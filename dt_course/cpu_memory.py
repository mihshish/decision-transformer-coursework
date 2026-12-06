"""Измерения памяти обучения на CPU в новых процессах, по фактическим выделениям."""
from __future__ import annotations

import argparse
import ctypes
import gc
import gzip
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

import numpy as np
import torch

from .data import SequenceSampler, load_dataset, sha256_file
from .final_study import read_json, write_json
from .model import DecisionTransformer
from .numeric import make_scaler, update
from .pendulum import RETURN_SCALE
from .train import initialize


def process_memory():
    """Пик частной зарегистрированной памяти; не размер файла подкачки и не VRAM."""
    if sys.platform!='win32':return None
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[
            (name,ctypes.c_size_t) for name in ('PeakWorkingSetSize','WorkingSetSize',
            'QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage',
            'QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage','PrivateUsage')]
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.GetCurrentProcess.argtypes=[]
    kernel.GetCurrentProcess.restype=wintypes.HANDLE
    psapi=ctypes.WinDLL('psapi',use_last_error=True)
    function=psapi.GetProcessMemoryInfo
    function.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
    function.restype=wintypes.BOOL
    counters=Counters();counters.cb=ctypes.sizeof(counters)
    if not function(kernel.GetCurrentProcess(),ctypes.byref(counters),counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return {'private_commit_bytes':counters.PrivateUsage,'peak_private_commit_bytes':counters.PeakPagefileUsage}


def trace_memory(trace_path, measured_steps):
    trace=read_json(trace_path)
    events=trace['traceEvents']
    scopes=[e for e in events if e.get('name')=='warm_training_measurement' and e.get('ph')=='X']
    assert len(scopes)==1
    scope=scopes[0];start=scope['ts'];stop=start+scope['dur']
    memory=[e for e in events if e.get('name')=='[memory]' and e.get('args',{}).get('Device Type')==0]
    if not memory:raise RuntimeError('В трассе нет событий CPU-аллокатора PyTorch')
    ordered=sorted(memory,key=lambda e:e['ts'])
    # Cross-check counter values by accounting signed allocations, not by
    # summing all allocations over time. Device Type 0 = CPU in c10.
    live=0;peak=0;before_scope=None;points=[]
    for ev in ordered:
        fields=ev['args']; delta=int(fields['Bytes']); value=int(fields['Total Allocated'])
        live+=delta
        if live!=value or live<0:
            raise RuntimeError(f'Нарушен баланс выделений: {live} != {value}')
        if ev['ts']<start:before_scope=live
        if start<=ev['ts']<=stop:
            peak=max(peak,live)
        points.append([ev['ts']-start,delta,value])
    assert before_scope is not None and before_scope>0 and peak>before_scope
    assert len([e for e in events if e.get('name')=='profiled_update' and e.get('ph')=='X'])==measured_steps
    return peak,before_scope,points


def make_batch(root, seed, context, batch_size):
    manifest=read_json(root/'data_manifest.json')
    dataset=root/'data'/'pendulum.npz'
    if sha256_file(dataset)!=manifest['sha256']:raise RuntimeError('Набор данных изменился')
    records=load_dataset(dataset)
    lookup={t['episode_id']:t for t in records}
    training=[lookup[i] for i in manifest['training_ids']]
    sampler=SequenceSampler(training,context,RETURN_SCALE,seed+101)
    return sampler.batch(batch_size)


def single(root, output, context, precision, repeat):
    config=read_json(root/'protocol.json');seed=config['seeds'][0]
    initialize(seed,config['threads'])
    torch.backends.mha.set_fastpath_enabled(False)
    batch=make_batch(root,seed,context,config['batch_size'])
    def make_model():
        model=DecisionTransformer(3,act_dim=3,width=config['width'],layers=config['layers'])
        optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=1e-4)
        return model,optimizer,make_scaler('cpu',precision)
    def step(model,optimizer,scaler):
        _,_,skipped=update(model,batch,optimizer,scaler,'cpu',precision)
        if skipped:raise FloatingPointError('Пропуск обновления в замере памяти')
    gc.collect()
    before=process_memory()
    model,optimizer,scaler=make_model()
    for _ in range(8):step(model,optimizer,scaler)
    times=[]
    for _ in range(25):
        start=time.perf_counter()
        step(model,optimizer,scaler)
        times.append(time.perf_counter()-start)
    after=process_memory()
    del model,optimizer,scaler
    gc.collect()

    # Model and optimizer are constructed inside the trace so live parameters
    # and AdamW buffers are counted even after the warm-up stage has passed.
    # NumPy-backed inputs exist beforehand and are accounted for separately.
    initialize(seed,config['threads'])
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                                profile_memory=True,record_shapes=False,with_stack=False) as profiler:
        model,optimizer,scaler=make_model()
        for _ in range(8):step(model,optimizer,scaler)
        optimizer.zero_grad(set_to_none=True)
        with torch.profiler.record_function('warm_training_measurement'):
            for _ in range(5):
                with torch.profiler.record_function('profiled_update'):
                    step(model,optimizer,scaler)
    output.parent.mkdir(parents=True,exist_ok=True)
    trace=output.with_suffix('.trace.json')
    profiler.export_chrome_trace(str(trace))
    peak,base,events=trace_memory(trace,5)
    trace.unlink()
    events_path=output.with_suffix('.allocations.json.gz')
    with gzip.open(events_path,'wt',encoding='utf-8') as handle:
        json.dump(events,handle,separators=(',',':'))
    parameter_bytes=sum(v.numel()*v.element_size() for v in model.parameters())
    optimizer_bytes=sum(v.numel()*v.element_size() for state in optimizer.state.values()
                        for v in state.values() if isinstance(v,torch.Tensor))
    assert base>=parameter_bytes+optimizer_bytes
    input_bytes=sum(value.numel()*value.element_size() for value in batch.values())
    result={'context':context,'observation':'full','precision':precision,'repeat':repeat,'seed':seed,
            'width':config['width'],'layers':config['layers'],'batch_size':config['batch_size'],
            'peak_traced_bytes':peak,'pre_step_traced_bytes':base,'input_bytes':input_bytes,
            'peak_with_inputs_bytes':peak+input_bytes,'parameters_bytes':parameter_bytes,
            'optimizer_bytes':optimizer_bytes,'param_dtype':str(next(model.parameters()).dtype),
            'time_seconds':times,'median_step_seconds':statistics.median(times),
            'windows_before':before,'windows_after_unprofiled':after,
            'torch':str(torch.__version__),'platform':platform.platform(),'threads':config['threads'],
            'trace_events_sha256':sha256_file(events_path),'trace_events_count':len(events)}
    write_json(output,result)
    print(f'PROFILE {precision} K={context} r={repeat}: {result["peak_with_inputs_bytes"]/2**20:.3f} MiB, '
          f'{result["median_step_seconds"]*1000:.2f} ms/update',flush=True)


def run(root,output,contexts,repeats):
    output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for repeat in range(1,repeats+1):
        for context in (contexts if repeat%2 else contexts[::-1]):
            modes=('fp32','cpu_amp_fp16') if repeat%2 else ('cpu_amp_fp16','fp32')
            for mode in modes:
                path=output/f'k{context}_{mode}_{repeat}.json'
                if not path.exists():
                    subprocess.run([sys.executable,'-u','-m','dt_course.cpu_memory','--root',str(root),
                        '--single',str(path),'--contexts',str(context),'--precision',mode,'--repeat',str(repeat)],check=True)
                data=read_json(path)
                assert (data['context'],data['precision'],data['repeat'])==(context,mode,repeat)
                rows.append(data)
    write_json(output/'measurements.json',{'contexts':contexts,'repeats':repeats,'results':rows})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('results/final'))
    parser.add_argument('--output',type=Path,default=Path('results/final/memory'))
    parser.add_argument('--contexts',type=int,nargs='+',default=[1,4,12])
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--single',type=Path)
    parser.add_argument('--precision',choices=['fp32','cpu_amp_fp16'],default='fp32')
    parser.add_argument('--repeat',type=int,default=1)
    a=parser.parse_args()
    if a.single:single(a.root,a.single,a.contexts[0],a.precision,a.repeat)
    else:run(a.root,a.output,a.contexts,a.repeats)


if __name__=='__main__':main()
