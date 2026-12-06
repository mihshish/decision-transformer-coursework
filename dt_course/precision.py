"""Подготовленный эксперимент точности. На CPU создаётся явный статус unavailable.

Замер памяти проводится отдельным процессом для каждой конфигурации. Скрипт
не выдаёт отношение размеров весов за экономию всей памяти обучения.
"""
from __future__ import annotations
from pathlib import Path
from contextlib import nullcontext
import argparse,json,time,subprocess,sys
import torch
import numpy as np

from .model import DecisionTransformer,last_action_loss
from .train import initialize


def probe(args):
    initialize(args.seed,2)
    if not torch.cuda.is_available():
        return {"status":"unavailable","reason":"CUDA GPU not available",
                "torch_version":str(torch.__version__),"measured_gpu_memory":False}
    device="cuda"
    model=DecisionTransformer(4,width=args.width,layers=args.layers,heads=4).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=5e-4)
    amp=args.precision=="amp_fp16"
    scaler=torch.amp.GradScaler("cuda",enabled=amp)
    rng=np.random.default_rng(args.seed)
    # Одинаковый фиксированный синтетический пакет предназначен только для
    # измерения вычислений. Он не служит доказательством качества управления.
    batch={"states":torch.tensor(rng.normal(size=(args.batch,args.context,4)),dtype=torch.float32,device=device),
           "actions":torch.tensor(rng.integers(2,size=(args.batch,args.context)),device=device),
           "rtg":torch.ones(args.batch,args.context,device=device),
           "times":torch.arange(args.context,device=device).expand(args.batch,-1),
           "mask":torch.ones(args.batch,args.context,dtype=torch.bool,device=device),
           "labels":torch.tensor(rng.integers(2,size=args.batch),device=device)}
    def step():
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.float16,enabled=amp):
            loss=last_action_loss(model,batch)
        scaler.scale(loss).backward();scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        scaler.step(optimizer);scaler.update()
        if not torch.isfinite(loss):raise FloatingPointError("nonfinite loss")
    for _ in range(10):step()
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    for _ in range(args.steps):step()
    torch.cuda.synchronize()
    result={"status":"completed","precision":args.precision,"context":args.context,
            "batch_size":args.batch,"width":args.width,"layers":args.layers,"seed":args.seed,
            "steps":args.steps,"seconds":time.perf_counter()-start,
            "peak_allocated_bytes":torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes":torch.cuda.max_memory_reserved(),
            "parameter_bytes":sum(p.numel()*p.element_size() for p in model.parameters()),
            "parameter_dtype":str(next(model.parameters()).dtype),
            "optimizer_state_bytes":sum(v.numel()*v.element_size() for state in optimizer.state.values() for v in state.values() if isinstance(v,torch.Tensor)),
            "gpu":torch.cuda.get_device_name(),"torch_version":str(torch.__version__),
            "purpose":"memory_and_timing_only_not_control_quality"}
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument("--output",default="results/precision_probe.json")
    p.add_argument("--context",type=int,default=64);p.add_argument("--batch",type=int,default=32)
    p.add_argument("--width",type=int,default=128);p.add_argument("--layers",type=int,default=4)
    p.add_argument("--steps",type=int,default=30);p.add_argument("--seed",type=int,default=17)
    p.add_argument("--precision",choices=["fp32","amp_fp16"],default="fp32")
    args=p.parse_args();result=probe(args)
    path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result))
    return 0 if result["status"]=="completed" else 2


if __name__=="__main__":raise SystemExit(main())
