"""Повторяемый факторный эксперимент по контексту и AMP на Pendulum-v1."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import time

import gymnasium
import numpy as np
import torch

from .data import SequenceSampler, collect_dataset, load_dataset, save_dataset, sha256_file, split_episodes
from .envs import make_env
from .evaluate import evaluate
from .model import last_action_loss
from .numeric import precision_context
from .pendulum import GAMMA, N_ANGLE, N_VELOCITY, NOISE, RETURN_SCALE, teacher_action, teacher_grid, view
from .train import initialize, train

FINISHED='completed.json'
REGIMES=(
    ('angle','dt',1,'fp32'),
    ('angle','dt',4,'fp32'),
    ('angle','dt',12,'fp32'),
    ('full','dt',1,'fp32'),
    ('full','dt',4,'fp32'),
    ('angle','bc',1,'fp32'),
    ('full','dt',1,'cpu_amp_fp16'),
)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path,data):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    tmp.replace(path)


def key(setting,seed):
    observation,kind,k,precision=setting
    return f'{observation}_{kind}_k{k}_{precision}_s{seed}'


def fixed_baselines(seeds):
    results={}
    for method in ('random','teacher'):
        env=make_env('pendulum_full')
        returns=[]
        try:
            for seed in seeds:
                obs,_=env.reset(seed=seed)
                rng=np.random.default_rng(seed+77003)
                score=0.0
                while True:
                    action=teacher_action(obs) if method=='teacher' else int(rng.integers(3))
                    obs,r,terminated,truncated,_=env.step(action)
                    score+=r
                    if terminated or truncated:break
                returns.append(score)
        finally:
            env.close()
        results[method]={'episode_seeds':list(seeds),'returns':returns,'mean':float(np.mean(returns))}
    return results


def prepare(root, config):
    root=Path(root)
    dataset=root/'data'/'pendulum.npz'
    if not dataset.exists():
        print('DATA: сбор фиксированных траекторий Pendulum',flush=True)
        records=collect_dataset('pendulum_full',config['data_episodes'],config['data_seed'])
        save_dataset(records,dataset)
        del records
    records=load_dataset(dataset)
    training,validation=split_episodes(records,config['split_seed'])
    assert len(records)==config['data_episodes']
    assert all(len(t['actions'])==200 for t in records)
    assert not {t['episode_id'] for t in training}&{t['episode_id'] for t in validation}
    seeds=range(config['eval_seed'],config['eval_seed']+config['eval_episodes'])
    assert not {t['seed'] for t in records}&set(seeds)
    target=float(np.quantile([float(t['rtg'][0]) for t in training],config['target_quantile']))
    if not (root/'baselines.json').exists():
        print('BASELINE: случайная стратегия и контроллер с полным состоянием',flush=True)
        write_json(root/'baselines.json',fixed_baselines(seeds))
    baseline=read_json(root/'baselines.json')
    assert all(baseline[method]['episode_seeds']==list(seeds) for method in ('teacher','random'))
    assert baseline['teacher']['mean']>baseline['random']['mean']
    data_manifest=dict(sha256=sha256_file(dataset),episodes=len(records),steps=200,transitions=len(records)*200,
        training_ids=[t['episode_id'] for t in training],validation_ids=[t['episode_id'] for t in validation],
        data_seed=config['data_seed'],split_seed=config['split_seed'],
        return_mean=float(np.mean([t['rtg'][0] for t in records])),
        return_min=float(np.min([t['rtg'][0] for t in records])),
        return_max=float(np.max([t['rtg'][0] for t in records])),
        target_return=target,target_quantile=config['target_quantile'],
        teacher=dict(gamma=GAMMA,angle_points=N_ANGLE,speed_points=N_VELOCITY,
                     iterations=180,residual=teacher_grid()[1],noise=list(NOISE)))
    if (root/'data_manifest.json').exists():
        assert read_json(root/'data_manifest.json')==data_manifest, 'Набор данных изменился'
    else:
        write_json(root/'data_manifest.json',data_manifest)
    return dict(full=(training,validation),
        angle=tuple([{**t,'states':view(t['states'],True)} for t in partition] for partition in (training,validation))), data_manifest


def validation_score(model,data,fit,k,seed,precision,episodes):
    validator=SequenceSampler(data,k,RETURN_SCALE,seed+991,fit.mean,fit.std)
    batch=validator.batch(episodes)
    before=model.training
    model.eval()
    with torch.no_grad(),precision_context('cpu',precision):
        loss=float(last_action_loss(model,batch))
    model.train(before)
    if not math.isfinite(loss):raise FloatingPointError('Нечисловая проверочная ошибка')
    return loss


def run_one(root,config,setting,seed,records,target):
    observation,kind,k,precision=setting
    directory=root/'runs'/key(setting,seed)
    if (directory/FINISHED).exists():
        print('SKIP',directory.name,flush=True)
        return
    if directory.exists():
        raise RuntimeError(f'Незавершённый каталог {directory}; сохраните его отдельно перед повтором')
    training,validation=records[observation]
    checkpoints=[]
    pause_seconds=0.0
    def observer(step,model,sampler):
        nonlocal pause_seconds
        if step in config['validation_steps']:
            before=time.perf_counter()
            loss=validation_score(model,validation,sampler,k,seed,precision,config['validation_windows'])
            pause_seconds+=time.perf_counter()-before
            checkpoints.append({'step':step,'loss':loss})
    print('TRAIN',directory.name,flush=True)
    model,sampler,meta,log=train(training,f'pendulum_{observation}',k,seed,config['steps'],config['batch_size'],directory,
                                  'cpu',precision,kind,config['width'],config['layers'],config['threads'],
                                  config['learning_rate'],observer)
    meta['validation_seconds']=pause_seconds
    meta['train_seconds_net']=max(0.0,meta['train_seconds']-pause_seconds)
    meta['target_return']=target
    write_json(directory/'training.json',{'metadata':meta,'log':log})
    write_json(directory/'validation.json',{'windows':config['validation_windows'],'seed':seed+991,'checkpoints':checkpoints})
    result=evaluate(model,f'pendulum_{observation}',k,sampler.mean,sampler.std,
        config['eval_episodes'],target,config['eval_seed'],'cpu',precision)
    score=float(np.mean(result['returns']))
    assert math.isfinite(score) and len(result['returns'])==config['eval_episodes']
    write_json(directory/'evaluation.json',result)
    write_json(directory/FINISHED,{'mean_return':score, 'sha256':{
        name:sha256_file(directory/name) for name in ('training.json','validation.json','evaluation.json','model.pt')}})
    print(f'DONE {directory.name} return={score:.2f} loss={checkpoints[-1]["loss"]:.4f} '
          f'skipped={meta["skipped_steps"]} time={meta["train_seconds_net"]:.1f}s',flush=True)


def run(root,config_path):
    root=Path(root);config=read_json(config_path)
    assert config['steps'] in config['validation_steps'] and max(config['validation_steps'])==config['steps']
    assert len(config['seeds'])==len(set(config['seeds']))
    root.mkdir(parents=True,exist_ok=True)
    config_snapshot=root/'protocol.json'
    if config_snapshot.exists():
        if read_json(config_snapshot)!=config:raise ValueError('Выбранный каталог принадлежит другому протоколу')
    else:write_json(config_snapshot,config)
    initialize(config['seeds'][0],config['threads'])
    torch.backends.mha.set_fastpath_enabled(False)
    records,data=prepare(root,config)
    regimes=tuple(tuple(s) for s in config.get('regimes',REGIMES))
    for i,seed in enumerate(config['seeds']):
        # Rotating order controls systematic warm-up effects; do not use these
        # training durations for the isolated precision memory/timing comparison.
        order=regimes[i%len(regimes):]+regimes[:i%len(regimes)]
        for setting in order:
            run_one(root,config,setting,seed,records,data['target_return'])
    status={'completed':True,'device':'cpu','precision_modes':['fp32','cpu_amp_fp16'],
            'platform':platform.platform(),'processor':platform.processor(),
            'python':platform.python_version(),'torch':str(torch.__version__),
            'gymnasium':gymnasium.__version__,'numpy':np.__version__,
            'dataset_sha256':data['sha256'],'run_count':len(regimes)*len(config['seeds']),
            'regimes':[list(s) for s in regimes]}
    write_json(root/'manifest.json',status)
    print(json.dumps(status,ensure_ascii=False),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/final_cpu.json')
    parser.add_argument('--output',default='results/final')
    args=parser.parse_args()
    run(args.output,args.config)


if __name__=='__main__':main()
