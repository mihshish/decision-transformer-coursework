"""Команды сбора данных, обучения и повторной оценки."""
from __future__ import annotations
from pathlib import Path
import argparse,json,time,platform,subprocess,sys
import numpy as np
import torch

from .data import collect_dataset,save_dataset,load_dataset,split_episodes,sha256_file
from .envs import specification
from .evaluate import evaluate,baseline
from .train import train,load_checkpoint,initialize
from .numeric import precision_context


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf-8")


def suite(args):
    root=Path(args.output)
    config=json.loads(Path(args.config).read_text(encoding="utf-8"))
    device=args.device
    if device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA недоступна; результаты GPU не создаются")
    root.mkdir(parents=True,exist_ok=True)
    started=time.time()
    manifest={"config":config,"platform":platform.platform(),"processor":platform.processor(),
              "cuda_available":torch.cuda.is_available(),"device":device,
              "torch":torch.__version__,"python":platform.python_version(),
              "started_unix":started,"completed":False}
    if device=="cuda":
        manifest["gpu"]=torch.cuda.get_device_name()
    write_json(root/"manifest.json",manifest)
    for name in config["environments"]:
        dataset_path=root/"data"/f"{name}.npz"
        if not dataset_path.exists():
            trajectories=collect_dataset(name,config["episodes"][name],config["data_seed"])
            save_dataset(trajectories,dataset_path)
        trajectories=load_dataset(dataset_path)
        training,validation=split_episodes(trajectories)
        write_json(root/"data"/f"{name}_manifest.json",{
            "sha256":sha256_file(dataset_path),"episodes":len(trajectories),
            "transitions":sum(len(t["actions"]) for t in trajectories),
            "returns":[float(t["rewards"].sum()) for t in trajectories],
            "training_ids":[t["episode_id"] for t in training],
            "validation_ids":[t["episode_id"] for t in validation],
            "data_seed":config["data_seed"],"split_seed":20261101,
            "collector":"PD-like controller with action noise" if name=="cartpole" else "random intermediate actions, mixed final correctness"})
        if name=="cartpole":
            for kind in ["random","controller"]:
                path=root/"baselines"/f"{name}_{kind}.json"
                if not path.exists():
                    write_json(path,baseline(name,kind,config["eval_episodes"][name],config["eval_seed"]))
        for seed in config["seeds"]:
            candidates=[("dt",k,p) for k in config["contexts"] for p in config["precisions"]]
            if config.get("behavior_cloning",True):
                candidates.append(("bc",1,"fp32"))
            for kind,context,precision in candidates:
                run_name=f"{name}_{kind}_k{context}_{precision}_s{seed}"
                directory=root/"runs"/run_name
                if (directory/"evaluation.json").exists():
                    print("SKIP",run_name,flush=True);continue
                if directory.exists():
                    raise RuntimeError(f"Незавершённый каталог {directory}; сохраните его и выберите новый выходной путь")
                print("TRAIN",run_name,flush=True)
                model,sampler,meta,log=train(training,name,context,seed,config["steps"][name],
                    config["batch_size"],directory,device,precision,kind,config["width"],config["layers"],
                    args.threads,config["learning_rate"])
                results={}
                for target in config["targets"][name]:
                    results[str(target)]=evaluate(model,name,context,sampler.mean,sampler.std,
                        config["eval_episodes"][name],target,config["eval_seed"],device,precision)
                write_json(directory/"evaluation.json",results)
                # Валидация фиксированными новыми окнами; не используется для выбора
                # результата по тестовым эпизодам или продления отдельного режима.
                from .data import SequenceSampler
                from .model import last_action_loss
                validator=SequenceSampler(validation,context,specification(name)["return_scale"],
                                          seed+991,sampler.mean,sampler.std)
                model.eval()
                with torch.no_grad():
                    validation_loss=float(last_action_loss(model,validator.batch(128,device,final_only=name=="memory")))
                write_json(directory/"validation.json",{"loss":validation_loss,"window_seed":seed+991})
                main_score=np.mean(results[str(config["targets"][name][-1])]["returns"])
                print(f"DONE {run_name} return={main_score:.3f} train={meta['train_seconds']:.1f}s",flush=True)
                del model
                if device=="cuda":torch.cuda.empty_cache()
    manifest.update(completed=True,elapsed_seconds=time.time()-started)
    write_json(root/"manifest.json",manifest)


def reevaluate(args):
    model, meta = load_checkpoint(args.checkpoint)
    precision = meta.get('precision', 'fp32')
    device = args.device or ('cuda' if precision == 'amp_fp16' else 'cpu')
    precision_context(device, precision)
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('Для выбранного режима оценки требуется доступная CUDA')
    initialize(meta['seed'], meta.get('threads', 2))
    target = args.target
    if meta['environment'].startswith('pendulum_'):
        torch.backends.mha.set_fastpath_enabled(False)
        if target is None:
            target = meta.get('target_return')
            sidecar = Path(args.checkpoint).with_name('training.json')
            if target is None and sidecar.is_file():
                saved = json.loads(sidecar.read_text(encoding='utf-8'))['metadata']
                if all(saved[name] == meta[name] for name in ('environment', 'context', 'seed', 'kind', 'precision')):
                    target = saved.get('target_return')
            if target is None:
                raise ValueError('Укажите целевой RTG Pendulum параметром --target')
    result = evaluate(model.to(device), meta['environment'], meta['context'],
                      np.asarray(meta['mean']), np.asarray(meta['std']),
                      args.episodes, target, args.seed, device, precision)
    write_json(args.output, result)
    print(json.dumps({'mean_return': float(np.mean(result['returns'])), 'episodes': args.episodes,
                      'device': device, 'precision': precision}))


def main():
    parser=argparse.ArgumentParser(description="Курсовая работа Алгоритм DT (Decision Transformer)")
    subs=parser.add_subparsers(dest="command",required=True)
    p=subs.add_parser("suite");p.add_argument("--config",default="configs/pilot.json")
    p.add_argument("--output",default="results/pilot");p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--threads",type=int,default=2);p.set_defaults(func=suite)
    p=subs.add_parser("evaluate");p.add_argument("checkpoint");p.add_argument("--episodes",type=int,default=40)
    p.add_argument("--target",type=float,default=None);p.add_argument("--seed",type=int,default=200000)
    p.add_argument("--device",choices=["cpu","cuda"])
    p.add_argument("--output",default="results/recheck.json")
    p.set_defaults(func=reevaluate)
    args=parser.parse_args();args.func(args)


if __name__=="__main__":main()
