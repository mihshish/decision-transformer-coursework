"""Обучение с журналом, общей единицей бюджета и сохранением модели."""
from __future__ import annotations

from pathlib import Path
import hashlib, json, random, time, platform
import numpy as np
import torch

from .model import DecisionTransformer, BehaviorCloning, last_action_loss
from .data import SequenceSampler
from .envs import specification
from .numeric import make_scaler, precision_context, update


def initialize(seed, threads=2):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def train(trajectories, name, context, seed, steps, batch_size, outdir,
          device="cpu", precision="fp32", kind="dt", width=64, layers=2,
          threads=2, learning_rate=3e-4, observer=None):
    initialize(seed,threads)
    precision_context(device,precision)  # Защита от неявной подмены устройства.
    spec = specification(name)
    sampler = SequenceSampler(trajectories, context, spec["return_scale"], seed=seed+101)
    model = (DecisionTransformer(spec["obs_dim"], act_dim=spec["act_dim"], width=width, layers=layers)
             if kind == "dt" else BehaviorCloning(spec["obs_dim"], act_dim=spec["act_dim"],width=width))
    model.to(device)
    init_hash=hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest()
    optimizer = torch.optim.AdamW(model.parameters(),lr=learning_rate,weight_decay=1e-4)
    scaler = make_scaler(device,precision)
    observed_dtypes=set()
    def record_dtype(module, inputs, output):
        observed_dtypes.add(str(output.dtype))
    handle=(model.action_head if kind=='dt' else model.net[-1]).register_forward_hook(record_dtype)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    start = time.perf_counter()
    log=[]
    skipped=0
    model.train()
    for step in range(1,steps+1):
        batch=sampler.batch(batch_size,device,final_only=name=="memory")
        loss,grad_norm,skip=update(model,batch,optimizer,scaler,device,precision)
        skipped += int(skip)
        if step == 1 or step%100==0 or step==steps:
            log.append({"step":step,"loss":loss,"grad_norm":grad_norm if np.isfinite(grad_norm) else None,
                        "elapsed_seconds":time.perf_counter()-start})
        if observer is not None:observer(step,model,sampler)
    handle.remove()
    expected_dtype='torch.float32' if precision=='fp32' else 'torch.float16'
    if observed_dtypes!={expected_dtype}:raise RuntimeError(f'Ожидался {expected_dtype}, получены {observed_dtypes}')
    if device=="cuda":
        torch.cuda.synchronize()
    duration=time.perf_counter()-start
    memory={"peak_allocated_bytes":torch.cuda.max_memory_allocated() if device=="cuda" else None,
            "peak_reserved_bytes":torch.cuda.max_memory_reserved() if device=="cuda" else None}
    metadata=dict(environment=name,context=context,seed=seed,steps=steps,batch_size=batch_size,
                  target_actions=steps*batch_size, input_timesteps=steps*batch_size*context,
                  precision=precision,device=device,kind=kind,model_config=model.config,
                  train_seconds=duration,skipped_steps=skipped,parameters=sum(p.numel() for p in model.parameters()),
                  optimizer="AdamW",learning_rate=learning_rate,weight_decay=1e-4,grad_clip_norm=1.0,
                  loss="cross_entropy_last_action",mean=sampler.mean.tolist(),std=sampler.std.tolist(),
                  return_scale=spec["return_scale"],torch_version=str(torch.__version__),
                  numpy_version=np.__version__,python_version=platform.python_version(),
                  threads=threads,initial_parameter_sha256=init_hash,logit_dtype=expected_dtype,
                  parameter_dtype=str(next(model.parameters()).dtype),grad_scale_final=scaler.get_scale(),
                  training_episode_ids=[t["episode_id"] for t in trajectories],**memory)
    outdir=Path(outdir)
    outdir.mkdir(parents=True,exist_ok=False)
    torch.save({"state_dict":{k:v.detach().cpu() for k,v in model.state_dict().items()},
                "metadata":metadata},outdir/"model.pt")
    (outdir/"training.json").write_text(json.dumps({"metadata":metadata,"log":log},indent=2),encoding="utf-8")
    return model,sampler,metadata,log


def load_checkpoint(path,device="cpu"):
    checkpoint=torch.load(path,map_location="cpu",weights_only=True)
    meta=checkpoint["metadata"]
    cls=DecisionTransformer if meta["kind"]=="dt" else BehaviorCloning
    model=cls(**meta["model_config"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(),meta
