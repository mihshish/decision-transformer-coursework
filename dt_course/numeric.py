"""Явное разделение режимов и общее обновление параметров для экспериментов."""
from contextlib import nullcontext
import torch


def precision_context(device, precision):
    if precision == 'fp32':
        return nullcontext()
    if (device, precision) not in {('cuda','amp_fp16'),('cpu','cpu_amp_fp16')}:
        raise ValueError(f'Недопустимая пара устройство/точность: {device}/{precision}')
    return torch.autocast(device_type=device,dtype=torch.float16)


def make_scaler(device, precision):
    return torch.amp.GradScaler(device, enabled=precision!='fp32', init_scale=1024.0)


def update(model, batch, optimizer, scaler, device, precision):
    from .model import last_action_loss
    optimizer.zero_grad(set_to_none=True)
    with precision_context(device,precision):
        loss=last_action_loss(model,batch)
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError('Нечисловая функция потерь')
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
    if precision=='fp32' and not bool(torch.isfinite(norm)):
        raise FloatingPointError('Нечисловая норма градиента FP32')
    before=scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    return float(loss.detach()),float(norm),scaler.get_scale()<before
