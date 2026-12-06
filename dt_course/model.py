"""Компактный DT с явной причинной маской и дискретными действиями.

Порядок токенов (RTG_t, s_t, a_t). Действие предсказывается по выходу s_t,
поэтому правильное a_t и будущие токены не видны этому предсказанию.
Реализация написана для курсовой по архитектурному принципу Chen et al. (2021).
"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F


class CausalBlock(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, width * 4), nn.GELU(),
                                 nn.Linear(width * 4, width), nn.Dropout(dropout))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, allowed, padding, capture=False):
        z = self.norm1(x)
        value, attention = self.attn(z, z, z, attn_mask=allowed,
                                    key_padding_mask=padding,
                                    need_weights=capture, average_attn_weights=False)
        # Первый ключ доступен даже строкам дополнения. Не скрываем
        # вычислительные ошибки: нечисловые значения обнаруживаются при обучении.
        x = x + self.dropout(value)
        return x + self.mlp(self.norm2(x)), attention


class DecisionTransformer(nn.Module):
    def __init__(self, obs_dim, act_dim=2, width=64, layers=2, heads=4,
                 dropout=0.1, max_timestep=1024):
        super().__init__()
        self.config = dict(obs_dim=obs_dim, act_dim=act_dim, width=width,
                           layers=layers, heads=heads, dropout=dropout,
                           max_timestep=max_timestep)
        self.state_embedding = nn.Linear(obs_dim, width)
        self.return_embedding = nn.Linear(1, width)
        self.action_embedding = nn.Embedding(act_dim, width)
        self.time_embedding = nn.Embedding(max_timestep, width)
        self.input_norm = nn.LayerNorm(width)
        self.blocks = nn.ModuleList([CausalBlock(width, heads, dropout) for _ in range(layers)])
        self.output_norm = nn.LayerNorm(width)
        self.action_head = nn.Linear(width, act_dim)

    def forward(self, states, actions, rtg, times, mask, capture=False):
        batch, context, _ = states.shape
        t = self.time_embedding(times)
        tokens = torch.stack((self.return_embedding(rtg.unsqueeze(-1)) + t,
                              self.state_embedding(states) + t,
                              self.action_embedding(actions) + t), dim=2)
        x = self.input_norm(tokens.reshape(batch, 3 * context, -1))
        causal = torch.ones(3 * context, 3 * context, device=x.device, dtype=torch.bool).triu(1)
        padding = ~mask.repeat_interleave(3, dim=1)
        # Нулевой padding-токен разрешён как нейтральный ключ: предупреждает
        # полностью замаскированные строки, не раскрывая данные будущего.
        padding[:, 0] = False
        attention = []
        for block in self.blocks:
            x, weights = block(x, causal, padding, capture)
            if capture:
                attention.append(weights)
        logits = self.action_head(self.output_norm(x[:, 1::3]))
        return (logits, attention) if capture else logits


class BehaviorCloning(nn.Module):
    """Базовый метод: предсказание действия только по текущему наблюдению."""
    def __init__(self, obs_dim, act_dim=2, width=64):
        super().__init__()
        self.config = dict(obs_dim=obs_dim, act_dim=act_dim, width=width)
        self.net = nn.Sequential(nn.Linear(obs_dim, width), nn.Tanh(),
                                 nn.Linear(width, width), nn.Tanh(), nn.Linear(width, act_dim))

    def forward(self, states, **kwargs):
        return self.net(states)


def last_action_loss(model, batch):
    """Одна целевая метка на окно: одинаковое число целей при разных K."""
    logits = model(**{k: batch[k] for k in ["states", "actions", "rtg", "times", "mask"]})
    return F.cross_entropy(logits[:, -1].float(), batch["labels"])
