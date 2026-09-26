"""Compact, mask-aware MulT-inspired model; not an exact MMSA reproduction.

Reference: thuiar/MMSA a94e65d07fa1ae0d44e552390074b29b0898edfd,
src/MMSA/models/singleTask/MULT.py. Retains six directed crossmodal
branches, three temporal memory branches, and residual fusion.
"""
import math

import torch
from torch import nn


class AttentionBlock(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.query_norm = nn.LayerNorm(dim)
        self.context_norm = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.ff_norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, 4 * dim), nn.ReLU(),
                                nn.Dropout(dropout), nn.Linear(4 * dim, dim))
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, context, valid):
        q = self.query_norm(query)
        kv = self.context_norm(context)
        # need_weights=True uses explicit attention operations; no weights are
        # exported or interpreted as explanations in this stage.
        attended, _ = self.attention(q, kv, kv, key_padding_mask=~valid,
                                     need_weights=True, average_attn_weights=False)
        h = query + self.dropout(attended)
        h = h + self.dropout(self.ff(self.ff_norm(h)))
        return h.masked_fill(~valid[..., None], 0)


class MulTAdapted(nn.Module):
    def __init__(self, name, cfg):
        super().__init__()
        if name != "M4_MulT":
            raise ValueError(name)
        self.name = name
        dim, heads = cfg["mult_dim"], cfg["mult_heads"]
        self.dim = dim
        self.projections = nn.ModuleList([nn.Linear(d, dim, bias=False) for d in (768, 74, 35)])
        self.input_dropout = nn.Dropout(cfg["dropout"])
        self.cross = nn.ModuleDict({
            f"{target}_{source}": nn.ModuleList([
                AttentionBlock(dim, heads, cfg["dropout"]) for _ in range(cfg["mult_cross_layers"])])
            for target in range(3) for source in range(3) if target != source
        })
        self.cross_norm = nn.ModuleDict({key: nn.LayerNorm(dim) for key in self.cross})
        self.memory = nn.ModuleList([nn.ModuleList([
            AttentionBlock(2 * dim, heads, cfg["dropout"]) for _ in range(cfg["mult_memory_layers"])])
            for _ in range(3)])
        self.memory_norm = nn.ModuleList([nn.LayerNorm(2 * dim) for _ in range(3)])
        combined = 6 * dim
        self.fusion = nn.Sequential(nn.Linear(combined, combined), nn.ReLU(),
                                    nn.Dropout(cfg["dropout"]), nn.Linear(combined, combined))
        self.classification_head = nn.Linear(combined, 3)
        self.regression_head = nn.Linear(combined, 1)
        pos = torch.arange(50, dtype=torch.float32)[:, None]
        frequencies = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000) / dim))
        pe = torch.zeros(50, dim)
        pe[:, 0::2] = torch.sin(pos * frequencies)
        pe[:, 1::2] = torch.cos(pos * frequencies)
        self.register_buffer("position_encoding", pe[None])

    def forward(self, xs, lengths):
        t = xs[0].shape[1]
        valid = torch.arange(t, device=xs[0].device)[None] < lengths.to(xs[0].device)[:, None]
        hs = [self.input_dropout(proj(x) * math.sqrt(self.dim) + self.position_encoding[:, :t])
              .masked_fill(~valid[..., None], 0) for proj, x in zip(self.projections, xs)]
        pooled = []
        for target in range(3):
            branches = []
            for source in range(3):
                if source == target:
                    continue
                key = f"{target}_{source}"
                q = hs[target]
                for block in self.cross[key]:
                    q = block(q, hs[source], valid)
                branches.append(self.cross_norm[key](q).masked_fill(~valid[..., None], 0))
            h = torch.cat(branches, dim=-1)
            for block in self.memory[target]:
                h = block(h, h, valid)
            h = self.memory_norm[target](h).masked_fill(~valid[..., None], 0)
            pooled.append(h.sum(1) / lengths.to(h.device)[:, None])
        fused = torch.cat(pooled, dim=-1)
        fused = fused + self.fusion(fused)
        return self.classification_head(fused), 3 * torch.tanh(self.regression_head(fused).squeeze(1)), None
