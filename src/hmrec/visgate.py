"""VisGate reimplementation for the H&M candidate-reranking protocol."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class VisGate(nn.Module):
    """Context-dependent fusion of ID and pretrained visual item embeddings."""

    def __init__(self, visual, dimension=256, max_len=50, gate_hidden=128):
        super().__init__()
        self.register_buffer("visual", torch.as_tensor(visual), persistent=False)
        self.projector = nn.Sequential(nn.Linear(visual.shape[-1], dimension), nn.GELU(),
                                       nn.Linear(dimension, dimension))
        self.mask_id = len(visual)
        self.ids = nn.Embedding(self.mask_id + 1, dimension, padding_idx=0)
        self.position = nn.Embedding(max_len, dimension)
        self.id_norm = nn.LayerNorm(dimension)
        self.visual_norm = nn.LayerNorm(dimension)
        self.context_norm = nn.LayerNorm(dimension)
        layer = nn.TransformerEncoderLayer(dimension, 4, 4 * dimension, 0.1, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        # Factor the first affine layer into item and context terms to avoid concatenating
        # the same item features for every shopper and masked position.
        self.item_gate = nn.Linear(2 * dimension, gate_hidden)
        self.context_gate = nn.Linear(dimension, gate_hidden, bias=False)
        self.gate_dropout = nn.Dropout(0.1)
        self.gate_out = nn.Linear(gate_hidden, dimension)
        self.alpha = nn.Parameter(torch.tensor(1.0))
        self.scale = math.sqrt(dimension)
        self.max_len = max_len

    def prepare_images(self):
        """Freeze the projector and cache its output on the already-aligned vocabulary."""
        self.projector.requires_grad_(False)
        with torch.no_grad():
            projected = torch.cat([self.projector(block) for block in self.visual.split(8192)])
        self.register_buffer("projected", projected, persistent=False)

    def encode(self, items):
        positions = torch.arange(items.shape[1], device=items.device)
        tokens = self.ids(items) + self.position(positions)
        encoded = self.encoder(tokens, src_key_padding_mask=items.eq(0))
        return self.context_norm(encoded)

    def item_terms(self, items):
        identity = self.id_norm(self.ids(items))
        visual = self.visual_norm(self.projected[items])
        item_gate = self.item_gate(torch.cat([identity, visual], dim=-1))
        return identity, self.alpha * visual, item_gate

    def scores(self, contexts, item_terms, regularize=False):
        """Score aligned pairs or a per-context candidate matrix with broadcasting."""
        identity, visual, item_gate = item_terms
        user_gate = self.context_gate(contexts)
        if item_gate.ndim > user_gate.ndim:
            user_gate = user_gate.unsqueeze(1)
            contexts = contexts.unsqueeze(1)
        gate = self.gate_out(self.gate_dropout(F.relu(item_gate + user_gate))).sigmoid()
        fused = visual + gate * (identity - visual)
        logits = (fused * contexts).sum(-1).float() / self.scale
        if regularize:
            gate = gate.float()
            return logits, (4 * gate * (1 - gate)).mean(), (gate.mean() - 0.5).abs()
        return logits


def freeze_visual_projector(model, sequences, device, seed, steps, window=3, batch=512):
    """Learn the visual projector from distinct nearby purchases and in-batch negatives."""
    if steps < 1:
        raise ValueError("Visual pretraining requires at least one step")
    rng = torch.Generator(device="cpu").manual_seed(seed)
    optimizer = torch.optim.Adam(model.projector.parameters(), lr=3e-4)
    log_tau = nn.Parameter(torch.tensor(math.log(0.1), device=device))
    optimizer.add_param_group({"params": [log_tau]})
    lengths = sequences.ne(0).sum(1)
    eligible = lengths.ge(2).nonzero().flatten()
    if not len(eligible):
        raise ValueError("Visual pretraining requires histories with at least two purchases")
    done = 0
    while done < steps:
        order = eligible[torch.randperm(len(eligible), generator=rng)]
        for idx in order.split(batch):
            count = lengths[idx]
            if len(count) < 2:
                continue
            left = sequences.shape[1] - count + (torch.rand(len(idx), generator=rng) * (count - 1)).long()
            width = (sequences.shape[1] - left - 1).clamp(max=window)
            right = left + 1 + (torch.rand(len(idx), generator=rng) * width).long()
            a = sequences[idx, left].to(device)
            b = sequences[idx, right].to(device)
            keep = (a != b) & model.visual[a].ne(0).any(-1) & model.visual[b].ne(0).any(-1)
            a, b = a[keep], b[keep]
            if len(a) < 2:
                continue
            x = F.normalize(model.projector(model.visual[a]), dim=-1)
            y = F.normalize(model.projector(model.visual[b]), dim=-1)
            logits = (x @ y.T) / log_tau.exp().clamp(0.02, 1.0)
            eye = torch.eye(len(a), device=device, dtype=torch.bool)
            logits = logits.masked_fill(((b[None, :] == a[:, None]) |
                                        (b[None, :] == b[:, None])) & ~eye, -torch.inf)
            loss = F.cross_entropy(logits, torch.arange(len(a), device=device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            done += 1
            if done == steps:
                break
        else:
            if done == 0:
                raise ValueError("No distinct neighboring items with available images")
    model.prepare_images()
    return float(loss.detach())
