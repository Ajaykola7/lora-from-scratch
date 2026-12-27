"""Low-rank adapters (LoRA; Hu et al., 2021) and the other ways compared here of fine-tuning a few parameters.

A weight matrix W (out, in) stays frozen. Beside it two small matrices are trained, A (rank, in) and B (out, rank), and
the layer computes x W^T + scale * x A^T B^T. B starts at zero, so the model starts out unchanged. Afterwards the
product can be added into W (merged), leaving a model of the original shape and speed, or kept apart as a small file.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

ATTENTION = ("attention.qkv", "attention.out")
EVERY = ATTENTION + ("ffn.gate", "ffn.up", "ffn.down")


class LoRALinear(nn.Module):
    """A frozen linear layer plus a trainable low-rank update."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base, self.rank = base, rank
        self.scale = alpha / rank
        self.A = nn.Parameter(torch.empty(rank, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.base.weight.requires_grad_(False)
        self.merged = False

    def delta(self):
        """The update to the weight, (out, in)."""
        return self.scale * (self.B @ self.A)

    def forward(self, x):
        y = self.base(x)
        return y if self.merged else y + self.scale * F.linear(F.linear(x, self.A), self.B)

    @torch.no_grad()
    def merge(self):
        if not self.merged:
            self.base.weight += self.delta()
            self.merged = True

    @torch.no_grad()
    def unmerge(self):
        if self.merged:
            self.base.weight -= self.delta()
            self.merged = False


def _parent(model, path):
    *parents, name = path.split(".")
    module = model
    for part in parents:
        module = getattr(module, part)
    return module, name


def linear_paths(model, targets=EVERY):
    """Paths of the linear layers inside the blocks whose name ends with one of `targets`."""
    return [name for name, module in model.named_modules() if isinstance(module, (nn.Linear, LoRALinear)) and name.endswith(tuple(targets))]


def add_lora(model, rank, alpha=None, targets=EVERY):
    """Freeze the model and put an adapter beside every targeted linear layer. alpha defaults to 2 * rank, which keeps
    the scale alpha / rank at 2 whatever the rank. Returns the adapter modules by path."""
    for p in model.parameters():
        p.requires_grad_(False)
    added = {}
    for path in linear_paths(model, targets):
        parent, name = _parent(model, path)
        layer = getattr(parent, name)
        if isinstance(layer, LoRALinear):
            raise ValueError(f"{path} already has an adapter")
        wrapped = LoRALinear(layer, rank, 2 * rank if alpha is None else alpha).to(layer.weight.device)
        setattr(parent, name, wrapped)
        added[path] = wrapped
    return added


def adapters(model):
    return {name: module for name, module in model.named_modules() if isinstance(module, LoRALinear)}


def merge(model):
    for module in adapters(model).values():
        module.merge()


def unmerge(model):
    for module in adapters(model).values():
        module.unmerge()


def remove_lora(model, keep=False):
    """Take the adapters out again. keep=True first adds each update into its weight; otherwise the model goes back
    to exactly what it was."""
    for path, module in adapters(model).items():
        module.merge() if keep else module.unmerge()
        parent, name = _parent(model, path)
        setattr(parent, name, module.base)
    return model


def adapter_state(model):
    """Only what was trained: the A and B of every adapter, as a small state to save."""
    return {f"{path}.{key}": getattr(module, key).detach().cpu().clone() for path, module in adapters(model).items() for key in ("A", "B")}


def load_adapter_state(model, state):
    found = adapters(model)
    for name, value in state.items():
        path, key = name.rsplit(".", 1)
        with torch.no_grad():
            getattr(found[path], key).copy_(value)


def select(model, method, top=2):
    """Choose what a method trains by setting requires_grad. Returns the number of trainable values.

    full: everything. norms: only the gains of the normalisation layers. top: only the last `top` blocks and the final
    normalisation. embeddings: only the token embeddings (which are also the output layer)."""
    for p in model.parameters():
        p.requires_grad_(method == "full")
    if method == "norms":
        for name, p in model.named_parameters():
            p.requires_grad_("norm" in name)
    elif method == "top":
        for block in model.blocks[len(model.blocks) - top:]:
            for p in block.parameters():
                p.requires_grad_(True)
        model.norm.weight.requires_grad_(True)
    elif method == "embeddings":
        model.embed.weight.requires_grad_(True)
    elif method != "full":
        raise ValueError(f"unknown method {method!r}")
    return trainable(model)


def trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def singular_values(before, after, targets=EVERY):
    """For every targeted weight, the singular values of what full fine-tuning changed (after - before), largest
    first. `before` and `after` are state dicts of the plain model."""
    out = {}
    for name in before:
        if name.endswith(tuple(t + ".weight" for t in targets)):
            out[name] = torch.linalg.svdvals((after[name] - before[name]).double().cpu()).float()
    return out
