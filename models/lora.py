import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LowRankLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True, rank=4):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank

        self.A = nn.Parameter(torch.empty(rank, in_features))
        self.B = nn.Parameter(torch.empty(out_features, rank))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.bias = None

        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        fan_in = in_features
        bound = 1.0 / math.sqrt(fan_in)
        nn.init.uniform_(self.B, -bound, bound)

    def forward(self, x):
        weight = self.B @ self.A
        return F.linear(x, weight, self.bias)

    def extra_repr(self):
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, bias={self.bias is not None}"
        )


class LowRankConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 padding=0, dilation=1, groups=1, bias=True, rank=4,
                 padding_mode='zeros'):
        super().__init__()
        self.rank = rank

        self.conv_A = nn.Conv1d(
            in_channels, rank, kernel_size,
            stride=stride, padding=padding, dilation=dilation,
            groups=groups, bias=False, padding_mode=padding_mode,
        )
        self.conv_B = nn.Conv1d(rank, out_channels, kernel_size=1, bias=bias)

        nn.init.kaiming_uniform_(self.conv_A.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.conv_B.weight, a=math.sqrt(5))

    def forward(self, x):
        return self.conv_B(self.conv_A(x))

    def extra_repr(self):
        return f"rank={self.rank}"


def _replace_module(parent, attr_name, new_module):
    setattr(parent, attr_name, new_module)


def apply_lora(model, rank=4, verbose=False):
    from .sparse_ops import SparseLinear

    replaced = 0
    skipped = 0
    replacements = []
    skip_parents = set()

    for name, module in model.named_modules():
        if isinstance(module, nn.MultiheadAttention):
            skip_parents.add(id(module))

    for name, module in model.named_modules():
        if module is model:
            continue
        if id(module) in skip_parents:
            skipped += 1
            continue

        for attr_name, child in module.named_children():
            if isinstance(child, (SparseLinear, LowRankLinear, LowRankConv1d)):
                skipped += 1
                continue

            if isinstance(child, nn.Linear):
                if child.in_features < rank or child.out_features < rank:
                    skipped += 1
                    continue
                new = LowRankLinear(
                    child.in_features, child.out_features,
                    bias=(child.bias is not None), rank=rank,
                )
                replacements.append((module, attr_name, new))
                replaced += 1

            elif isinstance(child, nn.Conv1d):
                if child.groups > 1:
                    skipped += 1
                    continue
                if child.in_channels < rank or child.out_channels < rank:
                    skipped += 1
                    continue
                new = LowRankConv1d(
                    child.in_channels, child.out_channels,
                    kernel_size=child.kernel_size[0],
                    stride=child.stride[0],
                    padding=child.padding[0] if isinstance(child.padding, tuple) else child.padding,
                    dilation=child.dilation[0],
                    groups=child.groups,
                    bias=(child.bias is not None),
                    rank=rank,
                    padding_mode=child.padding_mode,
                )
                replacements.append((module, attr_name, new))
                replaced += 1

    for parent, attr, new_mod in replacements:
        _replace_module(parent, attr, new_mod)

    if verbose:
        print(f"[LoRA] Replaced {replaced} layers with low-rank (rank={rank}), skipped {skipped}")

    return model


def count_lora_parameters(model):
    trainable = 0
    frozen = 0
    for p in model.parameters():
        if p.requires_grad:
            trainable += p.numel()
        else:
            frozen += p.numel()
    return trainable, frozen
