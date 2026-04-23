import torch
import math
import torch.nn as nn
import torch.nn.functional as F


class _STE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, threshold):
        mask = (torch.abs(weight) > torch.abs(threshold)).float()
        ctx.save_for_backward(mask)
        return weight * mask

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None          


class SparseLinear(nn.Module):
    def __init__(self, in_features, out_features, rank=4):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.lora_A = nn.Parameter(
            torch.randn(in_features, rank) / math.sqrt(rank)
        )
        self.lora_B = nn.Parameter(torch.zeros(rank, out_features))
        self.threshold = nn.Parameter(torch.tensor(0.01))

    def forward(self, x):
        weight = self.lora_A @ self.lora_B
        sparse_weight = _STE.apply(weight, self.threshold)
        return F.linear(x, sparse_weight.t())

    def extra_repr(self):
        return (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"rank={self.rank}"
        )


class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    @torch.no_grad()
    def update(self, model):
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.shadow[name].mul_(self.decay).add_(
                    param.data, alpha=1.0 - self.decay
                )

    def apply_shadow(self, model):
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name])

    def restore(self, model):
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.backup:
                param.data.copy_(self.backup[name])
        self.backup = {}

    def state_dict(self):
        return {"shadow": self.shadow, "decay": self.decay}

    def load_state_dict(self, state_dict):
        self.shadow = state_dict["shadow"]
        self.decay = state_dict["decay"]
