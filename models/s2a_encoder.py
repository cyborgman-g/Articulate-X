import torch
import math
import torch.nn as nn
import torch.nn.functional as F
from .sparse_ops import SparseLinear
from .lora import apply_lora, count_lora_parameters


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, dim, max_len=8192, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, dim, 2, dtype=torch.float) * (-math.log(10000.0) / dim)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class RelativeMultiHeadAttention(nn.Module):
    def __init__(self, dim, num_heads, dropout=0.1):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, 3 * dim)
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

        self.pos_bias = nn.Linear(dim, num_heads, bias=False)

    def _get_rel_pos_encoding(self, seq_len, device):
        positions = torch.arange(-(seq_len - 1), seq_len, dtype=torch.float, device=device)
        dim_range = torch.arange(0, self.dim, 2, dtype=torch.float, device=device)
        div_term = torch.exp(dim_range * (-math.log(10000.0) / self.dim))
        pe = torch.zeros(2 * seq_len - 1, self.dim, device=device)
        pe[:, 0::2] = torch.sin(positions.unsqueeze(1) * div_term)
        pe[:, 1::2] = torch.cos(positions.unsqueeze(1) * div_term)
        return pe

    def _rel_shift(self, x):
        B, H, T, _ = x.shape
        x = F.pad(x, (0, 1))
        x = x.view(B, H, -1, T)
        x = x[:, :, 1:, :]
        x = x.view(B, H, T, 2 * T - 1)
        x = x[:, :, :, :T]
        return x

    def forward(self, x, mask=None):
        B, T, C = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        content_score = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        rel_pe = self._get_rel_pos_encoding(T, x.device)
        rel_bias = self.pos_bias(rel_pe)
        rel_bias = rel_bias.permute(1, 0).unsqueeze(0).unsqueeze(2)
        rel_bias = rel_bias.expand(B, -1, T, -1)
        rel_score = self._rel_shift(rel_bias)

        attn = content_score + rel_score

        if mask is not None:
            attn = attn.masked_fill(
                mask.unsqueeze(1).unsqueeze(2), float("-inf")
            )

        attn = torch.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).reshape(B, T, C)
        return self.out_proj(out)


class AttentiveAvgPool(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attention = nn.Linear(dim, 1)

    def forward(self, x):
        x_t = x.transpose(1, 2)
        scores = torch.softmax(self.attention(x_t), dim=1)
        return (x_t * scores)


class FeatureExtractor(nn.Module):
    DOWNSAMPLE_PRESETS = {
        "64x":  [(4, 2), (6, 2), (8, 4), (10, 4)],
        "256x": [(8, 4), (10, 4), (12, 4), (14, 4)],
    }

    def __init__(self, in_channels=1, hidden_dim=64, downsample_preset="64x",
                 downsample_configs=None):
        super().__init__()
        self.dilated_blocks = nn.ModuleList()
        for n in range(4):
            self.dilated_blocks.append(nn.Sequential(
                nn.Conv1d(
                    in_channels if n == 0 else hidden_dim,
                    hidden_dim,
                    kernel_size=3 + 2 * n,
                    dilation=2 + n,
                    padding="same",
                ),
                nn.BatchNorm1d(hidden_dim),
                nn.LeakyReLU(0.2),
            ))

        if downsample_configs is not None:
            configs = downsample_configs
        else:
            configs = self.DOWNSAMPLE_PRESETS.get(downsample_preset, self.DOWNSAMPLE_PRESETS["64x"])

        self.downsample_blocks = nn.ModuleList()
        for k, s in configs:
            self.downsample_blocks.append(nn.Sequential(
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=k, stride=s, padding=k // 2),
                nn.BatchNorm1d(hidden_dim),
                nn.LeakyReLU(0.2),
            ))

        self.pool = AttentiveAvgPool(hidden_dim)

    def forward(self, x):
        for block in self.dilated_blocks:
            x = block(x)

        for block in self.downsample_blocks:
            x = block(x)
        return self.pool(x)



class ConformerBlock(nn.Module):
    def __init__(self, dim=64, num_heads=4, ff_mult=4, kernel_size=31, dropout=0.1):
        super().__init__()

        self.ff1 = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * ff_mult),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * ff_mult, dim),
            nn.Dropout(dropout),
        )

        self.attn_norm = nn.LayerNorm(dim)
        self.attn = RelativeMultiHeadAttention(dim, num_heads, dropout=dropout)

        self.conv_norm = nn.LayerNorm(dim)
        self.conv = nn.Sequential(
            nn.Conv1d(dim, dim * 2, 1),
            nn.GLU(dim=1),
            nn.Conv1d(dim, dim, kernel_size, padding=kernel_size // 2, groups=dim),
            nn.BatchNorm1d(dim),
            nn.SiLU(),
            nn.Conv1d(dim, dim, 1), 
            nn.Dropout(dropout),
        )

        self.ff2 = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * ff_mult),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * ff_mult, dim),
            nn.Dropout(dropout),
        )

        self.norm_out = nn.LayerNorm(dim)

    def forward(self, x, mask=None):
        x = x + 0.5 * self.ff1(x)

        x_norm = self.attn_norm(x)
        attn_out = self.attn(x_norm, mask=mask)
        x = x + attn_out

        x_norm = self.conv_norm(x)
        x = x + self.conv(x_norm.transpose(1, 2)).transpose(1, 2)

        x = x + 0.5 * self.ff2(x)

        return self.norm_out(x)


class SparseTransformerEncoder(nn.Module):
    def __init__(self, dim=64, num_heads=4, num_layers=2, rank=4, dropout=0.1):
        super().__init__()
        self.pe = SinusoidalPositionalEncoding(dim, dropout=dropout)
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(nn.ModuleDict({
                "norm1": nn.LayerNorm(dim),
                "attn": nn.MultiheadAttention(dim, num_heads, batch_first=True, dropout=dropout),
                "norm2": nn.LayerNorm(dim),
                "ff1": SparseLinear(dim, dim * 4, rank),
                "ff2": SparseLinear(dim * 4, dim, rank),
                "dropout": nn.Dropout(dropout),
            }))

    def forward(self, x, mask=None):
        x = self.pe(x)
        for layer in self.layers:
            x_norm = layer["norm1"](x)
            attn_out, _ = layer["attn"](x_norm, x_norm, x_norm, key_padding_mask=mask)
            x = x + attn_out
            x_norm = layer["norm2"](x)
            x = x + layer["dropout"](layer["ff2"](F.gelu(layer["ff1"](x_norm))))
        return x


class LengthPredictor(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(dim, 1),
        )

    def forward(self, encoder_output, mask=None):
        log_dur = self.proj(encoder_output).squeeze(-1)
        dur = torch.clamp(torch.exp(log_dur) - 1.0, min=0.0)
        if mask is not None:
            dur = dur.masked_fill(mask, 0.0)
        return dur


class SparseTransformerDecoder(nn.Module):
    def __init__(self, dim=64, num_heads=4, num_layers=2, rank=4, dropout=0.1):
        super().__init__()
        self.pe = SinusoidalPositionalEncoding(dim, dropout=dropout)
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(nn.ModuleDict({
                "norm1": nn.LayerNorm(dim),
                "self_attn": nn.MultiheadAttention(dim, num_heads, batch_first=True, dropout=dropout),
                "norm2": nn.LayerNorm(dim),
                "cross_attn": nn.MultiheadAttention(dim, num_heads, batch_first=True, dropout=dropout),
                "norm3": nn.LayerNorm(dim),
                "ff1": SparseLinear(dim, dim * 4, rank),
                "ff2": SparseLinear(dim * 4, dim, rank),
                "dropout": nn.Dropout(dropout),
            }))

    def forward(self, tgt, memory, tgt_mask=None, memory_mask=None):
        tgt = self.pe(tgt)
        for layer in self.layers:
            t_norm = layer["norm1"](tgt)
            sa_out, _ = layer["self_attn"](t_norm, t_norm, t_norm, key_padding_mask=tgt_mask)
            tgt = tgt + sa_out
            t_norm = layer["norm2"](tgt)
            ca_out, _ = layer["cross_attn"](t_norm, memory, memory, key_padding_mask=memory_mask)
            tgt = tgt + ca_out
            t_norm = layer["norm3"](tgt)
            tgt = tgt + layer["dropout"](layer["ff2"](F.gelu(layer["ff1"](t_norm))))
        return tgt


class SparseTransformer(nn.Module):
    def __init__(self, dim=64, num_heads=4, num_layers=2, rank=4, dropout=0.1):
        super().__init__()
        self.encoder = SparseTransformerEncoder(dim, num_heads, num_layers, rank, dropout)
        self.length_predictor = LengthPredictor(dim)
        self.decoder = SparseTransformerDecoder(dim, num_heads, num_layers, rank, dropout)

    def forward(self, x, mask=None):
        memory = self.encoder(x, mask)
        output = self.decoder(x, memory, tgt_mask=mask, memory_mask=mask)
        return output

    def predict_lengths(self, x, mask=None):
        memory = self.encoder(x, mask)
        return self.length_predictor(memory, mask)




class DurationPredictor(nn.Module):
    def __init__(self, hidden_dim=64, kernel_size=3, dropout=0.1):
        super().__init__()
        self.conv1 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size, padding=kernel_size // 2)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size, padding=kernel_size // 2)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)

        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x):
        residual = x
        h = x.transpose(1, 2)

        h = self.conv1(h)
        h = F.relu(h)
        h = self.norm1(h.transpose(1, 2)).transpose(1, 2)
        h = self.drop(h)

        h = self.conv2(h)
        h = F.relu(h)
        h = self.norm2(h.transpose(1, 2)).transpose(1, 2)
        h = self.drop(h)

        h = h.transpose(1, 2)
        h = h + residual

        log_dur = self.proj(h)
        dur = torch.clamp(torch.exp(log_dur) - 1.0, min=0.0)
        return dur.squeeze(-1)


class LengthRegulator(nn.Module):
    def forward(self, x, durations, max_len=None):
        batch_size, seq_len, hidden_dim = x.size()
        durations_int = torch.round(durations).long().clamp(min=0)
        output_lengths = durations_int.sum(dim=1)

        if max_len is None:
            max_len = output_lengths.max().item()
            
        expanded = torch.zeros(
            batch_size, max_len, hidden_dim, dtype=x.dtype, device=x.device
        )
        for b in range(batch_size):
            dur_b = durations_int[b]
            total = dur_b.sum().item()
            if total == 0:
                continue
            rep = torch.repeat_interleave(x[b], dur_b, dim=0)
            actual_len = min(rep.size(0), max_len)
            expanded[b, :actual_len] = rep[:actual_len]

        return expanded, output_lengths


class S2AEncoder(nn.Module):
    def __init__(
        self,
        hidden_dim=64,
        articulatory_dim=64,
        num_conformer_blocks=4,
        num_heads=4,
        ff_mult=4,
        conformer_kernel_size=31,
        sparse_transformer_layers=2,
        rank=4,
        dropout=0.1,
        downsample_preset="64x",
        downsample_configs=None,
        apply_lora_on_init=False,
    ):
        super().__init__()

        self.feature_extractor = FeatureExtractor(
            in_channels=1, hidden_dim=hidden_dim,
            downsample_preset=downsample_preset,
            downsample_configs=downsample_configs,
        )

        self.conformer_blocks = nn.ModuleList([
            ConformerBlock(
                dim=hidden_dim,
                num_heads=num_heads,
                ff_mult=ff_mult,
                kernel_size=conformer_kernel_size,
                dropout=dropout,
            )
            for _ in range(num_conformer_blocks)
        ])

        self.duration_predictor = DurationPredictor(
            hidden_dim=hidden_dim, dropout=dropout
        )
        self.length_regulator = LengthRegulator()

        self.sparse_transformer = SparseTransformer(
            dim=hidden_dim,
            num_heads=num_heads,
            num_layers=sparse_transformer_layers,
            rank=rank,
            dropout=dropout,
        )

        self.output_proj = nn.Linear(hidden_dim, articulatory_dim)
        if apply_lora_on_init:
            apply_lora(self, rank=rank, verbose=True)

    def forward(self, x, target_durations=None, src_mask=None):
        features = self.feature_extractor(x)
        for conformer in self.conformer_blocks:
            features = conformer(features)

        predicted_durations = self.duration_predictor(features)
        durations = target_durations if target_durations is not None else predicted_durations
        expanded, output_lengths = self.length_regulator(features, durations)

        articulatory_features = self.sparse_transformer(expanded)
        articulatory_features = self.output_proj(articulatory_features)

        return articulatory_features, predicted_durations, output_lengths


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


if __name__ == "__main__":
    model = S2AEncoder(hidden_dim=64, num_conformer_blocks=4, rank=4,
                       downsample_preset="64x", apply_lora_on_init=False)
    total, trainable = count_parameters(model)
    print(f"Total params:     {total / 1e6:.2f}M")
    print(f"Trainable params: {trainable / 1e6:.2f}M")

    x = torch.randn(2, 1, 64000)  # 4 sec @ 16kHz
    art, dur, lengths = model(x)
    print(f"Input:        {x.shape}")
    print(f"Articulatory: {art.shape}")
    print(f"Durations:    {dur.shape}")
    print(f"Lengths:      {lengths}")
