import torch
import torch.nn as nn
import torch.nn.functional as F


class MAELoss(nn.Module):
    def forward(self, pred, target, mask=None):
        loss = F.l1_loss(pred, target, reduction="none")
        if mask is not None:
            mask = mask.unsqueeze(-1).float()
            loss = (loss * mask).sum() / mask.sum().clamp(min=1) / pred.size(-1)
        else:
            loss = loss.mean()
        return loss


class MaskedPredictionLoss(nn.Module):
    def __init__(self, mask_ratio=0.15):
        super().__init__()
        self.mask_ratio = mask_ratio

    def forward(self, pred, target, mask=None):
        B, T, C = pred.shape
        device = pred.device
        rand_mask = torch.rand(B, T, device=device) < self.mask_ratio

        if mask is not None:
            rand_mask = rand_mask & mask
        if rand_mask.any():
            rand_mask_expanded = rand_mask.unsqueeze(-1).float()
            loss = F.l1_loss(pred, target, reduction="none")
            loss = (loss * rand_mask_expanded).sum() / rand_mask_expanded.sum().clamp(min=1) / C
        else:
            loss = torch.tensor(0.0, device=device)
        return loss


class DurationLoss(nn.Module):
    def forward(self, pred_dur, target_dur, mask=None):
        loss = F.mse_loss(pred_dur, target_dur, reduction="none")
        if mask is not None:
            mask = mask.float()
            loss = (loss * mask).sum() / mask.sum().clamp(min=1)
        else:
            loss = loss.mean()
        return loss


class S2ALoss(nn.Module):
    def __init__(self, mae_weight=1.0, masked_pred_weight=0.1, duration_weight=0.1, mask_ratio=0.15):
        super().__init__()
        self.mae_weight = mae_weight
        self.masked_pred_weight = masked_pred_weight
        self.duration_weight = duration_weight

        self.mae_loss = MAELoss()
        self.masked_pred_loss = MaskedPredictionLoss(mask_ratio=mask_ratio)
        self.duration_loss = DurationLoss()

    def forward(self, pred_art, target_art, pred_dur, target_dur, art_mask=None, dur_mask=None):
        l_mae = self.mae_loss(pred_art, target_art, art_mask)
        l_masked = self.masked_pred_loss(pred_art, target_art, art_mask)
        l_dur = self.duration_loss(pred_dur, target_dur, dur_mask)

        total = (
            self.mae_weight * l_mae
            + self.masked_pred_weight * l_masked
            + self.duration_weight * l_dur
        )

        loss_dict = {
            "loss/total": total.item(),
            "loss/mae": l_mae.item(),
            "loss/masked_pred": l_masked.item(),
            "loss/duration": l_dur.item(),
        }

        return total, loss_dict


class MultiResSTFTLoss(nn.Module):
    def __init__(self, fft_sizes=(512, 1024, 2048), hop_sizes=(120, 240, 480), win_sizes=(512, 1024, 2048)):
        super().__init__()
        self.fft_sizes = fft_sizes
        self.hop_sizes = hop_sizes
        self.win_sizes = win_sizes

    def _stft_loss(self, pred, target, fft_size, hop_size, win_size):
        window = torch.hann_window(win_size, device=pred.device)

        pred_stft = torch.stft(pred, fft_size, hop_size, win_size, window, return_complex=True)
        target_stft = torch.stft(target, fft_size, hop_size, win_size, window, return_complex=True)

        pred_mag = torch.abs(pred_stft)
        target_mag = torch.abs(target_stft)

        sc = torch.norm(target_mag - pred_mag, p="fro") / torch.norm(target_mag, p="fro").clamp(min=1e-8)

        log_mag = F.l1_loss(
            torch.log(pred_mag.clamp(min=1e-8)),
            torch.log(target_mag.clamp(min=1e-8)),
        )

        return sc, log_mag

    def forward(self, pred, target):
        if pred.dim() == 3:
            pred = pred.squeeze(1)
        if target.dim() == 3:
            target = target.squeeze(1)

        sc_loss = 0.0
        mag_loss = 0.0

        for fft, hop, win in zip(self.fft_sizes, self.hop_sizes, self.win_sizes):
            sc, mag = self._stft_loss(pred, target, fft, hop, win)
            sc_loss += sc
            mag_loss += mag

        n = len(self.fft_sizes)
        return sc_loss / n, mag_loss / n
