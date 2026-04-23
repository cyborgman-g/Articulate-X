import os
import sys
import time
import math
import yaml
import random
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import soundfile as sf
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.s2a_encoder import S2AEncoder, count_parameters
from models.sparse_ops import EMA
from training.losses import S2ALoss
from utils.logging_utils import Logger
from utils.checkpoint import CheckpointManager




def setup_ddp():
    """Initialize distributed training. Returns (rank, world_size, device)."""
    if "RANK" in os.environ:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        dist.init_process_group(backend="nccl")
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
        return rank, world_size, device
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return 0, 1, device


def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()


def set_seed(seed, rank=0):
    seed = seed + rank
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False





def _english_text_from_pair_field(third_field: str) -> str:
    """
    Third column is the English transcript, written as `[ ... ]` where the brackets are delimiters, not part of the spoken text.
    """
    s = third_field.strip()
    if len(s) >= 2 and s[0] == "[" and s[-1] == "]":
        return s[1:-1].strip()
    return s


def _load_mono_wav(path: str, target_sr: int, max_samples: int) -> torch.Tensor:
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = torch.from_numpy(data).mean(dim=1, keepdim=True).T.contiguous()
    if sr != target_sr:
        new_len = max(1, int(round(wav.size(-1) * float(target_sr) / float(sr))))
        wav = F.interpolate(wav.unsqueeze(0), size=new_len, mode="linear", align_corners=False).squeeze(0)
    if wav.size(-1) > max_samples:
        wav = wav[:, :max_samples]
    return wav


class TranslationDataset(Dataset):
    def __init__(
        self,
        parallel_pair_file: str,
        sample_rate: int,
        max_audio_sec: float,
        articulatory_dim: int = 64,
    ):
        self.sample_rate = int(sample_rate)
        self.max_samples = int(self.sample_rate * float(max_audio_sec))
        self.articulatory_dim = int(articulatory_dim)

        from utils.ToucanInference import ArticulatoryCombinedTextFrontend
        self.articulatory_model = ArticulatoryCombinedTextFrontend(language="eng", add_silence_to_end=True)

        self.rows: list[tuple[str, str, str]] = []
        with open(parallel_pair_file, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split(None, 2)
                if len(parts) < 3:
                    continue
                src_path, en_path, third = parts[0], parts[1], parts[2]
                en_text = _english_text_from_pair_field(third)
                self.rows.append((src_path, en_path, en_text))

        if not self.rows:
            raise ValueError(f"No valid rows in parallel pair file: {parallel_pair_file}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        src_path, en_path, en_text = self.rows[idx]
        source_audio = _load_mono_wav(src_path, self.sample_rate, self.max_samples)
        parallel_en_audio = _load_mono_wav(en_path, self.sample_rate, self.max_samples)

        art_seq = self.articulatory_model.string_to_tensor(en_text, input_phonemes=False)
        if art_seq.dim() != 2 or art_seq.size(-1) != self.articulatory_dim:
            raise RuntimeError(
                f"Expected articulatory tensor [T, {self.articulatory_dim}], got {tuple(art_seq.shape)}"
            )
        articulatory_features = art_seq.transpose(0, 1).contiguous()
        return source_audio, parallel_en_audio, articulatory_features


    def collate_fn(self, batch):
        src_audios, en_audios, arts = zip(*batch)

        max_src = max(a.size(-1) for a in src_audios)
        max_en = max(a.size(-1) for a in en_audios)
        max_art = max(a.size(-1) for a in arts)

        B = len(batch)
        C_art = arts[0].size(0)

        src_padded = torch.zeros(B, 1, max_src)
        en_padded = torch.zeros(B, 1, max_en)
        art_padded = torch.zeros(B, C_art, max_art)
        src_mask = torch.zeros(B, max_src, dtype=torch.bool)
        en_mask = torch.zeros(B, max_en, dtype=torch.bool)
        art_mask = torch.zeros(B, max_art, dtype=torch.bool)

        for i, (s, e, art) in enumerate(zip(src_audios, en_audios, arts)):
            ls, le, lart = s.size(-1), e.size(-1), art.size(-1)
            src_padded[i, :, :ls] = s
            en_padded[i, :, :le] = e
            art_padded[i, :, :lart] = art
            src_mask[i, :ls] = True
            en_mask[i, :le] = True
            art_mask[i, :lart] = True

        return src_padded, en_padded, art_padded, src_mask, en_mask, art_mask



def compute_duration_targets(art_features, encoder_seq_len):
    B = art_features.size(0)
    T_art = art_features.size(-1)
    base_dur = T_art // encoder_seq_len
    remainder = T_art % encoder_seq_len

    durations = torch.full((B, encoder_seq_len), base_dur, dtype=torch.float32, device=art_features.device)
    if remainder > 0:
        durations[:, :remainder] += 1.0

    return durations




def train(cfg, args):
    rank, world_size, device = setup_ddp()
    set_seed(cfg["training"]["seed"], rank)

    is_distributed = world_size > 1
    is_main = rank == 0

    s2a_cfg = cfg["s2a_encoder"]
    data_cfg = cfg["data"]

    ds_preset = s2a_cfg.get("downsample_preset", "64x")
    ds_configs = s2a_cfg.get("downsample_configs", None)
    if ds_configs:
        ds_configs = [tuple(pair) for pair in ds_configs]

    model = S2AEncoder(
        hidden_dim=s2a_cfg["hidden_dim"],
        articulatory_dim=data_cfg.get("articulatory_dim", 64),
        num_conformer_blocks=s2a_cfg["num_conformer_blocks"],
        num_heads=s2a_cfg["num_heads"],
        ff_mult=s2a_cfg["ff_mult"],
        conformer_kernel_size=s2a_cfg["conformer_kernel_size"],
        sparse_transformer_layers=s2a_cfg["sparse_transformer_layers"],
        rank=s2a_cfg["lora_rank"],
        dropout=s2a_cfg["dropout"],
        downsample_preset=ds_preset,
        downsample_configs=ds_configs,
        apply_lora_on_init=s2a_cfg.get("apply_lora", False),
    ).to(device)

    total_p, train_p = count_parameters(model)

    if is_distributed:
        model = DDP(
            model,
            device_ids=[device],
            find_unused_parameters=cfg["training"].get("find_unused_parameters", False),
        )

    train_cfg = cfg["training"]
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=train_cfg["lr"],
        betas=tuple(train_cfg["betas"]),
        eps=train_cfg["eps"],
        weight_decay=train_cfg.get("weight_decay", 1e-6),
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=train_cfg["T_max"],
        eta_min=train_cfg.get("eta_min", 1e-6),
    )

    use_amp = train_cfg.get("mixed_precision", True) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ema = None
    ema_cfg = train_cfg.get("ema", {})
    if ema_cfg.get("enabled", False):
        raw_model = model.module if hasattr(model, "module") else model
        ema = EMA(raw_model, decay=ema_cfg.get("decay", 0.999))

    loss_cfg = cfg["loss"]
    loss_fn = S2ALoss(
        mae_weight=loss_cfg["mae_weight"],
        masked_pred_weight=loss_cfg["masked_pred_weight"],
        duration_weight=loss_cfg["duration_weight"],
        mask_ratio=loss_cfg.get("mask_ratio", 0.15),
    )

    batch_size = args.batch_size or train_cfg["batch_size"]
    data_cfg = cfg["data"]
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    pair_rel = data_cfg.get("parallel_pair_file", "configs/parallel_pair.txt")
    train_pair_path = os.path.normpath(os.path.join(repo_root, pair_rel))
    train_dataset = TranslationDataset(
        parallel_pair_file=train_pair_path,
        sample_rate=data_cfg["sample_rate"],
        max_audio_sec=data_cfg["max_audio_sec"],
        articulatory_dim=data_cfg["articulatory_dim"],
    )
    train_sampler = DistributedSampler(train_dataset, shuffle=True) if is_distributed else None
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        collate_fn=train_dataset.collate_fn,
        num_workers=data_cfg.get("num_workers", 4),
        pin_memory=data_cfg.get("pin_memory", True),
        drop_last=True,
    )


    logger = Logger(cfg, rank=rank)
    ckpt_mgr = CheckpointManager(cfg, rank=rank)

    start_epoch = 0
    global_step = 0
    best_loss = float("inf")

    resume_path = args.resume or ckpt_mgr.get_resume_path(cfg)
    if resume_path:
        start_epoch, global_step, best_loss = ckpt_mgr.load(resume_path, model, optimizer, scheduler, scaler, ema)


    num_epochs = train_cfg["num_epochs"]
    grad_accum_steps = train_cfg.get("gradient_accumulation_steps", 1)
    grad_clip = train_cfg.get("gradient_clip_max_norm", 1.0)
    save_interval = cfg["checkpoint"].get("save_interval", 5000)
    max_steps = args.max_steps


    model.train()
    epoch_start_time = time.time()
    mb_stats_every = getattr(logger, "minibatch_stats_interval", 20)

    for epoch in range(start_epoch, num_epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        epoch_loss_sums = {}
        epoch_steps = 0
        epoch_t0 = time.time()
        last_grad_norm = None

        for batch_idx, batch in enumerate(train_loader):
            src_audio, _en_audio, art, src_mask, _en_mask, art_mask = [
                x.to(device, non_blocking=True) for x in batch
            ]

            with torch.amp.autocast("cuda", enabled=use_amp):
                pred_art, pred_dur, output_lengths = model(src_audio)

                art_target = art.transpose(1, 2)
                T_pred = pred_art.size(1)
                T_target = art_target.size(1)
                min_T = min(T_pred, T_target)

                pred_art_aligned = pred_art[:, :min_T, :]
                art_target_aligned = art_target[:, :min_T, :]
                art_mask_aligned = art_mask[:, :min_T] if art_mask.size(1) >= min_T else None

                enc_T = pred_dur.size(1)
                dur_targets = compute_duration_targets(art, enc_T).to(device)
                dur_mask = torch.ones(pred_dur.shape, dtype=torch.bool, device=device)

                loss, loss_dict = loss_fn(
                    pred_art_aligned,
                    art_target_aligned,
                    pred_dur,
                    dur_targets,
                    art_mask=art_mask_aligned,
                    dur_mask=dur_mask,
                )

                loss = loss / grad_accum_steps

            scaler.scale(loss).backward()
            if (batch_idx + 1) % grad_accum_steps == 0:
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    filter(lambda p: p.requires_grad, model.parameters()),
                    grad_clip,
                )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

                last_grad_norm = grad_norm.item() if isinstance(grad_norm, torch.Tensor) else float(grad_norm)
                if ema is not None:
                    raw_m = model.module if hasattr(model, "module") else model
                    ema.update(raw_m)

                global_step += 1
                if logger.should_log(global_step):
                    logger.log_scalars(loss_dict, global_step)
                    logger.log_scalar("train/grad_norm", last_grad_norm, global_step)
                    logger.log_learning_rate(optimizer, global_step)
                    logger.log_scalar("train/epoch", epoch, global_step)

                if global_step % save_interval == 0:
                    ckpt_mgr.save(
                        model, optimizer, scheduler, scaler, ema,
                        epoch,
                        global_step,
                        loss_dict["loss/total"],
                        best_loss,
                        is_best=False,
                    )

                if max_steps and global_step >= max_steps:
                    logger.close()
                    cleanup_ddp()
                    return

            for k, v in loss_dict.items():
                epoch_loss_sums[k] = epoch_loss_sums.get(k, 0.0) + float(v)
            epoch_steps += 1
            if (
                is_main
                and mb_stats_every > 0
                and (batch_idx + 1) % mb_stats_every == 0
            ):
                B = src_audio.size(0)
                src_lens = src_mask.sum(dim=1).float()
                en_lens = _en_mask.sum(dim=1).float()
                art_lens = art_mask.sum(dim=1).float()
                src_std = src_lens.std(unbiased=False).item()
                en_std = en_lens.std(unbiased=False).item()
                art_std = art_lens.std(unbiased=False).item()
                gn_str = f"{last_grad_norm:.4f}" if last_grad_norm is not None else "—"
                logger.info(
                    f"[minibatch {batch_idx + 1}] epoch {epoch + 1}/{num_epochs} "
                    f"B={B} global_step={global_step} | "
                    f"src_samples μ={src_lens.mean().item():.0f} σ={src_std:.1f} "
                    f"en_samples μ={en_lens.mean().item():.0f} σ={en_std:.1f} "
                    f"art_frames μ={art_lens.mean().item():.1f} σ={art_std:.1f} | "
                    f"T_pred={T_pred} T_target={T_target} min_T={min_T} | "
                    f"loss={loss_dict['loss/total']:.4f} "
                    f"mae={loss_dict['loss/mae']:.4f} "
                    f"mask={loss_dict['loss/masked_pred']:.4f} "
                    f"dur={loss_dict['loss/duration']:.4f} | "
                    f"grad_norm={gn_str}"
                )
                logger.log_event(
                    {
                        "kind": "minibatch_stats",
                        "epoch": epoch + 1,
                        "batch_in_epoch": batch_idx + 1,
                        "global_step": global_step,
                        "batch_size": B,
                        "src_len_mean": src_lens.mean().item(),
                        "src_len_std": src_std,
                        "en_len_mean": en_lens.mean().item(),
                        "en_len_std": en_std,
                        "art_len_mean": art_lens.mean().item(),
                        "art_len_std": art_std,
                        "T_pred": int(T_pred),
                        "T_target": int(T_target),
                        "min_T": int(min_T),
                        **{k.replace("/", "_"): v for k, v in loss_dict.items()},
                        "grad_norm": last_grad_norm,
                    }
                )
        scheduler.step()

        n_batches = max(epoch_steps, 1)
        avg = {k: epoch_loss_sums.get(k, 0.0) / n_batches for k in sorted(epoch_loss_sums.keys())}
        epoch_wall = time.time() - epoch_t0
        if is_main:
            lr0 = optimizer.param_groups[0]["lr"]
            logger.info(
                f"[epoch {epoch + 1}/{num_epochs} done] "
                f"batches={epoch_steps} wall_s={epoch_wall:.1f} lr={lr0:.2e} | "
                f"avg loss={avg.get('loss/total', 0.0):.4f} "
                f"mae={avg.get('loss/mae', 0.0):.4f} "
                f"mask={avg.get('loss/masked_pred', 0.0):.4f} "
                f"dur={avg.get('loss/duration', 0.0):.4f}"
            )
            logger.log_event(
                {
                    "kind": "epoch_stats",
                    "epoch": epoch + 1,
                    "num_batches": epoch_steps,
                    "wall_seconds": epoch_wall,
                    "lr": lr0,
                    **{f"avg_{k.replace('/', '_')}": v for k, v in avg.items()},
                }
            )
            
        epoch_avg_loss = avg.get("loss/total", float("inf"))
        is_best = epoch_avg_loss < best_loss
        if is_best:
            best_loss = epoch_avg_loss

        ckpt_mgr.save(
            model, optimizer, scheduler, scaler, ema,
            epoch + 1,
            global_step,
            epoch_avg_loss,
            best_loss,
            is_best=is_best,
        )

        epoch_start_time = time.time()

    logger.close()
    cleanup_ddp()



def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/articulatex.yaml", help="Path to config YAML")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--max_steps", type=int, default=None, help="Max training steps (for smoke test)")
    parser.add_argument("--batch_size", type=int, default=None, help="Override batch size")
    return parser.parse_args()


def main():
    args = parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    train(cfg, args)


if __name__ == "__main__":
    main()
