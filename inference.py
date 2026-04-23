import os
import sys
import yaml
import argparse
import time

import torch
import torch.nn.functional as F
import soundfile as sf
import numpy as np


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.s2a_encoder import S2AEncoder
from models.a2mel_vocoder import A2MelVocoder, PostNet




def load_audio(path: str, target_sr: int = 16000, max_sec: float = 12.0):
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = torch.from_numpy(data).mean(dim=1, keepdim=True).T.contiguous()   # [1, T]
    if sr != target_sr:
        new_len = max(1, int(round(wav.size(-1) * float(target_sr) / float(sr))))
        wav = F.interpolate(wav.unsqueeze(0), size=new_len, mode="linear", align_corners=False).squeeze(0)
    max_samples = int(target_sr * max_sec)
    if wav.size(-1) > max_samples:
        wav = wav[:, :max_samples]
    return wav.unsqueeze(0)                                                  # [1, 1, T]


def main():
    parser = argparse.ArgumentParser(description="ArticulateX Inference")
    parser.add_argument("--config", type=str, default="configs/articulatex.yaml")
    parser.add_argument("--checkpoint", type=str, default=None, help="S2A encoder checkpoint")
    parser.add_argument("--input", type=str, required=True, help="Input wav file (source language)")
    parser.add_argument("--output", type=str, default="translated_output.wav", help="Output wav file")
    parser.add_argument("--device", type=str, default=None, help="Device (auto-detects if not set)")
    parser.add_argument("--s2a_only", action="store_true", help="Output articulatory features only (no A2Mel/Vocoder)")
    parser.add_argument("--no_postnet", action="store_true", help="Disable CDiffuse post-processing")
    parser.add_argument("--language", type=str, default="eng", help="Target language code")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    s2a_cfg = cfg["s2a_encoder"]
    ds_preset = s2a_cfg.get("downsample_preset", "64x")
    ds_configs = s2a_cfg.get("downsample_configs", None)
    if ds_configs:
        ds_configs = [tuple(pair) for pair in ds_configs]

    data_cfg = cfg["data"]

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

    if args.checkpoint and not args.no_checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"], strict=False)

    elif not args.no_checkpoint:
        ckpt_dir = cfg.get("checkpoint", {}).get("save_dir", "./checkpoints")
        latest = os.path.join(ckpt_dir, "latest_checkpoint.pt")
        if os.path.isfile(latest):
            print(f"Loading latest checkpoint: {latest}")
            ckpt = torch.load(latest, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model"], strict=False)
        else:
            print("WARNING: No checkpoint found, using random weights.")

    model.eval()
    sample_rate = data_cfg["sample_rate"]
    max_sec = data_cfg.get("max_inference_sec", 12)
    audio = load_audio(args.input, target_sr=sample_rate, max_sec=max_sec).to(device)
    print(f"Input: {args.input} {audio.shape} ({audio.size(-1)/sample_rate:.2f}s  {sample_rate}Hz)")


    t0 = time.time()
    with torch.inference_mode():
        art_features, pred_dur, out_lengths = model(audio)
    s2a_time = time.time() - t0
    print(f"S2A Encoder: {art_features.shape} articulatory features in {s2a_time:.3f}s")
    print(f"  Predicted durations: mean={pred_dur.mean().item():.2f}, sum={pred_dur.sum().item():.0f}")

    if args.s2a_only:
        out_path = args.output.replace(".wav", "_articulatory.pt")
        torch.save({
            "articulatory_features": art_features.cpu(),
            "predicted_durations": pred_dur.cpu(),
            "output_lengths": out_lengths.cpu(),
        }, out_path)
        print(f"Saved articulatory features to: {out_path}")
        return

    a2mel_vocoder = A2MelVocoder(device=str(device))
    art_seq = art_features[0]
    actual_len = out_lengths[0].item()
    if actual_len > 0 and actual_len < art_seq.size(0):
        art_seq = art_seq[:actual_len]

    art_seq = torch.clamp(art_seq, 0.0, 1.0)

    t0 = time.time()
    waveform, mel = a2mel_vocoder(art_seq, language=args.language)
    a2mel_time = time.time() - t0
    print(f"A2Mel+Vocoder: mel={mel.shape}, wave={waveform.shape} in {a2mel_time:.3f}s")

    if not args.no_postnet:
        postnet = PostNet(enabled=False)
        waveform = postnet(waveform)

    wav_np = waveform.numpy()
    output_sr = a2mel_vocoder.sample_rate
    sf.write(args.output, wav_np, output_sr, subtype="PCM_16")
    total_time = s2a_time + a2mel_time
    rtf = total_time / (audio.size(-1) / sample_rate)
    print(f"\nOutput saved: {args.output} ({len(wav_np)/output_sr:.2f}s  {output_sr}Hz)")
    print(f"Total inference: {total_time:.3f}s | RTF: {rtf:.3f}")


if __name__ == "__main__":
    main()
