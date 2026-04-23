# ArticulateX

Implementation of

**[ArticulateX:](https://www.isca-archive.org/interspeech_2025/kumar25c_interspeech.html) A non-autoregressive direct S2S translation model that leverages a language-independent articulatory latent space.**

---

## Setup

```bash
# Install dependencies
pip install -r requirements.txt
```

---

## Quick Start
### 1. Full Training (with CVSS Data)

Prepare your parallel pair file (`configs/parallel_pair.txt`):
```
/path/to/german/001.wav /path/to/english/001.wav [english transcription]
/path/to/german/002.wav /path/to/english/002.wav [english transcription]
...
```

Then train:

```bash
# Single GPU
python training/train_s2a.py --config configs/articulatex.yaml

# Multi-GPU
torchrun --nproc_per_node=3 training/train_s2a.py --config configs/articulatex.yaml

# Resume from checkpoint
torchrun --nproc_per_node=3 training/train_s2a.py \
    --config configs/articulatex.yaml \
    --resume ./checkpoints/latest_checkpoint.pt
```

### 2. Inference


```bash
# Full pipeline: source audio → translated English audio
python inference.py \
    --config configs/articulatex.yaml \
    --checkpoint checkpoints/best_checkpoint.pt \
    --input path/to/source_language.wav \
    --output translated.wav
```

---

## Configuration

All hyperparameters are in [`configs/articulatex.yaml`](configs/articulatex.yaml):

| Section | Key Parameters |
|---------|---------------|
| **data** | `sample_rate: 16000`, `max_audio_sec: 4`, `articulatory_dim: 64` |
| **s2a_encoder** | `hidden_dim: 64`, `num_conformer_blocks: 4`, `lora_rank: 4`, `downsample_preset: "64x"` |
| **training** | `lr: 1e-3`, `batch_size: 64`, `num_epochs: 50`, `gradient_clip: 1.0` |
| **loss** | `mae_weight: 1.0`, `masked_pred_weight: 0.1`, `duration_weight: 0.1` |
| **a2mel** | `repo_id: Flux9665/ToucanTTS` (pretrained, auto-downloaded) |
| **vocoder** | `type: hifigan`, `sample_rate: 24000` |

### Downsampling Presets

The Feature Extractor downsampling can be configured:

```yaml
# 64× downsampling → ~1000 frames for 4s@16kHz (default)
downsample_preset: "64x"

# 256× downsampling → ~250 frames for 4s@16kHz
downsample_preset: "256x"

# Custom: list of [kernel_size, stride] pairs
downsample_configs: [[4,2],[6,2],[8,4],[10,4]]
```
---

## Citation

```bibtex
@inproceedings{kumar25c_interspeech,
  title     = {{ArticulateX: End-to-End Monolingual Speech Translation in Articulator Space}},
  author    = {Vishal Kumar and Vinayak Abrol},
  year      = {2025},
  booktitle = {{Interspeech 2025}},
  pages     = {11--15},
  doi       = {10.21437/Interspeech.2025-1305},
  issn      = {2958-1796},
}
```
