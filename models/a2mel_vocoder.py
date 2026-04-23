"""
Uses the pretrained ToucanTTS (A2Mel) and HiFiGAN from the IMS Toucan toolkit.Downloads weights from HuggingFace Hub on first use.
articulatory features [T, 64] → ToucanTTS → mel [T', spec_ch] → HiFiGAN → waveform [T'']
"""

import os
import torch
import torch.nn as nn


def _lazy_imports():
    from huggingface_hub import hf_hub_download
    return hf_hub_download


class A2MelVocoder(nn.Module):
    def __init__(self, device="cpu", cache_dir=None):
        super().__init__()
        self.device = device
        self.cache_dir = cache_dir
        self._tts_model = None
        self._vocoder = None
        self._default_emb = None
        self._loaded = False

    def _ensure_loaded(self):
        if self._loaded:
            return

        import sys
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if project_root not in sys.path:
            sys.path.insert(0, project_root)

        from utils.ToucanInference import ToucanTTS, HiFiGAN, get_language_id

        hf_hub_download = _lazy_imports()

        tts_path = hf_hub_download(
            repo_id="Flux9665/ToucanTTS", filename="ToucanTTS.pt",
            cache_dir=self.cache_dir
        )
        voc_path = hf_hub_download(
            repo_id="Flux9665/ToucanTTS", filename="Vocoder.pt",
            cache_dir=self.cache_dir
        )

        tts_ckpt = torch.load(tts_path, map_location="cpu", weights_only=False)
        self._tts_model = ToucanTTS(
            weights=tts_ckpt["model"], config=tts_ckpt["config"]
        )
        self._tts_model.store_inverse_all()
        self._tts_model = self._tts_model.eval().to(self.device)
        self._default_emb = tts_ckpt["default_emb"].to(self.device)

        voc_ckpt = torch.load(voc_path, map_location="cpu", weights_only=False)
        self._vocoder = HiFiGAN()
        self._vocoder.load_state_dict(voc_ckpt)
        self._vocoder = self._vocoder.eval().to(self.device)
        self._vocoder.remove_weight_norm()

        self._get_language_id = get_language_id
        self._loaded = True

    @torch.inference_mode()
    def articulatory_to_mel(self, art_features, language="eng",
                            duration_scaling=1.0, pitch_variance=1.0,
                            energy_variance=1.0, prosody_creativity=0.1):
        """
        Args:
            art_features: [T, 64] articulatory feature tensor
            language: language code (default "eng" for English)
            duration_scaling: scale factor for durations (1.0 = no change)
            pitch_variance: scale factor for pitch variance
            energy_variance: scale factor for energy variance
            prosody_creativity: temperature for prosody predictions

        Returns:
            mel: [spec_channels, T'] mel-spectrogram
            durations: [T] predicted durations
            pitch: [T] predicted pitch
            energy: [T] predicted energy
        """
        self._ensure_loaded()

        art_features = art_features.to(self.device)
        lang_id = self._get_language_id(language).to(self.device)

        mel, durations, pitch, energy = self._tts_model(
            art_features,
            return_duration_pitch_energy=True,
            utterance_embedding=self._default_emb,
            durations=None,
            pitch=None,
            energy=None,
            lang_id=lang_id,
            duration_scaling_factor=duration_scaling,
            pitch_variance_scale=pitch_variance,
            energy_variance_scale=energy_variance,
            pause_duration_scaling_factor=1.0,
            prosody_creativity=prosody_creativity,
        )

        return mel, durations, pitch, energy

    @torch.inference_mode()
    def mel_to_waveform(self, mel):
        """
        Args:
            mel: [spec_channels, T'] mel-spectrogram

        Returns:
            waveform: [T''] raw audio tensor (24kHz)
        """
        self._ensure_loaded()

        mel = mel.to(self.device)
        if mel.dim() == 2:
            mel = mel.unsqueeze(0)
        wave = self._vocoder(mel)
        return wave.squeeze().cpu()

    @torch.inference_mode()
    def forward(self, art_features, language="eng", **kwargs):
        """
        Args:
            art_features: [T, 64] articulatory feature tensor
            language: language code

        Returns:
            waveform: [T''] raw audio tensor (24kHz)
            mel: [spec_channels, T'] mel-spectrogram
        """
        mel, dur, pitch, energy = self.articulatory_to_mel(
            art_features, language=language, **kwargs
        )
        waveform = self.mel_to_waveform(mel)
        return waveform, mel

    @property
    def sample_rate(self):
        return 24000


class PostNet(nn.Module):
    """
    PostProcessing Module placeholder, use CDiffuSE for best results.
    """

    def __init__(self, enabled=False):
        super().__init__()
        self.enabled = enabled
        if enabled:
            layers = []
            for i in range(5):
                in_ch = 1 if i == 0 else 64
                out_ch = 1 if i == 4 else 64
                layers.append(nn.Conv1d(in_ch, out_ch, kernel_size=5, padding=2))
                if i < 4:
                    layers.append(nn.BatchNorm1d(out_ch))
                    layers.append(nn.Tanh())
            self.net = nn.Sequential(*layers)

    def forward(self, waveform):
        if not self.enabled:
            return waveform

        x = waveform.unsqueeze(0).unsqueeze(0)
        residual = self.net(x)                 
        enhanced = waveform + residual.squeeze()
        return enhanced
