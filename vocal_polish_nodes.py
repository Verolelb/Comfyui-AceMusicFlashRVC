"""Vocal Polish node: light post-processing for a converted voice stem.

Chain, in order: high-pass -> low-mid cut (300 Hz) -> harsh cut (3.4 kHz) -> air shelf
(9 kHz) -> de-esser -> gentle compressor -> light saturation -> short reverb -> output
gain -> peak protection. Standard DSP with numpy/scipy. Every stage is bypassed when its
setting is neutral (0 dB, ratio 1, mix 0, saturation 0).
"""

import math

import numpy as np
import torch


class VocalPolishError(RuntimeError):
    pass


def _to_2d(audio):
    wav = audio["waveform"]
    if wav.dim() == 3:
        wav = wav[0]
    if wav.dim() == 1:
        wav = wav.unsqueeze(0)
    return wav.detach().cpu().float()


def _need_scipy():
    try:
        from scipy import signal
    except Exception as exc:  # pragma: no cover
        raise VocalPolishError(
            "The Vocal Polish node needs scipy (installed with ComfyUI)."
        ) from exc
    return signal


def _highpass_sos(sr, freq):
    signal = _need_scipy()
    return signal.butter(2, float(freq), btype="highpass", fs=sr, output="sos")


def _lowpass_sos(sr, freq):
    signal = _need_scipy()
    return signal.butter(2, float(freq), btype="lowpass", fs=sr, output="sos")


def _peaking_sos(sr, freq, gain_db, q):
    """RBJ cookbook peaking EQ, as a single second-order section."""
    gain_db = float(gain_db)
    if abs(gain_db) < 1e-6:
        return None
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * float(freq) / sr
    alpha = math.sin(w0) / (2.0 * float(q))
    cos_w0 = math.cos(w0)
    b0 = 1.0 + alpha * a
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * a
    a0 = 1.0 + alpha / a
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / a
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]])


def _high_shelf_sos(sr, freq, gain_db):
    """RBJ cookbook high shelf (S = 1), as a single second-order section."""
    gain_db = float(gain_db)
    if abs(gain_db) < 1e-6:
        return None
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * float(freq) / sr
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / 2.0 * math.sqrt(2.0)
    sqrt_a = math.sqrt(a)
    b0 = a * ((a + 1.0) + (a - 1.0) * cos_w0 + 2.0 * sqrt_a * alpha)
    b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0)
    b2 = a * ((a + 1.0) + (a - 1.0) * cos_w0 - 2.0 * sqrt_a * alpha)
    a0 = (a + 1.0) - (a - 1.0) * cos_w0 + 2.0 * sqrt_a * alpha
    a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos_w0)
    a2 = (a + 1.0) - (a - 1.0) * cos_w0 - 2.0 * sqrt_a * alpha
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]])


def _apply_sos(x, sos):
    if sos is None:
        return x
    signal = _need_scipy()
    return signal.sosfilt(sos, x, axis=-1).astype(np.float32)


def _one_pole(values, sr, tau_ms):
    signal = _need_scipy()
    alpha = float(np.exp(-1.0 / (sr * max(0.01, tau_ms) / 1000.0)))
    return signal.lfilter([1.0 - alpha], [1.0, -alpha], values).astype(np.float32)


def _de_esser(x, sr, max_reduction_db):
    """Reduce the loudest sibilant peaks by up to -max_reduction_db (negative)."""
    if max_reduction_db >= 0.0:
        return x
    low = _apply_sos(x, _lowpass_sos(sr, 4500.0))
    high = x - low
    env = np.abs(high).max(axis=0)
    env = _one_pole(env, sr, 8.0)
    env_db = 20.0 * np.log10(env.astype(np.float64) + 1e-9)
    ref = float(np.percentile(env_db, 95.0))
    over = env_db - ref
    gain_db = np.clip(-over, float(max_reduction_db), 0.0)
    gain = 10.0 ** (gain_db / 20.0)
    gain = _one_pole(gain.astype(np.float32), sr, 5.0)
    return (low + high * gain[None, :]).astype(np.float32)


def _compress(x, sr, ratio):
    """Gentle compressor: threshold = signal RMS + 2 dB, gain reduction capped at 6 dB."""
    if ratio <= 1.0:
        return x
    env = np.abs(x).max(axis=0)
    env = _one_pole(env, sr, 40.0)
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-9)
    rms_db = 20.0 * math.log10(rms)
    env_db = 20.0 * np.log10(env.astype(np.float64) + 1e-9)
    over = np.maximum(env_db - (rms_db + 2.0), 0.0)
    gain_db = -over * (1.0 - 1.0 / float(ratio))
    gain_db = np.clip(gain_db, -6.0, 0.0)
    gain = 10.0 ** (gain_db / 20.0)
    return (x * gain[None, :]).astype(np.float32)


def _saturate(x, amount):
    if amount <= 0.0:
        return x
    drive = 1.0 + 6.0 * float(amount)
    return (np.tanh(x * drive) / drive).astype(np.float32)


def _reverb(x, sr, mix, decay_s):
    """Short reverb: convolution with a synthetic, stereo-decorrelated decaying noise tail."""
    if mix <= 0.0 or decay_s <= 0.0:
        return x
    signal = _need_scipy()
    channels = x.shape[0]
    n = int(sr * max(0.2, float(decay_s)) * 1.6)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(1234)
    ir = rng.standard_normal((2, n)) * np.exp(-6.9 * t / float(decay_s))
    ir = ir.astype(np.float32)
    ir = signal.sosfilt(_lowpass_sos(sr, 7000.0), ir, axis=-1).astype(np.float32)
    pre = int(sr * 0.02)  # 20 ms pre-delay
    ir = np.concatenate([np.zeros((2, pre), dtype=np.float32), ir], axis=1)
    ir /= np.sqrt(np.sum(ir.astype(np.float64) ** 2, axis=1, keepdims=True)) + 1e-12
    stereo = x if channels == 2 else np.repeat(x, 2, axis=0)
    wet = np.stack([
        signal.fftconvolve(stereo[c].astype(np.float32), ir[c])[: x.shape[-1]]
        for c in range(2)
    ]).astype(np.float32)
    if channels == 1:
        wet = wet.mean(axis=0, keepdims=True)
    return ((1.0 - float(mix)) * x + float(mix) * wet).astype(np.float32)


class VocalPolish:
    CATEGORY = "audio/voice"
    FUNCTION = "polish"
    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    DESCRIPTION = (
        "Light post-processing for a converted voice stem: high-pass, EQ, de-esser, gentle "
        "compressor, light saturation and short reverb. Put it after the voice conversion "
        "and before Remix Voice + Instrumental. Every stage is off at its neutral value."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO", {"tooltip": "The voice stem to polish (for example the converted voice)."}),
                "highpass_hz": ("FLOAT", {"default": 90.0, "min": 0.0, "max": 400.0, "step": 5.0,
                                          "tooltip": "Cut rumble below this frequency. 0 = off."}),
                "low_mid_cut_db": ("FLOAT", {"default": -2.0, "min": -9.0, "max": 0.0, "step": 0.5,
                                             "tooltip": "Cut around 300 Hz to remove mud. 0 = off."}),
                "harsh_cut_db": ("FLOAT", {"default": -1.5, "min": -9.0, "max": 0.0, "step": 0.5,
                                           "tooltip": "Cut around 3.4 kHz if the voice sounds harsh or metallic. 0 = off."}),
                "air_db": ("FLOAT", {"default": 1.5, "min": -6.0, "max": 6.0, "step": 0.5,
                                     "tooltip": "High shelf at 9 kHz: adds breath and air. 0 = off."}),
                "de_esser_db": ("FLOAT", {"default": -3.0, "min": -9.0, "max": 0.0, "step": 0.5,
                                          "tooltip": "Maximum attenuation of the loudest 's' sounds. 0 = off."}),
                "compressor_ratio": ("FLOAT", {"default": 2.0, "min": 1.0, "max": 6.0, "step": 0.1,
                                               "tooltip": "Gentle compression above RMS + 2 dB, max 6 dB reduction. 1 = off."}),
                "saturation": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 1.0, "step": 0.05,
                                         "tooltip": "Very light soft saturation for warmth. 0 = off."}),
                "reverb_mix": ("FLOAT", {"default": 0.12, "min": 0.0, "max": 0.5, "step": 0.01,
                                         "tooltip": "Amount of short reverb added. 0 = off."}),
                "reverb_decay_s": ("FLOAT", {"default": 0.9, "min": 0.2, "max": 3.0, "step": 0.1,
                                             "tooltip": "Reverb tail length in seconds."}),
                "output_gain_db": ("FLOAT", {"default": 0.0, "min": -12.0, "max": 12.0, "step": 0.5,
                                             "tooltip": "Output level adjustment in dB."}),
                "peak_protection": ("BOOLEAN", {"default": True,
                                                "tooltip": "Lower the whole signal if its peak exceeds the ceiling."}),
                "peak_ceiling_db": ("FLOAT", {"default": -1.0, "min": -3.0, "max": 0.0, "step": 0.1,
                                              "tooltip": "Peak ceiling in dBFS used by peak protection."}),
            },
        }

    def polish(self, audio, highpass_hz, low_mid_cut_db, harsh_cut_db, air_db, de_esser_db,
               compressor_ratio, saturation, reverb_mix, reverb_decay_s, output_gain_db,
               peak_protection, peak_ceiling_db):
        wav = _to_2d(audio)
        if wav.numel() == 0:
            raise VocalPolishError("The input audio is empty.")
        sr = int(audio["sample_rate"])
        channels = wav.shape[0]
        length = wav.shape[-1]
        x = wav.numpy().astype(np.float32)

        if highpass_hz and highpass_hz > 0.0:
            x = _apply_sos(x, _highpass_sos(sr, min(float(highpass_hz), sr * 0.45)))
        x = _apply_sos(x, _peaking_sos(sr, 300.0, low_mid_cut_db, 1.0))
        x = _apply_sos(x, _peaking_sos(sr, 3400.0, harsh_cut_db, 1.2))
        x = _apply_sos(x, _high_shelf_sos(sr, 9000.0, air_db))
        x = _de_esser(x, sr, de_esser_db)
        x = _compress(x, sr, compressor_ratio)
        x = _saturate(x, saturation)
        x = _reverb(x, sr, reverb_mix, reverb_decay_s)
        if output_gain_db:
            x = (x * (10.0 ** (float(output_gain_db) / 20.0))).astype(np.float32)

        peak = float(np.abs(x).max())
        if peak_protection:
            ceiling = 10.0 ** (float(peak_ceiling_db) / 20.0)
            if peak > ceiling:
                gain = ceiling / peak
                x = (x * gain).astype(np.float32)
                print("[VocalPolish] peak %.3f > %.1f dBFS, lowered by %.1f dB"
                      % (peak, peak_ceiling_db, 20.0 * math.log10(gain)))
        x = np.clip(x, -1.0, 1.0)
        if x.shape[0] != channels or x.shape[-1] != length:  # defensive, should not happen
            raise VocalPolishError("Vocal Polish changed the audio shape.")
        out = torch.from_numpy(x.astype(np.float32)).unsqueeze(0)
        print("[VocalPolish] voice polished, %.1f s, peak %.3f" % (length / sr, float(np.abs(x).max())))
        return ({"waveform": out, "sample_rate": sr},)


NODE_CLASS_MAPPINGS = {
    "VocalPolish": VocalPolish,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "VocalPolish": "Vocal Polish (voice)",
}
