"""Remix node: put a converted voice back over the instrumental of the original song.

Uses the BS-Roformer HyperACE v2 (vocals) separation model. The checkpoint is
downloaded (288 MB, SHA256 checked) into ComfyUI/models/seedvc/roformer on first use.
"""

import os

import torch

import folder_paths


class RemixError(RuntimeError):
    pass


def _to_2d(audio):
    wav = audio["waveform"]
    if wav.dim() == 3:
        wav = wav[0]
    if wav.dim() == 1:
        wav = wav.unsqueeze(0)
    return wav.detach().cpu().float()


def _resample(wav, src_sr, dst_sr):
    if src_sr == dst_sr or wav.shape[-1] == 0:
        return wav
    try:
        import torchaudio.functional as af

        return af.resample(wav, int(src_sr), int(dst_sr))
    except Exception:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(int(src_sr), int(dst_sr))
        out = resample_poly(wav.numpy(), int(dst_sr) // g, int(src_sr) // g, axis=-1)
        return torch.from_numpy(out.astype("float32"))


def _fit(wav, channels, length):
    if wav.shape[0] == 1 and channels > 1:
        wav = wav.repeat(channels, 1)
    elif wav.shape[0] > channels:
        wav = wav[:channels]
    if wav.shape[-1] >= length:
        return wav[:, :length]
    return torch.nn.functional.pad(wav, (0, length - wav.shape[-1]))


def _separate(audio):
    """Split a song into (vocals, instrumental) with BS-Roformer HyperACE v2, same shape as input."""
    import comfy.model_management as mm

    from .hyperace_sep import download, hyperace

    original = _to_2d(audio)
    sr = int(audio["sample_rate"])

    models_dir = os.path.join(folder_paths.models_dir, "seedvc")
    try:
        ckpt = download.ensure_hyperace(models_dir, log=print)["hyperace_roformer"]
    except Exception as exc:
        raise RemixError(f"Cannot get the BS-Roformer HyperACE v2 model: {exc}") from exc

    device = mm.get_torch_device()
    model = hyperace.load_model(ckpt, device)
    try:
        vocals, background = hyperace.split_vocals_background(
            model, original, sr, device, fp16=device.type == "cuda",
            check_interrupt=mm.throw_exception_if_processing_interrupted,
        )
    finally:
        del model
        mm.soft_empty_cache()
    return sr, vocals, background


class SeparateVoiceInstrumental:
    CATEGORY = "audio/voice"
    FUNCTION = "separate"
    RETURN_TYPES = ("AUDIO", "AUDIO")
    RETURN_NAMES = ("vocals", "instrumental")
    DESCRIPTION = (
        "Separates a song into voice and instrumental (BS-Roformer HyperACE v2). Connect "
        "Preview Audio to check the stems before conversion."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO", {"tooltip": "The song to separate."}),
            },
        }

    def separate(self, audio):
        sr, vocals, instrumental = _separate(audio)
        print("[Separate] voice and instrumental separated, %.1f s" % (vocals.shape[-1] / sr))
        return (
            {"waveform": vocals.unsqueeze(0), "sample_rate": sr},
            {"waveform": instrumental.unsqueeze(0), "sample_rate": sr},
        )


class RemixVoiceWithInstrumental:
    CATEGORY = "audio/voice"
    FUNCTION = "remix"
    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    DESCRIPTION = (
        "Separates the original song into voice and instrumental (BS-Roformer HyperACE v2), "
        "then mixes the instrumental with the converted voice. Same length and "
        "sample rate as the original song. If 'instrumental' is connected, it is "
        "used as-is and the separation is skipped."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "original_audio": ("AUDIO", {"tooltip": "The original song with music."}),
                "converted_voice": (
                    "AUDIO",
                    {"tooltip": "The converted voice, for example from Seed-VC Voice Conversion."},
                ),
            },
            "optional": {
                "instrumental": (
                    "AUDIO",
                    {"tooltip": "Optional: instrumental from 'Separate Voice and Instrumental'. Skips the separation."},
                ),
            },
        }

    def remix(self, original_audio, converted_voice, instrumental=None):
        original = _to_2d(original_audio)
        sr = int(original_audio["sample_rate"])
        channels, length = original.shape[0], original.shape[-1]

        if instrumental is not None:
            background = _resample(
                _to_2d(instrumental), int(instrumental["sample_rate"]), sr
            )
            background = _fit(background, channels, length)
        else:
            sr, _vocals, background = _separate(original_audio)

        voice = _to_2d(converted_voice)
        voice = _resample(voice, int(converted_voice["sample_rate"]), sr)
        voice = _fit(voice, channels, length)
        mix = background + voice
        # Scale the whole mix down instead of clipping it: hard clipping adds
        # digital crackles on every peak.
        peak = float(mix.abs().max())
        ceiling = 10.0 ** (-1.0 / 20.0)
        if peak > ceiling:
            gain = ceiling / peak
            mix = mix * gain
            print(
                "[Remix] peak %.3f > -1 dBFS, mix lowered by %.1f dB"
                % (peak, 20.0 * __import__("math").log10(gain))
            )
        mix = mix.clamp(-1.0, 1.0)
        print("[Remix] instrumental + converted voice mixed, %.1f s" % (length / sr))
        return ({"waveform": mix.unsqueeze(0), "sample_rate": sr},)


NODE_CLASS_MAPPINGS = {
    "SeparateVoiceInstrumental": SeparateVoiceInstrumental,
    "RemixVoiceWithInstrumental": RemixVoiceWithInstrumental,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SeparateVoiceInstrumental": "Separate Voice and Instrumental",
    "RemixVoiceWithInstrumental": "Remix Voice + Instrumental",
}
