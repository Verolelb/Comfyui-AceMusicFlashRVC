"""Vocal separation with the BS-Roformer HyperACE v2 (vocals) checkpoint.

Model: pcunwa/BS-Roformer-HyperACE, folder v2_voc
(https://huggingface.co/pcunwa/BS-Roformer-HyperACE, commit 76d35e479166ceb7dc07a457a37760de4f7091c1).
Vocals SDR 11.3957 on the MVSep Multisong dataset, against 10.87 for the older
BS-Roformer ViperX 1297 checkpoint used before.

The checkpoint lives in ComfyUI/models/seedvc/roformer/bs_roformer_voc_hyperacev2.ckpt
and is downloaded and SHA256-checked by hyperace_sep/download.py.
"""
import torch

from .audio_utils import fit_length, resample

SAMPLE_RATE = 44100
CHUNK_SIZE = 960000  # about 21.8 s: the checkpoint's own training window
NUM_OVERLAP = 4
FADE = CHUNK_SIZE // 10

# Values from the model's v2_voc/config.yaml (model section).
MODEL_KWARGS = dict(
    dim=256,
    depth=12,
    stereo=True,
    num_stems=1,
    time_transformer_depth=1,
    freq_transformer_depth=1,
    linear_transformer_depth=0,
    freqs_per_bands=(2,) * 24 + (4,) * 12 + (12,) * 8 + (24,) * 8 + (48,) * 8 + (128, 129),
    dim_head=64,
    heads=8,
    attn_dropout=0.0,
    ff_dropout=0.0,
    flash_attn=True,
    dim_freqs_in=1025,
    stft_n_fft=2048,
    stft_hop_length=512,
    stft_win_length=2048,
    stft_normalized=False,
    mask_estimator_depth=2,
    multi_stft_resolution_loss_weight=1.0,
    multi_stft_resolutions_window_sizes=(4096, 2048, 1024, 512, 256),
    multi_stft_hop_size=147,
    multi_stft_normalized=False,
    mlp_expansion_factor=4,
    use_torch_checkpoint=False,
    skip_connection=False,
)


def build_model():
    from .third_party.bs_roformer.hyperace_roformer import BSRoformer

    return BSRoformer(**MODEL_KWARGS)


def _load_state(checkpoint_path):
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if isinstance(state, dict):
        for key in ("state", "state_dict", "model_state_dict"):
            if isinstance(state.get(key), dict):
                state = state[key]
        state.pop("_metadata", None)
        if any(k.startswith("_orig_mod.") for k in state):
            state = {(k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v
                     for k, v in state.items()}
    return state


def load_model(checkpoint_path, device):
    model = build_model()
    model.load_state_dict(_load_state(checkpoint_path), strict=True)
    return model.eval().to(device)


def _window(size, fade, device):
    ramp = torch.linspace(0.0, 1.0, fade, device=device)
    window = torch.ones(size, device=device)
    window[:fade] = ramp
    window[-fade:] = ramp.flip(0)
    return window


@torch.no_grad()
def separate_vocals(model, mix, device, fp16=True, progress=None, check_interrupt=None):
    """mix: float tensor [2, T] at 44.1 kHz. Returns the vocal stem, same shape, on CPU."""
    length = mix.shape[-1]
    step = CHUNK_SIZE // NUM_OVERLAP
    border = CHUNK_SIZE - step
    fade = FADE
    padded = length > 2 * border
    if padded:
        mix = torch.nn.functional.pad(mix[None], (border, border), mode="reflect")[0]
    total = mix.shape[-1]
    result = torch.zeros_like(mix, dtype=torch.float32)
    counter = torch.zeros(total, dtype=torch.float32)
    dev = torch.device(device)
    window = _window(CHUNK_SIZE, fade, dev)
    use_amp = fp16 and dev.type == "cuda"
    starts = list(range(0, total, step))
    for index, start in enumerate(starts):
        if check_interrupt:
            check_interrupt()
        part = mix[:, start:start + CHUNK_SIZE]
        part_len = part.shape[-1]
        if part_len < CHUNK_SIZE:
            mode = "reflect" if part_len > CHUNK_SIZE // 2 else "constant"
            part = torch.nn.functional.pad(part[None], (0, CHUNK_SIZE - part_len), mode=mode)[0]
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
            out = model(part[None].to(dev))
        out = out.float().cpu()[0]
        if out.dim() == 3:  # [stems, channels, time]
            out = out[0]
        w = window.clone()
        if start == 0:
            w[:fade] = 1.0
        if start + step >= total:
            w[-fade:] = 1.0
        wl = w[:part_len].cpu()
        result[:, start:start + part_len] += out[:, :part_len] * wl
        counter[start:start + part_len] += wl
        if progress:
            progress(index + 1, len(starts))
    result = result / counter.clamp_min(1e-8)
    if padded:
        result = result[:, border:-border]
    return torch.nan_to_num(result)


def split_vocals_background(model, audio, sample_rate, device, fp16=True, progress=None,
                            check_interrupt=None):
    """audio: [C, T] (C = 1 or 2) at any sample rate.

    Returns (vocals, background), both [C, T] at the input rate and exactly the input
    length. background = audio - vocals, so vocals + background reproduces the input
    sample for sample and everything that is not voice keeps its original quality.
    """
    channels, length = audio.shape
    stereo = audio if channels == 2 else audio.repeat(2, 1)
    model_in = resample(stereo, sample_rate, SAMPLE_RATE)
    vocals = separate_vocals(model, model_in, device, fp16=fp16, progress=progress,
                             check_interrupt=check_interrupt)
    vocals = fit_length(resample(vocals, SAMPLE_RATE, sample_rate), length)
    if channels == 1:
        vocals = vocals.mean(dim=0, keepdim=True)
    return vocals, audio - vocals
