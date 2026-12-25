# ComfyUI AceMusicFlashRVC

[![Buy Me a Coffee](https://img.shields.io/badge/Buy%20Me%20a%20Coffee-PayPal-ffdd00?style=for-the-badge&logo=paypal&logoColor=003087)](https://paypal.me/NicolasDEROUSSEAUX)


Voice post-production and RVC conversion nodes for songs made with **ACE Music V1 Flash + YuE2**
in ComfyUI. Separate the vocals, convert them with your own RVC voice model, polish the voice
and remix it with the instrumental. The pack also trains your RVC voice model locally.

## Features

- `Separate Voice and Instrumental` : split a song into vocals and instrumental with the
  BS-Roformer HyperACE v2 (vocals) model. The model is downloaded and checked on first use.
- `Remix Voice + Instrumental` : mix the instrumental with the converted voice. The mix is
  turned down automatically if it goes over -1 dBFS, so it does not clip.
- `Vocal Polish (voice)` : light finishing for the converted voice (low cut, EQ, de-esser,
  soft compressor, saturation, short reverb, peak protection).
- RVC nodes (from Aero-Ex/ComfyUI-RVC, MIT license, see `NOTICE_rvc.txt`):
  `Load RVC Hubert`, `Load RVC Pitch (RMVPE/FCPE)`, `Load RVC Voice`, `Load RVC Index`,
  `RVC Convert`. RVC voice models go in `ComfyUI/models/rvc/`.
- `RVC Train (local)` : train an RVC voice model from a folder of voice recordings (wav, flac,
  mp3...), fully inside this pack: training code in `training/backend`, base models in
  `training/root/models`, results in `training/logs`. No need for Applio. The
  `RVC Training Panel - live log` node in the training workflow shows the live log in a
  terminal, a live activity chart (epoch progress, batches, speed per second, lowest loss
  curve per epoch) and three buttons: **New training**, **Resume** and **Stop**. At the end,
  checkpoints are copied to `ComfyUI/models/rvc/` as `<model_name>_<epoch>e.pth`.
- `RVC Train Status` : read the training state (`progress.json`) and the end of the log.

## Installation

1. Copy this folder to `ComfyUI/custom_nodes/Comfyui-AceMusicFlashRVC`.
2. Install the Python packages (use `--no-deps` to keep your existing torch/numpy):
   ```bash
   python -m pip install --no-deps librosa soundfile soxr scipy transformers einops pyworld praat-parselmouth faiss-cpu
   ```
   Training and conversion only need what ComfyUI already installs (torch, torchaudio, numpy,
   scipy, librosa, transformers, einops, matplotlib).
3. Training base models are not in the repository because they are large (~1.2 GB). Copy them
   to `training/root/models/` with the same layout as Applio (see `training/root/models/README.md`):
   ```text
   training/root/models/
     embedders/contentvec/pytorch_model.bin   (and config.json)
     predictors/rmvpe.pt, fcpe.pt
     pretraineds/rvc/hifi-gan/f0G32k.pth, f0D32k.pth, f0G40k.pth, f0D40k.pth, f0G48k.pth, f0D48k.pth
   ```
   You can copy them from an existing Applio install or download the same files from the
   Applio and RVC projects. The RVC inference models (`hubert_base.safetensors`,
   `rmvpe.safetensors`, `fcpe.safetensors`) go in `ComfyUI/models/rvc/`.
4. Restart ComfyUI and refresh the browser page.

## Workflows (in `example_workflows/`)

- **`ACE Music - RVC Post-Production.json`** : full workflow. It writes a song with ACE Music
  V1 Flash, renders it with YuE2, then separates the voice, converts it with your RVC model,
  polishes it, remixes it with the instrumental and saves the result.
- **`RVC Voice Post-Production.json`** : only the voice post-production part, starting from
  a song file (`Load Audio`).
- **`RVC Training.json`** : local RVC training with the live-log panel and a note with
  recording tips for your voice dataset (duration and recording conditions).

Copy these workflows to `ComfyUI/user/default/workflows/` to open them from the workflow
sidebar.

### ACE Music + YuE2 models

The full workflow needs:
- `ace_music_v1_flash_int8_convrot.safetensors` (6.92 GB)
- `yue2_3b_int8_convrot.safetensors` (3.69 GB)

Download them from Hugging Face
[Comfy-Org/ACE-Music-V1-Flash](https://huggingface.co/Comfy-Org/ACE-Music-V1-Flash) and
[Comfy-Org/YuE2](https://huggingface.co/Comfy-Org/YuE2) into `ComfyUI/models/checkpoints/`.
The ACE Music Flash and YuE2 nodes come from their own ComfyUI node packs.

## Screenshots

### Full workflow: ACE Music + RVC post-production

![ACE Music + RVC post-production workflow](screenshots/workflow_ace_rvc_postprod.png)

### RVC post-production part (zoom)

![RVC post-production part](screenshots/workflow_ace_rvc_postprod_detail.png)

### RVC training workflow

![RVC training workflow](screenshots/workflow_rvc_training.png)

## Training your voice model

1. Record 10 to 20 minutes of clean voice in a quiet room (no reverb, no effects, no clipping).
   The `Recording tips` note in `RVC Training.json` lists the details.
2. Put the files in a folder, for example `ComfyUI/input/voice_dataset`.
3. Open `RVC Training.json`, set `dataset_dir` and `model_name`, keep `sample_rate` at 48000
   and `f0_method` at `rmvpe`. Use `total_epoch` 200-300 for about 10 minutes of voice.
4. Click **New training** in the panel, or run the workflow. **Resume** continues from the
   last saved checkpoint (increase `total_epoch` first), **Stop** stops the process.
5. Load the checkpoints in `ComfyUI/models/rvc/` with `Load RVC Voice`.

Training uses the GPU. Do not run another generation at the same time.

## License

The code of this pack is released under the **MIT License** (see `LICENSE`).
It can be used, modified and shared freely, including in commercial projects, with attribution.

### Third-party components

This pack vendors code from projects with compatible licenses:

| Part | Origin | License |
| --- | --- | --- |
| `rvc_nodes.py`, `rvc/` | Aero-Ex/ComfyUI-RVC | MIT (`NOTICE_rvc.txt`) |
| `training/backend/` | Applio (IAHispano/Applio) | MIT (`NOTICE_training.txt`) |
| `training/backend/train/anyprecision_optimizer.py` | Meta Platforms | BSD-style |
| `hyperace_sep/third_party/bs_roformer/` | bs_roformer (ZFTurbo), adapted from BS-Roformer-HyperACE | MIT (`hyperace_sep/third_party/bs_roformer/LICENSE`) |

### Model weights

The model files are **not** in this repository. They are downloaded or copied separately, and
each one keeps its own license:

- **RVC inference models** (`hubert_base.safetensors`, `rmvpe.safetensors`, `fcpe.safetensors`):
  MIT (RVC / VoiceConversionWebUI).
- **HyperACE v2 BS-Roformer weights** (`bs_roformer_voc_hyperacev2.ckpt`): the model card does
  not state a license. Check the Hugging Face page before any commercial use or redistribution
  (see `NOTICE_hyperace_roformer.txt`).
- **Training base models** (`embedders/contentvec`, `predictors/rmvpe.pt` and `fcpe.pt`,
  `pretraineds/rvc/hifi-gan`): ContentVec, RMVPE, FCPE and HiFi-GAN (MIT in their original
  projects; check their project pages for details).
- **ACE Music V1 Flash and YuE2** models and their nodes come from other projects: they are not
  part of this repository and follow their own licenses (see Comfy-Org/ACE-Music-V1-Flash and
  Comfy-Org/YuE2 on Hugging Face).

If you plan a commercial use, read the model licenses above first. The MIT license of this
pack covers only its own code.
