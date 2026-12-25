# Training base models (not included in this repository)

The files in this folder are large (~1.2 GB) and are not stored on GitHub. Copy them from an
Applio installation or download the same files, keeping this layout:

```text
embedders/contentvec/config.json
embedders/contentvec/pytorch_model.bin
predictors/rmvpe.pt
predictors/fcpe.pt
pretraineds/rvc/hifi-gan/f0G32k.pth
pretraineds/rvc/hifi-gan/f0D32k.pth
pretraineds/rvc/hifi-gan/f0G40k.pth
pretraineds/rvc/hifi-gan/f0D40k.pth
pretraineds/rvc/hifi-gan/f0G48k.pth
pretraineds/rvc/hifi-gan/f0D48k.pth
```

For RVC conversion (inference), put `hubert_base.safetensors`, `rmvpe.safetensors` and
`fcpe.safetensors` in `ComfyUI/models/rvc/`.
