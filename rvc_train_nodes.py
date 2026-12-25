"""RVC training nodes. The training runs in the background (rvc_train_service.py).

The RVC Training panel (web/rvc_train_panel.js) shows the live log and has buttons:
New training, Resume, Stop.
"""

from pathlib import Path

from . import rvc_train_service as svc


class RVCTrainError(RuntimeError):
    pass


class RVCTrain:
    CATEGORY = "audio/voice"
    FUNCTION = "train"
    OUTPUT_NODE = True
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("status", "models")
    DESCRIPTION = (
        "Starts RVC training from a dataset folder, like Applio, fully inside this pack. "
        "Training runs in the background: the RVC Training panel (bottom right) shows the "
        "live log and the buttons New training / Resume / Stop."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "dataset_dir": ("STRING", {
                    "default": "D:/ComfyUI_windows_portable/ComfyUI/input/voice_dataset",
                    "tooltip": "Folder with the voice recordings (wav, flac, mp3...).",
                }),
                "model_name": ("STRING", {
                    "default": "my_model",
                    "tooltip": "Name of the trained model (letters, digits, space, _ . -).",
                }),
                "total_epoch": ("INT", {
                    "default": 200, "min": 1, "max": 10000, "step": 1,
                    "tooltip": "Total training epochs (200-300 for about 10 min of voice).",
                }),
                "batch_size": ("INT", {
                    "default": 8, "min": 1, "max": 50, "step": 1,
                }),
                "save_every_epoch": ("INT", {
                    "default": 20, "min": 1, "max": 100, "step": 1,
                    "tooltip": "A checkpoint is saved every N epochs.",
                }),
                "sample_rate": (["48000", "40000", "32000"], {
                    "default": "48000",
                    "tooltip": "Training sample rate. 48000 is the usual RVC v2 choice.",
                }),
                "cut_preprocess": (["Automatic", "Simple", "Skip"], {
                    "default": "Automatic",
                    "tooltip": "Dataset cutting method in preprocessing.",
                }),
                "chunk_len": (["0.5", "1.0", "1.5", "2.0", "2.5", "3.0",
                               "3.5", "4.0", "4.5", "5.0"], {
                    "default": "3.0",
                    "tooltip": "Slice length in seconds (Simple cut).",
                }),
                "overlap_len": (["0.0", "0.1", "0.2", "0.3", "0.4"], {
                    "default": "0.3",
                    "tooltip": "Overlap between slices in seconds (Simple cut).",
                }),
                "f0_method": (["rmvpe", "fcpe"], {
                    "default": "rmvpe",
                    "tooltip": "Pitch extraction method for training features.",
                }),
                "embedder_model": (["contentvec"], {
                    "default": "contentvec",
                }),
                "vocoder": (["HiFi-GAN"], {
                    "default": "HiFi-GAN",
                }),
                "gpu": ("STRING", {
                    "default": "0",
                    "tooltip": "GPU index, or '-' for CPU.",
                }),
                "cpu_cores": ("INT", {
                    "default": 4, "min": 1, "max": 64, "step": 1,
                }),
                "pretrained": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Start from the bundled pretrained HiFi-GAN base model.",
                }),
                "clean_previous": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Unused for now: New training always backs up the old logs folder.",
                }),
                "copy_to_models": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Copy the saved checkpoints to ComfyUI/models/rvc at the end.",
                }),
            },
        }

    def train(self, dataset_dir, model_name, total_epoch, batch_size, save_every_epoch,
              sample_rate, cut_preprocess, chunk_len, overlap_len, f0_method,
              embedder_model, vocoder, gpu, cpu_cores, pretrained, clean_previous,
              copy_to_models):
        params = {
            "dataset_dir": dataset_dir, "model_name": model_name,
            "total_epoch": total_epoch, "batch_size": batch_size,
            "save_every_epoch": save_every_epoch, "sample_rate": sample_rate,
            "cut_preprocess": cut_preprocess, "chunk_len": chunk_len,
            "overlap_len": overlap_len, "f0_method": f0_method,
            "embedder_model": embedder_model, "vocoder": vocoder, "gpu": gpu,
            "cpu_cores": cpu_cores, "pretrained": pretrained,
            "clean_previous": clean_previous, "copy_to_models": copy_to_models,
        }
        if svc.SERVICE.running():
            cur = svc.SERVICE.status()
            status = ("Training is already running for %r (phase: %s). "
                      "Nothing new was started: follow it, stop it or resume it "
                      "with the RVC Training Panel node." % (cur.get("model"), cur.get("phase")))
            print("[RVCTrain] " + status, flush=True)
            return (status, "")
        try:
            res = svc.SERVICE.start(params, "new")
        except svc.TrainError as exc:
            raise RVCTrainError(str(exc)) from exc
        status = ("Training started in the background for %r (new run). "
                  "Follow it in the RVC Training Panel node of the workflow." % res["model"])
        print("[RVCTrain] " + status, flush=True)
        return (status, "")


class RVCTrainStatus:
    CATEGORY = "audio/voice"
    FUNCTION = "status"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("status",)
    DESCRIPTION = ("Reads the training state (progress.json) and the end of the log file of a model.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model_name": ("STRING", {"default": "my_model"}),
            "log_lines": ("INT", {"default": 12, "min": 0, "max": 200, "step": 1}),
        }}

    def status(self, model_name, log_lines):
        model_logs = svc.TRAIN_LOGS / model_name.strip()
        parts = []
        try:
            import json
            state = json.loads((model_logs / "progress.json").read_text(encoding="utf-8"))
            parts.append("status: %s | phase: %s | epoch: %s/%s | %s | %s"
                         % (state.get("status"), state.get("phase"), state.get("epoch"),
                            state.get("total_epoch"), state.get("message"), state.get("updated")))
        except Exception:
            parts.append("No progress.json yet for model %r (%s)" % (model_name, model_logs))
        try:
            lines = (model_logs / "comfy_train.log").read_text(encoding="utf-8", errors="replace").splitlines()
            if log_lines > 0 and lines:
                parts.append("--- last log lines ---")
                parts.extend(lines[-int(log_lines):])
        except Exception:
            pass
        text = chr(10).join(parts)
        print("[RVCTrainStatus] " + text, flush=True)
        return (text,)


class RVCTrainMonitor:
    """Node that shows the RVC Training terminal and buttons inside the workflow."""

    CATEGORY = "audio/voice"
    FUNCTION = "info"
    OUTPUT_NODE = True
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("status",)
    DESCRIPTION = (
        "Terminal and buttons for RVC training (New training, Resume, Stop), "
        "inside the training workflow only. Reads the settings of the RVC Train (local) "
        "node in the same workflow."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    def info(self):
        st = svc.SERVICE.status()
        return (st.get("message", ""),)


NODE_CLASS_MAPPINGS = {
    "RVCTrain": RVCTrain,
    "RVCTrainStatus": RVCTrainStatus,
    "RVCTrainMonitor": RVCTrainMonitor,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "RVCTrain": "RVC Train (local)",
    "RVCTrainStatus": "RVC Train Status",
    "RVCTrainMonitor": "RVC Training Panel",
}
