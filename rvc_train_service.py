"""Background RVC training service: job control, live log, HTTP routes for the UI panel."""

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

import folder_paths

PACK_DIR = Path(__file__).resolve().parent
TRAINING_DIR = PACK_DIR / "training"
TRAIN_ROOT = TRAINING_DIR / "root"
TRAIN_LOGS = TRAINING_DIR / "logs"
JOB_FILE = TRAINING_DIR / "job.json"
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.-]{0,63}$")
_EPOCH_RE = re.compile(r"epoch=(\d+)")
_AUDIO_EXT = (".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aiff", ".opus")


class TrainError(RuntimeError):
    pass


class _Stopped(Exception):
    pass


def _env():
    env = os.environ.copy()
    env["APPLIO_ROOT"] = str(TRAIN_ROOT)
    env["APPLIO_CONFIG_FILE"] = str(TRAIN_ROOT / "assets" / "config.json")
    env["APPLIO_LOGS_DIR"] = str(TRAIN_LOGS)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def default_params():
    return {
        "dataset_dir": "D:/ComfyUI_windows_portable/ComfyUI/input/voice_dataset",
        "model_name": "my_model",
        "total_epoch": 200,
        "batch_size": 8,
        "save_every_epoch": 20,
        "sample_rate": "48000",
        "cut_preprocess": "Automatic",
        "chunk_len": "3.0",
        "overlap_len": "0.3",
        "f0_method": "rmvpe",
        "embedder_model": "contentvec",
        "vocoder": "HiFi-GAN",
        "gpu": "0",
        "cpu_cores": 4,
        "pretrained": True,
        "clean_previous": False,
        "copy_to_models": True,
    }


def clean_params(raw):
    p = default_params()
    if isinstance(raw, dict):
        for k, v in raw.items():
            if k in p and v is not None:
                p[k] = v
    for k in ("total_epoch", "batch_size", "save_every_epoch", "cpu_cores"):
        p[k] = int(p[k])
    for k in ("pretrained", "clean_previous", "copy_to_models"):
        p[k] = bool(p[k])
    p["dataset_dir"] = str(p["dataset_dir"]).strip().strip('"')
    p["model_name"] = str(p["model_name"]).strip()
    p["sample_rate"] = str(p["sample_rate"])
    p["chunk_len"] = str(p["chunk_len"])
    p["overlap_len"] = str(p["overlap_len"])
    p["f0_method"] = str(p["f0_method"])
    p["embedder_model"] = str(p["embedder_model"])
    p["vocoder"] = str(p["vocoder"])
    p["gpu"] = str(p["gpu"]).strip() or "0"
    return p


def _backup_dir(model_logs, model_name):
    backup = TRAIN_LOGS / ("%s_backup_%s" % (model_name, time.strftime("%Y%m%d_%H%M%S")))
    if model_logs.resolve().parent != TRAIN_LOGS.resolve():
        raise TrainError("Refusing to move logs outside %s" % TRAIN_LOGS)
    model_logs.rename(backup)
    return backup


def _checkpoint_epochs(model_logs, model_name):
    epochs = []
    for path in model_logs.glob("%s_*e_*s.pth" % model_name):
        m = re.search(r"_(\d+)e_(\d+)s\.pth$", path.name)
        if m:
            epochs.append((int(m.group(1)), int(m.group(2)), str(path)))
    epochs.sort()
    return epochs


class TrainService:
    def __init__(self):
        self._lock = threading.RLock()
        self._thread = None
        self._proc = None
        self._stop_event = threading.Event()
        self._log = deque(maxlen=800)
        self._state = {"status": "idle", "phase": "-", "model": "", "epoch": 0,
                       "total_epoch": 0, "message": "No training started yet",
                       "updated": "", "models": [], "mode": "", "history": [],
                       "epoch_batch": 0, "epoch_batches": 0, "rate": ""}
        self._params = self._load_job()

    @staticmethod
    def _load_job():
        try:
            return clean_params(json.loads(JOB_FILE.read_text(encoding="utf-8")))
        except Exception:
            return None

    def _save_job(self, params):
        try:
            JOB_FILE.write_text(json.dumps(params, ensure_ascii=False, indent=1), encoding="utf-8")
        except OSError:
            pass

    def _write_state(self, model_logs=None):
        st = dict(self._state)
        st["running"] = False if st.get("status") in ("done", "stopped", "error") else self.running()
        st["log"] = list(self._log)[-400:]
        if model_logs is not None:
            try:
                tmp = model_logs / "progress.json.tmp"
                tmp.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
                os.replace(tmp, model_logs / "progress.json")
            except OSError:
                pass

    def running(self):
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def log_line(self, line):
        line = line.rstrip()
        if not line:
            return
        with self._lock:
            self._log.append(line)
        print("[RVCTrain] " + line, flush=True)

    def status(self):
        with self._lock:
            st = dict(self._state)
            st["running"] = self.running()
            st["log"] = list(self._log)[-400:]
            st["params"] = self._params
            return st

    def start(self, raw_params, mode="new"):
        params = clean_params(raw_params if raw_params else self._params)
        with self._lock:
            if self.running():
                raise TrainError("Training is already running. Click Stop first.")
            if not _NAME_RE.match(params["model_name"]):
                raise TrainError("Invalid model name: %r" % params["model_name"])
            if not (TRAIN_ROOT / "assets" / "config.json").is_file():
                raise TrainError("Training files are missing in %s" % TRAINING_DIR)
            dataset = Path(params["dataset_dir"])
            model_logs = TRAIN_LOGS / params["model_name"]
            if mode == "new":
                if not dataset.is_dir():
                    raise TrainError("Dataset folder not found: %s" % dataset)
                if not any(p.is_file() and p.suffix.lower() in _AUDIO_EXT for p in dataset.rglob("*")):
                    raise TrainError("No audio file in: %s" % dataset)
            elif mode == "resume":
                if not model_logs.is_dir():
                    raise TrainError("No training to resume for %r." % params["model_name"])
                if not (model_logs / "config.json").is_file() or not (model_logs / "filelist.txt").is_file():
                    raise TrainError("Preparation is incomplete: run a New training first.")
                epochs = _checkpoint_epochs(model_logs, params["model_name"])
                last_epoch = epochs[-1][0] if epochs else 0
                if last_epoch > 0 and int(params["total_epoch"]) <= last_epoch:
                    raise TrainError(
                        "The model is already trained up to epoch %d. Increase total_epoch (for example %d) then Resume."
                        % (last_epoch, last_epoch + 20))
            else:
                raise TrainError("Unknown mode: %r" % mode)
            self._params = params
            self._save_job(params)
            self._stop_event.clear()
            self._log.clear()
            old_history = []
            if mode == "resume":
                try:
                    old = json.loads((model_logs / "progress.json").read_text(encoding="utf-8"))
                    old_history = list(old.get("history", []))
                except Exception:
                    old_history = []
            self._state = {"status": "running", "phase": "preparation", "model": params["model_name"],
                           "epoch": 0, "total_epoch": params["total_epoch"], "mode": mode,
                           "message": "Starting...", "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
                           "models": [], "history": old_history, "epoch_batch": 0,
                           "epoch_batches": 0, "rate": ""}
            self._thread = threading.Thread(target=self._worker, args=(params, mode),
                                            daemon=True, name="RVCTrain")
            self._thread.start()
        return {"ok": True, "status": "started", "mode": mode, "model": params["model_name"]}

    def stop(self):
        with self._lock:
            if not self.running():
                return {"ok": True, "status": "not running"}
            self._stop_event.set()
            proc = self._proc
            self._state.update(status="stopping", message="Stop requested...",
                               updated=time.strftime("%Y-%m-%d %H:%M:%S"))
        self.log_line("Stop requested by the user.")
        if proc is not None and proc.poll() is None:
            try:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                                   capture_output=True, timeout=15)
                else:
                    proc.kill()
            except Exception as exc:
                self.log_line("Stop error: %s" % exc)
        return {"ok": True, "status": "stopping"}

    def _run_phase(self, title, args, model_logs, log_file, percent_of=None):
        if self._stop_event.is_set():
            raise _Stopped()
        self.log_line("=== %s ===" % title)
        with self._lock:
            self._state.update(phase=title, message=title + " in progress...",
                               updated=time.strftime("%Y-%m-%d %H:%M:%S"))
        self._write_state(model_logs)
        cmd = [sys.executable, "-u", *args]
        proc = subprocess.Popen(cmd, cwd=str(TRAIN_ROOT), env=_env(),
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0)
        with self._lock:
            self._proc = proc
        last_epoch = -1
        buf = b""
        try:
            while True:
                chunk = proc.stdout.read(4096)
                if not chunk:
                    break
                buf += chunk
                parts = re.split(rb"[\r\n]+", buf)
                buf = parts.pop()
                for raw in parts:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line:
                        continue
                    self.log_line(line)
                    try:
                        with open(log_file, "a", encoding="utf-8") as fh:
                            fh.write(line + "\n")
                    except OSError:
                        pass
                    m = _EPOCH_RE.search(line)
                    if m and percent_of:
                        ep = int(m.group(1))
                        upd = {}
                        changed = False
                        if ep > last_epoch:
                            last_epoch = ep
                            upd["epoch"] = ep
                            upd["message"] = "Training epoch %d/%d" % (ep, self._state["total_epoch"])
                            changed = True
                        tm = re.search(r"batch=(\d+)/(\d+)", line)
                        if tm:
                            b, n = int(tm.group(1)), int(tm.group(2))
                            if n and (b != self._state.get("epoch_batch") or n != self._state.get("epoch_batches")):
                                upd["epoch_batch"] = b
                                upd["epoch_batches"] = n
                                upd["epoch_progress"] = round(b / n, 4)
                                changed = True
                        rm = re.search(r"([0-9.]+)\s*(it/s|s/it)", line)
                        if rm and not changed:
                            rate = "%s %s" % (rm.group(1), rm.group(2))
                            if rate != self._state.get("rate"):
                                upd["rate"] = rate
                                changed = True
                        sm = re.search(r"epoch=(\d+) \| step=(\d+) \|.*lowest_value=([0-9.]+)", line)
                        if sm:
                            se, ss, sv = int(sm.group(1)), int(sm.group(2)), float(sm.group(3))
                            hist = list(self._state.get("history", []))
                            hist = [h for h in hist if h.get("epoch") != se]
                            hist.append({"epoch": se, "step": ss, "value": sv})
                            hist.sort(key=lambda h: h["epoch"])
                            upd["history"] = hist
                            upd["epoch_progress"] = 1.0
                            upd["rate"] = ""
                            changed = True
                        if changed:
                            upd["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
                            with self._lock:
                                self._state.update(upd)
                            self._write_state(model_logs)
                if self._stop_event.is_set():
                    self._kill(proc)
                    raise _Stopped()
        finally:
            with self._lock:
                self._proc = None
        code = proc.wait()
        if self._stop_event.is_set():
            raise _Stopped()
        if code != 0:
            raise TrainError("%s failed (code %d)." % (title, code))
        return last_epoch

    def _kill(self, proc):
        if proc is not None and proc.poll() is None:
            try:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                                   capture_output=True, timeout=15)
                else:
                    proc.kill()
            except Exception:
                pass

    def _worker(self, p, mode):
        model_logs = TRAIN_LOGS / p["model_name"]
        log_file = model_logs / "comfy_train.log"
        try:
            TRAIN_LOGS.mkdir(parents=True, exist_ok=True)
            if mode == "new":
                if model_logs.exists():
                    backup = _backup_dir(model_logs, p["model_name"])
                    self.log_line("Old logs folder renamed to: %s" % backup.name)
                model_logs.mkdir(parents=True, exist_ok=True)
                log_file.write_text("=== New training %s (%s) ===\n"
                                    % (p["model_name"], time.strftime("%Y-%m-%d %H:%M:%S")), encoding="utf-8")
            else:
                with open(log_file, "a", encoding="utf-8") as fh:
                    fh.write("\n=== Resume training %s (%s) ===\n"
                             % (p["model_name"], time.strftime("%Y-%m-%d %H:%M:%S")))
            sr = p["sample_rate"]
            cores = str(p["cpu_cores"])
            gpu = p["gpu"]
            if mode == "new":
                self._run_phase("Preprocess", [
                    str(TRAINING_DIR / "backend" / "train" / "preprocess" / "preprocess.py"),
                    str(model_logs), p["dataset_dir"], sr, cores, p["cut_preprocess"],
                    "False", p["chunk_len"], p["overlap_len"], "none",
                ], model_logs, log_file)
                self._run_phase("Feature extraction", [
                    str(TRAINING_DIR / "backend" / "train" / "extract" / "extract.py"),
                    str(model_logs), p["f0_method"], cores, gpu, sr, p["embedder_model"], "None", "2",
                ], model_logs, log_file)
            pre_dir = TRAIN_ROOT / "models" / "pretraineds" / "rvc" / "hifi-gan"
            if p["pretrained"]:
                pg = pre_dir / ("f0G%sk.pth" % (int(sr) // 1000))
                pd = pre_dir / ("f0D%sk.pth" % (int(sr) // 1000))
                if not pg.is_file() or not pd.is_file():
                    raise TrainError("Pretrained model missing for %s Hz: %s" % (sr, pre_dir))
                pg_arg, pd_arg = str(pg), str(pd)
            else:
                pg_arg = pd_arg = ""
            self._run_phase("Training", [
                str(TRAINING_DIR / "backend" / "architectures" / "rvc" / "train.py"),
                p["model_name"], str(p["save_every_epoch"]), str(p["total_epoch"]),
                pg_arg, pd_arg, gpu, str(p["batch_size"]), sr,
                "False", "True", "False", "False", p["vocoder"], "False",
            ], model_logs, log_file, percent_of=True)
            checkpoints = _checkpoint_epochs(model_logs, p["model_name"])
            if not checkpoints:
                raise TrainError("Training finished but no checkpoint was found in %s." % model_logs)
            saved = []
            if p["copy_to_models"]:
                rvc_dir = Path(folder_paths.models_dir) / "rvc"
                rvc_dir.mkdir(parents=True, exist_ok=True)
                for epoch, _step, src in checkpoints:
                    dst = rvc_dir / ("%s_%de.pth" % (p["model_name"], epoch))
                    shutil.copy2(src, dst)
                    saved.append(str(dst))
                    self.log_line("Checkpoint copied: %s" % dst.name)
            else:
                saved = [src for _e, _s, src in checkpoints]
            status = "Training finished for %r: %d epoch(s), %d checkpoint(s)." % (
                p["model_name"], p["total_epoch"], len(checkpoints))
            with self._lock:
                self._state.update(status="done", phase="done", epoch=p["total_epoch"],
                                   message=status, models=saved,
                                   updated=time.strftime("%Y-%m-%d %H:%M:%S"))
            self.log_line(status)
            self._write_state(model_logs)
        except _Stopped:
            with self._lock:
                self._state.update(status="stopped", message="Training stopped. Resume continues from the last saved checkpoint.",
                                   updated=time.strftime("%Y-%m-%d %H:%M:%S"))
            self.log_line("Training stopped.")
            self._write_state(model_logs)
        except Exception as exc:
            with self._lock:
                self._state.update(status="error", message=str(exc),
                                   updated=time.strftime("%Y-%m-%d %H:%M:%S"))
            self.log_line("ERROR: %s" % exc)
            self._write_state(model_logs)


SERVICE = TrainService()


def get_service():
    return SERVICE


try:
    from aiohttp import web
    from server import PromptServer

    _routes = PromptServer.instance.routes

    async def _rvc_train_status(request):
        return web.json_response(SERVICE.status())

    async def _rvc_train_start(request):
        try:
            data = await request.json()
        except Exception:
            data = {}
        try:
            res = SERVICE.start(data.get("params"), data.get("mode", "new"))
        except TrainError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=500)
        return web.json_response(res)

    async def _rvc_train_stop(request):
        return web.json_response(SERVICE.stop())

    for _prefix in ("/api/rvc_train", "/rvc_train"):
        _routes.get(_prefix + "/status")(_rvc_train_status)
        _routes.post(_prefix + "/start")(_rvc_train_start)
        _routes.post(_prefix + "/stop")(_rvc_train_stop)
except Exception as _route_exc:  # outside ComfyUI (tests)
    print("[RVCTrain] HTTP routes not registered: %s" % _route_exc)
