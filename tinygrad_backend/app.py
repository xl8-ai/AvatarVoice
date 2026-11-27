"""The web server's side of the tinygrad backend (voicechat/server.py with AF_BACKEND=tinygrad).

The server process doesn't import tinygrad: it talks to the model service processes (tinygrad_backend/service.py)
over Unix sockets, which the launcher (tinygrad_backend/launch.py) starts. This module builds the objects server.py
expects, with the same interfaces as the MLX backend's: STT, TTS, the VAD worker, the avatar worker, and the portrait
crop (AGENT.data_processor).
"""
from __future__ import annotations

import logging
import os
import types

import numpy as np

from tinygrad_backend.rpc import Client

log = logging.getLogger("af-voice")

# socket of the service hosting each model (the launcher sets these; stt/turn/tts may share one service)
SOCKETS = {k: os.environ.get(f"AF_TINYGRAD_{k.upper()}_SOCK", f"/tmp/avatarvoice-tg-{v}.sock")
           for k, v in (("avatar", "avatar"), ("face", "avatar"), ("feats", "avatar"),
                        ("stt", "speech"), ("turn", "speech"), ("tts", "speech"))}
SVC: dict[str, Client] = {}
DEVICE = ""   # the avatar service's tinygrad device (METAL, NV, AMD, ...), set by connect()
_PRETTY = {"METAL": "Metal", "NV": "NVIDIA", "CUDA": "NVIDIA CUDA", "AMD": "AMD", "CPU": "CPU", "CL": "OpenCL", "WEBGPU": "WebGPU"}


class _PortraitCrop:
    """Stands in for AvatarForcing's DataProcessor: preprocess() -> {"avatar_ref": (512, 512, 3) uint8 face crop},
    computed by S3FD in the avatar service."""
    def preprocess(self, avatar_ref_path: str, **_unused) -> dict:
        from PIL import Image
        return {"avatar_ref": SVC["face"].call("crop_face", np.array(Image.open(avatar_ref_path).convert("RGB")))}


def connect():
    """Connect to every model service (waits for their warm-up). Returns (AGENT, STT, TTS) for server.py."""
    from tinygrad_backend.stt import TinyParakeetSTT
    from tinygrad_backend.tts import TinyPhononTTS
    for k, sock in SOCKETS.items():
        log.info(f"tinygrad: connecting to the {k} service at {sock} (waits for its warm-up)")
        SVC[k] = Client(sock)
        log.info(f"tinygrad: {k} service up on {SVC[k].call('ping')}")
    global DEVICE
    DEVICE = SVC["avatar"].call("ping")
    agent = types.SimpleNamespace(data_processor=_PortraitCrop(), G=None)
    return agent, TinyParakeetSTT(SVC["stt"]), TinyPhononTTS(SVC["tts"])


def avatar_worker(avatar_ref: np.ndarray):
    from tinygrad_backend.avatar_worker_tiny import TinyAvatarWorker
    return TinyAvatarWorker(SVC["avatar"], SVC["feats"], avatar_ref)


def make_vad(**kwargs):
    """VADWorker's arguments, minus smart_turn_onnx_path (Smart Turn runs in the speech service)."""
    from tinygrad_backend.vad import TinyVADWorker
    kwargs.pop("smart_turn_onnx_path", None)
    return TinyVADWorker(turn_service=SVC["turn"], **kwargs)


def device_label() -> str:
    """The GPU the models run on, for the page header: "Metal", "NVIDIA", "AMD", ..."""
    base = DEVICE.split(":")[0]
    return _PRETTY.get(base, base)


def memory_stats() -> dict:
    """Which device each model service runs on (tinygrad doesn't expose allocator stats the way torch does)."""
    return {k: {"socket": c.address, "device": c.call("ping")} for k, c in SVC.items()}
