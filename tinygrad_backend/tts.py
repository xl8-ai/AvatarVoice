"""TTS on tinygrad: Phonon (phonon-tinygrad) runs in the speech service; this is AvatarVoice's PhononTTS with its
model calls sent there. Number expansion, the async streaming wrapper and the voices are inherited from
voicechat/tts.py, so they stay in step with it."""
from __future__ import annotations

import concurrent.futures
import logging
import os
from typing import Iterator

import numpy as np

from voicechat.tts import PhononTTS, _expand_numbers
from tinygrad_backend.rpc import Client

log = logging.getLogger("af-tts")


class TinyPhononTTS(PhononTTS):
    def __init__(self, service: Client, voice: str | None = None):
        # not super().__init__(): that loads the Rust runtime (ptts). The service warmed itself up at startup.
        self.svc = service
        self.voice = voice or os.environ.get("AF_TTS_VOICE", self.DEFAULT_VOICE_FEMALE)
        self.sample_rate = 24000
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="af-tts")

    def _blocking_stream(self, text: str) -> Iterator[np.ndarray]:
        for chunk in self.svc.stream("tts", _expand_numbers(text), self.voice):
            arr = np.asarray(chunk, dtype=np.float32).reshape(-1)
            if arr.size:
                yield arr
