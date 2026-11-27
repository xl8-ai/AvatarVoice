"""STT: Parakeet TDT 0.6B v2 on tinygrad (parakeet-tinygrad), in the speech service. Same async API as AvatarVoice's
STT classes: `await transcribe(f32_pcm_16k) -> str`."""
from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import time

import numpy as np

from tinygrad_backend.rpc import Client

log = logging.getLogger("af-stt")


class TinyParakeetSTT:
  def __init__(self, service: Client):
    self.svc = service
    self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="tf-stt")

  def _blocking_transcribe(self, audio: np.ndarray, language: str = "en") -> str:
    t0 = time.perf_counter()
    text = self.svc.call("transcribe", np.asarray(audio, np.float32))
    log.info(f"stt: {audio.shape[0] / 16000:.2f}s audio -> {(time.perf_counter() - t0) * 1000:.1f}ms  text={text!r}")
    return text

  async def transcribe(self, audio: np.ndarray, language: str = "en") -> str:
    return await asyncio.get_running_loop().run_in_executor(self._executor, self._blocking_transcribe, audio, language)
