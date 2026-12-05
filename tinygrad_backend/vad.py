"""VAD + end-of-turn detection for the tinygrad backend: AvatarVoice's VADWorker (voicechat/vad.py) with Silero VAD
and Smart Turn running on tinygrad in the speech service (turn-tinygrad).

The config, state and turn-taking logic are AvatarVoice's. run() is a copy of VADWorker.run with the two model
calls moved off the event loop (each is an RPC to the speech service, which may be busy with a TTS chunk); a test,
tests/test_vad_in_sync.py, fails if the copy and the original differ anywhere else.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import logging
from typing import Awaitable, Callable

import numpy as np

from voicechat.rings import AudioRing
from voicechat.vad import TurnDetectorConfig, VADWorker, _State

log = logging.getLogger("af-vad")


class TinyVADWorker(VADWorker):
    """Background asyncio task; polls `user_audio_ring`, calls event handlers."""

    def __init__(
        self,
        audio_ring: AudioRing,
        turn_service,                      # tinygrad_backend.rpc.Client for the service hosting 'turn'
        on_start_of_speech: Callable[[float], Awaitable[None]],
        on_turn_complete:  Callable[[np.ndarray, float, float], Awaitable[None]],
        config: TurnDetectorConfig = TurnDetectorConfig(),
        logger_tag: str = "vad",
    ):
        # not super().__init__(): that loads Silero (torch) and Smart Turn (onnxruntime) in this process
        self.audio_ring = audio_ring
        self.on_start_of_speech = on_start_of_speech
        self.on_turn_complete = on_turn_complete
        self.cfg = config
        self.tag = logger_tag
        self.state = _State()

        # One RPC per 32 ms chunk (~0.2 ms of model + a local-socket round trip). The Silero state is per stream.
        self._svc = turn_service
        self._svc.call("vad_reset")
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"tg-{logger_tag}")

        # Sliding read cursor through the audio ring
        self._read_ts: float = 0.0

    async def run(self) -> None:
        log.info(f"[{self.tag}] VAD worker started (chunk={self.cfg.chunk_samples} samples)")
        sr = self.audio_ring.sample_rate
        chunk_s = self.cfg.chunk_samples / sr
        while True:
            # Wait until the ring has at least one chunk past our read cursor
            while self.audio_ring.write_ts < self._read_ts + chunk_s:
                await asyncio.sleep(chunk_s / 2)
            # Read exactly one chunk
            chunk = self.audio_ring.read_window(self._read_ts, self._read_ts + chunk_s)
            if chunk.size < self.cfg.chunk_samples:
                # shouldn't happen past the initial frames
                await asyncio.sleep(chunk_s / 2)
                continue
            chunk = chunk[:self.cfg.chunk_samples]
            self._read_ts += chunk_s

            # RMS gate ahead of Silero. If the mic chunk is too quiet,
            # force prob to 0 — avoids Silero mistaking low-volume avatar
            # audio bleeding through AEC as speech.
            rms = float(np.sqrt(np.mean(chunk.astype(np.float32) ** 2)))
            if rms < self.cfg.rms_gate:
                prob = 0.0
            else:
                # off the event loop: a busy speech service must never stall the asyncio loop (see rpc.py)
                prob = float(await asyncio.get_running_loop().run_in_executor(self._pool, self._svc.call, "vad", chunk))
            is_speech = prob > self.cfg.speech_prob_threshold

            self.state.recent.append(is_speech)
            if is_speech:
                self.state.n_silence_frames_in_window = 0
            else:
                self.state.n_silence_frames_in_window += 1

            if not self.state.in_speech:
                # Entering speech? (the gear panel's "enter" knob can raise
                # enter_speech_frames past the window, so the window grows with it)
                n_window = max(self.cfg.enter_window_frames, self.cfg.enter_speech_frames)
                window = list(self.state.recent)[-n_window:]
                if sum(window) >= self.cfg.enter_speech_frames:
                    self.state.in_speech = True
                    # Rewind start to the window's first speech chunk, plus a little pre-roll
                    first = window.index(True)
                    self.state.speech_start_ts = max(
                        0.0, self._read_ts - chunk_s * (len(window) - first) - self.cfg.speech_preroll_s)
                    log.info(f"[{self.tag}] start-of-speech @ {self.state.speech_start_ts:.2f}")
                    asyncio.create_task(self.on_start_of_speech(self.state.speech_start_ts))
            else:
                # In speech; wait for sustained silence then ask Smart Turn
                if self.state.n_silence_frames_in_window >= self.cfg.exit_speech_frames:
                    # Rate-limit Smart Turn checks
                    if (self._read_ts - self.state.last_smart_turn_check_ts
                            >= self.cfg.smart_turn_recheck_interval_s):
                        self.state.last_smart_turn_check_ts = self._read_ts
                        silence_s = self.state.n_silence_frames_in_window * chunk_s
                        done = (silence_s >= self.cfg.max_trailing_silence_s
                                or await asyncio.get_running_loop().run_in_executor(self._pool, self._smart_turn_check, self._read_ts))
                        if done:
                            start_ts = self.state.speech_start_ts
                            end_ts = self._read_ts
                            seg = self.audio_ring.read_window(start_ts, end_ts)
                            log.info(f"[{self.tag}] turn-complete [{start_ts:.2f}, {end_ts:.2f}] "
                                     f"= {end_ts - start_ts:.2f}s audio")
                            asyncio.create_task(self.on_turn_complete(seg, start_ts, end_ts))
                            # Reset
                            self.state = _State()

    def _smart_turn_check(self, end_ts: float) -> bool:
        """Return True if Smart Turn says the turn is complete at `end_ts`."""
        sr = self.audio_ring.sample_rate
        start_ts = max(0.0, end_ts - self.cfg.smart_turn_window_s)
        audio = self.audio_ring.read_window(start_ts, end_ts)
        # The service does pipecat's preprocessing (last 8 s, left-padded; Whisper log-mel) and returns the probability.
        prob = float(self._svc.call("smart_turn", np.ascontiguousarray(audio, np.float32)))
        log.debug(f"[{self.tag}] smart-turn prob={prob:.3f} (threshold={self.cfg.smart_turn_prob_threshold})")
        return prob > self.cfg.smart_turn_prob_threshold
