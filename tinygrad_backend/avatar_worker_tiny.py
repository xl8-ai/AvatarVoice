"""The avatar worker on tinygrad: AvatarVoice's MLX worker loop (avatar_worker_mlx.py), with every model call sent
to the avatar service process (tinygrad_backend.service --models avatar).

What stays here, unchanged from AvatarVoice: the session lifecycle, the feature/PCM rings, barge-in, pink-noise
"room tone" features for silence, reanchoring every ~45 s with a crossfade, pacing against the wall clock. What
moves to the service: wav2vec2 features, the diffusion primer/steps (its KV caches never leave the service), and the
512x512 decoder, which returns uint8 frames.
"""
from __future__ import annotations

import logging
import queue
import time

import numpy as np

from voicechat.avatar_worker import AvatarWorker, _shaped_pink_noise
from tinygrad_backend.rpc import Client

log = logging.getLogger("af-avatar")
CLIP, BLOCK = 50, 10


class TinyAvatarWorker(AvatarWorker):
  def __init__(self, service: Client, feats_service: Client, avatar_ref: np.ndarray, seed: int = 25):
    """avatar_ref: the (512, 512, 3) uint8 face crop (the face service's crop_face output). feats_service hosts
    wav2vec2 (the same process as the avatar on Metal; on Metal next to the speech models in the nvidia profile)."""
    super().__init__(af_model=None, avatar_ref_tensor=avatar_ref, device="cpu", seed=seed)
    self.name = "tinygrad-avatar"
    self.svc, self.feats_svc = service, feats_service
    self.pipe = None   # server.py checks this after warm-up
    self.block_time_ewma = 0.3
    self._ref_sent = None

  # ----------------------------------------------------------------------------------------------- lifecycle
  def run(self):
    log.info("avatar worker (tinygrad): starting (persistent mode)")
    try:
      self._warmup()
      self._warmup_done.set()
      while not self._shutdown.is_set():
        self._session_ready.wait()
        if self._shutdown.is_set(): break
        with self._state_lock: self._session_ready.clear()
        log.info("avatar worker (tinygrad): new session attached, running loop")
        try: self._run_loop()
        except Exception: log.exception("avatar worker (tinygrad): session loop crashed")
        finally:
          if self.out_q is not None:
            try: self.out_q.put_nowait(None)
            except queue.Full: pass
        log.info("avatar worker (tinygrad): session ended, back to idle")
    except Exception:
      log.exception("avatar worker (tinygrad): fatal crash")
      self._warmup_done.set()

  def _warmup(self):
    # the service warmed its graphs at startup; here: the reference portrait and the room-tone features
    t0 = time.perf_counter()
    self._send_reference()
    n_sil_sec = 5
    pink = _shaped_pink_noise(n_sil_sec * 16000, sample_rate=16000, level_dbfs=-50.0)
    self.silence_feats_np = self.feats_svc.call("audio_features", pink)
    self.pipe = self.svc
    log.info(f"avatar worker (tinygrad): ready in {time.perf_counter() - t0:.1f} s "
             f"(silence features {self.silence_feats_np.shape})")

  def _send_reference(self):
    if self._ref_sent is not self.avatar_ref:   # /set-avatar swaps self.avatar_ref
      self.svc.call("set_reference", self.avatar_ref)
      self._ref_sent = self.avatar_ref

  # ------------------------------------------------------------------------------------------------- helpers
  def _feats(self, t0: float, n_frames: int) -> np.ndarray:
    """Ring features with the room-tone fill, (n, 512) float32 (the base class returns a torch tensor)."""
    dt = 1.0 / 25
    feats = self.af_ring.read_window(t0, t0 + n_frames * dt)
    if self.silence_feats_np is not None:
      silence_start = min(max(0, int(np.ceil((self.af_ring.write_ts - t0) * 25))), n_frames)
      if silence_start < n_frames:
        n_sil = n_frames - silence_start
        idx = (self._silence_phase + np.arange(n_sil)) % self.silence_feats_np.shape[0]
        feats[silence_start:] = self.silence_feats_np[idx]
        self._silence_phase = int((self._silence_phase + n_sil) % self.silence_feats_np.shape[0])
    return np.ascontiguousarray(feats, np.float32)

  def _noise(self, n_frames: int) -> np.ndarray:
    return self._rng.standard_normal((n_frames, 512), dtype=np.float32)

  def _drain_tts_queue(self):
    """wav2vec each queued TTS phrase (in the service) and schedule features + PCM into the rings."""
    while True:
      epoch = self._tts_epoch
      try: phrase, pcm_16k = self.tts_in_q.get_nowait()
      except queue.Empty: return
      try:
        n_frames = max(1, (pcm_16k.size + 639) // 640)
        need = n_frames * 640
        pcm_16k = np.concatenate([pcm_16k, np.zeros(need - pcm_16k.size, np.float32)]) if pcm_16k.size < need else pcm_16k[:need]
        tt = time.perf_counter()
        feats_np = self.feats_svc.call("audio_features", pcm_16k)[:n_frames]
        self._schedule_phrase(epoch, phrase, feats_np, pcm_16k, (time.perf_counter() - tt) * 1000, "wav2vec")
      except Exception:
        log.exception("[wav2vec] phrase processing failed")

  def _emit(self, frames: np.ndarray, block_start_ts: float):
    """frames: (k, 512, 512, 3) uint8 straight from the decoder. Same queueing and reanchor crossfade as the base
    class's _emit_pixel_block (which min-max stretches float pixels; tinygrad's decoder already returns uint8)."""
    dt = 1.0 / 25
    for i, frame in enumerate(frames):
      if self._reanchor_fade_remaining > 0 and self._fade_anchor is not None and self._fade_anchor.shape == frame.shape:
        alpha = self._reanchor_fade_remaining / self.REANCHOR_FADE_FRAMES
        frame = (alpha * self._fade_anchor.astype(np.float32) + (1.0 - alpha) * frame.astype(np.float32)).clip(0, 255).astype(np.uint8)
        self._reanchor_fade_remaining -= 1
        if self._reanchor_fade_remaining == 0: self._fade_anchor = None
      self._last_emitted_frame = frame
      while True:
        try:
          self.out_q.put((block_start_ts + i * dt, frame), timeout=0.1); break
        except queue.Full:
          if self._session_end.is_set() or self._shutdown.is_set(): return

  # ----------------------------------------------------------------------------------------------- main loop
  def _run_loop(self):
    self._rng = np.random.default_rng(self.seed)
    self._send_reference()
    prime_start = max(0.0, self.now() - CLIP / 25.0)
    tp = time.perf_counter()
    self.svc.call("prime", self._feats(prime_start, CLIP), self._noise(CLIP))
    log.info(f"avatar worker (tinygrad): primer done in {(time.perf_counter() - tp) * 1000:.0f} ms")
    gen_t = CLIP
    next_block_ts = max(prime_start + CLIP / 25.0, self.now())
    start_pos = gen_t - 2
    self.gen_horizon = next_block_ts
    REANCHOR_EVERY, MAX_DEFER = 112, 162   # ~45 s, ~65 s (AvatarVoice's values)
    blocks_since_reanchor = 0
    while not (self._session_end.is_set() or self._shutdown.is_set()):
      t_loop0 = time.perf_counter()
      self._drain_tts_queue()
      self._send_reference()
      block_end_ts = next_block_ts + BLOCK / 25.0
      do_reanchor = False
      if blocks_since_reanchor >= REANCHOR_EVERY and self.tts_in_q.empty():
        pb_delay = max(0.15, min(0.6, self.block_time_ewma * 1.2))
        if self.af_ring.write_ts <= self.now() - pb_delay + 0.05: do_reanchor = True
      if blocks_since_reanchor >= MAX_DEFER: do_reanchor = True
      if do_reanchor:
        window_start_ts = next_block_ts + BLOCK / 25.0 - CLIP / 25.0
        self.svc.call("prime", self._feats(window_start_ts, CLIP), self._noise(CLIP))
        if self._last_emitted_frame is not None: self._fade_anchor = self._last_emitted_frame.copy()
        self._reanchor_fade_remaining = self.REANCHOR_FADE_FRAMES
        log.info(f"avatar worker (tinygrad): reanchored @ gen_t={gen_t}")
        if self.on_reanchor is not None:
          try: self.on_reanchor()
          except Exception: log.exception("on_reanchor callback failed")
        blocks_since_reanchor, gen_t = 0, CLIP
        start_pos = gen_t - 2
        compute_time = time.perf_counter() - t_loop0
      else:
        frames = self.svc.call("step", self._feats(next_block_ts - 2 / 25, BLOCK + 2), self._noise(BLOCK), start_pos)
        compute_time = time.perf_counter() - t_loop0
        self._emit(frames, next_block_ts)
        blocks_since_reanchor += 1
        start_pos = gen_t + BLOCK - 2
        gen_t += BLOCK
      next_block_ts = max(block_end_ts, self.now())
      self.gen_horizon = next_block_ts
      self._release_played()
      a = 0.5 if compute_time > self.block_time_ewma else 0.08
      self.block_time_ewma = (1 - a) * self.block_time_ewma + a * compute_time
      lead = next_block_ts - self.now()
      if lead > 0.0: time.sleep(min(lead, 0.4))
      if (gen_t // BLOCK) % 10 == 0:
        log.info(f"avatar worker (tinygrad): block @ gen_t={gen_t} wall={(time.perf_counter() - t_loop0) * 1000:.0f}ms "
                 f"compute={compute_time * 1000:.0f}ms q={self.out_q.qsize()} ewma={self.block_time_ewma * 1000:.0f}ms")
