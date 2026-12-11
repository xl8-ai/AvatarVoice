"""The optional prewarm session: one throwaway session right after start-up, so the first visitor does not wait for the avatar's first-session
priming. No heavy imports: the worker and the session factory are passed in (testable without the models)."""
from __future__ import annotations

import asyncio
import logging
import queue
import time
from typing import Any, Callable

import numpy as np

log = logging.getLogger("prewarm")


async def prewarm_once(worker, new_session: Callable[[], Any], sessions: dict, frames_wanted: int = 75, budget_s: float = 180.0,
                       poll_s: float = 0.05, sleep=asyncio.sleep, clock=time.monotonic) -> int:
    """Run the throwaway session; returns how many frames it drew (0 if it did not run). Whatever ends it (done, cancelled because a visitor
    arrived, shutdown), the worker is given back with `end_session`, so the next session starts on its own clock."""
    t0 = clock()
    while not worker.warmup_done:           # a property, not a method
        await sleep(0.5)
    if sessions:                            # a visitor connected while it warmed up
        return 0
    sess = new_session()
    sess.worker = worker
    worker.start_session(uv_ring=sess.user_video_ring, af_ring=sess.avatar_audio_feat_ring, pcm_ring=sess.avatar_audio_pcm_ring,
                         out_q=sess.out_video_q, now_fn=sess.now, playhead_fn=lambda: sess.video_playhead)
    frames = 0
    try:
        worker.submit_tts("warm-up", np.zeros(16000 * 3, dtype=np.float32))
        while frames < frames_wanted and clock() - t0 < budget_s:
            try:
                sess.out_video_q.get_nowait()
                frames += 1
            except queue.Empty:
                await sleep(poll_s)
        log.info(f"prewarm session done: {frames} frames in {clock() - t0:.1f}s")
        return frames
    finally:
        worker.end_session()


def start_prewarm(app, enabled: bool, worker, new_session: Callable[[], Any], sessions: dict) -> None:
    """AF_PREWARM=1: start the prewarm session as a task on `app`."""
    if not enabled or worker is None:
        return
    app["prewarm"] = asyncio.create_task(prewarm_once(worker, new_session, sessions))


async def stop_prewarm(app) -> None:
    """End the prewarm session, if one is running, and wait until the worker has been given back."""
    task = app.get("prewarm")
    if task is not None and not task.done():
        task.cancel()
    if task is not None:
        await asyncio.gather(task, return_exceptions=True)
