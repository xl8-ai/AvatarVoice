"""The prewarm session's paths, with a fake worker and no real waiting."""
import asyncio
import queue

import pytest

from voicechat.prewarm import prewarm_once, start_prewarm, stop_prewarm


class FakeWorker:
    def __init__(self, warm=True):
        self.warmup_done = warm
        self.events = []

    def start_session(self, **kw):
        self.events.append("start")

    def submit_tts(self, phrase, pcm):
        self.events.append(f"tts:{phrase}")

    def end_session(self):
        self.events.append("end")


class FakeSession:
    def __init__(self):
        self.out_video_q = queue.Queue()
        self.user_video_ring = self.avatar_audio_feat_ring = self.avatar_audio_pcm_ring = object()
        self.video_playhead = 0.0
        self.worker = None

    def now(self):
        return 0.0


def test_a_full_prewarm_draws_its_frames_and_gives_the_worker_back_once():
    w, s = FakeWorker(), FakeSession()
    for _ in range(5):
        s.out_video_q.put(object())
    frames = asyncio.run(prewarm_once(w, lambda: s, {}, frames_wanted=5))
    assert frames == 5
    assert w.events == ["start", "tts:warm-up", "end"]


def test_a_visitor_arriving_mid_prewarm_cancels_it_and_the_worker_is_ended_exactly_once():
    async def go():
        w, s = FakeWorker(), FakeSession()
        gate = asyncio.Event()

        async def sleep(_):                 # "waiting for frames": never any, until cancelled
            await gate.wait()

        app = {}
        app["prewarm"] = asyncio.ensure_future(prewarm_once(w, lambda: s, {}, sleep=sleep))
        for _ in range(5):
            await asyncio.sleep(0)
        assert w.events == ["start", "tts:warm-up"]      # in the loop, waiting
        await stop_prewarm(app)                          # what /offer does before it hands the worker to the visitor
        assert w.events == ["start", "tts:warm-up", "end"]
        await stop_prewarm(app)                          # nothing more to end
        assert w.events.count("end") == 1
    asyncio.run(go())


def test_a_visitor_already_connected_after_warmup_means_no_prewarm_session():
    w = FakeWorker()
    made = []
    frames = asyncio.run(prewarm_once(w, lambda: made.append(1), {"s1": object()}))
    assert frames == 0 and w.events == [] and made == []


def test_it_waits_for_the_worker_to_warm_up_without_real_sleeping():
    async def go():
        w, s = FakeWorker(warm=False), FakeSession()
        s.out_video_q.put(object())
        waits = []

        async def sleep(t):
            waits.append(t)
            w.warmup_done = True            # the worker finishes warming after the first wait

        frames = await prewarm_once(w, lambda: s, {}, frames_wanted=1, sleep=sleep)
        return frames, waits
    frames, waits = asyncio.run(go())
    assert frames == 1 and waits == [0.5]


def test_the_time_budget_ends_a_prewarm_that_never_gets_frames():
    async def go():
        w, s = FakeWorker(), FakeSession()
        now = [0.0]

        async def sleep(t):
            now[0] += 100.0

        return await prewarm_once(w, lambda: s, {}, budget_s=180.0, sleep=sleep, clock=lambda: now[0]), w.events
    frames, events = asyncio.run(go())
    assert frames == 0 and events[-1] == "end"


def test_start_prewarm_does_nothing_when_off_or_without_a_worker_and_stop_with_no_task_is_fine():
    async def go():
        app = {}
        start_prewarm(app, False, FakeWorker(), FakeSession, {})
        start_prewarm(app, True, None, FakeSession, {})
        assert "prewarm" not in app
        await stop_prewarm(app)             # no task: nothing to do
        start_prewarm(app, True, FakeWorker(), FakeSession, {})
        assert "prewarm" in app
        app["prewarm"].cancel()
        await asyncio.gather(app["prewarm"], return_exceptions=True)
    asyncio.run(go())


def test_a_failure_while_the_prewarm_runs_still_gives_the_worker_back():
    class Boom(FakeWorker):
        def submit_tts(self, phrase, pcm):
            super().submit_tts(phrase, pcm)
            raise RuntimeError("tts queue broke")

    w, s = Boom(), FakeSession()
    with pytest.raises(RuntimeError):
        asyncio.run(prewarm_once(w, lambda: s, {}, frames_wanted=5))
    assert w.events == ["start", "tts:warm-up", "end"], "ended exactly once, after the failure"


def test_a_session_that_cannot_start_leaves_the_worker_untouched():
    class NoStart(FakeWorker):
        def start_session(self, **kw):
            raise RuntimeError("no rings")

    w, s = NoStart(), FakeSession()
    with pytest.raises(RuntimeError):
        asyncio.run(prewarm_once(w, lambda: s, {}, frames_wanted=5))
    assert w.events == [], "nothing was started, so nothing is ended"
