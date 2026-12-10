"""AvatarWorker's count of phrases whose audio is not in the rings yet (`tts_pending`), and the session hand-over, without a GPU.

The worker module imports torch at the top; the tests only need its plain-Python bookkeeping, so torch and the model modules are
stubbed. The worker is built without running __init__ and given just the state these methods use.
"""
import queue
import sys
import threading
from unittest.mock import MagicMock

import numpy as np
import pytest

STUBBED = ("torch", "torch._dynamo", "torch.nn", "torch.nn.functional", "cv2", "inference", "mlx", "mlx.core", "pipeline_mlx")
_AW = None       # AvatarWorker, imported with the stubs in place (see the fixture)
_MLX = None

def _package_attrs(names):
    """The `voicechat.<module>` attributes the import system sets on the package as a side effect of importing a submodule, so the fixture can
    put them back with the modules (otherwise `from voicechat import x` could still see a module built against stubs)."""
    import voicechat
    attrs = [n.split(".", 1)[1] for n in names if n.startswith("voicechat.")]
    return {a: (hasattr(voicechat, a), getattr(voicechat, a, None)) for a in attrs}


def _restore_package_attrs(saved):
    import voicechat
    for attr, (had, value) in saved.items():
        if had:
            setattr(voicechat, attr, value)
        elif hasattr(voicechat, attr):
            delattr(voicechat, attr)


@pytest.fixture(scope="module", autouse=True)
def worker_classes():
    """Import the worker modules with torch and the model modules stubbed, and put sys.modules back as it was afterwards, so the
    stubs cannot leak into other tests whatever the collection order."""
    global _AW, _MLX
    saved = {n: sys.modules.get(n) for n in (*STUBBED, "voicechat.avatar_worker", "voicechat.avatar_worker_mlx")}
    attrs = _package_attrs(("voicechat.avatar_worker", "voicechat.avatar_worker_mlx"))
    for name in STUBBED:
        sys.modules[name] = MagicMock()
    sys.modules.pop("voicechat.avatar_worker", None)
    sys.modules.pop("voicechat.avatar_worker_mlx", None)
    import voicechat.avatar_worker as aw
    import voicechat.avatar_worker_mlx as mlx
    _AW, _MLX = aw.AvatarWorker, mlx.MLXAvatarWorker
    yield
    for name, mod in saved.items():
        if mod is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = mod
    _restore_package_attrs(attrs)


class Ring:
    def __init__(self):
        self.write_ts = 0.0
        self.writes = []
        self.cuts = []

    def write(self, data, start_ts):
        self.writes.append((start_ts, len(data)))
        self.write_ts = start_ts + len(data) / 16000

    def truncate_at(self, ts):
        self.cuts.append(ts)

    def release_before(self, ts):
        pass


def make_worker(maxsize=32, cls=None):
    w = object.__new__(cls or _AW)
    w.tts_in_q = queue.Queue(maxsize=maxsize)
    w._tts_pending = 0
    w._tts_failed = 0
    w._tts_pending_lock = threading.Lock()
    w._sched_lock = threading.Lock()
    w._state_lock = threading.Lock()
    w._tts_epoch = 0
    w._session_gen = 0
    w._loop_gen = 0
    w._loop_q = None
    w._session_end = threading.Event()
    w._session_ready = threading.Event()
    w._shutdown = threading.Event()
    w.pcm_ring, w.af_ring = Ring(), Ring()
    w.uv_ring = None
    w.out_q = queue.Queue()
    w.playhead = lambda: 0.0
    return w


PCM = np.zeros(640, dtype=np.float32)
FEATS = np.zeros((1, 512), dtype=np.float32)


def test_each_submitted_phrase_counts_until_it_is_scheduled():
    w = make_worker()
    for i in range(3):
        w.submit_tts(f"p{i}", PCM)
    assert w.tts_pending == 3
    epoch = w._tts_epoch
    w._schedule_phrase(epoch, "p0", FEATS, PCM, 1.0, "t")
    assert w.tts_pending == 2


def test_a_phrase_dropped_by_a_barge_in_while_in_wav2vec_is_settled_too():
    w = make_worker()
    w.submit_tts("p", PCM)
    epoch = w._tts_epoch
    w.tts_in_q.get_nowait()          # the wav2vec thread took it
    w.barge_in(0.0)                  # the epoch moves on while it is being processed
    assert w.tts_pending == 1        # still in flight: the thread has not finished it
    w._schedule_phrase(epoch, "p", FEATS, PCM, 1.0, "t")   # finishes with the old epoch: dropped, not written
    assert w.tts_pending == 0
    assert w.pcm_ring.writes == []


def test_barge_in_settles_everything_still_queued():
    w = make_worker()
    for i in range(4):
        w.submit_tts(f"p{i}", PCM)
    w.barge_in(0.0)
    assert w.tts_pending == 0 and w.tts_in_q.empty()


def test_a_full_queue_drops_the_phrase_and_does_not_count_it():
    w = make_worker(maxsize=2)
    for i in range(5):
        w.submit_tts(f"p{i}", PCM)
    assert w.tts_in_q.qsize() == 2 and w.tts_pending == 2


def test_a_phrase_taken_and_settled_before_submit_returns_does_not_leave_the_count_stuck():
    # The worker thread may take a phrase the moment it is queued. Counting after the put would let its settle run first.
    w = make_worker()
    real_put = w.tts_in_q.put_nowait

    def put_and_settle_at_once(item):
        real_put(item)
        w.tts_in_q.get_nowait()
        w._schedule_phrase(w._tts_epoch, item[0], FEATS, PCM, 1.0, "t")

    w.tts_in_q.put_nowait = put_and_settle_at_once
    w.submit_tts("p", PCM)
    assert w.tts_pending == 0


def test_settling_more_than_was_submitted_is_clamped_and_logged(caplog):
    w = make_worker()
    with caplog.at_level("WARNING"):
        w._tts_settled()
    assert w.tts_pending == 0 and "below zero" in caplog.text


def test_start_session_drops_queued_phrases_and_phrases_in_wav2vec_for_the_old_session():
    w = make_worker()
    w.submit_tts("old-queued", PCM)
    w.submit_tts("old-in-wav2vec", PCM)
    epoch = w._tts_epoch
    w.tts_in_q.get_nowait()
    w.start_session(uv_ring=None, af_ring=Ring(), pcm_ring=Ring(), out_q=queue.Queue(), now_fn=lambda: 0.0)
    assert w.tts_pending == 1                      # the queued one was settled; the one in wav2vec is still being processed
    new_pcm = w.pcm_ring
    w._schedule_phrase(epoch, "old-in-wav2vec", FEATS, PCM, 1.0, "t")
    assert w.tts_pending == 0 and new_pcm.writes == [], "the old session's audio never reaches the new session's rings"


def test_a_loop_that_began_before_a_new_session_took_over_is_over():
    w = make_worker()
    w._loop_gen = w._session_gen                    # the loop of the first session
    assert w._session_over() is False
    w.start_session(uv_ring=None, af_ring=Ring(), pcm_ring=Ring(), out_q=queue.Queue(), now_fn=lambda: 0.0)
    assert w._session_end.is_set() is False        # the new session cleared the flag...
    assert w._session_over() is True               # ...but the old loop still sees that it is no longer current
    w._loop_gen = w._session_gen                    # the loop of the new session
    assert w._session_over() is False
    w.end_session()
    assert w._session_over() is True


def test_a_finishing_old_loop_cannot_publish_its_clock_or_release_on_the_new_session():
    w = make_worker()
    w.start_session(uv_ring=None, af_ring=Ring(), pcm_ring=Ring(), out_q=queue.Queue(), now_fn=lambda: 100.0)
    w._loop_gen = w._session_gen                    # the loop of the first session
    w._publish_progress(105.0)
    assert w.gen_horizon == 105.0
    new_clock = {"t": 2.0}
    w.start_session(uv_ring=None, af_ring=Ring(), pcm_ring=Ring(), out_q=queue.Queue(), now_fn=lambda: new_clock["t"])
    assert w.gen_horizon == 2.0, "the new session starts from its own playhead, not the old session's horizon"
    w._publish_progress(110.0)                      # the old loop finishes its iteration
    assert w.gen_horizon == 2.0, "the old loop's horizon is on the old clock and is ignored"
    w._loop_gen = w._session_gen                    # the new loop attaches
    w._publish_progress(3.0)
    assert w.gen_horizon == 3.0


def test_the_clocks_are_swapped_with_the_rings_under_the_scheduling_lock():
    w = make_worker()
    new_now, new_playhead = (lambda: 3.0), (lambda: 2.5)
    seen = {}

    class Lock:
        def __enter__(self): return self
        def __exit__(self, *a):
            seen["playhead"] = getattr(w, "playhead", None) is new_playhead
            seen["now"] = getattr(w, "now", None) is new_now
            seen["rings"] = w.pcm_ring is not None
    w._sched_lock = Lock()
    w.start_session(uv_ring=None, af_ring=Ring(), pcm_ring=Ring(), out_q=queue.Queue(), now_fn=new_now, playhead_fn=new_playhead)
    assert seen == {"playhead": True, "now": True, "rings": True}, "a phrase scheduling under the lock could see the new rings with the old clock"


def test_speech_right_after_a_session_attaches_is_not_scheduled_behind_playback():
    w = make_worker()
    clock = {"t": 10.0}
    w.start_session(uv_ring=None, af_ring=Ring(), pcm_ring=Ring(), out_q=queue.Queue(), now_fn=lambda: 10.0, playhead_fn=lambda: clock["t"])
    clock["t"] = 14.0                              # the primer took a while: playback is past where the session attached
    w._schedule_phrase(w._tts_epoch, "early", FEATS, PCM, 1.0, "t")
    start_ts = w.pcm_ring.writes[-1][0]
    assert start_ts >= 14.0, "the start of the line would never be played"


def test_speech_is_not_scheduled_behind_the_session_clock_even_while_the_playhead_has_not_moved():
    w = make_worker()
    clock = {"t": 10.0}
    w.start_session(uv_ring=None, af_ring=Ring(), pcm_ring=Ring(), out_q=queue.Queue(), now_fn=lambda: clock["t"], playhead_fn=lambda: 0.0)
    clock["t"] = 14.0                              # the primer took a while; no video frame has been emitted, so the playhead is still 0
    w._schedule_phrase(w._tts_epoch, "early", FEATS, PCM, 1.0, "t")
    assert w.pcm_ring.writes[-1][0] >= 14.0


def test_a_phrase_of_a_request_that_gave_up_waiting_is_dropped_and_settled_not_spoken():
    from voicechat.phrase_tag import PhraseTag
    w = make_worker()
    w.start_session(uv_ring=None, af_ring=Ring(), pcm_ring=Ring(), out_q=queue.Queue(), now_fn=lambda: 0.0)
    tag = PhraseTag()
    w.submit_tts("late", PCM, tag)
    phrase, pcm, epoch, owner = w.tts_in_q.get_nowait()
    tag.cancelled = True                            # the /speak answered 504 'not scheduled'
    w._schedule_phrase(epoch, phrase, FEATS, pcm, 1.0, "t", owner)
    assert w.pcm_ring.writes == [] and tag.settled == 1 and tag.failed == 0


def test_the_tag_remembers_where_its_speech_starts():
    from voicechat.phrase_tag import PhraseTag
    w = make_worker()
    w.start_session(uv_ring=None, af_ring=Ring(), pcm_ring=Ring(), out_q=queue.Queue(), now_fn=lambda: 5.0)
    tag = PhraseTag()
    assert tag.start_ts is None
    w.submit_tts("a", PCM, tag)
    phrase, pcm, epoch, owner = w.tts_in_q.get_nowait()
    w._schedule_phrase(epoch, phrase, FEATS, pcm, 1.0, "t", owner)
    assert tag.start_ts == w.pcm_ring.writes[0][0]


def test_the_start_is_the_earliest_phrase_and_a_retraction_cuts_the_rings_there_and_drops_what_comes_after():
    from voicechat.phrase_tag import PhraseTag
    w = make_worker()
    w.start_session(uv_ring=None, af_ring=Ring(), pcm_ring=Ring(), out_q=queue.Queue(), now_fn=lambda: 5.0)
    tag = PhraseTag()
    for text in ("a", "b"):
        w.submit_tts(text, PCM, tag)
        phrase, pcm, epoch, owner = w.tts_in_q.get_nowait()
        w._schedule_phrase(epoch, phrase, FEATS, pcm, 1.0, "t", owner)
    first = w.pcm_ring.writes[0][0]
    assert tag.start_ts == first, "the second phrase starts later and does not move the start"
    w.retract(tag)
    assert tag.cancelled and w.pcm_ring.cuts == [first] and w.af_ring.cuts == [first]
    w.submit_tts("c", PCM, tag)                     # one more arriving after the retraction
    phrase, pcm, epoch, owner = w.tts_in_q.get_nowait()
    before = len(w.pcm_ring.writes)
    w._schedule_phrase(epoch, phrase, FEATS, pcm, 1.0, "t", owner)
    assert len(w.pcm_ring.writes) == before


def test_the_reanchor_fade_is_armed_for_the_current_session_and_never_by_a_replaced_loop():
    for cls in (None, _MLX):                       # the CUDA loop and the MLX loop share the one helper
        w = make_worker(cls=cls)
        w.REANCHOR_FADE_FRAMES = 25
        w._last_emitted_frame = np.zeros((2, 2, 3), np.uint8)
        w._fade_anchor, w._reanchor_fade_remaining = None, 0
        w.start_session(uv_ring=None, af_ring=Ring(), pcm_ring=Ring(), out_q=queue.Queue(), now_fn=lambda: 0.0)
        w._loop_gen = w._session_gen                # this loop belongs to the current session
        w._last_emitted_frame = np.zeros((2, 2, 3), np.uint8)
        assert w._arm_reanchor_fade() is True
        assert w._reanchor_fade_remaining == 25 and w._fade_anchor is not None
        w.start_session(uv_ring=None, af_ring=Ring(), pcm_ring=Ring(), out_q=queue.Queue(), now_fn=lambda: 0.0)   # a new session replaces it
        w._last_emitted_frame = np.zeros((2, 2, 3), np.uint8)
        assert w._arm_reanchor_fade() is False, "the old loop's last iteration"
        assert w._reanchor_fade_remaining == 0 and w._fade_anchor is None


def test_retract_cuts_only_the_session_the_speech_was_scheduled_in_and_copes_with_nothing_scheduled_or_no_rings():
    from voicechat.phrase_tag import PhraseTag
    w = make_worker()
    w.start_session(uv_ring=None, af_ring=Ring(), pcm_ring=Ring(), out_q=queue.Queue(), now_fn=lambda: 5.0)
    tag = PhraseTag()
    w.submit_tts("a", PCM, tag)
    phrase, pcm, epoch, owner = w.tts_in_q.get_nowait()
    w._schedule_phrase(epoch, phrase, FEATS, pcm, 1.0, "t", owner)
    new_pcm, new_af = Ring(), Ring()
    w.start_session(uv_ring=None, af_ring=new_af, pcm_ring=new_pcm, out_q=queue.Queue(), now_fn=lambda: 1.0)   # a new session before the retract
    w.retract(tag)
    assert tag.cancelled and new_pcm.cuts == [] and new_af.cuts == [], "a cut at the old session's time would land on the new session's rings"

    nothing = PhraseTag()                           # nothing was scheduled: nothing to cut
    w.retract(nothing)
    assert nothing.cancelled and new_pcm.cuts == []

    w.pcm_ring = w.af_ring = None                   # no rings (no session attached yet)
    scheduled = PhraseTag()
    scheduled.start_ts, scheduled.session_gen = 3.0, w._session_gen
    w.retract(scheduled)
    assert scheduled.cancelled


def test_a_new_session_starts_with_no_fade_left_over_from_the_previous_avatar():
    w = make_worker()
    w._reanchor_fade_remaining = 20
    w._fade_anchor = object()
    w._last_emitted_frame = object()
    w.start_session(uv_ring=None, af_ring=Ring(), pcm_ring=Ring(), out_q=queue.Queue(), now_fn=lambda: 0.0)
    assert (w._reanchor_fade_remaining, w._fade_anchor, w._last_emitted_frame) == (0, None, None)


def test_a_phrase_submitted_after_a_session_change_is_scheduled_even_if_the_consumer_was_already_waiting():
    # The wav2vec thread blocks on the queue; the epoch moves on while it waits (a new session attaches); the next phrase must not
    # be dropped as if it belonged to the old epoch: it is stamped with the epoch it was submitted in.
    w = make_worker()
    w.start_session(uv_ring=None, af_ring=Ring(), pcm_ring=Ring(), out_q=queue.Queue(), now_fn=lambda: 0.0)
    w.submit_tts("warm-up", PCM)
    phrase, pcm, epoch, owner = w.tts_in_q.get_nowait()
    w._schedule_phrase(epoch, phrase, FEATS, pcm, 1.0, "t", owner)
    assert w.pcm_ring.writes, "the warm-up line reached the rings"
    assert w.tts_pending == 0


def test_a_phrase_submitted_before_a_barge_in_is_dropped_whatever_the_consumer_does():
    w = make_worker()
    w.submit_tts("before", PCM)
    item = w.tts_in_q.get_nowait()                  # taken by the consumer just before the barge-in
    w.barge_in(0.0)
    w._schedule_phrase(item[2], item[0], FEATS, item[1], 1.0, "t", item[3])
    assert w.pcm_ring.writes == [] and w.tts_pending == 0


class FakeTensor:
    """Enough of a tensor for _emit_pixel_block: every step returns itself, and numpy() gives k frames."""
    def __init__(self, k):
        self._k = k
    def __getattr__(self, name):
        if name == "numpy":
            return lambda: np.zeros((self._k, 2, 2, 3), dtype=np.uint8)
        if name in ("min", "max"):
            return lambda *a, **k: 0.0
        return lambda *a, **k: self
    def __sub__(self, o): return self
    def __truediv__(self, o): return self
    def __mul__(self, o): return self
    def __add__(self, o): return self


def test_the_rest_of_a_block_never_lands_on_the_next_sessions_queue():
    w = make_worker()
    w._reanchor_fade_remaining = 0
    w._fade_anchor = None
    old_q = queue.Queue()
    w.out_q = old_q
    w._loop_gen = w._session_gen
    w._loop_q = old_q
    new_q = queue.Queue()
    real_put = old_q.put

    def put_then_a_new_session_attaches(item, timeout=None):
        real_put(item, timeout=timeout)
        if old_q.qsize() == 1:
            w.start_session(uv_ring=None, af_ring=Ring(), pcm_ring=Ring(), out_q=new_q, now_fn=lambda: 0.0)

    old_q.put = put_then_a_new_session_attaches
    w._emit_pixel_block(FakeTensor(5), 0.0)
    assert new_q.empty(), "nothing of the old block reached the new session"
    assert old_q.qsize() == 1, "and the old block stopped once its session was over"


def test_a_phrase_that_fails_in_wav2vec_is_settled_and_writes_nothing():
    w = make_worker()
    w.submit_tts("p", PCM)
    phrase, pcm, epoch, owner = w.tts_in_q.get_nowait()

    def boom(pcm_, n):
        raise RuntimeError("encoder failed")

    w._handle_tts_item(phrase, pcm, epoch, owner, boom, "t")
    assert w.tts_pending == 0 and w.pcm_ring.writes == [] and w.af_ring.writes == []


def test_a_phrase_that_encodes_is_padded_to_whole_frames_and_scheduled():
    w = make_worker()
    seen = {}

    def encode(pcm_, n):
        seen.update(n=n, size=pcm_.size)
        return FEATS

    w.submit_tts("p", np.zeros(700, dtype=np.float32))
    phrase, pcm, epoch, owner = w.tts_in_q.get_nowait()
    w._handle_tts_item(phrase, pcm, epoch, owner, encode, "t")
    assert seen == {"n": 2, "size": 1280}
    assert w.tts_pending == 0 and len(w.pcm_ring.writes) == 1


def test_the_mlx_drain_settles_a_failing_phrase_too():
    w = make_worker(cls=_MLX)
    w.pipe = MagicMock()
    w.pipe.audio_features.side_effect = RuntimeError("encoder failed")
    w.submit_tts("p", PCM)
    w._drain_tts_queue()
    assert w.tts_pending == 0 and w.tts_in_q.empty() and w.pcm_ring.writes == []
    w.pipe.audio_features.side_effect = None
    w.pipe.audio_features.return_value = [FEATS]
    w.submit_tts("q", PCM)
    w._drain_tts_queue()
    assert w.tts_pending == 0 and len(w.pcm_ring.writes) == 1


class _SpyLock:
    """A lock that records what `w` looks like at the moment it is first taken (the first replacement of session state happens under it)."""
    def __init__(self, w, seen):
        self._real, self._w, self._seen = threading.Lock(), w, seen

    def __enter__(self):
        self._seen.setdefault("gen_before_lock", self._w._session_gen)
        self._seen.setdefault("pcm_ring_still_old", self._w.pcm_ring is self._seen.get("old_pcm"))
        return self._real.__enter__()

    def __exit__(self, *a):
        self._seen.setdefault("gen_at_exit", self._w._session_gen)
        self._seen.setdefault("pcm_ring_new_at_exit", self._w.pcm_ring is not self._seen.get("old_pcm"))
        return self._real.__exit__(*a)


def test_a_new_session_moves_the_generation_together_with_the_rings_under_the_lock():
    w = make_worker()
    old_q = queue.Queue()
    w.out_q = old_q
    w._loop_gen, w._loop_q = w._session_gen, old_q
    seen = {"old_pcm": w.pcm_ring}
    w._sched_lock = _SpyLock(w, seen)
    new_q = queue.Queue()
    w.start_session(uv_ring=None, af_ring=Ring(), pcm_ring=Ring(), out_q=new_q, now_fn=lambda: 0.0)
    # The generation and the rings move together under _sched_lock: anyone holding the lock sees a consistent view.
    # Before the lock is acquired, the old state is visible; at exit, both have changed atomically.
    assert seen["pcm_ring_still_old"] is True, "rings are still old at __enter__ (before the lock is acquired)"
    assert seen["gen_before_lock"] == 0, "generation is still old at __enter__ (before the lock is acquired)"
    assert seen["gen_at_exit"] == 1, "generation moved inside the lock"
    assert seen["pcm_ring_new_at_exit"] is True, "rings moved inside the lock too"
    # After start_session completes, the old loop sees its session as over.
    assert w._session_over() is True, "the old loop (loop_gen=0) sees itself as over (session_gen=1)"
    assert w._loop_q is old_q, "the running loop keeps its own session's queue until the next loop starts"


def test_an_error_writing_the_rings_settles_the_phrase_and_does_not_escape_the_handler():
    w = make_worker()

    class BrokenRing(Ring):
        def write(self, data, start_ts):
            raise RuntimeError("ring write failed")

    w.pcm_ring = BrokenRing()
    w.submit_tts("p", PCM)
    phrase, pcm, epoch, owner = w.tts_in_q.get_nowait()
    w._handle_tts_item(phrase, pcm, epoch, owner, lambda p_, n: FEATS, "t")      # must not raise: the wav2vec thread has to carry on
    assert w.tts_pending == 0
    # and a later phrase still goes through
    w.pcm_ring = Ring()
    w.submit_tts("q", PCM)
    phrase, pcm, epoch, owner = w.tts_in_q.get_nowait()
    w._handle_tts_item(phrase, pcm, epoch, owner, lambda p_, n: FEATS, "t")
    assert w.tts_pending == 0 and len(w.pcm_ring.writes) == 1


def test_schedule_phrase_itself_settles_when_the_write_raises():
    w = make_worker()
    w.af_ring.write = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
    w.submit_tts("p", PCM)
    with pytest.raises(RuntimeError):
        w._schedule_phrase(w._tts_epoch, "p", FEATS, PCM, 1.0, "t")
    assert w.tts_pending == 0


def test_failures_are_counted_apart_from_barge_in_drops():
    w = make_worker(maxsize=1)
    assert w.tts_failed == 0
    w.submit_tts("a", PCM)
    w.submit_tts("b", PCM)                                        # the queue is full: dropped, counted as a failure
    assert w.tts_failed == 1
    w.barge_in(0.0)                                               # a barge-in drops the queued one on purpose: not a failure
    assert w.tts_failed == 1 and w.tts_pending == 0
    w.submit_tts("c", PCM)
    phrase, pcm, epoch, owner = w.tts_in_q.get_nowait()
    w._handle_tts_item(phrase, pcm, epoch, owner, lambda p_, n: (_ for _ in ()).throw(RuntimeError("encoder")), "t")
    assert w.tts_failed == 2
    class BrokenRing(Ring):
        def write(self, data, start_ts):
            raise RuntimeError("ring")
    w.pcm_ring = BrokenRing()
    w.submit_tts("d", PCM)
    phrase, pcm, epoch, owner = w.tts_in_q.get_nowait()
    w._handle_tts_item(phrase, pcm, epoch, owner, lambda p_, n: FEATS, "t")
    assert w.tts_failed == 3
    w.pcm_ring = Ring()
    w.submit_tts("e", PCM)
    phrase, pcm, epoch, owner = w.tts_in_q.get_nowait()
    w._handle_tts_item(phrase, pcm, epoch, owner, lambda p_, n: FEATS, "t")
    assert w.tts_failed == 3 and w.tts_pending == 0               # a good phrase is not a failure


def test_a_requests_own_phrases_are_counted_apart_from_everyone_elses():
    from voicechat.phrase_tag import PhraseTag
    w = make_worker()
    mine, other = PhraseTag(), PhraseTag()
    w.submit_tts("a", PCM, mine)
    w.submit_tts("b", PCM, other)
    w.submit_tts("c", PCM, mine)
    assert (mine.submitted, mine.settled, mine.failed, mine.done) == (2, 0, 0, False)
    # a's phrase of the other request fails; mine are scheduled
    items = [w.tts_in_q.get_nowait() for _ in range(3)]
    for phrase, pcm, epoch, owner in items:
        if owner is other:
            w._handle_tts_item(phrase, pcm, epoch, owner, lambda p_, n: (_ for _ in ()).throw(RuntimeError("encoder")), "t")
        else:
            w._handle_tts_item(phrase, pcm, epoch, owner, lambda p_, n: FEATS, "t")
    assert (mine.submitted, mine.settled, mine.failed, mine.done) == (2, 2, 0, True), "the other request's failure is not mine"
    assert (other.submitted, other.settled, other.failed) == (1, 1, 1)


def test_a_barge_in_settles_a_requests_queued_phrases_without_counting_them_failed():
    from voicechat.phrase_tag import PhraseTag
    w = make_worker()
    tag = PhraseTag()
    w.submit_tts("a", PCM, tag)
    w.submit_tts("b", PCM, tag)
    w.barge_in(0.0)
    assert (tag.submitted, tag.settled, tag.failed, tag.done) == (2, 2, 0, True)


def test_a_full_queue_counts_against_the_request_that_was_dropped():
    from voicechat.phrase_tag import PhraseTag
    w = make_worker(maxsize=1)
    first, second = PhraseTag(), PhraseTag()
    w.submit_tts("a", PCM, first)
    w.submit_tts("b", PCM, second)                 # dropped
    assert (first.failed, second.failed, second.done) == (0, 1, True)


def test_ending_a_session_settles_what_was_still_queued_instead_of_leaving_it_pending():
    from voicechat.phrase_tag import PhraseTag
    w = make_worker()
    tag = PhraseTag()
    w.submit_tts("a", PCM, tag)
    w.submit_tts("b", PCM, tag)
    w.end_session()                                   # no session loop may ever run again to drain the queue (the MLX worker drains only at a loop's start)
    assert w.tts_in_q.empty() and w.tts_pending == 0
    assert (tag.submitted, tag.settled, tag.failed, tag.done) == (2, 2, 0, True)


def test_the_end_of_a_requests_speech_is_recorded_as_it_is_scheduled():
    from voicechat.phrase_tag import PhraseTag
    w = make_worker()
    tag = PhraseTag()
    w.submit_tts("a", np.zeros(16000, dtype=np.float32), tag)
    phrase, pcm, epoch, owner = w.tts_in_q.get_nowait()
    w._handle_tts_item(phrase, pcm, epoch, owner, lambda p_, n: FEATS, "t")
    assert tag.end_ts == pytest.approx(w.pcm_ring.write_ts) and tag.end_ts > 0


def test_the_epoch_moves_together_with_the_new_sessions_rings_not_before_them():
    w = make_worker()
    new_pcm = Ring()
    seen = {}
    real = w._drop_inflight_tts_locked

    def spy():
        seen["rings_replaced_first"] = w.pcm_ring is new_pcm
        seen["epoch_not_moved_yet"] = w._tts_epoch == 0
        real()
        seen["epoch_moved_in_the_same_step"] = w._tts_epoch == 1

    w._drop_inflight_tts_locked = spy
    w.start_session(uv_ring=None, af_ring=Ring(), pcm_ring=new_pcm, out_q=queue.Queue(), now_fn=lambda: 0.0)
    assert seen == {"rings_replaced_first": True, "epoch_not_moved_yet": True, "epoch_moved_in_the_same_step": True}


def test_a_phrase_that_fails_after_its_features_were_written_takes_them_back():
    w = make_worker()

    class BrokenPcm(Ring):
        def write(self, data, start_ts):
            raise RuntimeError("pcm write failed")

    w.pcm_ring = BrokenPcm()
    w.submit_tts("p", PCM)
    phrase, pcm, epoch, owner = w.tts_in_q.get_nowait()
    w._handle_tts_item(phrase, pcm, epoch, owner, lambda p_, n: FEATS, "t")
    assert len(w.af_ring.writes) == 1, "the features were written first"
    assert w.af_ring.cuts == [w.af_ring.writes[0][0]], "and taken back at the place they were written"
    assert w.tts_pending == 0 and w.tts_failed == 1


class _WatchedLock:
    """A lock that says when someone is trying to take it, so a test can wait for that (a positive event) instead of sleeping."""
    def __init__(self):
        self._real = threading.Lock()
        self.someone_is_waiting = threading.Event()

    def __enter__(self):
        if self._real.locked():
            self.someone_is_waiting.set()
        self._real.acquire()
        return self

    def __exit__(self, *a):
        self._real.release()


def test_a_phrase_being_scheduled_while_a_session_starts_is_written_to_the_old_rings_or_dropped_never_to_the_new_ones():
    w = make_worker()
    w._sched_lock = _WatchedLock()
    old_pcm = w.pcm_ring
    new_pcm = Ring()
    w.submit_tts("old", PCM)
    phrase, pcm, epoch, owner = w.tts_in_q.get_nowait()      # the old session's phrase is in wav2vec (stamped with the old epoch)
    done_schedule, done_start = threading.Event(), threading.Event()

    def schedule():
        w._schedule_phrase(epoch, phrase, FEATS, pcm, 1.0, "t", owner)
        done_schedule.set()

    def start():
        w.start_session(uv_ring=None, af_ring=Ring(), pcm_ring=new_pcm, out_q=queue.Queue(), now_fn=lambda: 0.0)
        done_start.set()

    with w._sched_lock:                                       # held, as a phrase being checked and written would hold it
        scheduler = threading.Thread(target=schedule)
        starter = threading.Thread(target=start)
        scheduler.start()
        assert w._sched_lock.someone_is_waiting.wait(5), "the scheduler is waiting for the lock"
        w._sched_lock.someone_is_waiting.clear()
        starter.start()
        assert w._sched_lock.someone_is_waiting.wait(5), "start_session is waiting for the lock too"
        assert w.pcm_ring is old_pcm and not done_start.is_set(), "the new session's rings do not arrive while the lock is held"
    scheduler.join(5)
    starter.join(5)
    assert done_schedule.is_set() and done_start.is_set(), "both finished"
    assert new_pcm.writes == [], "nothing was written onto the new session's rings"
    assert w.tts_pending == 0, "the phrase was settled, written to the old rings or dropped"


def test_the_cuda_wav2vec_loop_schedules_a_phrase_and_survives_a_failing_one():
    w = make_worker()
    w.device = "cuda:0"
    w.af = MagicMock()
    w.start_session(uv_ring=None, af_ring=Ring(), pcm_ring=Ring(), out_q=queue.Queue(), now_fn=lambda: 0.0)
    encoded = MagicMock()
    encoded.__getitem__.return_value.float.return_value.cpu.return_value.numpy.return_value = FEATS
    calls = {"n": 0}

    def inference(audio, seq_len):
        calls["n"] += 1
        if calls["n"] == 2:                       # call 1 is the thread's own warm-up; call 2 is the first phrase: it fails
            raise RuntimeError("encoder failed")
        return encoded

    w.af.audio_encoder.inference.side_effect = inference
    t = threading.Thread(target=w._wav2vec_loop, daemon=True)
    t.start()
    try:
        w.submit_tts("bad", PCM)
        deadline = threading.Event()
        for _ in range(500):
            if w.tts_pending == 0:
                break
            deadline.wait(0.01)
        assert w.tts_pending == 0 and w.tts_failed == 1, "the failing phrase is settled as failed"
        assert t.is_alive(), "and the loop carries on"
        w.submit_tts("good", PCM)
        for _ in range(500):
            if w.tts_pending == 0 and w.pcm_ring.writes:
                break
            deadline.wait(0.01)
        assert w.tts_pending == 0 and len(w.pcm_ring.writes) == 1, "the next phrase reaches the rings"
    finally:
        w._shutdown.set()
        t.join(5)
    assert not t.is_alive()


def test_a_replaced_loop_does_not_fold_its_last_block_into_the_new_sessions_timing():
    for cls in (None, _MLX):
        w = make_worker(cls=cls)
        w.start_session(uv_ring=None, af_ring=Ring(), pcm_ring=Ring(), out_q=queue.Queue(), now_fn=lambda: 0.0)
        w._loop_gen = w._session_gen
        w._note_compute_time(1.0)
        assert w.block_time_ewma > 0.3, "the current session's blocks count"
        w.start_session(uv_ring=None, af_ring=Ring(), pcm_ring=Ring(), out_q=queue.Queue(), now_fn=lambda: 0.0)
        assert w.block_time_ewma == 0.3
        w._note_compute_time(5.0)                   # the old loop's last iteration
        assert w.block_time_ewma == 0.3, "the new session keeps its own starting average"
