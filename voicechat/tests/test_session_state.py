from unittest.mock import MagicMock

import asyncio

import pytest

from voicechat.session_state import ActiveSession, SessionBoundWorker, barge_in_worker, hand_over, release_session, retire_previous_session


def test_only_the_active_session_ends_the_worker_and_resets_the_history():
    active, worker, llm = ActiveSession(), MagicMock(), MagicMock()
    old, new = object(), object()
    active.attach(old)
    active.attach(new)                              # a newer /offer took the worker
    assert release_session(active, old, worker, llm) is False     # the older peer disconnecting late
    worker.end_session.assert_not_called()
    llm.reset.assert_not_called()                   # the live conversation is not wiped
    assert active.get() is new
    assert release_session(active, new, worker, llm) is True
    worker.end_session.assert_called_once()
    llm.reset.assert_called_once()
    assert active.get() is None
    assert release_session(active, new, worker, llm) is False     # closing twice does nothing more
    worker.end_session.assert_called_once()


def test_a_session_without_a_worker_or_model_still_releases():
    active, sess = ActiveSession(), object()
    active.attach(sess)
    assert release_session(active, sess, None, None) is True
    assert active.get() is None


def test_only_the_session_the_worker_is_attached_to_may_cut_it():
    active, worker = ActiveSession(), MagicMock()
    old, new = object(), object()
    active.attach(old)
    active.attach(new)                                # a newer /offer took the worker; the old peer is still listening
    assert barge_in_worker(active, old, worker) is None, "the old session's visitor must not drop the new session's queued speech"
    assert barge_in_worker(active, new, worker) is worker
    assert barge_in_worker(active, new, None) is None


def test_a_new_offer_detaches_the_previous_session_before_cancelling_and_resets_the_model_only_after_its_reply_is_over():
    async def go():
        active = ActiveSession()
        events = []
        loop = asyncio.get_running_loop()

        class Sess:
            reply_task = None

        old = Sess()
        started = asyncio.Event()

        async def reply():
            started.set()
            try:
                await asyncio.sleep(10)
            finally:
                events.append(f"reply over (still attached: {active.get() is old})")

        old.reply_task = loop.create_task(reply())
        await started.wait()
        active.attach(old)

        class Llm:
            def reset(self):
                events.append(f"reset (reply done: {old.reply_task.done()}, attached: {active.get() is not None})")

        await retire_previous_session(active, Llm())
        assert events == ["reply over (still attached: False)", "reset (reply done: True, attached: False)"], events
        assert active.get() is None, "nothing can start speech for the old session while the new offer is being set up"
    asyncio.run(go())


def test_retiring_with_nothing_attached_or_no_model_is_fine_and_a_finished_reply_is_not_waited_for():
    async def go():
        llm = MagicMock()
        await retire_previous_session(ActiveSession(), llm)
        llm.reset.assert_called_once()                       # a fresh conversation per offer even with no previous session
        active = ActiveSession()
        sess = MagicMock()
        sess.reply_task = None
        active.attach(sess)
        await retire_previous_session(active, None)
        assert active.get() is None
    asyncio.run(go())


def _old_session_with_a_reply(loop_events=None):
    class Sess:
        reply_task = None
    return Sess()


def test_a_request_or_a_session_that_cannot_be_built_leaves_the_live_visitor_attached_and_untouched():
    for failing in ("read", "build"):
        async def go():
            active, worker, llm = ActiveSession(), MagicMock(), MagicMock()
            live = _old_session_with_a_reply()
            active.attach(live)

            async def read_request():
                if failing == "read":
                    raise ValueError("bad body")
                return {"sdp": "x"}

            def build_session(request):
                if failing == "build":
                    raise RuntimeError("peer setup failed")
                return object(), {}

            with pytest.raises((ValueError, RuntimeError)):
                await hand_over(active, llm, worker, read_request, build_session)
            assert active.get() is live, "the visitor who is live is still the active session"
            llm.reset.assert_not_called()
            worker.start_session.assert_not_called()
        asyncio.run(go())


def test_a_successful_hand_over_retires_then_starts_the_worker_then_attaches_in_that_order():
    async def go():
        active, events = ActiveSession(), []
        old, new = _old_session_with_a_reply(), object()
        active.attach(old)

        class Llm:
            def reset(self):
                events.append(f"reset (old still attached: {active.get() is old})")

        class Worker:
            def start_session(self, **kw):
                events.append(f"start_session {kw} (attached: {active.get()})")

        async def read_request():
            events.append("read")
            return "req"

        async def build_session(request):               # a coroutine is fine too
            events.append(f"build {request}")
            return new, {"now_fn": 1}

        got = await hand_over(active, Llm(), Worker(), read_request, build_session)
        assert got is new and active.get() is new
        assert events == ["read", "build req", "reset (old still attached: False)", "start_session {'now_fn': 1} (attached: None)"], events
    asyncio.run(go())


def test_a_reply_that_will_not_stop_does_not_hang_the_offer_and_one_that_is_already_over_is_not_waited_for():
    async def go():
        active, llm = ActiveSession(), MagicMock()
        old = _old_session_with_a_reply()
        started, release = asyncio.Event(), asyncio.Event()

        async def stubborn():
            started.set()
            while not release.is_set():
                try:
                    await asyncio.sleep(10)
                except asyncio.CancelledError:
                    pass                                    # swallows the cancel and carries on, until the test lets it go

        old.reply_task = asyncio.get_running_loop().create_task(stubborn())
        await started.wait()
        active.attach(old)
        await retire_previous_session(active, llm, wait_s=0.05)
        assert active.get() is None
        llm.reset.assert_called_once()
        assert not old.reply_task.done(), "it is still running; the offer went on regardless"
        release.set()                                           # let it finish so the loop can close
        old.reply_task.cancel()
        await asyncio.wait({old.reply_task}, timeout=2)

        done = _old_session_with_a_reply()
        done.reply_task = asyncio.get_running_loop().create_task(asyncio.sleep(0))
        await done.reply_task
        active.attach(done)
        llm2 = MagicMock()
        await retire_previous_session(active, llm2, wait_s=0.05)
        llm2.reset.assert_called_once()
    asyncio.run(go())


def test_two_offers_at_once_take_the_worker_one_at_a_time_and_the_second_retires_the_first():
    async def go():
        active, events = ActiveSession(), []
        old = _old_session_with_a_reply()
        running, unwinding, let_go = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def reply():
            running.set()
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                unwinding.set()                             # the old reply has been told to stop and is taking its time
                await let_go.wait()
                raise

        old.reply_task = asyncio.get_running_loop().create_task(reply())
        await running.wait()
        active.attach(old)

        class Llm:
            def reset(self):
                events.append("reset")

        class Worker:
            def start_session(self, **kw):
                events.append(f"start {kw['name']}")

        class Named:
            reply_task = None

            def __init__(self, name):
                self.name = name

        def build(name):
            async def build_session(request):
                return Named(name), {"name": name}
            return build_session

        async def read_request():
            return None

        a = asyncio.ensure_future(hand_over(active, Llm(), Worker(), read_request, build("A")))
        await unwinding.wait()                              # A has detached the old session and is waiting for its reply to unwind
        b = asyncio.ensure_future(hand_over(active, Llm(), Worker(), read_request, build("B")))
        await asyncio.sleep(0)
        await asyncio.sleep(0)                              # B has had every chance to run: it can only be waiting for A's lock
        assert events == [], "neither has touched the worker yet"
        let_go.set()
        await asyncio.gather(a, b)
        assert active.get().name == "B", "the later offer holds the worker in the end"
        assert events == ["reset", "start A", "reset", "start B"], events      # A completed (reset, start, attach) before B began to retire A
    asyncio.run(go())


def test_an_offer_cancelled_while_it_waits_for_another_still_discards_the_session_it_built():
    async def go():
        active, discarded = ActiveSession(), []
        worker, llm = MagicMock(), MagicMock()

        async def read_request():
            return None

        def build_session(request):
            return "new", {}

        async def discard(sess):
            discarded.append(sess)

        async with active.hand_over_lock():                 # another offer holds the worker
            offer = asyncio.ensure_future(hand_over(active, llm, worker, read_request, build_session, discard))
            for _ in range(5):
                await asyncio.sleep(0)                      # it is now waiting for the lock
            offer.cancel()
            with pytest.raises(asyncio.CancelledError):
                await offer
        assert discarded == ["new"], "built, never attached: not left registered"
        worker.start_session.assert_not_called()
        llm.reset.assert_not_called()
    asyncio.run(go())


def test_a_session_that_was_built_but_could_not_be_attached_is_discarded():
    async def go():
        active, discarded = ActiveSession(), []
        live = _old_session_with_a_reply()
        active.attach(live)

        class Worker:
            def start_session(self, **kw):
                raise RuntimeError("worker refused")

        async def read_request():
            return None

        def build_session(request):
            return "new", {}

        async def discard(sess):
            discarded.append(sess)

        with pytest.raises(RuntimeError):
            await hand_over(active, MagicMock(), Worker(), read_request, build_session, discard)
        assert discarded == ["new"]
    asyncio.run(go())


def test_a_failed_or_cancelled_offer_gives_the_live_visitor_back_the_worker():
    for how in ("start fails", "cancelled"):
        async def go():
            active, llm = ActiveSession(), MagicMock()
            live = _old_session_with_a_reply()
            active.attach(live)
            discarded = []

            class Worker:
                def start_session(self, **kw):
                    if how == "start fails":
                        raise RuntimeError("worker refused")

            async def read_request():
                return None

            async def build_session(request):
                return "new", {}

            async def discard(sess):
                discarded.append(sess)

            if how == "cancelled":
                # the offer is cancelled while it waits for the old reply to unwind
                async def runner():
                    try:
                        await asyncio.sleep(10)
                    except asyncio.CancelledError:
                        await asyncio.sleep(0.2)
                        raise
                live.reply_task = asyncio.get_running_loop().create_task(runner())
                await asyncio.sleep(0)
                offer = asyncio.ensure_future(hand_over(active, llm, Worker(), read_request, build_session, discard))
                await asyncio.sleep(0.05)
                offer.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await offer
            else:
                with pytest.raises(RuntimeError):
                    await hand_over(active, llm, Worker(), read_request, build_session, discard)
            assert active.get() is live, "the visitor who was live is attached again"
            assert discarded == ["new"]
        asyncio.run(go())


def test_a_reply_of_a_replaced_session_cannot_hand_speech_to_the_worker():
    worker, active = MagicMock(), ActiveSession()
    old, new = object(), object()
    active.attach(old)
    bound = SessionBoundWorker(worker, active, old)
    bound.submit_tts("hello", "pcm", "tag")
    worker.submit_tts.assert_called_once_with("hello", "pcm", "tag")
    active.attach(new)                                  # a new /offer took the worker; the old reply is still running
    bound.submit_tts("late line", "pcm", "tag")
    assert worker.submit_tts.call_count == 1, "the late line was dropped, not written onto the new session's rings"
    assert bound.something_else is worker.something_else, "everything else passes through"
