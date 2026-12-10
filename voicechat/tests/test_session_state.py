from unittest.mock import MagicMock

import asyncio

from voicechat.session_state import ActiveSession, barge_in_worker, release_session, retire_previous_session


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


def test_offer_retires_the_previous_session_only_after_its_request_is_read_and_with_nothing_awaited_before_the_attach():
    """The order inside `/offer`, pinned in its source (the handler needs the models to run): a failed request must leave the live visitor
    attached, so the retire comes after the body is read, and straight into the worker's `start_session` and the attach."""
    from pathlib import Path
    src = (Path(__file__).resolve().parent.parent / "server.py").read_text()
    body = src[src.index("async def offer(request):"):src.index("def _trim_ice_candidates")]
    read = body.index("await request.json()")
    retire = body.index("await retire_previous_session(")
    start = body.index("AVATAR_WORKER.start_session(")
    attach = body.index("ACTIVE.attach(sess)")
    assert read < retire < start < attach
    assert body.count("retire_previous_session(") == 1
    assert "await " not in body[retire + len("await retire_previous_session(ACTIVE, LLM)"):attach], "nothing is awaited between the retire and the attach"
