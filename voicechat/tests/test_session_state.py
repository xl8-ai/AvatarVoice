from unittest.mock import MagicMock

from voicechat.session_state import ActiveSession, barge_in_worker, release_session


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
