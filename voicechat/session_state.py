"""Which browser session the avatar worker belongs to, and what closing a session may touch. No heavy imports (testable without the models)."""
from __future__ import annotations

from typing import Any, Optional


class ActiveSession:
    """The one session the avatar worker is attached to (set when /offer hands it the worker's rings)."""

    def __init__(self) -> None:
        self.current: Optional[Any] = None

    def attach(self, sess) -> None:
        self.current = sess

    def get(self):
        return self.current

    def release(self, sess) -> bool:
        """`sess` is closing. True, and nothing is attached any more, if it was the active session; False for any other."""
        if self.current is sess:
            self.current = None
            return True
        return False


def release_session(active: ActiveSession, sess, worker, llm) -> bool:
    """What closing a session does to what is shared. Only the session the worker is attached to may end it and reset the model's
    conversation: an older session closing late (after a newer /offer took over) must not end the newer one's worker or wipe its history.
    Returns whether `sess` was the active one."""
    owns = active.release(sess)
    if owns:
        if worker is not None:
            worker.end_session()
        if llm is not None:
            llm.reset()
    return owns


def barge_in_worker(active: ActiveSession, sess, worker):
    """The worker to cut when `sess`'s visitor starts speaking, or None. Only the session the worker is attached to may cut it: an older
    session still listening (its peer connection not yet closed) would otherwise drop the new session's queued speech."""
    return worker if worker is not None and active.get() is sess else None
