"""Which browser session the avatar worker belongs to, and what closing a session may touch. No heavy imports (testable without the models)."""
from __future__ import annotations

import asyncio
from typing import Any, Optional


class ActiveSession:
    """The one session the avatar worker is attached to (set when /offer hands it the worker's rings)."""

    def __init__(self) -> None:
        self.current: Optional[Any] = None
        self._lock: Optional[asyncio.Lock] = None
        self._lock_loop = None

    def hand_over_lock(self) -> asyncio.Lock:
        """The lock that lets one /offer at a time take over the worker (made when first needed, in the running event loop)."""
        loop = asyncio.get_running_loop()
        if self._lock is None or self._lock_loop is not loop:
            self._lock, self._lock_loop = asyncio.Lock(), loop
        return self._lock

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


async def retire_previous_session(active: ActiveSession, llm, wait_s: float = 2.0) -> None:
    """What a new /offer does about the session the worker is attached to, in the one order that is safe:

    1. Detach it first. From here nothing may start speech for it: `/speak`, its visitor's turn (`run_reply`) and its barge-in all check that
       the session is the active one, and during the awaits a new /offer still has ahead of it (reading the request, the peer setup) it would
       otherwise still be.
    2. Cancel its reply and wait for the task to be over (bounded), so no reply of the old session is still running.
    3. Only then reset the model's conversation: a reply that started after the reset would take the new generation and write into the new
       session's history.
    Everything here happens before the caller's first await of its own."""
    previous = active.get()
    task = None
    if previous is not None:
        active.attach(None)
        task = previous.reply_task
        if task is not None and not task.done():
            task.cancel()
    if task is not None and not task.done():
        await asyncio.wait({task}, timeout=wait_s)
    if llm is not None:
        llm.reset()


async def hand_over(active: ActiveSession, llm, worker, read_request, build_session, discard=None):
    """The order of a new /offer, in one place: read the request, build the new session (both can fail: then nothing has been touched and the
    visitor who is live stays attached), and only then retire the previous session, give the worker the new one's rings and attach it.
    `build_session(request)` returns the session and the keyword arguments for `worker.start_session`. The retire, the worker's start and the
    attach happen one /offer at a time (`active.hand_over_lock()`): a second /offer arriving while the first waits for the old reply would
    otherwise find nothing attached, take the worker, and be overwritten by the first when it resumed, leaving a connected session that is
    never retired. If the retire or the worker's start fails, `discard(sess)` (awaited if it returns an awaitable) is called for the session
    that was built and never attached, so it does not linger. Returns the new session."""
    request = await read_request()
    built = build_session(request)
    if asyncio.iscoroutine(built):
        built = await built
    sess, start_kwargs = built
    previous = None
    try:
        # Everything from waiting for the lock on is inside the try: an offer cancelled while it waits (the client went away) must still
        # discard the session it built, or that session would stay registered.
        async with active.hand_over_lock():
            previous = active.get()
            try:
                await retire_previous_session(active, llm)
                worker.start_session(**start_kwargs)
                active.attach(sess)
            except BaseException:
                # The visitor who was live was detached by the retire: if this offer fails or is cancelled before the new session is
                # attached, they get the worker back (it never left their rings), so they can still be heard, interrupted and shut down.
                if previous is not None and active.get() is None:
                    active.attach(previous)
                raise
    except BaseException:
        if discard is not None:
            gone = discard(sess)
            if asyncio.iscoroutine(gone):
                await gone
        raise
    return sess


class SessionBoundWorker:
    """The avatar worker as one session's reply sees it: speech is handed over only while that session is the one the worker is attached to.
    A reply of a session that has been replaced (it ignored its cancel, or the offer stopped waiting for it) would otherwise submit its lines
    through the process-wide worker onto the new session's rings. Everything else of the worker is passed through."""

    def __init__(self, worker, active: ActiveSession, sess) -> None:
        self._worker, self._active, self._sess = worker, active, sess

    def submit_tts(self, phrase, pcm_16k, owner=None):
        if self._active.get() is not self._sess:
            return          # not this session's worker any more: the line is dropped, and counted as submitted by no one
        return self._worker.submit_tts(phrase, pcm_16k, owner)

    def __getattr__(self, name):
        return getattr(self._worker, name)
