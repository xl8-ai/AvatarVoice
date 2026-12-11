"""HTTP endpoints that let an outside program (a demo agent) make the avatar talk: /speak, /stop and /sessions.

All three need AF_SPEAK_TOKEN, sent as `Authorization: Bearer <token>`. Without the variable the endpoints are off.

The avatar worker is one process-wide object that writes the rings of the session it is attached to, so only that session
(`get_active`, which server.py sets when /offer attaches the worker) can really speak. A `session_id` that names any other
session is refused, not played on the wrong one.

The module has no heavy imports, so it can be tested with fakes: server.py hands it the live sessions, the worker, and the
function that starts a reply.
"""
from __future__ import annotations

import asyncio
import hmac
import logging
import os
import time
import weakref
from typing import Any, Callable, Optional, Protocol

from aiohttp import web

from voicechat.phrase_tag import PhraseTag

class SpeakSession(Protocol):
    """What the API needs of a session (server.py's Session has all of it)."""
    id: str
    reply_task: Optional["asyncio.Task"]
    lipsync_offset_s: float
    avatar_audio_pcm_ring: Any   # .write_ts

    def now(self) -> float: ...


log = logging.getLogger("speak-api")

# How long /speak with "wait" gives the worker to put the new speech into the rings before it reports a duration.
SETTLE_TIMEOUT_S = 5.0


class SpeakApi:
    def __init__(
        self,
        sessions: dict,
        get_active: Callable[[], Optional[SpeakSession]],
        get_worker: Callable[[], Any],
        playback_delay: Callable[[Any], float],
        start_reply: Callable[[Any, str, Any], "asyncio.Task"],
        on_spoken: Optional[Callable[[str, Any], None]] = None,
        spoken_mark: Optional[Callable[[], Any]] = None,
        environ: Any = os.environ,
        settle_timeout_s: float = SETTLE_TIMEOUT_S,
    ):
        self._sessions = sessions
        self._get_active = get_active
        self._worker = get_worker
        self._delay = playback_delay
        self._start_reply = start_reply
        # Called with a line once it has finished playing, uncut (the model's history learns what the avatar really said).
        self._on_spoken = on_spoken
        # Taken when a line is asked for and handed back with it (where in the model's history the line belongs).
        self._spoken_mark = spoken_mark
        self._background: set = set()
        self._environ = environ
        self._settle_timeout_s = settle_timeout_s
        # Per-session state is kept here, not written onto the sessions: one lock (one pipeline at a time) and a count of /stop calls.
        self._locks: "weakref.WeakKeyDictionary[Any, asyncio.Lock]" = weakref.WeakKeyDictionary()
        self._stops: "weakref.WeakKeyDictionary[Any, int]" = weakref.WeakKeyDictionary()

    def add_routes(self, app: web.Application) -> None:
        app.router.add_post("/speak", self.speak)
        app.router.add_post("/stop", self.stop)
        app.router.add_get("/sessions", self.sessions)

    # ----- helpers -----

    def _token(self) -> str:
        return self._environ.get("AF_SPEAK_TOKEN", "")

    def _authorised(self, request: web.Request) -> bool:
        token = self._token()
        given = request.headers.get("Authorization", "")
        # aiohttp decodes header bytes with surrogateescape: encode the same way, so a header that is not valid UTF-8 is a 401, not an error.
        return bool(token) and hmac.compare_digest(given.encode("utf-8", "surrogateescape"), f"Bearer {token}".encode("utf-8", "surrogateescape"))

    def _active(self):
        """The session the avatar worker is attached to, if it is still connected."""
        sess = self._get_active()
        return sess if sess is not None and self._sessions.get(sess.id) is sess else None

    def _pick(self, sid: Any):
        """(session, error response). A given id must be the active session."""
        active = self._active()
        if active is None:
            return None, web.json_response({"error": "no active session"}, status=409)
        if sid is not None and sid != active.id:
            why = "no such session" if sid not in self._sessions else "not the session the avatar is showing"
            return None, web.json_response({"error": why, "active_session": active.id}, status=409)
        return active, None

    def note_stop(self, sess) -> None:
        """Record that the session's speech was cut (a /stop, or the visitor speaking over the avatar): a /speak already under way
        sees it and neither starts nor reports its speech as scheduled."""
        self._stops[sess] = self._stops.get(sess, 0) + 1

    async def run_reply(self, sess, start: Callable[[], "asyncio.Task"]) -> bool:
        """Start a reply that is not a /speak (the visitor's turn) under the same session lock, so the two never run pipelines at once:
        it waits for the reply in progress to finish, then starts and records its own. Returns False, starting nothing, when the session
        is no longer the one the avatar is showing by then (it closed while this waited, and a newer one may have the worker), or when a stop or
        the visitor speaking again came in while it waited (this turn's task does not exist yet, so that cut could not cancel it: it is not
        started late, over the speech that cut it)."""
        stops_when_asked = self._stops.get(sess, 0)
        async with self._lock(sess):
            prev = sess.reply_task
            if prev and not prev.done():
                await asyncio.wait({prev})
            if self._active() is not sess or self._stops.get(sess, 0) != stops_when_asked:
                return False
            sess.reply_task = start()
            return True

    def _playing_for(self, sess, worker, tag=None) -> float:
        """How long until this request's speech has played: to where ITS audio ends (`tag.end_ts`), not to the end of the ring, which a later
        /speak extends. Without a scheduled phrase (or a tag), the end of the ring."""
        delay = (self._delay(worker) if worker is not None else 0.0) + sess.lipsync_offset_s
        end = (tag.end_ts if tag is not None and tag.end_ts else None) or sess.avatar_audio_pcm_ring.write_ts
        return max(0.0, end - (sess.now() - delay))

    def _watch_until_played(self, sess, task, text: str, stops_at_start: int, tag, mark: Any = None) -> None:
        """Tell `on_spoken` about `text` once it has played to the end: after the reply task finished, something was submitted and all of it
        reached the rings without a failure, and then for as long as it plays, with no stop, barge-in or change of session in between. A line
        that was cut, or produced no speech, is not recorded (nothing, rather than a claim that it was said)."""
        if self._on_spoken is None:
            return

        async def watch():
            def intact():
                # A line whose request was retracted ('not scheduled') was never said, even if part of it had reached the rings.
                return self._stops.get(sess, 0) == stops_at_start and self._active() is sess and not tag.cancelled
            try:
                # `wait`, not `await task`: awaiting a task directly would cancel it along with this watcher, and could not tell
                # the reply being cut (nothing to record) from the watcher itself being cancelled (which must propagate).
                await asyncio.wait({task})
                if task.cancelled() or task.exception() is not None:
                    return                      # the reply was cut or failed: nothing to record
                if tag.submitted == 0:
                    return                      # the text produced no speech
                if not await self._wait_settled(tag):
                    return
                if tag.failed or not intact():
                    return
                await asyncio.sleep(self._playing_for(sess, self._worker(), tag))
                if intact():
                    self._on_spoken(text, mark)
            except Exception:
                # Recording what was said is best effort: a failure here must not reach the request, but it is not hidden either.
                log.debug("recording a spoken line failed", exc_info=True)

        t = asyncio.ensure_future(watch())
        self._background.add(t)
        t.add_done_callback(self._background.discard)

    def _retract(self, tag) -> None:
        """Take back a request that is being answered 'not scheduled': its phrases still queued are dropped, and what it already wrote into the
        rings is cut, so the client is not told the line was not scheduled while part of it is heard (and a retry says it twice). Done by the
        worker in one step under its scheduling lock, so a phrase being scheduled at this very moment cannot slip past."""
        worker = self._worker()
        if worker is not None:
            worker.retract(tag)
        else:
            tag.cancelled = True

    def _cut_playback(self, sess) -> None:
        worker = self._worker()
        if worker is not None:
            worker.barge_in(max(0.0, sess.now() - (self._delay(worker) + sess.lipsync_offset_s)))

    def _lock(self, sess) -> asyncio.Lock:
        """One lock per session, so two /speak requests cannot both see an idle reply and start overlapping pipelines."""
        lock = self._locks.get(sess)
        if lock is None:
            lock = self._locks[sess] = asyncio.Lock()
        return lock

    async def _wait_settled(self, tag) -> bool:
        """Wait until the worker has dealt with everything this request submitted (it does so after the reply task returns): scheduled into the
        rings, dropped by a barge-in, or failed. Counted per request, so another request's phrase still in wav2vec does not matter."""
        deadline = time.monotonic() + self._settle_timeout_s
        while not tag.done:
            if time.monotonic() >= deadline:
                return False
            await asyncio.sleep(0.02)
        return True

    # ----- endpoints -----

    async def speak(self, request: web.Request) -> web.Response:
        """POST /speak {"text": "...", "session_id": optional, "interrupt": optional bool, "wait": optional bool}

        Makes the avatar say `text` (an outside program writes the words; the avatar only voices them). Without `interrupt`,
        speech that is still playing finishes first. With `interrupt`, what is playing or queued is cut first.
        With "wait": true the reply comes once the speech is in the rings, with `playing_for_s` (how long the avatar still
        talks) and `interrupted` (a visitor or a later request cut it first).
        """
        if not self._token():
            return web.json_response({"error": "speak endpoint disabled (set AF_SPEAK_TOKEN)"}, status=404)
        if not self._authorised(request):
            return web.json_response({"error": "unauthorized"}, status=401)
        try:
            data = await request.json()
        except Exception:
            return web.json_response({"error": 'expected JSON {"text": ...}'}, status=400)
        if not isinstance(data, dict):
            return web.json_response({"error": 'expected a JSON object {"text": ...}'}, status=400)
        text = data.get("text")
        if not isinstance(text, str):
            return web.json_response({"error": "text must be a string"}, status=400)
        text = text.strip()
        if not text:
            return web.json_response({"error": "empty text"}, status=400)
        sid = data.get("session_id")
        if sid is not None and not isinstance(sid, str):
            return web.json_response({"error": "session_id must be a string"}, status=400)
        sess, err = self._pick(sid)
        if err is not None:
            return err
        interrupt, wait = bool(data.get("interrupt")), bool(data.get("wait"))
        base = [self._stops.get(sess, 0)]
        stopped = lambda: self._stops.get(sess, 0) != base[0]   # a /stop came in after this request did: it cuts this one too

        # The whole request, including the wait for the speech to be scheduled, is under the session's lock: a later /speak
        # cannot submit or cut audio while this one is still measuring, so its numbers describe its own speech.
        async with self._lock(sess):
            # The lock may have been held by an in-flight reply while a new session attached: cutting now would cut the new session's audio.
            if self._active() is not sess:
                return web.json_response({"error": "the session closed or is no longer the one the avatar is showing"}, status=409)
            prev = sess.reply_task
            if interrupt:
                # This cuts what is playing: an earlier line's watcher must see it (it would otherwise record a truncated line as said).
                # Not counted against this request itself, which starts after the cut.
                self.note_stop(sess)
                # Only this request's own stop is forgiven: a /stop or barge-in that landed while it waited for the lock still cuts it.
                base[0] += 1
                if prev and not prev.done():
                    prev.cancel()
                # Cut what is playing and queued too: the reply task ends once the speech is handed over, long before it has played.
                self._cut_playback(sess)
            if prev and not prev.done():
                # Wait for it to finish (or its cancellation to land). A cancel of this request propagates from here.
                await asyncio.wait({prev})
            if stopped():
                return web.json_response({"ok": True, "session_id": sess.id, "interrupted": True, "playing_for_s": 0.0})
            if self._active() is not sess:
                return web.json_response({"error": "the session closed or is no longer the one the avatar is showing"}, status=409)
            tag = PhraseTag()
            task = self._start_reply(sess, text, tag)
            sess.reply_task = task
            self._watch_until_played(sess, task, text, base[0], tag, self._spoken_mark() if self._spoken_mark else None)
            if not wait:
                return web.json_response({"ok": True, "session_id": sess.id})
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                if task.cancelled():
                    return web.json_response({"ok": True, "session_id": sess.id, "interrupted": True, "playing_for_s": 0.0})
                # HTTP handler cancelled (client disconnect) but task is still running: retract so a retry doesn't speak the line twice.
                self._retract(tag)
                if not task.done():
                    task.cancel()
                raise
            except Exception:
                # The reply pipeline itself failed (TTS or the like): whatever it had already queued or written must not play after the error
                # answer, or a retry would say it twice.
                self._retract(tag)
                raise
            try:
                worker = self._worker()
                settled = await self._wait_settled(tag)
            except asyncio.CancelledError:
                self._retract(tag)
                raise
            # Cut by a stop or a barge-in, or the worker moved to a newer session meanwhile (its queued phrases were dropped, which
            # also settles them): in both cases the speech did not play.
            if stopped() or self._active() is not sess:
                return web.json_response({"ok": True, "session_id": sess.id, "interrupted": True, "playing_for_s": 0.0})
            if not settled:
                self._retract(tag)   # nothing of it is spoken after "not scheduled" was answered
                # The worker did not deal with this request's phrases in time: it is not "queued", whatever the caller reads from `ok`.
                return web.json_response({"ok": False, "session_id": sess.id, "interrupted": False, "playing_for_s": 0.0, "scheduled": False, "error": "timed out waiting for the speech to be scheduled"}, status=504)
            if tag.submitted == 0:
                # Nothing was handed to the worker (the text has nothing to say, or the voice returned no audio): "nothing pending" is not "scheduled".
                return web.json_response({"ok": False, "session_id": sess.id, "interrupted": False, "playing_for_s": 0.0, "scheduled": False, "error": "the text produced no speech"}, status=422)
            # A phrase of this request that failed (a ring write error, a full queue) is settled too, so "nothing pending" is not "it reached the rings".
            if tag.failed:
                self._retract(tag)   # a part that did reach the rings is taken back too
                return web.json_response({"ok": False, "session_id": sess.id, "interrupted": False, "playing_for_s": 0.0, "scheduled": False, "error": "the speech could not be scheduled"}, status=500)
            return web.json_response({"ok": True, "session_id": sess.id, "interrupted": False, "playing_for_s": round(self._playing_for(sess, worker, tag), 2), "scheduled": settled})

    async def stop(self, request: web.Request) -> web.Response:
        """POST /stop {"session_id": optional}: cut what the avatar is saying and drop what is queued."""
        if not self._authorised(request):
            return web.json_response({"error": "unauthorized"}, status=401)
        try:
            data = await request.json()
        except Exception:
            data = {}
        sid = data.get("session_id") if isinstance(data, dict) else None
        if self._active() is None:
            return web.json_response({"ok": True, "session_id": None})
        sess, err = self._pick(sid if isinstance(sid, str) else None)
        if err is not None:
            return err
        # Noted first: a /speak already waiting for the previous reply (inside the lock) sees it and starts nothing.
        self.note_stop(sess)
        task = sess.reply_task
        if task and not task.done():
            task.cancel()
        self._cut_playback(sess)
        return web.json_response({"ok": True, "session_id": sess.id})

    async def sessions(self, request: web.Request) -> web.Response:
        """GET /sessions: how many browser sessions are connected, and which one the avatar is showing."""
        if not self._authorised(request):
            return web.json_response({"error": "unauthorized"}, status=401)
        active = self._active()
        return web.json_response({"sessions": len(self._sessions), "active_session": active.id if active else None})
