"""The /speak, /stop and /sessions endpoints, with fakes for the sessions and the avatar worker (no models, no GPU)."""
import asyncio

import pytest

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from voicechat.speak_api import SpeakApi

TOKEN = "t0ken"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


class Ring:
    write_ts = 0.0


class FakeSession:
    def __init__(self, sid):
        self.id = sid
        self.reply_task = None
        self.lipsync_offset_s = 0.0
        self.avatar_audio_pcm_ring = Ring()
        self.clock = 100.0

    def now(self):
        return self.clock


class FakeWorker:
    def __init__(self):
        self.cuts = []
        self.tts_pending = 0
        self.tts_failed = 0

    def barge_in(self, cut_ts):
        self.cuts.append(cut_ts)

    def retract(self, tag):
        tag.cancelled = True
        if tag.start_ts is not None:
            self.cuts.append(tag.start_ts)


class Rig:
    """An SpeakApi over fake sessions; `spoken` records every text a reply was started for, in order."""

    def __init__(self, sessions=("s1",), env=None, reply_s=0.0, settle_timeout_s=1.0, active=None, record=True):
        self.sessions = {sid: FakeSession(sid) for sid in sessions}
        # The worker's attached session: by default the newest, as /offer leaves it; a test can say otherwise.
        self.active = active
        self.worker = FakeWorker()
        self.spoken = []
        self.running = 0
        self.max_running = 0
        self.reply_s = reply_s
        self.env = {"AF_SPEAK_TOKEN": TOKEN} if env is None else env
        self.recorded = []
        # What each reply hands to the worker: `phrases` phrases, settled at once unless `hold` (a test then calls `settle()`), counted as failed if `fail`.
        self.phrases = 1
        self.hold = False
        self.fail = False
        self.tags = []
        self.end_ts = None   # where each reply's speech ends in the ring (the worker sets it per request)
        self.api = SpeakApi(self.sessions, self._get_active, lambda: self.worker, lambda w: 0.5, self._start, on_spoken=((lambda text, mark: self.recorded.append(text)) if record else None), spoken_mark=lambda: 'mark', environ=self.env, settle_timeout_s=settle_timeout_s)

    def _get_active(self):
        if self.active is not None:
            return self.sessions.get(self.active) or FakeSession(self.active)
        return list(self.sessions.values())[-1] if self.sessions else None

    def settle(self):
        for tag in self.tags:
            tag.settled = tag.submitted

    def _start(self, sess, text, tag=None):
        async def reply():
            self.running += 1
            self.max_running = max(self.max_running, self.running)
            try:
                self.spoken.append(text)
                if tag is not None:
                    self.tags.append(tag)
                    tag.submitted += self.phrases
                    if self.end_ts is not None:
                        tag.end_ts = self.end_ts
                    if getattr(self, 'start_ts', None) is not None:
                        tag.start_ts = self.start_ts
                    if not self.hold:
                        tag.settled += self.phrases
                    if self.fail:
                        tag.failed += self.phrases
                if getattr(self, 'boom', False):
                    raise RuntimeError('tts exploded')
                await asyncio.sleep(self.reply_s)
            finally:
                self.running -= 1
        return asyncio.ensure_future(reply())


def with_client(rig, body):
    async def go():
        app = web.Application()
        rig.api.add_routes(app)
        async with TestClient(TestServer(app)) as client:
            return await body(client)
    return asyncio.run(go())


def post(client, path, json=None, headers=AUTH, data=None):
    return client.post(path, json=json, data=data, headers=headers)


def test_speak_is_off_without_a_token_and_refuses_a_wrong_or_missing_one():
    async def body(c):
        assert (await post(c, "/speak", {"text": "hi"})).status == 404
    with_client(Rig(env={}), body)

    async def body2(c):
        assert (await post(c, "/speak", {"text": "hi"}, headers={})).status == 401
        assert (await post(c, "/speak", {"text": "hi"}, headers={"Authorization": "Bearer nope"})).status == 401
        assert (await post(c, "/speak", {"text": "hi"}, headers={"Authorization": TOKEN})).status == 401
    rig = Rig()
    with_client(rig, body2)
    assert rig.spoken == []


def test_speak_refuses_bad_bodies_with_400():
    async def body(c):
        for payload in ({"text": ""}, {"text": "   "}, {"text": None}, {"text": 5}, {"text": ["a"]}, {}, {"text": "hi", "session_id": 7}):
            assert (await post(c, "/speak", payload)).status == 400, payload
        assert (await post(c, "/speak", data="not json")).status == 400
        assert (await post(c, "/speak", [1, 2])).status == 400
        assert (await post(c, "/speak", "text")).status == 400
    rig = Rig()
    with_client(rig, body)
    assert rig.spoken == []


def test_speak_with_no_session_or_the_wrong_session_is_a_conflict():
    async def none(c):
        assert (await post(c, "/speak", {"text": "hi"})).status == 409
    with_client(Rig(sessions=()), none)

    async def wrong(c):
        r = await post(c, "/speak", {"text": "hi", "session_id": "s1"})
        assert r.status == 409                      # s1 is not the one the worker is attached to
        assert (await r.json())["active_session"] == "s2"
        assert (await post(c, "/speak", {"text": "hi", "session_id": "zzz"})).status == 409
        ok = await post(c, "/speak", {"text": "hi", "session_id": "s2"})
        assert ok.status == 200 and (await ok.json())["session_id"] == "s2"
    rig = Rig(sessions=("s1", "s2"))
    with_client(rig, wrong)
    assert rig.spoken == ["hi"]


def test_speak_starts_a_reply_for_the_newest_session():
    async def body(c):
        r = await post(c, "/speak", {"text": "  Hello there.  "})
        assert r.status == 200 and (await r.json()) == {"ok": True, "session_id": "s2"}
    rig = Rig(sessions=("s1", "s2"))
    with_client(rig, body)
    assert rig.spoken == ["Hello there."]


def test_without_interrupt_speech_in_progress_finishes_first_and_requests_never_overlap():
    async def body(c):
        rs = await asyncio.gather(*[post(c, "/speak", {"text": t}) for t in ("one", "two", "three")])
        assert [r.status for r in rs] == [200, 200, 200]
        await asyncio.sleep(0.2)
    rig = Rig(reply_s=0.05)
    with_client(rig, body)
    assert sorted(rig.spoken) == ["one", "three", "two"]
    assert rig.max_running == 1, "one pipeline at a time per session"
    assert rig.worker.cuts == [], "nothing was interrupted"


def test_interrupt_cuts_the_running_reply_and_what_is_already_queued_for_playback():
    async def body(c):
        await post(c, "/speak", {"text": "long speech"})
        await asyncio.sleep(0.02)
        assert (await post(c, "/speak", {"text": "new", "interrupt": True})).status == 200
        await asyncio.sleep(0.02)
    rig = Rig(reply_s=5.0)
    with_client(rig, body)
    assert rig.spoken == ["long speech", "new"]
    assert len(rig.worker.cuts) == 1

    # Idle reply task (synthesis done, audio still queued in the worker): interrupt still cuts playback.
    async def idle(c):
        await post(c, "/speak", {"text": "a"})
        await asyncio.sleep(0.05)
        await post(c, "/speak", {"text": "b", "interrupt": True})
    rig2 = Rig(reply_s=0.0)
    with_client(rig2, idle)
    assert len(rig2.worker.cuts) == 1
    assert rig2.worker.cuts[0] == 100.0 - 0.5, "cut at the audio playback cursor (now minus the playback delay)"


def test_a_request_cancelled_while_waiting_does_not_start_speech_afterwards():
    async def go():
        rig = Rig(reply_s=5.0)
        sess = rig.sessions["s1"]
        sess.reply_task = rig._start(sess, "earlier")
        await asyncio.sleep(0)

        class Req:
            headers = AUTH
            async def json(self):
                return {"text": "later"}

        handler = asyncio.ensure_future(rig.api.speak(Req()))
        await asyncio.sleep(0.02)
        handler.cancel()
        try:
            await handler
        except asyncio.CancelledError:
            pass
        assert handler.cancelled()
        assert rig.spoken == ["earlier"]
        sess.reply_task.cancel()
    asyncio.run(go())


def test_a_session_that_closed_while_the_request_waited_gets_no_speech():
    async def go():
        rig = Rig(reply_s=0.05)
        sess = rig.sessions["s1"]
        sess.reply_task = rig._start(sess, "earlier")
        await asyncio.sleep(0)

        class Req:
            headers = AUTH
            async def json(self):
                return {"text": "later"}

        handler = asyncio.ensure_future(rig.api.speak(Req()))
        await asyncio.sleep(0.01)
        del rig.sessions["s1"]                      # the visitor left meanwhile
        resp = await handler
        assert resp.status == 409
        assert rig.spoken == ["earlier"]
    asyncio.run(go())


def test_wait_reports_how_long_the_speech_plays_only_after_the_worker_has_scheduled_it():
    rig = Rig()
    sess = rig.sessions["s1"]
    rig.hold = True                      # handed to the worker, not in the rings yet

    async def worker_catches_up():
        await asyncio.sleep(0.1)
        sess.avatar_audio_pcm_ring.write_ts = 103.5  # the line lands in the ring
        rig.settle()

    async def body(c):
        task = asyncio.ensure_future(worker_catches_up())
        r = await post(c, "/speak", {"text": "hello", "wait": True})
        await task
        return await r.json()
    out = with_client(rig, body)
    # now 100.0, playback delay 0.5: the ring ends 3.5 s ahead of the clock plus the delay.
    assert out["scheduled"] is True and out["interrupted"] is False
    assert out["playing_for_s"] == 4.0


def test_wait_does_not_hang_when_the_worker_never_settles():
    rig = Rig(settle_timeout_s=0.1)
    rig.hold = True

    async def body(c):
        r = await post(c, "/speak", {"text": "hello", "wait": True})
        return await r.json()
    out = with_client(rig, body)
    assert out["scheduled"] is False


def test_wait_says_interrupted_when_the_reply_was_cancelled():
    rig = Rig(reply_s=5.0)

    async def body(c):
        first = asyncio.ensure_future(post(c, "/speak", {"text": "long", "wait": True}))
        await asyncio.sleep(0.05)
        await post(c, "/stop", {})
        r = await first
        return await r.json()
    out = with_client(rig, body)
    assert out["interrupted"] is True and out["playing_for_s"] == 0.0


def test_stop_needs_the_token_cuts_everything_and_is_fine_with_no_session():
    async def body(c):
        assert (await post(c, "/stop", {}, headers={})).status == 401
        await post(c, "/speak", {"text": "long"})
        await asyncio.sleep(0.02)
        r = await post(c, "/stop", {})
        assert r.status == 200 and (await r.json())["session_id"] == "s1"
        assert (await post(c, "/stop", {"session_id": "other"})).status == 409
    rig = Rig(reply_s=5.0)
    with_client(rig, body)
    assert len(rig.worker.cuts) == 1

    async def empty(c):
        r = await post(c, "/stop", {})
        assert r.status == 200 and (await r.json()) == {"ok": True, "session_id": None}
    with_client(Rig(sessions=()), empty)

    async def off(c):
        assert (await post(c, "/stop", {})).status == 401
    with_client(Rig(env={}), off)


def test_sessions_needs_the_token_and_counts():
    async def body(c):
        assert (await c.get("/sessions")).status == 401
        assert (await c.get("/sessions", headers={"Authorization": "Bearer x"})).status == 401
        r = await c.get("/sessions", headers=AUTH)
        assert await r.json() == {"sessions": 2, "active_session": "s2"}
    with_client(Rig(sessions=("s1", "s2")), body)


def test_the_active_session_is_the_one_the_worker_is_attached_to_not_the_last_in_the_dict():
    # s2 is newer, but the worker is on s1 (s2's offer has not attached yet, or s2 was attached then ended).
    async def body(c):
        assert (await post(c, "/speak", {"text": "hi"})).status == 200
        r = await post(c, "/speak", {"text": "hi", "session_id": "s2"})
        assert r.status == 409 and (await r.json())["active_session"] == "s1"
        assert (await (await c.get("/sessions", headers=AUTH)).json())["active_session"] == "s1"
    rig = Rig(sessions=("s1", "s2"), active="s1")
    with_client(rig, body)
    assert rig.spoken == ["hi"]


def test_a_session_that_is_no_longer_connected_is_not_active_even_if_it_was_attached():
    async def body(c):
        assert (await post(c, "/speak", {"text": "hi"})).status == 409
        assert (await post(c, "/stop", {})).status == 200      # nothing to stop
    rig = Rig(sessions=("s1",), active="gone")                  # the worker's session has left the registry
    with_client(rig, body)
    assert rig.spoken == []


def test_the_api_keeps_its_own_state_and_does_not_write_onto_sessions():
    rig = Rig()

    async def body(c):
        await post(c, "/speak", {"text": "a"})
        await post(c, "/stop", {})
    with_client(rig, body)
    assert not any(k.startswith("_speak") or k.startswith("_stop") for k in vars(rig.sessions["s1"]))


def test_a_stop_while_a_speak_waits_for_the_previous_reply_means_the_speak_starts_nothing():
    async def go():
        rig = Rig(reply_s=5.0)
        sess = rig.sessions["s1"]
        sess.reply_task = rig._start(sess, "earlier")
        await asyncio.sleep(0)

        class Req:
            headers = AUTH
            async def json(self):
                return {"text": "later"}

        speak = asyncio.ensure_future(rig.api.speak(Req()))
        await asyncio.sleep(0.02)                               # inside the lock, waiting for "earlier"

        class Stop:
            headers = AUTH
            async def json(self):
                return {}

        await rig.api.stop(Stop())                              # cancels "earlier", cuts playback
        resp = await speak
        assert rig.spoken == ["earlier"], "the waiting speak did not start after the stop"
        assert resp.status == 200 and b'"interrupted": true' in resp.body
    asyncio.run(go())


def test_a_later_speak_does_not_run_until_an_earlier_wait_request_has_measured():
    rig = Rig()
    sess = rig.sessions["s1"]
    rig.hold = True

    async def worker_catches_up():
        await asyncio.sleep(0.15)
        sess.avatar_audio_pcm_ring.write_ts = 102.0
        rig.settle()

    async def body(c):
        catch = asyncio.ensure_future(worker_catches_up())
        first = asyncio.ensure_future(post(c, "/speak", {"text": "one", "wait": True}))
        await asyncio.sleep(0.03)
        second = asyncio.ensure_future(post(c, "/speak", {"text": "two"}))
        await asyncio.sleep(0.03)
        assert rig.spoken == ["one"], "two is held back while one is still being measured"
        out = await (await first).json()
        await second
        await catch
        return out
    out = with_client(rig, body)
    assert rig.spoken == ["one", "two"]
    assert out["playing_for_s"] == 2.5 and out["scheduled"] is True    # 102.0 - (100.0 - 0.5)


def test_a_visitor_barge_in_stops_a_speak_that_is_waiting_for_the_previous_reply():
    async def go():
        rig = Rig(reply_s=5.0)
        sess = rig.sessions["s1"]
        sess.reply_task = rig._start(sess, "earlier")
        await asyncio.sleep(0)

        class Req:
            headers = AUTH
            async def json(self):
                return {"text": "later"}

        speak = asyncio.ensure_future(rig.api.speak(Req()))
        await asyncio.sleep(0.02)
        rig.api.note_stop(sess)                     # what server.py does when the visitor starts speaking
        sess.reply_task.cancel()                    # ... and cancels the running reply
        resp = await speak
        assert rig.spoken == ["earlier"]
        assert resp.status == 200 and b'"interrupted": true' in resp.body
    asyncio.run(go())


def test_a_visitor_barge_in_while_a_speak_waits_for_the_audio_reports_it_interrupted():
    rig = Rig()
    rig.hold = True                      # never settles by itself

    async def body(c):
        first = asyncio.ensure_future(post(c, "/speak", {"text": "hello", "wait": True}))
        await asyncio.sleep(0.05)
        rig.api.note_stop(rig.sessions["s1"])
        r = await first
        return await r.json()
    out = with_client(rig, body)
    assert out["interrupted"] is True and out["playing_for_s"] == 0.0


def test_a_voice_turn_waits_for_the_reply_in_progress_under_the_same_lock():
    async def go():
        rig = Rig(reply_s=0.05)
        sess = rig.sessions["s1"]
        sess.reply_task = rig._start(sess, "speak")
        await asyncio.sleep(0)
        await rig.api.run_reply(sess, lambda: rig._start(sess, "voice turn"))
        assert rig.running == 0, "the speak reply had finished before the voice turn was started"
        await sess.reply_task
        assert rig.spoken == ["speak", "voice turn"]
        assert rig.max_running == 1, "the two pipelines never ran at once"
    asyncio.run(go())


def test_a_voice_turn_whose_session_stopped_being_active_while_it_waited_starts_nothing():
    async def go():
        rig = Rig(sessions=("s1", "s2"), reply_s=0.05, active="s1")
        sess = rig.sessions["s1"]
        sess.reply_task = rig._start(sess, "earlier")
        await asyncio.sleep(0)
        waiting = asyncio.ensure_future(rig.api.run_reply(sess, lambda: rig._start(sess, "late voice turn")))
        await asyncio.sleep(0.01)
        rig.active = "s2"                       # the session closed and a newer /offer took the worker
        started = await waiting
        assert started is False
        assert rig.spoken == ["earlier"]
        # and when it is still the active one, it starts and says so
        rig.active = "s1"
        assert await rig.api.run_reply(sess, lambda: rig._start(sess, "now")) is True
        await sess.reply_task
        assert rig.spoken == ["earlier", "now"]
    asyncio.run(go())


def test_a_voice_turn_that_is_cut_while_it_waits_for_the_lock_is_not_started_late():
    async def go():
        rig = Rig(reply_s=0.05)
        sess = rig.sessions["s1"]
        sess.reply_task = rig._start(sess, "long speak")          # holds the lock's turn: the voice turn has to wait for it
        await asyncio.sleep(0)
        waiting = asyncio.ensure_future(rig.api.run_reply(sess, lambda: rig._start(sess, "stale voice turn")))
        await asyncio.sleep(0.01)
        rig.api.note_stop(sess)                                    # the visitor starts speaking again (the voice turn has no task yet to cancel)
        assert await waiting is False
        assert "stale voice turn" not in rig.spoken
        # a turn asked for after that cut is not affected by it
        assert await rig.api.run_reply(sess, lambda: rig._start(sess, "fresh voice turn")) is True
        await sess.reply_task
        assert rig.spoken[-1] == "fresh voice turn"
    asyncio.run(go())


def test_a_waited_speak_reports_interrupted_when_the_worker_moved_to_a_newer_session_meanwhile():
    rig = Rig(sessions=("s1",), active="s1")
    rig.hold = True

    async def body(c):
        first = asyncio.ensure_future(post(c, "/speak", {"text": "hello", "wait": True}))
        await asyncio.sleep(0.05)
        # a newer /offer: the worker is on another session, its queued phrases were dropped and the pending count settled
        rig.sessions["s2"] = FakeSession("s2")
        rig.active = "s2"
        rig.settle()
        r = await first
        return await r.json()
    out = with_client(rig, body)
    assert out["interrupted"] is True and out["playing_for_s"] == 0.0


def test_an_interrupting_speak_that_waited_for_the_lock_does_not_cut_a_session_that_attached_meanwhile():
    rig = Rig(sessions=("s1",), active="s1")
    rig.hold = True

    async def body(c):
        first = asyncio.ensure_future(post(c, "/speak", {"text": "hello", "wait": True, "session_id": "s1"}))
        await asyncio.sleep(0.05)
        second = asyncio.ensure_future(post(c, "/speak", {"text": "again", "interrupt": True, "session_id": "s1"}))   # waits for the lock
        await asyncio.sleep(0.05)
        rig.sessions["s2"] = FakeSession("s2")      # a new /offer attaches the worker
        rig.active = "s2"
        rig.settle()
        await first
        return (await second).status
    status = with_client(rig, body)
    assert status == 409
    assert rig.worker.cuts == [], "the new session's audio was not cut"


def test_a_stop_that_lands_while_an_interrupting_speak_waits_for_the_lock_still_cuts_it():
    rig = Rig(sessions=("s1",), active="s1")
    rig.hold = True

    async def body(c):
        first = asyncio.ensure_future(post(c, "/speak", {"text": "hello", "wait": True, "session_id": "s1"}))
        await asyncio.sleep(0.05)
        second = asyncio.ensure_future(post(c, "/speak", {"text": "again", "interrupt": True, "session_id": "s1"}))   # waits for the lock
        await asyncio.sleep(0.05)
        rig.api.note_stop(rig.sessions["s1"])        # a /stop or the visitor speaking, after the second request arrived
        rig.settle()
        await first
        r = await second
        return r.status, await r.json()
    status, out = with_client(rig, body)
    assert status == 200 and out["interrupted"] is True
    assert "again" not in rig.spoken, "the line that arrived before the stop was not started"


def test_a_request_answered_not_scheduled_cuts_what_it_had_already_written_into_the_rings():
    # timeout: part of the speech reached the rings (start_ts is set), the rest never settled
    rig = Rig(settle_timeout_s=0.1)
    rig.hold = True
    rig.start_ts = 12.5

    async def body(c):
        r = await post(c, "/speak", {"text": "hello", "wait": True})
        return r.status
    assert with_client(rig, body) == 504
    assert rig.worker.cuts == [12.5], "the part already written is cut, so it is not heard after 'not scheduled'"

    # a phrase failed: same
    rig2 = Rig()
    rig2.fail = True
    rig2.start_ts = 7.0

    async def body2(c):
        r = await post(c, "/speak", {"text": "hello", "wait": True})
        return r.status
    assert with_client(rig2, body2) == 500
    assert rig2.worker.cuts == [7.0]


def test_a_reply_pipeline_that_raises_retracts_what_it_had_already_queued_or_written():
    rig = Rig()
    rig.boom = True
    rig.start_ts = 9.0

    async def body(c):
        r = await post(c, "/speak", {"text": "hello", "wait": True})
        return r.status
    assert with_client(rig, body) == 500
    assert rig.worker.cuts == [9.0] and all(t.cancelled for t in rig.tags)


def test_a_waited_speak_whose_client_goes_away_takes_its_speech_back_so_a_retry_does_not_say_it_twice():
    async def go():
        rig = Rig(reply_s=5.0)
        rig.start_ts = 4.0
        sess = rig.sessions["s1"]

        class Req:
            headers = AUTH
            async def json(self):
                return {"text": "hello", "wait": True}

        handler = asyncio.ensure_future(rig.api.speak(Req()))
        await asyncio.sleep(0.05)                    # the reply is running and the request is waiting for it
        handler.cancel()                             # the client disconnected: aiohttp cancels the handler
        with pytest.raises(asyncio.CancelledError):
            await handler
        await asyncio.sleep(0.05)
        assert rig.tags and all(t.cancelled for t in rig.tags), "the request was retracted"
        assert rig.worker.cuts == [4.0]
        assert rig.running == 0, "the reply it started is not left running"
    asyncio.run(go())


def test_a_line_whose_request_was_retracted_is_never_recorded_as_said():
    rig = Rig()
    async def body(c):
        await post(c, "/speak", {"text": "Hello there."})
        for tag in rig.tags:
            tag.cancelled = True           # answered 'not scheduled' meanwhile
        await asyncio.sleep(0.1)
    with_client(rig, body)
    assert rig.recorded == []


def test_a_line_is_recorded_for_the_model_only_after_it_has_played_to_the_end():
    rig = Rig()                                   # nothing in the ring: it "plays" for 0 s
    async def body(c):
        await post(c, "/speak", {"text": "Hello there."})
        await asyncio.sleep(0.1)
    with_client(rig, body)
    assert rig.recorded == ["Hello there."]


def test_a_line_that_was_cut_or_failed_or_overtaken_is_not_recorded():
    # 1. a stop while it was still playing
    rig = Rig()
    rig.sessions["s1"].avatar_audio_pcm_ring.write_ts = 100.0 + 0.5 + 0.3   # 0.3 s of speech still to play
    async def stopped(c):
        await post(c, "/speak", {"text": "cut by a stop"})
        await asyncio.sleep(0.05)
        await post(c, "/stop", {})
        await asyncio.sleep(0.4)
    with_client(rig, stopped)
    assert rig.recorded == []
    # 2. the visitor spoke over it
    rig2 = Rig()
    rig2.sessions["s1"].avatar_audio_pcm_ring.write_ts = 100.8
    async def barge(c):
        await post(c, "/speak", {"text": "cut by the visitor"})
        await asyncio.sleep(0.05)
        rig2.api.note_stop(rig2.sessions["s1"])
        await asyncio.sleep(0.4)
    with_client(rig2, barge)
    assert rig2.recorded == []
    # 3. the worker moved to a newer session while it played
    rig3 = Rig(sessions=("s1", "s2"), active="s1")
    rig3.sessions["s1"].avatar_audio_pcm_ring.write_ts = 100.8
    async def moved(c):
        await post(c, "/speak", {"text": "overtaken"})
        await asyncio.sleep(0.05)
        rig3.active = "s2"
        await asyncio.sleep(0.4)
    with_client(rig3, moved)
    assert rig3.recorded == []
    # 4. a phrase failed on the way to the rings
    rig4 = Rig()
    rig4.hold = True
    async def failed(c):
        first = asyncio.ensure_future(post(c, "/speak", {"text": "failed"}))
        await asyncio.sleep(0.05)
        rig4.tags[-1].failed += 1                 # the worker gave up on it ...
        rig4.settle()                             # ... and settled it
        await first
        await asyncio.sleep(0.1)
    with_client(rig4, failed)
    assert rig4.recorded == []
    # 5. the reply task itself was cancelled or raised
    rig5 = Rig(reply_s=5.0)
    async def cancelled(c):
        await post(c, "/speak", {"text": "never finishes"})
        await asyncio.sleep(0.02)
        await post(c, "/stop", {})
        await asyncio.sleep(0.1)
    with_client(rig5, cancelled)
    assert rig5.recorded == []


def test_a_waited_speak_whose_phrase_failed_does_not_say_scheduled():
    rig = Rig()
    rig.hold = True

    async def body(c):
        first = asyncio.ensure_future(post(c, "/speak", {"text": "hello", "wait": True}))
        await asyncio.sleep(0.05)
        rig.tags[-1].failed += 1
        rig.settle()
        r = await first
        return r.status, await r.json()
    status, out = with_client(rig, body)
    assert status == 500 and out["scheduled"] is False and "could not be scheduled" in out["error"]


def test_no_recording_hook_means_nothing_is_watched():
    rig = Rig(record=False)
    async def body(c):
        assert (await post(c, "/speak", {"text": "hi"})).status == 200
    with_client(rig, body)
    assert rig.recorded == []


def test_an_interrupting_speak_cuts_an_earlier_line_that_is_still_playing_so_it_is_not_recorded():
    rig = Rig()
    rig.sessions["s1"].avatar_audio_pcm_ring.write_ts = 100.0 + 0.5 + 0.3     # the first line has 0.3 s still to play
    async def body(c):
        await post(c, "/speak", {"text": "first line"})
        await asyncio.sleep(0.02)
        rig.sessions["s1"].avatar_audio_pcm_ring.write_ts = 0.0               # the cut empties the ring: the second line plays for 0 s
        await post(c, "/speak", {"text": "second line", "interrupt": True})   # cuts the rings: "first line" never finishes
        await asyncio.gather(*list(rig.api._background))                       # every watcher has finished
    with_client(rig, body)
    assert rig.recorded == ["second line"], "the cut line is not recorded, and the line that played is (so nothing is hidden by recording nothing at all)"
    assert rig.worker.cuts, "playback was cut"


def test_the_mark_is_taken_when_the_line_is_asked_for_and_handed_back_with_it():
    marks = []
    rig = Rig()
    rig.api._spoken_mark = lambda: ("gen", 3)
    rig.api._on_spoken = lambda text, mark: marks.append((text, mark))
    async def body(c):
        await post(c, "/speak", {"text": "hello"})
        await asyncio.sleep(0.1)
    with_client(rig, body)
    assert marks == [("hello", ("gen", 3))]


def test_a_header_that_is_not_valid_utf8_is_unauthorised_not_an_error():
    """Real invalid bytes on the wire (a client library would refuse to send them): the server must answer 401, not fail."""
    async def body(c):
        host, port = c.server.host, c.server.port
        for path, method in (("/sessions", "GET"), ("/speak", "POST")):
            reader, writer = await asyncio.open_connection(host, port)
            payload = b"{}" if method == "POST" else b""
            writer.write(method.encode() + b" " + path.encode() + b" HTTP/1.1\r\nHost: x\r\nContent-Length: " + str(len(payload)).encode()
                         + b"\r\nAuthorization: Bearer \xff\xfe\r\nConnection: close\r\n\r\n" + payload)
            await writer.drain()
            status_line = (await reader.readline()).decode()
            writer.close()
            assert " 401 " in status_line, f"{path}: {status_line!r}"
    with_client(Rig(), body)


def test_another_requests_failure_does_not_fail_this_one():
    rig = Rig()                                    # this request's phrase is scheduled fine
    rig.worker.tts_failed = 5                      # ... while some earlier phrase of another request failed in wav2vec
    async def body(c):
        first = await post(c, "/speak", {"text": "hello", "wait": True})
        assert first.status == 200
        out = await first.json()
        assert out["scheduled"] is True and out["ok"] is True
        await asyncio.gather(*list(rig.api._background))
    with_client(rig, body)
    assert rig.recorded == ["hello"], "and it is recorded as said"


def test_a_text_that_produced_no_speech_is_not_reported_as_scheduled_or_recorded():
    rig = Rig()
    rig.phrases = 0                                # the reply submitted nothing (empty audio, or text with nothing to say)
    async def body(c):
        r = await post(c, "/speak", {"text": "...", "wait": True})
        out = await r.json()
        assert r.status == 422 and out["scheduled"] is False and "no speech" in out["error"]
        await asyncio.gather(*list(rig.api._background))
    with_client(rig, body)
    assert rig.recorded == []


def test_a_line_is_recorded_when_it_ends_even_if_a_later_line_extends_the_ring_after_it():
    rig = Rig()
    rig.end_ts = 99.8                                           # this line ends 0.3 s from now
    rig.sessions["s1"].avatar_audio_pcm_ring.write_ts = 110.0   # a later /speak has appended far more audio after it
    async def body(c):
        await post(c, "/speak", {"text": "first line"})
        await asyncio.wait_for(asyncio.gather(*list(rig.api._background)), 2.0)   # sleeping to the end of the ring would take 10 s
    with_client(rig, body)
    assert rig.recorded == ["first line"]


def test_a_stop_after_a_line_has_played_does_not_unrecord_it():
    rig = Rig()
    rig.end_ts = 99.5                                           # already played
    async def body(c):
        await post(c, "/speak", {"text": "done line"})
        await asyncio.gather(*list(rig.api._background))
        await post(c, "/stop", {})                              # a later cut changes nothing about what was said
    with_client(rig, body)
    assert rig.recorded == ["done line"]


def test_a_waited_speak_the_worker_does_not_settle_in_time_is_a_timeout_not_a_success():
    rig = Rig(settle_timeout_s=0.1)
    rig.hold = True                                      # the worker never settles the phrase

    async def body(c):
        r = await post(c, "/speak", {"text": "hello", "wait": True})
        return r.status, await r.json()
    status, out = with_client(rig, body)
    assert status == 504 and out["ok"] is False and out["scheduled"] is False and "timed out" in out["error"]
    assert rig.tags and all(t.cancelled for t in rig.tags), "what is still queued for a request that gave up must not be spoken afterwards"


def test_a_failure_while_recording_is_logged_and_cancelling_the_watcher_is_not_swallowed(caplog):
    rig = Rig()
    def boom(text, mark):
        raise RuntimeError("history is broken")
    rig.api._on_spoken = boom
    async def body(c):
        with caplog.at_level("DEBUG", logger="speak-api"):
            await post(c, "/speak", {"text": "hello"})
            await asyncio.gather(*list(rig.api._background))
    with_client(rig, body)
    assert "recording a spoken line failed" in caplog.text

    async def cancel():
        rig2 = Rig(reply_s=5.0)
        sess = rig2.sessions["s1"]
        from voicechat.phrase_tag import PhraseTag
        task = rig2._start(sess, "long")
        rig2.api._watch_until_played(sess, task, "long", 0, PhraseTag())
        watcher = list(rig2.api._background)[0]
        await asyncio.sleep(0.02)
        watcher.cancel()                                 # the watcher itself, not the reply: cancellation must propagate
        results = await asyncio.gather(watcher, return_exceptions=True)
        assert isinstance(results[0], asyncio.CancelledError)
        task.cancel()
    asyncio.run(cancel())
