import asyncio
import base64
import struct
import numpy as np
import pytest

from voicechat.tts_google import GoogleTTS, language_of, pcm_from_wav


def wav(samples):
    pcm = np.asarray(samples, dtype="<i2").tobytes()
    return b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, 24000, 48000, 2, 16) + b"data" + struct.pack("<I", len(pcm)) + pcm


def test_language_of_voice():
    assert language_of("ko-KR-Chirp3-HD-Aoede") == "ko-KR"
    assert language_of("en-US-Chirp3-HD-Aoede") == "en-US"


def test_wav_to_float():
    out = pcm_from_wav(wav([0, 16384, -32768]))
    assert out.dtype == np.float32 and np.allclose(out, [0, 0.5, -1.0])


def test_stream_posts_voice_and_returns_chunks():
    seen = {}

    async def post(url, headers, body):
        seen.update(url=url, headers=headers, body=body)
        return {"audioContent": base64.b64encode(wav(np.ones(24000 * 2, dtype="<i2") * 1000)).decode()}

    tts = GoogleTTS(voice="ja-JP-Chirp3-HD-Aoede", api_key="k", post=post)

    async def run():
        return [c async for c in tts.stream("こんにちは")]

    chunks = asyncio.run(run())
    assert seen["body"]["voice"] == {"languageCode": "ja-JP", "name": "ja-JP-Chirp3-HD-Aoede"}
    assert seen["body"]["audioConfig"]["sampleRateHertz"] == 24000
    assert seen["headers"] == {"x-goog-api-key": "k"}      # the key is a header, not part of the address
    assert "key=" not in seen["url"]
    assert len(chunks) == 4 and sum(c.size for c in chunks) == 48000   # two seconds in half-second chunks


def test_repeated_short_phrases_are_synthesised_once():
    calls = []

    async def post(url, headers, body):
        calls.append(body["input"]["text"])
        return {"audioContent": base64.b64encode(wav(np.ones(2400, dtype="<i2") * 500)).decode()}

    tts = GoogleTTS(voice="en-US-Chirp3-HD-Aoede", api_key="k", post=post)

    async def run():
        for _ in range(3):
            async for _c in tts.stream("I see."):
                pass
        await tts.preload(["Good question.", "I see."])

    asyncio.run(run())
    assert calls == ["I see.", "Good question."]


def _post_counting(calls):
    async def post(url, headers, body):
        calls.append((body["voice"]["name"], body["input"]["text"]))
        return {"audioContent": base64.b64encode(wav(np.ones(2400, dtype="<i2") * 500)).decode()}
    return post


def test_cache_is_per_voice_skips_long_text_and_is_bounded():
    calls = []
    tts = GoogleTTS(voice="en-US-Chirp3-HD-Aoede", api_key="k", post=_post_counting(calls))

    async def run():
        await tts.synth("Hello.")
        tts.set_voice("en-US-Chirp3-HD-Charon")
        await tts.synth("Hello.")                      # another voice: not the cached audio of the first
        await tts.synth("Hello.")
        long = "x" * 81
        await tts.synth(long)
        await tts.synth(long)                          # over 80 characters: never kept
        return long

    long = asyncio.run(run())
    assert calls == [("en-US-Chirp3-HD-Aoede", "Hello."), ("en-US-Chirp3-HD-Charon", "Hello."), ("en-US-Chirp3-HD-Charon", long), ("en-US-Chirp3-HD-Charon", long)]

    calls.clear()

    async def many():
        for i in range(250):
            await tts.synth(f"line {i}")
        n_before = len(calls)
        await tts.synth("line 249")                    # newest: still cached
        newest_cached = len(calls) == n_before
        await tts.synth("line 0")                      # oldest: evicted, so synthesised again
        return len(tts._cache), newest_cached, len(calls) == n_before + 1

    size, newest_cached, oldest_evicted = asyncio.run(many())
    assert size <= 200 and newest_cached and oldest_evicted


def test_an_empty_answer_gives_no_audio_without_raising():
    async def post(url, headers, body):
        return {}

    tts = GoogleTTS(voice="en-US-Chirp3-HD-Aoede", api_key="k", post=post)

    async def run():
        return [c async for c in tts.stream("x")]

    assert asyncio.run(run()) == []


def test_pcm_from_wav_handles_headerless_and_odd_data():
    raw = np.asarray([0, 16384], dtype="<i2").tobytes()
    assert np.allclose(pcm_from_wav(raw), [0, 0.5])                    # no RIFF header: the bytes are the samples
    assert np.allclose(pcm_from_wav(raw + b"\x01"), [0, 0.5])          # an odd trailing byte is dropped
    assert pcm_from_wav(b"RIFF" + b"\x00" * 8).size == 0               # a header with no data chunk: nothing, not a crash
    assert pcm_from_wav(b"").size == 0


def test_chirp_voice_swap_keeps_the_language_and_changes_the_speaker():
    from voicechat.tts_google import chirp_voice_for

    assert chirp_voice_for("ko-KR-Chirp3-HD-Aoede", "male") == "ko-KR-Chirp3-HD-Charon"
    assert chirp_voice_for("ko-KR-Chirp3-HD-Charon", "female") == "ko-KR-Chirp3-HD-Aoede"
    assert chirp_voice_for("en-US-Chirp3-HD-Aoede", "female") == "en-US-Chirp3-HD-Aoede"
    assert chirp_voice_for("Chirp", "male") == "Chirp-Charon"          # no dash to split on: the whole name is the head
    assert chirp_voice_for("some-phonon-voice", "male") is None        # not a Chirp voice: the caller uses the Phonon defaults
    assert chirp_voice_for(None, "male") is None and chirp_voice_for("", "female") is None


@pytest.fixture()
def tts_module_with_a_fake_model(monkeypatch):
    """`voicechat.tts` imported fresh against a stand-in for the bundled model, and put back as it was (absent, or the real one) afterwards, whatever
    the test order: nothing bound to the stand-in stays cached for later tests."""
    import importlib
    import sys
    import types

    import voicechat

    saved = sys.modules.pop("voicechat.tts", None)
    had_attr = hasattr(voicechat, "tts")
    saved_attr = getattr(voicechat, "tts", None)
    monkeypatch.setitem(sys.modules, "ptts", types.ModuleType("ptts"))   # the bundled model is not needed to choose
    try:
        yield importlib.import_module("voicechat.tts")
    finally:
        sys.modules.pop("voicechat.tts", None)
        if saved is not None:
            sys.modules["voicechat.tts"] = saved
        if had_attr:
            voicechat.tts = saved_attr
        elif hasattr(voicechat, "tts"):
            delattr(voicechat, "tts")


def test_make_tts_picks_the_backend_from_the_environment(monkeypatch, tts_module_with_a_fake_model):
    tts_module = tts_module_with_a_fake_model

    class FakePhonon:
        pass
    monkeypatch.setattr(tts_module, "PhononTTS", FakePhonon)
    monkeypatch.delenv("AF_TTS_BACKEND", raising=False)
    assert isinstance(tts_module.make_tts(), FakePhonon)
    monkeypatch.setenv("AF_TTS_BACKEND", "google")
    monkeypatch.setenv("GOOGLE_TTS_API_KEY", "k")
    assert isinstance(tts_module.make_tts(), GoogleTTS)
    monkeypatch.setenv("AF_TTS_BACKEND", "Google")                       # case does not matter
    assert isinstance(tts_module.make_tts(), GoogleTTS)
    monkeypatch.setenv("AF_TTS_BACKEND", "phonon")
    assert isinstance(tts_module.make_tts(), FakePhonon)


def test_chirp_voices_get_no_speaking_rate_and_the_others_do():
    bodies = []

    async def post(url, headers, body):
        bodies.append(body)
        return {"audioContent": base64.b64encode(wav(np.ones(2400, dtype="<i2") * 500)).decode()}

    async def run():
        await GoogleTTS(voice="en-US-Chirp3-HD-Aoede", api_key="k", post=post).synth("a")
        await GoogleTTS(voice="en-US-Neural2-F", api_key="k", post=post).synth("a")

    asyncio.run(run())
    assert "speakingRate" not in bodies[0]["audioConfig"]
    assert bodies[1]["audioConfig"]["speakingRate"] == 1.0


def test_an_empty_answer_is_not_cached_so_the_next_request_asks_again():
    answers = [{}, {"audioContent": base64.b64encode(wav(np.ones(2400, dtype="<i2") * 500)).decode()}]
    calls = []

    async def post(url, headers, body):
        calls.append(body["input"]["text"])
        return answers.pop(0)

    tts = GoogleTTS(voice="en-US-Chirp3-HD-Aoede", api_key="k", post=post)

    async def run():
        first = await tts.synth("I see.")
        second = await tts.synth("I see.")
        third = await tts.synth("I see.")           # now cached
        return first.size, second.size, third.size

    sizes = asyncio.run(run())
    assert sizes[0] == 0 and sizes[1] > 0 and sizes[2] == sizes[1]
    assert calls == ["I see.", "I see."]


def test_after_an_avatar_switch_only_the_right_kind_of_voice_is_changed():
    from voicechat.tts_google import voice_after_avatar_switch as f

    assert f(True, "ko-KR-Chirp3-HD-Aoede", "male", "Miles", "Harper") == "ko-KR-Chirp3-HD-Charon"     # Chirp: same language, other speaker
    assert f(True, "en-US-Neural2-F", "male", "Miles", "Harper") is None                              # another Google voice: kept, not replaced by a Phonon name
    assert f(False, "Harper", "male", "Miles", "Harper") == "Miles"                                   # the bundled model: its default for the gender
    assert f(False, None, "female", "Miles", "Harper") == "Harper"


class FakeResponse:
    def __init__(self, status_code, text="", payload=None):
        self.status_code, self.text, self._payload = status_code, text, payload or {}

    def json(self):
        return self._payload


class FakeClient:
    def __init__(self, response):
        self.response = response
        self.calls = []

    async def post(self, url, headers=None, json=None):
        self.calls.append((url, headers, json))
        return self.response


def test_the_real_http_path_sends_the_key_only_as_a_header_and_reports_an_error_with_its_body():
    import pytest
    tts = GoogleTTS(api_key="k")
    audio = base64.b64encode(wav(np.ones(2400, dtype="<i2") * 500)).decode()
    tts._client = FakeClient(FakeResponse(200, payload={"audioContent": audio}))
    out = asyncio.run(tts.synth("Hello."))
    url, headers, body = tts._client.calls[0]
    assert headers == {"x-goog-api-key": "k"} and "key=" not in url and out.size > 0
    tts._client = FakeClient(FakeResponse(403, text="quota exceeded " + "x" * 400))
    with pytest.raises(RuntimeError, match=r"HTTP 403: quota exceeded") as e:
        asyncio.run(tts.synth("Another."))
    assert len(str(e.value)) < 300, "the body is truncated"
    assert "k" != str(e.value) and "x-goog-api-key" not in str(e.value), "the key is not in the error"


def test_without_a_key_and_without_an_injected_post_it_refuses_to_start(monkeypatch):
    import pytest
    monkeypatch.delenv("GOOGLE_TTS_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GOOGLE_TTS_API_KEY"):
        GoogleTTS()


def test_a_phrase_that_fails_to_preload_does_not_stop_the_others(caplog):
    async def post(url, headers, body):
        if body["input"]["text"] == "bad":
            raise RuntimeError("quota")
        return {"audioContent": base64.b64encode(wav(np.ones(2400, dtype="<i2") * 500)).decode()}

    tts = GoogleTTS(voice="en-US-Chirp3-HD-Aoede", api_key="k", post=post)
    with caplog.at_level("WARNING"):
        asyncio.run(tts.preload(["bad", "ok"]))
    assert ("en-US-Chirp3-HD-Aoede", "ok") in tts._cache and ("en-US-Chirp3-HD-Aoede", "bad") not in tts._cache
    assert "bad" in caplog.text and "quota" in caplog.text


def test_the_preload_file_skips_blank_lines_and_a_missing_file_is_a_warning(tmp_path, caplog):
    from voicechat.tts_google import read_phrases
    f = tmp_path / "phrases.txt"
    f.write_text("I see.\n\n   \nGood question.\n", encoding="utf-8")
    assert read_phrases(str(f)) == ["I see.", "Good question."]
    with caplog.at_level("WARNING"):
        assert read_phrases(str(tmp_path / "missing.txt")) == []
    assert "cannot read AF_TTS_PRELOAD_FILE" in caplog.text
    bad = tmp_path / "latin1.txt"
    bad.write_bytes("caf\xe9\n".encode("latin-1"))   # not UTF-8: a startup hook must not die on it
    assert read_phrases(str(bad)) == []
