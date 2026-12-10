import asyncio
import base64
import struct
import numpy as np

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


def test_make_tts_picks_the_backend_from_the_environment(monkeypatch):
    import sys
    import types

    monkeypatch.setitem(sys.modules, "ptts", types.ModuleType("ptts"))   # the bundled model is not needed to choose
    from voicechat import tts as tts_module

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
