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
