"""Google Cloud Text-to-Speech as the avatar's voice (instead of the bundled Phonon model).

Why: Phonon is English-only and a small model; Chirp 3 HD voices are cleaner and cover many languages.
The avatar's face follows whatever audio it is given, so the voice can be swapped freely.

Turn it on with AF_TTS_BACKEND=google and GOOGLE_TTS_API_KEY (a key limited to the Text-to-Speech API).
Optional: AF_GOOGLE_TTS_VOICE (default en-US-Chirp3-HD-Aoede; the language code is the first two
parts of the voice name, e.g. ko-KR-Chirp3-HD-Aoede), AF_GOOGLE_TTS_RATE (speaking rate, default 1.0).
"""
from __future__ import annotations

import base64
import logging
import os
from typing import AsyncIterator, Awaitable, Callable

import numpy as np

log = logging.getLogger("tts-google")

URL = "https://texttospeech.googleapis.com/v1/text:synthesize"
DEFAULT_VOICE = "en-US-Chirp3-HD-Aoede"
CHUNK_SECONDS = 0.5


def language_of(voice: str) -> str:
    """'ko-KR-Chirp3-HD-Aoede' -> 'ko-KR'."""
    parts = voice.split("-")
    return "-".join(parts[:2]) if len(parts) >= 2 else "en-US"


def chirp_voice_for(voice, gender: str) -> str | None:
    """The same Chirp voice family with the speaker for `gender` (Charon: male, Aoede: female), or None when `voice` is not a Chirp voice.
    'ko-KR-Chirp3-HD-Aoede', 'male' -> 'ko-KR-Chirp3-HD-Charon'. Google voices keep their language."""
    if not voice or "Chirp" not in str(voice):
        return None
    head = str(voice).rsplit("-", 1)[0]
    return f"{head}-{'Charon' if gender == 'male' else 'Aoede'}"


def voice_after_avatar_switch(is_google: bool, current, gender: str, phonon_male: str, phonon_female: str) -> str | None:
    """The voice to use after the avatar changes to one of `gender`, or None to keep the current one.
    A Chirp voice keeps its language and swaps the speaker; any other Google voice (Neural2, ...) is kept as it is, since the
    Phonon names mean nothing to Google; the bundled Phonon model gets its default for the gender."""
    swapped = chirp_voice_for(current, gender)
    if swapped:
        return swapped
    if is_google:
        return None
    return phonon_male if gender == "male" else phonon_female


def read_phrases(path: str) -> list:
    """The phrases to preload, one per line (blank lines skipped). An unreadable file gives none and a warning: the preload is optional."""
    try:
        with open(path, encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]
    except (OSError, UnicodeDecodeError) as e:   # a file that is not UTF-8 raises ValueError, not OSError
        log.warning(f"cannot read AF_TTS_PRELOAD_FILE {path!r}: {e}")
        return []


def pcm_from_wav(data: bytes) -> np.ndarray:
    """Float32 samples from a LINEAR16 response (Google prepends a WAV header)."""
    if data[:4] == b"RIFF":
        i = data.find(b"data")
        data = data[i + 8:] if i >= 0 else data[44:]
    if len(data) % 2:
        data = data[:-1]
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


class GoogleTTS:
    sample_rate = 24000

    def __init__(self, voice: str | None = None, api_key: str | None = None,
                 post: Callable[[str, dict, dict], Awaitable[dict]] | None = None):
        self.voice = voice or os.environ.get("AF_GOOGLE_TTS_VOICE", DEFAULT_VOICE)
        self._key = api_key or os.environ.get("GOOGLE_TTS_API_KEY", "")
        self._rate = float(os.environ.get("AF_GOOGLE_TTS_RATE", "1.0"))
        self._post = post or self._http_post
        self._client = None
        self._cache: dict[tuple[str, str], np.ndarray] = {}
        if not self._key and post is None:
            raise RuntimeError("GOOGLE_TTS_API_KEY is not set")
        log.info(f"Google TTS voice={self.voice}")

    def set_voice(self, voice: str) -> None:
        if voice and voice != self.voice:
            log.info(f"tts voice: {self.voice!r} -> {voice!r}")
            self.voice = voice

    async def _http_post(self, url: str, headers: dict, body: dict) -> dict:
        if self._client is None:
            import httpx
            self._client = httpx.AsyncClient(timeout=httpx.Timeout(20.0, connect=5.0))
        r = await self._client.post(url, headers=headers, json=body)
        if r.status_code != 200:
            # The body names the problem (quota, bad voice); the key is in a header, never in the URL or the log.
            raise RuntimeError(f"Google TTS HTTP {r.status_code}: {r.text[:200]}")
        return r.json()

    async def synth(self, text: str) -> np.ndarray:
        """All the audio for `text`. Repeated phrases (acknowledgements such as "I see.") are kept, so they start at once."""
        key = (self.voice, text)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        body = {
            "input": {"text": text},
            "voice": {"languageCode": language_of(self.voice), "name": self.voice},
            "audioConfig": {"audioEncoding": "LINEAR16", "sampleRateHertz": self.sample_rate},
        }
        # Chirp 3 HD voices reject a speaking rate; the other voices take it.
        if "Chirp" not in self.voice:
            body["audioConfig"]["speakingRate"] = self._rate
        res = await self._post(URL, {"x-goog-api-key": self._key}, body)
        audio = pcm_from_wav(base64.b64decode(res.get("audioContent", "")))
        # An empty answer is not kept: the next request asks again instead of staying silent until restart.
        if len(text) <= 80 and audio.size:
            if len(self._cache) >= 200:
                self._cache.pop(next(iter(self._cache)))
            self._cache[key] = audio
        return audio

    async def preload(self, phrases) -> None:
        for p in phrases:
            try:
                await self.synth(p)
            except Exception as e:
                log.warning(f"preload failed for {p!r}: {e}")

    async def stream(self, text: str) -> AsyncIterator[np.ndarray]:
        audio = await self.synth(text)
        step = int(self.sample_rate * CHUNK_SECONDS)
        for i in range(0, audio.size, step):
            yield audio[i:i + step]
