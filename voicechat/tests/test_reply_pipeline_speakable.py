"""Which phrases the reply pipeline voices (it skips ones with nothing to say), without the models."""
import asyncio
import sys
from unittest.mock import MagicMock

import numpy as np
import pytest

STUBBED = ("torch", "ptts", "httpx", "scipy", "scipy.signal")

def _package_attrs(names):
    """The `voicechat.<module>` attributes the import system sets on the package as a side effect of importing a submodule, so a fixture can
    put them back with the modules: otherwise `from voicechat import x` could still see a module built against stubs."""
    import voicechat
    attrs = [n.split(".", 1)[1] for n in names if n.startswith("voicechat.")]
    return {a: (hasattr(voicechat, a), getattr(voicechat, a, None)) for a in attrs}


def _restore_package_attrs(saved):
    import voicechat
    for attr, (had, value) in saved.items():
        if had:
            setattr(voicechat, attr, value)
        elif hasattr(voicechat, attr):
            delattr(voicechat, attr)


@pytest.fixture(scope="module")
def rp_module():
    saved = {n: sys.modules.get(n) for n in (*STUBBED, "voicechat.reply_pipeline", "voicechat.tts", "voicechat.llm")}
    attrs = _package_attrs(("voicechat.reply_pipeline", "voicechat.tts", "voicechat.llm"))
    for name in STUBBED:
        sys.modules[name] = MagicMock()
    for name in ("voicechat.reply_pipeline", "voicechat.tts", "voicechat.llm"):
        sys.modules.pop(name, None)
    import voicechat.reply_pipeline as rp
    yield rp
    for name, mod in saved.items():
        if mod is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = mod
    _restore_package_attrs(attrs)


@pytest.mark.parametrize("phrase", ["Hello.", "42", "안녕하세요", "こんにちは。", "你好", "Привет!", "Où est la gare ?", "!!! ok"])
def test_phrases_with_letters_or_digits_in_any_script_are_voiced(rp_module, phrase):
    assert rp_module._SPEAKABLE.search(phrase)


@pytest.mark.parametrize("phrase", ["...", "!?", "😀", "_", "  ", "—", ""])
def test_phrases_with_only_punctuation_or_emoji_are_skipped(rp_module, phrase):
    assert not rp_module._SPEAKABLE.search(phrase)


class FakeTts:
    def __init__(self, chunks):
        self.chunks = chunks
        self.said = []

    async def stream(self, text):
        self.said.append(text)
        for c in self.chunks:
            yield c


class FakeWorker:
    def __init__(self):
        self.calls = []

    def submit_tts(self, phrase, pcm, owner=None):
        self.calls.append((phrase, pcm, owner))


def run_speak(rp, phrase, tts, worker, owner):
    rp.resample_24k_to_16k = lambda audio: np.zeros(int(audio.size * 2 / 3), dtype=np.float32)
    asyncio.run(rp.speak_phrase(phrase, tts, None, None, None, lambda: 0.0, worker=worker, owner=owner))


def test_the_requests_tag_goes_to_the_worker_with_the_phrase(rp_module):
    from voicechat.phrase_tag import PhraseTag
    tag, worker = PhraseTag(), FakeWorker()
    run_speak(rp_module, "Hi there.", FakeTts([np.zeros(2400, dtype=np.float32)]), worker, tag)
    assert len(worker.calls) == 1
    phrase, pcm, owner = worker.calls[0]
    assert phrase == "Hi there." and owner is tag and pcm.size == 1600


def test_nothing_is_submitted_when_the_voice_gives_no_audio_or_the_phrase_has_nothing_to_say(rp_module):
    from voicechat.phrase_tag import PhraseTag
    tag, worker = PhraseTag(), FakeWorker()
    run_speak(rp_module, "Hi.", FakeTts([]), worker, tag)                                  # no chunks: nothing to hand over
    run_speak(rp_module, "...", FakeTts([np.zeros(2400, dtype=np.float32)]), worker, tag)  # nothing speakable: the voice is not even asked
    assert worker.calls == []


def test_without_a_tag_the_phrase_is_still_submitted(rp_module):
    worker = FakeWorker()
    run_speak(rp_module, "Hello.", FakeTts([np.zeros(2400, dtype=np.float32)]), worker, None)
    assert [c[2] for c in worker.calls] == [None]
