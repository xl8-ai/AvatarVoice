"""Which phrases the reply pipeline voices (it skips ones with nothing to say), without the models."""
import sys
from unittest.mock import MagicMock

import pytest

STUBBED = ("torch", "ptts", "httpx", "scipy", "scipy.signal")


@pytest.fixture(scope="module")
def speakable():
    saved = {n: sys.modules.get(n) for n in (*STUBBED, "voicechat.reply_pipeline", "voicechat.tts", "voicechat.llm")}
    for name in STUBBED:
        sys.modules[name] = MagicMock()
    for name in ("voicechat.reply_pipeline", "voicechat.tts", "voicechat.llm"):
        sys.modules.pop(name, None)
    import voicechat.reply_pipeline as rp
    yield rp._SPEAKABLE
    for name, mod in saved.items():
        if mod is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = mod


@pytest.mark.parametrize("phrase", ["Hello.", "42", "안녕하세요", "こんにちは。", "你好", "Привет!", "Où est la gare ?", "!!! ok"])
def test_phrases_with_letters_or_digits_in_any_script_are_voiced(speakable, phrase):
    assert speakable.search(phrase)


@pytest.mark.parametrize("phrase", ["...", "!?", "😀", "_", "  ", "—", ""])
def test_phrases_with_only_punctuation_or_emoji_are_skipped(speakable, phrase):
    assert not speakable.search(phrase)
