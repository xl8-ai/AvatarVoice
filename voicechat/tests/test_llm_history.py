"""The model's conversation history, without a model or network."""
import sys
from unittest.mock import MagicMock

import pytest


@pytest.fixture()
def client():
    saved = {n: sys.modules.get(n) for n in ("httpx", "voicechat.llm")}
    sys.modules["httpx"] = MagicMock()
    sys.modules.pop("voicechat.llm", None)
    from voicechat.llm import VLLMClient
    yield VLLMClient(model="m", max_history=2)
    for name, mod in saved.items():
        if mod is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = mod


def test_a_line_the_avatar_said_outside_the_model_joins_the_history(client):
    client.note_spoken("  Let me show you the settings.  ")
    assert client.history == [{"role": "assistant", "content": "Let me show you the settings."}]


def test_consecutive_spoken_lines_join_one_assistant_turn_so_turns_still_alternate(client):
    client.history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Hello."}]
    client.note_spoken("Here is the page.")
    assert client.history[-1] == {"role": "assistant", "content": "Hello. Here is the page."}
    assert [m["role"] for m in client.history] == ["user", "assistant"]


def test_empty_text_is_ignored_and_the_history_stays_within_its_limit(client):
    client.note_spoken("")
    client.note_spoken("   ")
    assert client.history == []
    for i in range(6):
        client.history.append({"role": "user", "content": f"q{i}"})
        client.note_spoken(f"a{i}")
    assert len(client.history) <= client.max_history * 2
    assert client.history[-1]["content"] == "a5"
