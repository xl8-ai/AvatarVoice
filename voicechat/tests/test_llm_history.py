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


def test_a_line_goes_where_it_was_said_and_is_dropped_if_the_conversation_was_reset(client):
    client.history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Hello."}]
    mark = client.mark()
    # a visitor turn lands while the line plays
    client.history += [{"role": "user", "content": "and then?"}, {"role": "assistant", "content": "Then this."}]
    client.note_spoken("Scripted line.", mark)
    assert client.history[1] == {"role": "assistant", "content": "Hello. Scripted line."}, "joined the turn it followed, not the later reply"
    assert client.history[-1]["content"] == "Then this."
    # a reset (a new session) while it played: it belongs to nothing
    mark2 = client.mark()
    client.reset()
    client.note_spoken("Old session line.", mark2)
    assert client.history == []
    assert client.generation == 1


def test_a_mark_past_the_end_after_trimming_is_clamped(client):
    mark = (client.generation, 99)
    client.note_spoken("Hello.", mark)
    assert client.history == [{"role": "assistant", "content": "Hello."}]
