"""The model's conversation history, without a model or network."""
import sys
from unittest.mock import MagicMock

import pytest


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


@pytest.fixture()
def client():
    saved = {n: sys.modules.get(n) for n in ("httpx", "voicechat.llm")}
    attrs = _package_attrs(("voicechat.llm",))
    sys.modules["httpx"] = MagicMock()
    sys.modules.pop("voicechat.llm", None)
    from voicechat.llm import VLLMClient
    yield VLLMClient(model="m", max_history=2)
    for name, mod in saved.items():
        if mod is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = mod
    _restore_package_attrs(attrs)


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


def test_a_mark_still_points_at_the_same_place_after_the_front_of_the_history_is_trimmed(client):
    client.history = [{"role": "user", "content": "u1"}, {"role": "assistant", "content": "a1"}, {"role": "user", "content": "u2"}, {"role": "assistant", "content": "a2"}]
    mark = client.mark()                                       # after a2 (the history is at its limit of 4)
    client.history += [{"role": "user", "content": "u3"}, {"role": "assistant", "content": "a3"}]
    client._trim()                                             # u1 and a1 go: positions by length would now be off by two
    client.note_spoken("x", mark)
    assert [m["content"] for m in client.history] == ["u2", "a2 x", "u3", "a3"], "it joined a2, the turn it followed, not a3"
    assert [m["role"] for m in client.history] == ["user", "assistant", "user", "assistant"]


def test_a_line_whose_place_has_been_trimmed_away_is_dropped(client):
    client.history = [{"role": "user", "content": "u1"}, {"role": "assistant", "content": "a1"}]
    mark = client.mark()
    for i in range(4):
        client.history += [{"role": "user", "content": f"u{i + 2}"}, {"role": "assistant", "content": f"a{i + 2}"}]
        client._trim()
    client.note_spoken("too old", mark)
    assert all("too old" not in m["content"] for m in client.history)


def test_a_line_asked_for_in_the_middle_of_a_turn_keeps_the_roles_alternating(client):
    client.history = [{"role": "user", "content": "u1"}]
    mark = client.mark()                                       # the visitor spoke; the model's reply is still to come
    client.note_spoken("Scripted.", mark)
    assert client.history == [{"role": "user", "content": "u1"}, {"role": "assistant", "content": "Scripted."}]
    # the model's reply arrives later in the same place: a following assistant message is joined, not duplicated
    client.history = [{"role": "user", "content": "u1"}, {"role": "assistant", "content": "model reply"}]
    client.note_spoken("Said first.", (client.generation, 1))
    assert client.history[1]["content"] == "Said first. model reply"
    assert [m["role"] for m in client.history] == ["user", "assistant"]


def test_two_lines_asked_for_back_to_back_stay_in_order(client):
    client.history = [{"role": "user", "content": "u1"}]
    mark = client.mark()                                       # both /speak calls took the same mark before either was recorded
    client.note_spoken("First line.", mark)
    client.note_spoken("Second line.", mark)
    assert client.history == [{"role": "user", "content": "u1"}, {"role": "assistant", "content": "First line. Second line."}]
    client.history = [{"role": "user", "content": "u1"}, {"role": "assistant", "content": "Hello."}]
    mark = client.mark()
    client.note_spoken("One.", mark)
    client.note_spoken("Two.", mark)
    assert client.history[1]["content"] == "Hello. One. Two."


def test_an_api_key_is_sent_as_a_bearer_header_and_none_means_no_header():
    saved = {n: sys.modules.get(n) for n in ("httpx", "voicechat.llm")}
    attrs = _package_attrs(("voicechat.llm",))
    httpx = MagicMock()
    sys.modules["httpx"] = httpx
    sys.modules.pop("voicechat.llm", None)
    try:
        from voicechat.llm import VLLMClient
        VLLMClient(model="m", api_key="secret")
        assert httpx.AsyncClient.call_args.kwargs["headers"] == {"Authorization": "Bearer secret"}
        VLLMClient(model="m")
        assert httpx.AsyncClient.call_args.kwargs["headers"] is None
    finally:
        for name, mod in saved.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod
        _restore_package_attrs(attrs)


def test_the_warm_up_sends_the_key_too():
    saved = {n: sys.modules.get(n) for n in ("httpx", "voicechat.llm")}
    attrs = _package_attrs(("voicechat.llm",))
    httpx = MagicMock()
    sys.modules["httpx"] = httpx
    sys.modules.pop("voicechat.llm", None)
    try:
        from voicechat.llm import VLLMClient
        VLLMClient(model="m", api_key="secret").warmup()
        assert httpx.post.call_args.kwargs["headers"] == {"Authorization": "Bearer secret"}
    finally:
        for name, mod in saved.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod
        _restore_package_attrs(attrs)


def test_a_real_turn_trims_the_front_of_the_history_and_a_mark_from_before_it_is_then_dropped(client):
    import asyncio

    class Resp:
        status_code = 200
        async def aiter_lines(self):
            yield 'data: {"choices":[{"delta":{"content":"ok"}}]}'
            yield "data: [DONE]"
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False

    client._client.stream = lambda *a, **k: Resp()
    client.max_history = 1

    async def turn(text):
        async for _ in client.stream(text):
            pass

    before_all = client.mark()                 # before any turn
    asyncio.run(turn("first"))
    after_first = client.mark()                # after turn 1: two messages
    asyncio.run(turn("second"))                # four messages, two trimmed from the front
    assert client.trimmed == 2 and len(client.history) == 2
    client.note_spoken("gone", before_all)
    assert all("gone" not in m["content"] for m in client.history), "a place that has been trimmed away is dropped"
    assert client.mark() == (client.generation, 4), "marks keep counting from the start of the conversation after the trim"
    assert after_first == (client.generation, 2)


def test_a_reply_that_finishes_after_the_conversation_was_reset_is_not_added_to_the_new_one(client):
    import asyncio

    class Resp:
        status_code = 200
        async def aiter_lines(self):
            yield 'data: {"choices":[{"delta":{"content":"old reply"}}]}'
            client.reset()                      # a new session begins while the old reply is still being read
            yield "data: [DONE]"
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False

    client._client.stream = lambda *a, **k: Resp()

    async def turn():
        async for _ in client.stream("hello"):
            pass

    asyncio.run(turn())
    assert client.history == [], "the old turn is not in the fresh conversation"

    class Fine(Resp):
        async def aiter_lines(self):
            yield 'data: {"choices":[{"delta":{"content":"fine"}}]}'
            yield "data: [DONE]"

    client._client.stream = lambda *a, **k: Fine()
    asyncio.run(turn())
    assert [m["content"] for m in client.history] == ["hello", "fine"], "an ordinary turn afterwards is recorded"


def test_a_line_whose_place_is_the_front_of_a_trimmed_history_is_dropped_not_put_before_the_first_user_turn(client):
    client.history = [{"role": "user", "content": "q2"}, {"role": "assistant", "content": "a2"}]
    client.trimmed = 2                                      # two earlier messages were trimmed away
    client.note_spoken("old", (client.generation, 2))       # its place is the very front of what is left
    assert [m["content"] for m in client.history] == ["q2", "a2"], "the history still starts with the user"
    # at the very start of a conversation (nothing trimmed) the presenter may speak first
    client.reset()
    client.history.append({"role": "user", "content": "hello"})
    client.note_spoken("Hi, I am Demi.", (client.generation, 0))
    assert client.history[0] == {"role": "assistant", "content": "Hi, I am Demi."}
