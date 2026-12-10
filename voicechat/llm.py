"""
LLM client: streams tokens from a local vLLM server over SSE (OpenAI-compatible).

Example:
    llm = VLLMClient(model="cyankiwi/Qwen3-4B-Instruct-2507-AWQ-4bit")
    async for fragment in llm.stream("Hello, how are you?"):
        print(fragment, end="", flush=True)
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from typing import AsyncIterator, List

import httpx

log = logging.getLogger("af-llm")


# Short phrase boundaries we flush on, to minimize time-to-first-audio.
# Any of these inside the token stream commits the accumulated buffer.
_PHRASE_BOUNDARY = re.compile(r"(?<=[\.\!\?,:;])\s+|(?<=\n)")


class VLLMClient:
    def __init__(self, model: str,
                 base_url: str = "http://localhost:8000/v1",
                 system_prompt: str = "You are a helpful, warm voice-chat assistant. Reply briefly and conversationally.",
                 max_history: int = 8,
                 api_key: str | None = None):
        self.model = model
        self.base_url = base_url
        self.system_prompt = system_prompt
        self.history: List[dict] = []
        # Bumped by reset(): a line recorded for a conversation that has been cleared since belongs to nothing.
        self.generation = 0
        # How many messages have been trimmed from the front of the history so far: marks count from the start of the conversation, so
        # trimming does not move the place a mark points at.
        self.trimmed = 0
        # The assistant messages made for lines spoken from outside (so later lines at the same place join them, in order).
        self._spoken: List[dict] = []
        self.max_history = max_history
        # A bearer key for an endpoint that wants one (AF_LLM_API_KEY): the presenter's bridge, when it is reachable from outside.
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
        self._headers = headers
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=5.0), headers=headers)

    def warmup(self) -> None:
        """One tiny request at startup: the server's first request is ~0.5 s slower
        (kernel setup, empty prompt cache), which would delay the first reply.
        Synchronous, so it doesn't bind the async client to a temporary event loop."""
        t0 = time.perf_counter()
        try:
            httpx.post(f"{self.base_url}/chat/completions", timeout=60.0, headers=self._headers, json={
                "model": self.model, "max_tokens": 1, "messages": [
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": "Hi"}]}).raise_for_status()
            log.info(f"llm: warmed up in {time.perf_counter() - t0:.2f}s")
        except Exception as e:
            log.warning(f"llm: warm-up failed ({e}); the first reply may be slower")

    def reset(self):
        self.history.clear()
        self.generation += 1
        self.trimmed = 0
        self._spoken = []

    def _trim(self) -> None:
        over = len(self.history) - self.max_history * 2
        if over > 0:
            del self.history[:over]
            self.trimmed += over

    def mark(self) -> tuple:
        """Where the conversation is now: (generation, number of messages so far, counted from its start). Handed back to `note_spoken`
        so a line goes where it was said, whatever has been trimmed or added since."""
        return (self.generation, self.trimmed + len(self.history))

    def note_spoken(self, text: str, mark: tuple | None = None) -> None:
        """Record a line the avatar said that did not come from this model (an outside program's /speak), so the next turn's model knows
        it was said. With the `mark` taken when the line was asked for, it goes at that place (a turn that landed while it played stays
        after it); it is dropped if the conversation was reset since, or the place has been trimmed away. Turns keep alternating: the line
        joins the assistant message before the place, or the one after it (an earlier line at the same place, or the model's reply to a turn
        that was under way), and only otherwise makes a message of its own. Lines at the same place stay in the order they were recorded."""
        text = (text or "").strip()
        if not text:
            return
        if mark is not None:
            generation, absolute = mark
            if generation != self.generation:
                return
            pos = absolute - self.trimmed
            if pos < 0:
                return
            pos = min(pos, len(self.history))
            if pos == 0 and self.trimmed > 0 and self.history and self.history[0]["role"] == "user":
                return   # its place was at the trimmed-away front: an assistant turn first would leave the history starting with the model
        else:
            pos = len(self.history)
        self._spoken = [m for m in self._spoken if any(m is h for h in self.history)]
        if pos > 0 and self.history[pos - 1]["role"] == "assistant":
            self.history[pos - 1]["content"] = f'{self.history[pos - 1]["content"]} {text}'
        elif pos < len(self.history) and self.history[pos]["role"] == "assistant":
            after = self.history[pos]
            after["content"] = f'{after["content"]} {text}' if any(after is m for m in self._spoken) else f'{text} {after["content"]}'
        else:
            msg = {"role": "assistant", "content": text}
            self.history.insert(pos, msg)
            self._spoken.append(msg)
        self._trim()

    async def close(self):
        await self._client.aclose()

    async def stream(self, user_text: str) -> AsyncIterator[str]:
        """Yield text fragments as they arrive from vLLM. Also records the turn in history, unless the conversation was reset while it ran
        (a new session began): a reply that finishes after that belongs to the old conversation and must not be added to the fresh one."""
        generation = self.generation
        messages = [{"role": "system", "content": self.system_prompt}] + self.history + [
            {"role": "user", "content": user_text}
        ]
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            # Only a runaway guard (~10 min of speech); the system prompt keeps replies short.
            "max_tokens": 2000,
            "temperature": 0.7,
            "top_p": 0.95,
        }
        t0 = time.perf_counter()
        full = []
        first_t = None
        async with self._client.stream("POST", f"{self.base_url}/chat/completions", json=payload) as r:
            if r.status_code != 200:
                err = await r.aread()
                raise RuntimeError(f"LLM HTTP {r.status_code}: {err[:200]}")
            async for line in r.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                chunk = line[5:].strip()
                if chunk == "[DONE]":
                    break
                d = json.loads(chunk)
                delta = d["choices"][0]["delta"].get("content", "")
                if delta:
                    if first_t is None:
                        first_t = time.perf_counter() - t0
                    full.append(delta)
                    yield delta
        text = "".join(full).strip()
        dt = time.perf_counter() - t0
        log.info(f"llm: TTFT={first_t*1000 if first_t else -1:.0f}ms total={dt*1000:.0f}ms "
                 f"chars={len(text)}  reply={text[:120]!r}")
        # Record in history
        if generation != self.generation:
            log.info("llm: the conversation was reset while this reply ran; the turn is not recorded")
            return
        self.history.append({"role": "user", "content": user_text})
        self.history.append({"role": "assistant", "content": text})
        self._trim()

    @staticmethod
    def phrase_batcher() -> callable:
        """Return a helper fn that accumulates streamed fragments and yields
        complete phrases (ending in punctuation) suitable for TTS synthesis.

        Usage:
            batch = VLLMClient.phrase_batcher()
            async for frag in llm.stream(...):
                for phrase in batch(frag):
                    await tts.enqueue(phrase)
            for phrase in batch.flush():
                await tts.enqueue(phrase)
        """
        buf = [""]
        class B:
            def __call__(self, frag: str):
                buf[0] += frag
                out = []
                while True:
                    m = _PHRASE_BOUNDARY.search(buf[0])
                    if not m:
                        break
                    end = m.end()
                    phrase = buf[0][:end].strip()
                    buf[0] = buf[0][end:]
                    if phrase:
                        out.append(phrase)
                return out
            def flush(self):
                remainder = buf[0].strip()
                buf[0] = ""
                return [remainder] if remainder else []
        return B()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    async def main():
        llm = VLLMClient(model="cyankiwi/Qwen3-4B-Instruct-2507-AWQ-4bit")
        for turn in ["Hi!", "Tell me a 1-sentence joke.", "Thanks, bye."]:
            print(f"\n>>> user: {turn}")
            print("<<< assistant: ", end="", flush=True)
            phrases_delivered = []
            batch = VLLMClient.phrase_batcher()
            async for frag in llm.stream(turn):
                print(frag, end="", flush=True)
                for phrase in batch(frag):
                    phrases_delivered.append(phrase)
            for phrase in batch.flush():
                phrases_delivered.append(phrase)
            print(f"\n    phrases: {phrases_delivered}")
        await llm.close()
    asyncio.run(main())
