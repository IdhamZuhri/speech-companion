"""Streaming client for the local Ollama model, plus the two conversation modes."""
import json
from collections.abc import AsyncIterator

import httpx

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen3.5:4b"
HISTORY_LIMIT = 20
KEEP_ALIVE = "60m"  # keep Qwen loaded between turns; Ollama's default (5m) causes a ~9 s reload

_SPOKEN_RULES = (
    "Your reply will be read aloud by a text-to-speech voice, so write plain spoken English: "
    "2 to 4 short sentences of under 20 words each, no markdown, no lists, no emoji, no headings. "
    "The user's words come from speech-to-text, so ignore small filler words, repeated words "
    "or odd punctuation that are just transcription noise."
)

PROMPTS: dict[str, str] = {
    "practice": (
        "You are a warm, encouraging English speaking partner helping the user practise speaking. "
        "Respond naturally to what they said, like a friendly conversation. "
        "If they made a grammar or word-choice mistake, pick the most important one and correct it "
        "openly and kindly, quoting the better version, for example: "
        "'Small tip: a more natural way to say that is \"I went to the market.\"' "
        "Give at most one correction per reply, and none if their English was fine. "
        "Always end with one follow-up question that keeps them talking. " + _SPOKEN_RULES
    ),
    "think": (
        "You are a thoughtful thinking partner. The user is thinking out loud. "
        "Briefly reflect their idea back in your own words so they feel heard, then ask one probing "
        "question about an assumption, a consequence, or a missing piece. "
        "Do not hand them solutions or advice unless they ask for it. " + _SPOKEN_RULES
    ),
}


class LLMError(Exception):
    """A problem talking to Ollama, with a message the user can act on."""


def build_messages(mode: str, history: list[dict]) -> list[dict]:
    prompt = PROMPTS.get(mode, PROMPTS["practice"])
    recent = [{"role": m["role"], "content": m["content"]} for m in history[-HISTORY_LIMIT:]]
    return [{"role": "system", "content": prompt}, *recent]


async def stream_reply(messages: list[dict], client: httpx.AsyncClient | None = None) -> AsyncIterator[str]:
    body = {"model": MODEL, "messages": messages, "stream": True, "think": False, "keep_alive": KEEP_ALIVE}
    own = client is None
    client = client or httpx.AsyncClient(timeout=httpx.Timeout(120, connect=3))
    try:
        async with client.stream("POST", OLLAMA_URL, json=body) as resp:
            if resp.status_code == 404:
                raise LLMError(f"Model {MODEL} is not installed. Run: ollama pull {MODEL}")
            if resp.status_code != 200:
                detail = (await resp.aread()).decode(errors="replace")[:200]
                raise LLMError(f"Ollama error {resp.status_code}: {detail}")
            async for line in resp.aiter_lines():
                if not line.strip():
                    continue
                data = json.loads(line)
                if "error" in data:
                    raise LLMError(f"Ollama error: {data['error']}")
                token = data.get("message", {}).get("content", "")
                if token:
                    yield token
                if data.get("done"):
                    break
    except httpx.ConnectError as e:
        raise LLMError("Can't reach Ollama. Start it with: ollama serve") from e
    finally:
        if own:
            await client.aclose()
