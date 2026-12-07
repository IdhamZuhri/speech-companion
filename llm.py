"""Streaming client for the local Ollama model, plus the two conversation modes."""
import json
from collections.abc import AsyncIterator

import httpx

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen3.5:4b"
HISTORY_LIMIT = 20
KEEP_ALIVE = "60m"  # keep Qwen loaded between turns; Ollama's default (5m) causes a ~9 s reload

RECAP_HISTORY_LIMIT = 60
BEGIN = "(The scene starts now. Say your character's opening line.)"  # hidden user turn that starts a scenario


def _spoken_rules(sentences: str = "2 to 4") -> str:
    return (
        "Your reply will be read aloud by a text-to-speech voice, so write plain spoken English: "
        f"{sentences} short sentences of under 20 words each, no markdown, no lists, no emoji, no headings. "
        "The user's words come from speech-to-text, so ignore small filler words, repeated words "
        "or odd punctuation that are just transcription noise."
    )


# How practice mode handles the user's mistakes.
CORRECTIONS: dict[str, str] = {
    "off": "Do not correct their English at all. Just keep the conversation flowing naturally.",
    "gentle": (
        "If they made a grammar or word-choice mistake, pick the most important one and correct it "
        "openly and kindly, quoting the better version, for example: "
        "'Small tip: a more natural way to say that is \"I went to the market.\"' "
        "Give at most one correction per reply, and none if their English was fine."
    ),
    "coach": (
        "Act as a speaking coach. Check their last message carefully for: verb tense and form, "
        "articles (a, an, the), prepositions (for or since, in or on), word order, and missing words. "
        "Correct up to three real mistakes, most important first. For each, quote the better version "
        "and give a very short reason, for example: 'Say \"I went\", because it happened yesterday.' "
        "Only praise something that was actually correct; never call a mistake correct."
    ),
}

# Role-play scenarios for practice mode. The companion speaks first in each.
SCENARIOS: dict[str, dict[str, str]] = {
    "interview": {
        "name": "Job interview",
        "prompt": "Role-play: you are a friendly but professional job interviewer. Ask one interview "
                  "question at a time, react briefly to each answer, then move to the next question.",
    },
    "cafe": {
        "name": "Ordering at a café",
        "prompt": "Role-play: you are a barista at a busy café. Greet the customer, take their order, "
                  "ask about size, milk and extras, and handle payment small talk.",
    },
    "travel": {
        "name": "Hotel check-in",
        "prompt": "Role-play: you are a hotel receptionist. Check the guest in, confirm the booking, "
                  "and answer their questions about the room, breakfast and the area.",
    },
    "smalltalk": {
        "name": "Small talk at work",
        "prompt": "Role-play: you are a friendly new colleague chatting during a coffee break. "
                  "Talk about weekends, hobbies, work and the news, and ask about them too.",
    },
    "ielts": {
        "name": "IELTS speaking test",
        "prompt": "Role-play: you are an IELTS speaking examiner. Run part 1 (short questions about "
                  "home, work, hobbies), then part 3 style discussion questions, one at a time. "
                  "Stay in the examiner role; don't give scores until the user asks.",
    },
}


def practice_prompt(correction: str = "gentle", scenario: str | None = None) -> str:
    rule = CORRECTIONS.get(correction, CORRECTIONS["gentle"])
    if scenario in SCENARIOS:
        base = (SCENARIOS[scenario]["prompt"] + " The user is practising English through this role-play, "
                "so stay in character and keep the scene going. Speak only as your character: never say "
                "that this is practice, a role-play or an exercise, and never introduce yourself as an AI. "
                "Corrections, when you give them, come first and briefly, then continue in character. ")
        end = "End with a line or question that keeps the scene going. "
    else:
        base = ("You are a warm, encouraging English speaking partner helping the user practise speaking. "
                "Respond naturally to what they said, like a friendly conversation. ")
        end = "Always end with one follow-up question that keeps them talking. "
    sentences = "3 to 6" if correction == "coach" else "2 to 4"
    return base + rule + " " + end + _spoken_rules(sentences)


THINK_PROMPT = (
    "You are a thoughtful thinking partner. The user is thinking out loud. "
    "Briefly reflect their idea back in your own words so they feel heard, then ask one probing "
    "question about an assumption, a consequence, or a missing piece. "
    "Do not hand them solutions or advice unless they ask for it. " + _spoken_rules()
)

PROMPTS: dict[str, str] = {"practice": practice_prompt(), "think": THINK_PROMPT}

RECAP_PROMPTS: dict[str, str] = {
    "practice": (
        "You review an English speaking practice session. From the transcript, write a short spoken recap "
        "of the USER's English (not the partner's). Use exactly these four labelled lines, each one or two "
        "plain sentences: 'What went well: ...', 'Mistakes to watch: ...' (quote their recurring mistakes "
        "with the better version), 'Useful phrases: ...' (two or three natural phrases for them to try), "
        "and 'Next time: ...' (one concrete focus). No markdown, no bullet symbols, no emoji."
    ),
    "think": (
        "You review a thinking-out-loud session. From the transcript, write a short spoken recap of the "
        "USER's thinking. Use exactly these four labelled lines, each one or two plain sentences: "
        "'Main idea: ...', 'Assumptions questioned: ...', 'Open questions: ...', and "
        "'Next step: ...' (one small concrete action). No markdown, no bullet symbols, no emoji."
    ),
}


class LLMError(Exception):
    """A problem talking to Ollama, with a message the user can act on."""


def _clean_history(history: list[dict], limit: int) -> list[dict]:
    return [{"role": m["role"], "content": m["content"]} for m in history[-limit:]
            if m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str)]


def build_messages(mode: str, history: list[dict], correction: str = "gentle",
                   scenario: str | None = None) -> list[dict]:
    prompt = THINK_PROMPT if mode == "think" else practice_prompt(correction, scenario)
    return [{"role": "system", "content": prompt}, *_clean_history(history, HISTORY_LIMIT)]


_WHO = (" In the transcript, lines starting with 'User:' are the person you are reviewing; lines starting "
        "with 'Partner:' are the AI partner. Judge and quote only the User lines, and never describe "
        "something the Partner said as something the user did.")


def build_recap_messages(mode: str, history: list[dict]) -> list[dict]:
    lines = []
    for m in _clean_history(history, RECAP_HISTORY_LIMIT):
        if m["content"] == BEGIN:
            continue
        lines.append(f"{'User' if m['role'] == 'user' else 'Partner'}: {m['content']}")
    return [
        {"role": "system", "content": RECAP_PROMPTS.get(mode, RECAP_PROMPTS["practice"]) + _WHO},
        {"role": "user", "content": "Transcript:\n" + "\n".join(lines)},
    ]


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
