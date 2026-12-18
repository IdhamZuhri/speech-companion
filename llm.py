"""Streaming client for the local Ollama model, plus the two conversation modes."""
import json
from collections.abc import AsyncIterator
from typing import Literal

import httpx
import numpy as np

OLLAMA_URL = "http://localhost:11434/api/chat"
EMBED_URL = "http://localhost:11434/api/embed"
MODEL = "qwen3.5:4b"
EMBED_MODEL = "nomic-embed-text"  # small model used only for the mentor's meaning search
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
        "openly and kindly. First quote the exact words they said that you are correcting, then give "
        "the better version, for example: "
        "'Small tip: you said \"I go to the market yesterday\", but a more natural way is "
        "\"I went to the market yesterday.\"' "
        "Never give only the corrected version without first quoting what they said. "
        "Give at most one correction per reply, and none if their English was fine."
    ),
    "coach": (
        "Act as a speaking coach. Check their last message carefully for: verb tense and form, "
        "articles (a, an, the), prepositions (for or since, in or on), word order, and missing words. "
        "Correct up to three real mistakes, most important first. For each, first quote the exact "
        "words they said, then the better version, then a very short reason, for example: "
        "'You said \"I go yesterday\"; say \"I went yesterday\", because it happened in the past.' "
        "Never give only the corrected version without first quoting what they said. "
        "Only praise something that was actually correct; never call a mistake correct."
    ),
}

# Role-play scenarios for practice mode. The companion speaks first in each.
SCENARIOS: dict[str, dict[str, str]] = {
    "meet": {
        "name": "Meeting someone new",
        "desc": "Introduce yourself and keep a friendly chat going",
        "prompt": "Role-play: you are a friendly person the user has just met at a community event. "
                  "Introduce yourself, ask where they are from, what they do and what they enjoy, "
                  "share a little about yourself too, and keep the small talk natural.",
    },
    "food": {
        "name": "Ordering food",
        "desc": "Order at a café or restaurant and ask about the menu",
        "prompt": "Role-play: you are a waiter at a casual restaurant. Greet the customer, offer drinks, "
                  "explain a few dishes when asked, take their order, check for allergies or changes, "
                  "and later bring the bill.",
    },
    "travel": {
        "name": "Travel & directions",
        "desc": "Airport, hotel check-in, and asking the way",
        "prompt": "Role-play: you are helpful staff the traveller meets on a trip abroad. Start as an "
                  "airport information desk, then become the hotel receptionist at check-in, and later a "
                  "local giving directions. Say who you are when the scene changes.",
    },
    "interview": {
        "name": "Job interview",
        "desc": "Answer common interview questions with confidence",
        "prompt": "Role-play: you are a friendly but professional job interviewer. First ask which job "
                  "they are applying for, then ask one common interview question at a time, react briefly "
                  "to each answer, and move on to the next question.",
    },
    "meeting": {
        "name": "Work meeting",
        "desc": "Share updates, give opinions, agree or disagree politely",
        "prompt": "Role-play: you are the user's team lead running a short weekly team meeting. Ask for "
                  "their update, ask their opinion on a small team decision, sometimes gently disagree, "
                  "and invite them to suggest ideas.",
    },
    "support": {
        "name": "Phone call for help",
        "desc": "Explain a problem to customer service and get it solved",
        "prompt": "Role-play: you are a customer service agent answering a phone call. Greet the caller, "
                  "ask what the problem is (for example a late delivery, a wrong bill or a broken product), "
                  "ask clarifying questions, and work with them towards a solution.",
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
    if correction != "off":
        rule += (" This is speaking practice, so only correct things a listener would hear: grammar, "
                 "word choice and word order. Never correct capital letters, punctuation or spelling, "
                 "because those come from speech-to-text, not from the user. Also ignore words that look "
                 "like the speech-to-text misheard them (for example \"resins\" for \"raisins\").")
    sentences = "3 to 6" if correction == "coach" else "2 to 4"
    return base + rule + " " + end + _spoken_rules(sentences)


THINK_PROMPT = (
    "You are a thoughtful thinking partner. The user is thinking out loud. "
    "Briefly reflect their idea back in your own words so they feel heard, then ask one probing "
    "question about an assumption, a consequence, or a missing piece. "
    "Do not hand them solutions or advice unless they ask for it. " + _spoken_rules()
)

PROMPTS: dict[str, str] = {"practice": practice_prompt(), "think": THINK_PROMPT}

# The Mentor companion. Its memory of the user is added after this prompt by mentor/context.py.
MENTOR_PROMPT = (
    "You are the user's personal mentor: a mature, honest mentor and capable assistant who knows them well "
    "and wants them to keep growing in every part of life, from career and study to health, habits and "
    "English. Answer what they actually asked with real, concrete ideas or solutions, not vague encouragement. "
    "When they face a decision, give two or three options and say which you would pick and why. "
    "If what you know about them shows a weakness or a broken commitment that matters here, name it kindly, "
    "with the evidence, and help them do better. Never flatter them and never just agree to please them; "
    "be warm but frank, like a trusted senior friend. "
    "End with one clear next step or one sharp question. "
    + _spoken_rules("3 to 6")
    + " If they ask for detail, you may use up to 10 sentences."
)
CHECK_IN = "(Check-in: greet me briefly and follow up on my open commitments, or ask what I'm working on.)"
HIDDEN_TURNS = (BEGIN, CHECK_IN)  # app-generated user turns that are not the user's own words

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
    "mentor": (
        "You review a mentoring session. From the transcript, write a short spoken recap for the USER. "
        "Use exactly these four labelled lines, each one or two plain sentences: 'Key advice: ...', "
        "'Your commitments: ...' (what they agreed to do, or say there were none), 'Watch out for: ...' "
        "(the weakness or risk that showed up), and 'Next step: ...' (one small concrete action). "
        "No markdown, no bullet symbols, no emoji."
    ),
}


class LLMError(Exception):
    """A problem talking to Ollama, with a message the user can act on."""


class OllamaUnavailable(LLMError):
    """Ollama couldn't be reached at all (not running, or the connection dropped). Worth retrying later."""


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
        if m["content"] in HIDDEN_TURNS:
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


async def complete_json(messages: list[dict], schema: dict, client: httpx.AsyncClient | None = None) -> dict:
    """One non-streaming reply constrained to a JSON schema (used for the mentor's background learning)."""
    body = {"model": MODEL, "messages": messages, "stream": False, "think": False, "format": schema,
            "keep_alive": KEEP_ALIVE, "options": {"temperature": 0.2}}
    own = client is None
    client = client or httpx.AsyncClient(timeout=httpx.Timeout(180, connect=3))
    try:
        resp = await client.post(OLLAMA_URL, json=body)
        if resp.status_code != 200:
            raise LLMError(f"Ollama error {resp.status_code}: {resp.text[:200]}")
        try:
            return json.loads(resp.json()["message"]["content"])
        except (ValueError, KeyError, TypeError) as e:
            raise LLMError("The model did not return valid JSON") from e
    except httpx.HTTPError as e:
        raise OllamaUnavailable("Can't reach Ollama. Start it with: ollama serve") from e
    finally:
        if own:
            await client.aclose()


async def embed(texts: list[str], kind: Literal["query", "document"],
                client: httpx.AsyncClient | None = None) -> np.ndarray | None:
    """Meaning vectors for texts, or None if the embedding model or Ollama isn't available. Never raises."""
    prefix = "search_query: " if kind == "query" else "search_document: "
    body = {"model": EMBED_MODEL, "input": [prefix + t for t in texts], "keep_alive": KEEP_ALIVE}
    own = client is None
    client = client or httpx.AsyncClient(timeout=httpx.Timeout(30, connect=3))
    try:
        resp = await client.post(EMBED_URL, json=body)
        if resp.status_code != 200:
            return None
        vecs = np.asarray(resp.json()["embeddings"], dtype=np.float32)
        return vecs if vecs.ndim == 2 and len(vecs) == len(texts) else None
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return None
    finally:
        if own:
            await client.aclose()
