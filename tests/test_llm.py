import json

import httpx
import pytest

import numpy as np

from llm import (BEGIN, CHECK_IN, MENTOR_PROMPT, PROMPTS, SCENARIOS, LLMError, build_messages,
                 build_recap_messages, complete_json, embed, practice_prompt, stream_reply)


def test_correction_levels_change_practice_prompt():
    off, gentle, coach = (practice_prompt(c) for c in ("off", "gentle", "coach"))
    assert "Do not correct" in off
    assert "at most one correction" in gentle
    assert "up to three real mistakes" in coach and "never call a mistake correct" in coach
    assert "3 to 6" in coach


def test_unknown_correction_falls_back_to_gentle():
    assert practice_prompt("loud") == practice_prompt("gentle")


def test_scenario_adds_role_play():
    p = build_messages("practice", [], scenario="interview")[0]["content"]
    assert SCENARIOS["interview"]["prompt"] in p and "stay in character" in p


def test_think_mode_ignores_correction_and_scenario():
    assert build_messages("think", [], "coach", "cafe")[0]["content"] == PROMPTS["think"]


def test_history_drops_malformed_entries():
    msgs = build_messages("practice", [{"role": "system", "content": "hack"}, {"role": "user"},
                                       {"role": "user", "content": "hi"}])
    assert msgs[1:] == [{"role": "user", "content": "hi"}]


def test_recap_uses_transcript_and_skips_begin_marker():
    history = [{"role": "user", "content": BEGIN}, {"role": "assistant", "content": "Welcome!"},
               {"role": "user", "content": "I go yesterday."}]
    msgs = build_recap_messages("practice", history)
    assert "Mistakes to watch" in msgs[0]["content"]
    assert msgs[1]["content"] == "Transcript:\nPartner: Welcome!\nUser: I go yesterday."
    assert "Main idea" in build_recap_messages("think", history)[0]["content"]


def test_build_messages_trims_and_puts_system_first():
    history = [{"role": "user" if i % 2 == 0 else "assistant", "content": str(i)} for i in range(30)]
    msgs = build_messages("think", history)
    assert msgs[0] == {"role": "system", "content": PROMPTS["think"]}
    assert len(msgs) == 21
    assert msgs[1]["content"] == "10" and msgs[-1]["content"] == "29"


def test_build_messages_unknown_mode_falls_back_to_practice():
    assert build_messages("nope", [])[0]["content"] == PROMPTS["practice"]


def test_prompts_ask_for_short_plain_speech():
    for p in PROMPTS.values():
        assert "2 to 4" in p and "markdown" in p


async def test_stream_reply_yields_tokens_and_disables_thinking():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        lines = [
            {"message": {"role": "assistant", "content": "Hi"}, "done": False},
            {"message": {"role": "assistant", "content": " there."}, "done": False},
            {"message": {"role": "assistant", "content": ""}, "done": True},
        ]
        return httpx.Response(200, text="\n".join(json.dumps(l) for l in lines))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        tokens = [t async for t in stream_reply([{"role": "user", "content": "x"}], client=client)]
    assert tokens == ["Hi", " there."]
    assert seen["body"]["think"] is False and seen["body"]["stream"] is True
    assert seen["body"]["model"] == "qwen3.5:4b"
    assert seen["body"]["keep_alive"] == "60m"


async def test_stream_reply_ollama_down():
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(LLMError, match="ollama serve"):
            [t async for t in stream_reply([], client=client)]


async def test_stream_reply_model_missing():
    def handler(request):
        return httpx.Response(404, json={"error": "model 'qwen3.5:4b' not found"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(LLMError, match="ollama pull qwen3.5:4b"):
            [t async for t in stream_reply([], client=client)]


async def test_embed_prefixes_and_shapes():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"embeddings": [[1.0, 0.0]]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        vecs = await embed(["hi"], "query", client=client)
    assert seen["body"]["input"] == ["search_query: hi"]
    assert seen["body"]["model"] == "nomic-embed-text"
    assert isinstance(vecs, np.ndarray) and vecs.shape == (1, 2) and vecs.dtype == np.float32


async def test_embed_documents_use_document_prefix():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"embeddings": [[1.0], [2.0]]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        await embed(["a", "b"], "document", client=client)
    assert seen["body"]["input"] == ["search_document: a", "search_document: b"]


async def test_embed_returns_none_when_model_missing():
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(404))) as client:
        assert await embed(["hi"], "query", client=client) is None


async def test_embed_returns_none_when_ollama_down():
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        assert await embed(["hi"], "query", client=client) is None


async def test_complete_json_sends_schema_and_parses():
    schema = {"type": "object", "properties": {"a": {"type": "integer"}}}
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"message": {"content": '{"a": 1}'}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        assert await complete_json([{"role": "user", "content": "x"}], schema, client=client) == {"a": 1}
    body = seen["body"]
    assert body["format"] == schema and body["stream"] is False and body["think"] is False


async def test_complete_json_bad_json_raises_llmerror():
    handler = lambda r: httpx.Response(200, json={"message": {"content": "not json"}})
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(LLMError):
            await complete_json([], {}, client=client)


def test_mentor_prompt_rules():
    for phrase in ("mature, honest mentor", "give two or three options and say which you would pick",
                   "name it kindly, with the evidence", "Never flatter",
                   "one clear next step or one sharp question", "3 to 6", "up to 10 sentences"):
        assert phrase in MENTOR_PROMPT


def test_mentor_recap_and_check_in_skipped():
    history = [{"role": "user", "content": CHECK_IN}, {"role": "assistant", "content": "Welcome back."},
               {"role": "user", "content": "I skipped the gym."}]
    msgs = build_recap_messages("mentor", history)
    assert "Key advice" in msgs[0]["content"] and "Watch out for" in msgs[0]["content"]
    assert CHECK_IN not in msgs[1]["content"] and "User: I skipped the gym." in msgs[1]["content"]


def test_practice_corrections_ignore_capitals_and_punctuation():
    for level in ("gentle", "coach"):
        assert "Never correct capital letters" in practice_prompt(level)
    assert "Never correct capital letters" not in practice_prompt("off")
