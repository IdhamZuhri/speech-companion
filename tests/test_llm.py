import json

import httpx
import pytest

from llm import PROMPTS, LLMError, build_messages, stream_reply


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
