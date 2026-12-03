# Speech Companion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Local browser chat companion: dictated text in → Qwen (Ollama) reply streamed as a bubble → reply spoken with Kokoro sentence by sentence.

**Architecture:** FastAPI server with one WebSocket `/ws`. Server streams Ollama tokens to the browser, splits them into sentences, synthesizes each with kokoro-onnx on CPU, and sends numbered WAV chunks. Browser plays the chunks in order.

**Tech Stack:** Python 3.12, FastAPI, uvicorn, httpx, kokoro-onnx, soundfile, numpy, pytest; vanilla HTML/JS/CSS.

**Spec:** `docs/superpowers/specs/2026-12-03-speech-companion-design.md`

## Global Constraints

- Fully local: Ollama at `http://localhost:11434`, model `qwen3.5:4b`, `think: false`, `stream: true`.
- Kokoro via `kokoro-onnx`, CPU only, model files in `models/` (`kokoro-v1.0.onnx`, `voices-v1.0.bin`), default voice `af_heart`, lang `en-us`.
- Server on `http://localhost:8765`.
- Replies: plain spoken English, 2–4 short sentences, no markdown/lists/emoji.
- History sent to the LLM: last 20 messages.
- Auto-send: paste (or a burst of >15 chars within 100 ms), then 800 ms quiet → send. Manual typing sends on Enter.
- Project venv at `.venv`; run everything with `.venv\Scripts\python`.

## Review Focus

1. Ollama not running / model missing → a clear status message in the UI with the fix command, and the server doesn't crash. (Task 2 test: `test_stream_reply_ollama_down`)
2. A new message sent while the previous reply is still streaming/speaking → old audio stops and the old reply is cancelled. Chunks from the old turn are never played. (Task 3: every message carries `turn` id; client drops stale turns.)
3. Model output containing markdown, emoji or numbered lists → spoken text is clean. (Task 1 test: `test_clean_for_speech_*`)
4. Abbreviations/decimals ("Mr. Smith", "3.5") don't split sentences early. (Task 1 test: `test_splitter_abbrev_decimal`)
5. A final sentence with no closing punctuation still gets spoken. (Task 1 test: `test_splitter_flush`)

---

### Task 1: Text processing (`text.py`)

**Files:** Create `text.py`, `tests/test_text.py`, `requirements.txt`

**Interfaces — Produces:**
- `clean_for_speech(text: str) -> str` removes markdown (`*`, `_`, `#`, backticks, `[x](url)` → `x`), emoji, and leading list markers, and collapses whitespace.
- `class SentenceSplitter: feed(chunk: str) -> list[str]` (completed sentences) and `flush() -> list[str]` (remainder, if not blank).

- [ ] Tests: `clean_for_speech("**Great** job! 😊")=="Great job!"`. `"1. First\n- Second"` → `"First Second"`. `"[link](http://x)"` → `"link"`. Splitter: feeding `"Hello there. How"` then `" are you?"` yields `["Hello there."]` then `["How are you?"]`. `"Mr. Smith has 3.5 apples. Ok."` yields `["Mr. Smith has 3.5 apples."]` and flush gives `["Ok."]`. Flush of `"no punctuation"` gives `["no punctuation"]`.
- [ ] Run `pytest tests/test_text.py` → FAIL, then implement, then PASS.

### Task 2: LLM client (`llm.py`)

**Interfaces — Produces:**
- `PROMPTS: dict[str, str]` with keys `"practice"` and `"think"` (wording per spec §5.3).
- `build_messages(mode: str, history: list[dict]) -> list[dict]` returns the system prompt plus the last 20 history items. An unknown mode falls back to `"practice"`.
- `async stream_reply(messages: list[dict], client: httpx.AsyncClient | None = None) -> AsyncIterator[str]` yields content tokens. It raises `LLMError(msg)` with a human fix hint when it can't connect (`ollama serve`) or the model is missing (`ollama pull qwen3.5:4b`).

- [ ] Tests: `build_messages` trims to 20 and puts the system prompt first. With `httpx.MockTransport` returning NDJSON lines, `stream_reply` yields tokens in order and sends `think: false`. A connect error raises `LLMError` containing `ollama serve` (`test_stream_reply_ollama_down`).

### Task 3: TTS + server (`tts.py`, `server.py`)

**Interfaces — Produces:**
- `class TTS: __init__(model_dir: Path)`, `voices() -> list[str]` (English: `a*`/`b*` prefixes), `synth_wav(text: str, voice: str) -> bytes`. It warms up at init and raises `FileNotFoundError` with the download command if model files are missing.
- WebSocket protocol, client → server: `{"type":"chat","turn":int,"mode":str,"voice":str,"history":[{role,content}]}` and `{"type":"stop"}`. Server → client: `{"type":"token","turn","text"}`, `{"type":"audio","turn","seq","wav":base64}`, `{"type":"done","turn"}`, `{"type":"error","turn","message"}`.
- `GET /api/voices` returns the voice list. Static files are served from `static/`.
- A new `chat` or `stop` cancels the running turn task. TTS runs in a thread (`asyncio.to_thread`) so tokens keep flowing, and audio for a sentence is sent in order.

- [ ] `scripts/download_models.py` downloads the two files from the kokoro-onnx GitHub release `model-files-v1.0`.
- [ ] Smoke test: start the server, connect a WebSocket client script, and send a chat. Expect tokens, ≥1 audio chunk and `done`.

### Task 4: Front end (`static/`)

- [ ] `index.html`/`style.css`/`app.js` per spec §5.4 layout: mode toggle, voice dropdown, New conversation, bubbles, 🔊 replay (re-plays that message's stored chunks), Stop, and status line. The input keeps focus.
- [ ] Auto-send logic per Global Constraints. The audio queue uses Web Audio (`decodeAudioData`) and plays chunks sequentially. Chunks whose `turn` isn't the current turn are dropped.
- [ ] Manual check in the browser: send typed text, paste text (it auto-sends), Stop mid-reply.

### Task 5: Launcher

- [ ] `start.bat`: create `.venv` + install requirements if missing, download models if missing, start `ollama serve` if `:11434` isn't reachable, run `uvicorn server:app --port 8765`, and open the browser.
- [ ] `README.md`: how to run, and the OpenWhispr tip (focus the chat box).
