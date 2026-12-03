# Speech Companion

A local, free voice companion for **speaking practice** and **thinking out loud**.

You speak → OpenWhispr types your words into the chat → Qwen (via Ollama) replies → the reply appears as a chat bubble and is read aloud by Kokoro.

## Run

Double-click `start.bat`. On first run it sets up Python packages and downloads the voice model (~340 MB). Then it opens http://localhost:8765.

1. Click **Click to start**. This lets the browser play sound.
2. Pick a mode: **Speaking practice** or **Thinking out loud**.
3. Use your OpenWhispr hotkey and speak. The text lands in the chat box and is sent automatically about 0.8 s after it stops arriving.
4. You can also type and press **Enter**. Text you type is never sent automatically.

**Stop** cuts the voice off. **🔊** replays a reply. **New** clears the conversation.

## Requirements

- Ollama with `qwen3.5:4b` (`ollama pull qwen3.5:4b`).
- Python 3.12.
- OpenWhispr for speech-to-text, set to paste into the focused window.

## Parts

| File | Role |
|---|---|
| `server.py` | FastAPI server and WebSocket; streams reply text and voice to the browser |
| `llm.py` | Ollama streaming client and the two mode prompts (edit wording here) |
| `tts.py` | Kokoro voice (kokoro-onnx, CPU) |
| `text.py` | Sentence splitting and markdown/emoji cleanup before speaking |
| `static/` | Chat page |

## Tests

```
.venv\Scripts\python -m pytest
```
