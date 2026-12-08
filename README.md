# Speech Companion

A local, free voice companion for **speaking practice**, **thinking out loud**, and a personal **mentor** that remembers you.

You speak → OpenWhispr types your words into the chat → Qwen (via Ollama) replies → the reply appears as a chat bubble and is read aloud by Kokoro.

## Run

Double-click `start.bat`. On first run it sets up Python packages and downloads the voice model (~340 MB). Then it opens http://localhost:8765.

1. Click **Click to start**. This lets the browser play sound.
2. Pick a mode: **Speaking practice**, **Thinking out loud** or **Mentor**.
3. Use your OpenWhispr hotkey and speak. The text lands in the chat box and is sent automatically about 0.8 s after it stops arriving.
4. You can also type and press **Enter**. Text you type is never sent automatically.

**Stop** cuts the voice off. **🔊** replays a reply. **New** clears the conversation.

### Extras
- **Role-play** (Speaking practice): pick a real situation on the start screen: *Meeting someone new*, *Ordering food*, *Travel & directions*, *Job interview*, *Work meeting* or *Phone call for help*. The companion speaks first, in character. Edit or add situations in `SCENARIOS` in `llm.py`.
- **Settings** (sliders icon): voice speed, pause between phrases, and correction strength. *Off* means no corrections, *Gentle* means at most one per reply, and *Coach* means up to three, each with a reason. Settings are remembered in your browser.
- **Session recap** (sparkle icon): a short summary of the session. In practice mode it covers what went well, mistakes to watch, useful phrases and next time. In think mode it covers the main idea, assumptions, open questions and the next step.

**Tip:** turn off OpenWhispr's AI cleanup while practising, so the companion hears your real mistakes.

## Mentor

The third mode is a personal mentor that **remembers you**. Bring it anything: career, study, business, health, English or habits. It gives concrete options and says which it would pick. It points out patterns that hold you back, with evidence, and follows up on what you said you'd do.

- **Check in** (on the Mentor start screen): the mentor speaks first and asks about your open commitments.
- **Memory** (brain icon, Mentor mode only) has four tabs:
  - **Profile:** who you are, your goals, your current focus, and how you like to be spoken to. The mentor reads this before every reply.
  - **Growth:** patterns it has noticed, marked as noticed, improving or resolved.
  - **Commitments:** things you said you'd do.
  - **Notes:** everything else it learned.

  You can edit or delete anything.
- **How it learns:** after a session ends (New, switching mode, closing the tab, or 10 minutes idle), it reviews the conversation in the background and saves what matters. It never makes a reply wait.
- **How it stays fast:** each reply reads only a small, fixed slice of memory, about 1,000 words: your profile, top patterns, open commitments and the 5 most relevant notes. Old session notes are merged into monthly summaries.
- **Where your data lives:** `data/mentor.db`, a single SQLite file. It is never uploaded and is kept out of git. Copy the file to back it up.
- **Only for the Mentor:** Speaking practice and Thinking out loud store nothing.
- **Memory search model:** `start.bat` downloads `nomic-embed-text` (~274 MB, one time) so the mentor can find memories by meaning, not just exact words. Without it, word search still works.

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
| `mentor/` | Mentor memory: SQLite store, search, context, background learning, Memory API |
| `static/` | Chat page |

## Tests

```
.venv\Scripts\python -m pytest
```
