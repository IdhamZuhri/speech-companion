# Speech Companion

A local, free voice companion for **speaking practice**, **thinking out loud**, and a personal **mentor** that remembers you.

You speak → Parakeet (built in, on your PC) writes down exactly what you said → Qwen (via Ollama) replies → the reply appears as a chat bubble and is read aloud by Kokoro.

## Run

Double-click `start.bat`. On first run it sets up Python packages and downloads the voice model (~340 MB) and the speech-to-text model (~500 MB download, ~630 MB on disk). Then it opens http://localhost:8765.

1. Click **Click to start**. This lets the browser play sound.
2. Pick a mode at the top: **Practice** (speaking practice), **Think** (thinking out loud) or **Mentor**.
3. **Tap `Right Ctrl`** (or the 🎤 button) and just talk. The first time, the browser asks for microphone access.
   - When you finish, the companion replies on its own, then **listens again**, so the conversation keeps going hands-free.
   - **Pausing to think is fine.** It decides by how finished your words sound: after a full sentence it replies soon, but if you stop on a word like *and*, *because* or *the*, it waits much longer. A ring fills around the mic just before it replies. Keep talking and the ring resets.
   - **Tap again** to get the reply right away. Tapping before you've said anything, or pressing `Esc`, stops listening. It also stops by itself after 60 seconds of silence.
   - **Hold** `Right Ctrl` instead for push-to-talk: it sends when you release.
4. You can also type and press **Enter**. Text you type is never sent automatically.

The mic is off while the companion speaks, so it never hears itself. Tap to interrupt it.
A small voice detector (Silero VAD) tells your voice from fan, typing and room noise, so it knows when you've stopped even on a loud laptop.

**Stop** cuts the voice off. The **play** button on a reply replays it. **New** clears the conversation.

### Extras
- **Role-play** (Speaking practice): pick a real situation on the start screen: *Meeting someone new*, *Ordering food*, *Travel & directions*, *Job interview*, *Work meeting* or *Phone call for help*. The companion speaks first, in character. Edit or add situations in `SCENARIOS` in `llm.py`.
- **Settings** (sliders icon): the voice (press play to hear each one), voice speed, pause between phrases, correction strength, and **Wait before replying**. For corrections, *Off* means none, *Gentle* means at most one per reply, and *Coach* means up to three, each with a reason. For waiting, *Quick*, *Normal* or *Patient* (the default) sets how long it waits through your pauses. Settings are remembered in your browser.
- **Session recap** (sparkle icon): a short summary of the session. In practice mode it covers what went well, mistakes to watch, useful phrases and next time. In think mode it covers the main idea, assumptions, open questions and the next step.

### Speech-to-text
- **Model:** NVIDIA Parakeet 0.6B (English), the same model OpenWhispr offers. It runs through sherpa-onnx on the CPU, takes about 1 s per 10 s of speech, and leaves the GPU free for Qwen.
- **Word for word:** nothing cleans up or corrects the transcript, so in Speaking practice the companion hears your real mistakes.
- **Fast:** speech is transcribed while you talk. At each pause, the part so far is sent, so when you release only the last few words are left.
- **Accuracy:** the mic is recorded raw (no browser noise suppression). Half a second from before your press is kept, so your first word isn't cut off.
- **English only.** Words in other languages will come out wrong.
- **Dictation apps still work:** OpenWhispr or any app that pastes into the chat box is still sent automatically. If you use one in practice mode, turn off its AI cleanup.

## Mentor

The third mode is a personal mentor that **remembers you**. Bring it anything: career, study, business, health, English or habits. It gives concrete options and says which it would pick. It points out patterns that hold you back, with evidence, and follows up on what you said you'd do.

- **Check in** (on the Mentor start screen): the mentor speaks first and asks about your open commitments.
- **Memory** (the Memory button, Mentor mode only) has four tabs:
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
- A microphone. Speech-to-text is built in, so no other app is needed.

## Parts

| File | Role |
|---|---|
| `server.py` | FastAPI server and WebSocket; streams reply text and voice to the browser |
| `llm.py` | Ollama streaming client and the two mode prompts (edit wording here) |
| `tts.py` | Kokoro voice (kokoro-onnx, CPU) |
| `stt.py` | Parakeet speech-to-text and Silero voice detection (sherpa-onnx, CPU); `/api/transcribe` and the `/ws` mic stream in `server.py` |
| `text.py` | Sentence splitting and markdown/emoji cleanup before speaking |
| `mentor/` | Mentor memory: SQLite store, search, context, background learning, Memory API |
| `static/` | Chat page |

## Tests

```
.venv\Scripts\python -m pytest
```
