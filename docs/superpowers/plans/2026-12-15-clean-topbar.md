# Clean Top Bar Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Shrink the top bar to short mode tabs plus Recap, Memory (Mentor only, text), New and Settings, with Voice moved inside Settings.

**Architecture:** Pure front-end change in `static/index.html`, `static/style.css`, `static/app.js`. Markup is pinned by a new pytest that parses `static/index.html`; behaviour is checked by running the app in a browser.

**Tech Stack:** Vanilla HTML/CSS/JS served by FastAPI; pytest with stdlib `html.parser`.

**Spec:** `docs/superpowers/specs/2026-12-15-clean-topbar-design.md`

## Global Constraints
- No emoji anywhere in UI files (`static/*.html|css|js`). Line icons or plain words only.
- No new dependencies.
- Saved settings in `localStorage` (`voice`, speed, pause, correction, patience, mic) keep working unchanged.
- Mode switching stays one click; Right Ctrl / Esc shortcuts unchanged.
- Top bar order: brand · tabs · Recap · Memory (Mentor only) · New · Settings.

## Review Focus
1. Escape while the voice list is open inside Settings should close only the list, not the whole Settings panel. (Task 2, manual check 4)
2. Choosing a voice inside Settings should keep Settings open and return focus to the Voice button, not jump to the chat input. (Task 2, manual check 3)
3. Clicking a sample play button inside Settings must not close Settings (document click handlers). (Task 2, manual check 2)
4. Switching from Mentor to another mode while Memory is open still closes Memory, and the Memory button disappears. (Task 1, manual check 2)
5. Narrow window (~400 px): tabs, Recap, New, Settings fit without overlap; the Settings panel stays on screen. (Task 2, manual check 5)

---

### Task 1: Short tabs and the text Memory button

**Files:**
- Create: `tests/test_page_markup.py`
- Modify: `static/index.html` (sprite: remove `#i-brain`; `.modes` buttons; `#memory-btn`; actions order)
- Modify: `static/style.css` (`.modes` long/short rules lines ~115 and ~455-458; new `.text-btn`)
- Modify: `README.md` line 43; `.gitignore`

**Interfaces:**
- Produces: `tests/test_page_markup.py` with helpers `by_id(id) -> dict`, `ancestors(id) -> list[str]`, `button_text(id) -> str`, `tab_texts()`, `tab_titles()`, `action_ids()` (ids of buttons that are direct children of `.actions`), all built on one parse of `static/index.html`.

- [ ] **Step 1: Write the failing tests** in `tests/test_page_markup.py`. Parse `ROOT / "static" / "index.html"` (import `ROOT` from `server`) with `html.parser.HTMLParser`, recording each start tag, its attrs and the ids of its open ancestors, plus the text inside each button.

```python
def test_mode_tabs_use_short_labels():
    assert tab_texts() == ["Practice", "Think", "Mentor"]
    assert tab_titles() == ["Speaking practice", "Thinking out loud", "Mentor"]  # title and aria-label

def test_memory_button_is_text_and_mentor_only():
    btn = by_id("memory-btn")
    assert "mentor-only" in btn["class"] and button_text("memory-btn") == "Memory"
    assert "i-brain" not in INDEX

def test_ui_files_have_no_emoji():
    for f in ["index.html", "style.css", "app.js", "companion.js"]:
        text = (ROOT / "static" / f).read_text(encoding="utf-8")
        assert not re.search(r"[\U0001F300-\U0001FAFF☀-➿]", text), f
```

- [ ] **Step 2: Run** `.venv\Scripts\python -m pytest tests/test_page_markup.py -v`. Expected: the first two FAIL; the emoji test may pass already (keep it as a guard; if it fails, replace the emoji found with words).

- [ ] **Step 3: Implement.**
  - Tabs: each `.modes button` contains only the short word; add `title` and `aria-label` with the long name. Delete the `.long`/`.short` spans and their CSS rules.
  - Memory: `<button id="memory-btn" class="text-btn mentor-only" ...>Memory</button>` (keep `aria-expanded`, `aria-controls`, title "What your mentor remembers"). `.text-btn`: 40px tall pill, `padding: 0 14px`, 13.5px/500, same surface, hairline, muted colour, hover and `[aria-expanded="true"]` states as `.icon-btn`.
  - Delete the `#i-brain` symbol. Reorder actions to Recap, Memory, New, Settings (the Voice button stays for now; Task 2 removes it).
  - README line 43: "**Memory** (the Memory button, Mentor mode only)". Line 23: replace the speaker emoji with "The play button". Add `.superpowers/` to `.gitignore`.

- [ ] **Step 4: Run** `.venv\Scripts\python -m pytest -q`. Expected: all pass.

- [ ] **Step 5: Manual check** (start with `start.bat`, open http://localhost:8765):
  1. Tabs read Practice / Think / Mentor; the gold thumb slides under the clicked tab and fits it.
  2. In Mentor, "Memory" appears and opens the panel; switch to Think with Memory open: panel closes, button hides.

- [ ] **Step 6: Commit** `git add tests/test_page_markup.py static/ README.md .gitignore docs/superpowers` then `git commit -m "Shorten mode tabs and make Memory a text button"`.

### Task 2: Voice moves into Settings

**Files:**
- Modify: `static/index.html` (move `#voice-btn` + `#voice-menu` into `#settings` as the first `.field`)
- Modify: `static/style.css` (`.panel.voice-menu` lines ~137-141, `.select` voice rules, responsive block ~437-460)
- Modify: `static/app.js` (`openVoiceMenu`, `chooseVoice`, voice-menu keydown, lines ~868-912; settings handlers ~696-704)
- Modify: `tests/test_page_markup.py`; `README.md` line 27

**Interfaces:**
- Consumes: `by_id`, `ancestors`, `action_ids` from Task 1; add `first_field_label_in(id) -> str`.
- Keeps: element ids `voice-btn`, `voice-menu`, `voice-name`, `voice-tag` and functions `openVoiceMenu(open, refocus)`, `chooseVoice(v)`, `buildVoiceMenu`, `playSample` (same names, adjusted behaviour).

- [ ] **Step 1: Write the failing test** 

```python
def test_voice_picker_lives_in_settings():
    assert "settings" in ancestors("voice-btn") and "settings" in ancestors("voice-menu")
    assert first_field_label_in("settings") == "Voice"

def test_topbar_action_order():
    assert action_ids() == ["recap", "memory-btn", "new", "settings-btn"]
```

- [ ] **Step 2: Run** `.venv\Scripts\python -m pytest tests/test_page_markup.py -v`. Expected: both FAIL (voice button is still in `.actions`).

- [ ] **Step 3: Implement.**
  - Markup: first field in `#settings` is `.field.voice-field` with a `.field-head` label "Voice" and, below it, the existing `#voice-btn` (full width, label then tag then chevron; drop the wave icon) followed by `#voice-menu` (`role="listbox"`, `hidden`).
  - CSS: inside Settings the list is in-flow, not floating: `position: static`, no own panel chrome or pop animation, `margin-top: 8px`, `max-height: 260px`, `overflow-y: auto`. Remove the `right: 150px` / `right: 0` rules and the narrow-screen voice-tag hiding. Keep tabs on the top row at widths >= 421px; below that they wrap under the brand as today.
  - JS: `openVoiceMenu(true)` no longer calls `openPanel(false)`. Closing after a choice focuses `voiceBtn`, not `input`. In the voice-menu keydown, Escape and Tab call `e.stopPropagation()` so the Settings Escape handler does not fire. `voiceBtn` and `voiceMenu` clicks keep `stopPropagation`; check the Settings "click outside" handler still treats them as inside (they are now inside `panel`). Closing Settings also closes the voice list.
  - README line 27: Settings list starts with "voice (with a sample of each)".

- [ ] **Step 4: Run** `.venv\Scripts\python -m pytest -q`. Expected: all pass.

- [ ] **Step 5: Manual check** in the running app:
  1. Settings opens with Voice first, showing the current voice and US/UK tag. A voice saved before the change is still selected after reload.
  2. Open the list, press a sample play button: the sample plays and Settings stays open.
  3. Choose a voice: list closes, Settings stays open, focus is on the Voice button; next reply uses the new voice.
  4. Open the list, press Esc: only the list closes. Press Esc again: Settings closes.
  5. Resize to ~400 px wide: top bar fits without overlap, Settings panel and voice list stay on screen and scroll.

- [ ] **Step 6: Commit** `git add static/ tests/test_page_markup.py README.md` then `git commit -m "Move voice picker into Settings"`.
