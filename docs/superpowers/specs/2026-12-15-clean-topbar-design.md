# Clean top bar: design

## Why
The top bar has 8 controls (three long mode tabs, Voice, Recap, Memory, Settings, New) competing for
attention. The user wants the page to look cleaner. Notes/Obsidian integration was discussed and
deliberately postponed.

## Goals
- A calmer top bar with fewer, smaller controls.
- Switching mode stays one click.
- No emoji anywhere in the UI: thin line icons or plain words only.

## Non-goals
- No change to the welcome-screen cards, chat, input bar, or how any mode behaves.
- No change to saved settings (localStorage) or keyboard shortcuts.

## Approaches considered (picked in mockups)
- **A. One mode switcher + one menu (3 controls).** Calmest, but switching mode takes 2 clicks.
- **B. Keep the tabs, shorten them, move the rest (picked).** One-click switching, smaller bar.
- **C. Choose the companion on the welcome screen (2 controls).** Cleanest mid-conversation, but
  turns the modes into separate rooms.

The user picked **B**.

## Design
Top bar: `brand` · `[ Practice | Think | Mentor ]` · `Recap` `Memory (Mentor only)` `New` `Settings`

- **Tab labels** become Practice, Think, Mentor at every width. The long names ("Speaking practice",
  "Thinking out loud") stay as each tab's tooltip and accessible name. (Builder's call: the welcome
  headings never contained the long names, so nothing is added there; adding text would undo the cleanup.)
- **Voice moves into Settings** as the first field: a "Voice" row whose button shows the current voice
  and accent tag (e.g. Heart · US) and opens the existing voice list (groups, check mark, sample play
  button, keyboard navigation), now inside the Settings panel.
- **Memory** (user choice): stays visible only in Mentor mode, as a small **text button "Memory"**
  instead of the brain icon. Same panel and behaviour as today.
- **Right-side order:** Recap, Memory (Mentor only), New, Settings.

## Builder's calls
- Remove the brain icon from the SVG sprite if nothing else uses it.
- With shorter tabs, the narrow-screen layout keeps tabs on the same row as the buttons where they fit;
  wrapping under the brand is still the fallback on very narrow windows.
- Add `.superpowers/` (mockup files) to `.gitignore`.
- Update the README sentences that mention the brain icon and the Voice control.
