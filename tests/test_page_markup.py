"""Checks on the page markup: the top bar layout and the no-emoji rule."""
import re
from html.parser import HTMLParser

from server import ROOT

INDEX = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
VOID = {"meta", "link", "input", "br", "img", "hr", "use", "path", "rect", "circle", "source"}


class _Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.stack: list[dict] = []  # open elements
        self.elements: list[dict] = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        el = {"tag": tag, "attrs": a, "class": (a.get("class") or "").split(), "text": "",
              "ancestors": [e["attrs"].get("id") for e in self.stack if e["attrs"].get("id")],
              "parent": self.stack[-1] if self.stack else None}
        self.elements.append(el)
        if tag not in VOID:
            self.stack.append(el)

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in VOID:
            self.stack.pop()

    def handle_endtag(self, tag):
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i]["tag"] == tag:
                del self.stack[i:]
                break

    def handle_data(self, data):
        for el in self.stack:
            el["text"] += data


_page = _Page()
_page.feed(INDEX)
ELEMENTS = _page.elements


def by_id(id_: str) -> dict:
    return next(e for e in ELEMENTS if e["attrs"].get("id") == id_)


def ancestors(id_: str) -> list[str]:
    return by_id(id_)["ancestors"]


def button_text(id_: str) -> str:
    return " ".join(by_id(id_)["text"].split())


def _tabs() -> list[dict]:
    return [e for e in ELEMENTS if e["tag"] == "button" and e["parent"] and "modes" in e["parent"]["class"]]


def tab_texts() -> list[str]:
    return [" ".join(e["text"].split()) for e in _tabs()]


def tab_titles() -> list[str]:
    return [e["attrs"].get("title") for e in _tabs()]


def tab_labels() -> list[str]:
    return [e["attrs"].get("aria-label") for e in _tabs()]


def action_ids() -> list[str]:
    return [e["attrs"]["id"] for e in ELEMENTS
            if e["tag"] == "button" and e["parent"] and "actions" in e["parent"]["class"]]


def first_field_label_in(id_: str) -> str:
    field = next(e for e in ELEMENTS if "field" in e["class"] and e["parent"] is by_id(id_))
    head = next(e for e in ELEMENTS if "field-head" in e["class"] and e["parent"] is field)
    label = next(e for e in ELEMENTS if e["parent"] is head)
    return label["text"].strip()


def test_mode_tabs_use_short_labels():
    assert tab_texts() == ["Practice", "Think", "Mentor"]
    assert tab_titles() == ["Speaking practice", "Thinking out loud", "Mentor"]
    assert tab_labels() == ["Speaking practice", "Thinking out loud", "Mentor"]


def test_memory_button_is_text_and_mentor_only():
    btn = by_id("memory-btn")
    assert "mentor-only" in btn["class"] and button_text("memory-btn") == "Memory"
    assert "i-brain" not in INDEX


def test_ui_files_have_no_emoji():
    for f in ["index.html", "style.css", "app.js", "companion.js"]:
        text = (ROOT / "static" / f).read_text(encoding="utf-8")
        assert not re.search(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]", text), f


def test_voice_picker_lives_in_settings():
    assert "settings" in ancestors("voice-btn") and "settings" in ancestors("voice-menu")
    assert first_field_label_in("settings") == "Voice"


def test_topbar_action_order():
    assert action_ids() == ["recap", "memory-btn", "new", "settings-btn"]
