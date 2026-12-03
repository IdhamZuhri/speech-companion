"""Text helpers: make LLM output speakable and split a token stream into sentences."""
import re

_EMOJI = re.compile(
    "["
    "\U0001F000-\U0001FAFF"  # symbols, pictographs, emoticons, transport, etc.
    "\U00002600-\U000027BF"  # misc symbols, dingbats
    "\U0000FE0F\U0000200D"   # variation selector, zero-width joiner
    "]+"
)
_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_LIST_MARKER = re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+", re.MULTILINE)
_HEADING = re.compile(r"^\s*#+\s*", re.MULTILINE)
_MARKUP = re.compile(r"[*_`~]+")


def clean_for_speech(text: str) -> str:
    """Strip markdown, list markers and emoji so the voice reads plain words."""
    text = _LINK.sub(r"\1", text)
    text = _HEADING.sub("", text)
    text = _LIST_MARKER.sub("", text)
    text = _MARKUP.sub("", text)
    text = _EMOJI.sub("", text)
    return " ".join(text.split())


_ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "st", "prof", "sr", "jr", "vs", "etc", "e.g", "i.e", "approx"}
# End punctuation, optional closing quotes/brackets, then whitespace (or newline anywhere).
_BOUNDARY = re.compile(r"[.!?]+[\"'”’)\]]*(?=\s)|\n")


LONG_SENTENCE_CHARS = 80
MIN_CLAUSE_CHARS = 30
FIRST_CLAUSE_CHARS = 12  # first chunk of a reply: break at the first clause this long
_CLAUSE = re.compile(r"[,;:](?= )")


class SentenceSplitter:
    """Feed streamed text chunks; get back sentences as soon as they are complete."""

    def __init__(self) -> None:
        self._buf = ""
        self._emitted = 0

    def feed(self, chunk: str) -> list[str]:
        self._buf += chunk
        out: list[str] = []
        start = 0
        for m in _BOUNDARY.finditer(self._buf):
            if m.group() != "\n" and self._is_abbreviation(self._buf[start:m.start()]):
                continue
            sentence = self._buf[start:m.end()].strip()
            if sentence:
                out.append(sentence)
            start = m.end()
        self._buf = self._buf[start:]
        # Sentence still open. Speak up to a clause break early so the voice starts sooner:
        # the very first chunk of a reply breaks at its first decent clause, later ones only when long.
        first = not out and not self._emitted
        if first or len(self._buf) >= LONG_SENTENCE_CHARS:
            min_chars = FIRST_CLAUSE_CHARS if first else MIN_CLAUSE_CHARS
            cuts = [m.start() for m in _CLAUSE.finditer(self._buf) if m.start() >= min_chars]
            if cuts:
                cut = cuts[0] if first else cuts[-1]
                out.append(self._buf[:cut + 1].strip())
                self._buf = self._buf[cut + 2:]
        self._emitted += len(out)
        return out

    def flush(self) -> list[str]:
        rest, self._buf = self._buf.strip(), ""
        return [rest] if rest else []

    @staticmethod
    def _is_abbreviation(before: str) -> bool:
        words = before.split()
        return bool(words) and words[-1].lower().rstrip(".") in _ABBREVIATIONS
