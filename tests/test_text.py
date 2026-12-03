from text import SentenceSplitter, clean_for_speech


def test_clean_for_speech_markdown_and_emoji():
    assert clean_for_speech("**Great** job! 😊") == "Great job!"


def test_clean_for_speech_lists():
    assert clean_for_speech("1. First\n- Second") == "First Second"


def test_clean_for_speech_links_and_code():
    assert clean_for_speech("See [link](http://x) and `code`") == "See link and code"


def test_clean_for_speech_headings_underscores():
    assert clean_for_speech("## Title\n_nice_ work") == "Title nice work"


def test_splitter_across_chunks():
    s = SentenceSplitter()
    assert s.feed("Hello there. How") == ["Hello there."]
    assert s.feed(" are you? ") == ["How are you?"]
    assert s.flush() == []


def test_splitter_abbrev_decimal():
    s = SentenceSplitter()
    assert s.feed("Mr. Smith has 3.5 apples. Ok.") == ["Mr. Smith has 3.5 apples."]
    assert s.flush() == ["Ok."]


def test_splitter_flush():
    s = SentenceSplitter()
    assert s.feed("no punctuation") == []
    assert s.flush() == ["no punctuation"]
    assert s.flush() == []


def test_splitter_long_sentence_breaks_at_comma():
    s = SentenceSplitter()
    long = "That sounds like a really practical way to turn an idea into something real, and I wonder"
    assert s.feed(long) == ["That sounds like a really practical way to turn an idea into something real,"]


def test_splitter_short_sentence_keeps_comma():
    s = SentenceSplitter()
    s.feed("Done. ")  # first chunk already spoken
    assert s.feed("Well, yes, I think") == []


def test_splitter_first_chunk_breaks_at_early_comma():
    s = SentenceSplitter()
    assert s.feed("That sounds like fun, and I wonder") == ["That sounds like fun,"]
    assert s.feed(" what else") == []


def test_splitter_first_chunk_ignores_tiny_clause():
    s = SentenceSplitter()
    assert s.feed("Well, I think") == []


def test_splitter_newline_breaks_sentence():
    s = SentenceSplitter()
    assert s.feed("First line\nSecond") == ["First line"]


def test_splitter_quote_after_punct():
    s = SentenceSplitter()
    assert s.feed('Say "I went there." Then') == ['Say "I went there."']
