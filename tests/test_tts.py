import numpy as np

from tts import MAX_PAUSE, SPEED, clamp_settings, compress_pauses, trim_edges


def test_clamp_settings_limits_range():
    assert clamp_settings(5, 9) == (1.5, 0.4)
    assert clamp_settings(0.1, 0) == (0.8, 0.04)
    assert clamp_settings(1.2, 0.1) == (1.2, 0.1)


def test_clamp_settings_bad_input_uses_defaults():
    assert clamp_settings("fast", None) == (SPEED, MAX_PAUSE)


def test_compress_pauses_caps_long_silence():
    rate = 1000
    sound = np.concatenate([np.full(100, 0.5), np.zeros(400), np.full(100, 0.5)])
    out = compress_pauses(sound, rate, max_pause=0.12)
    assert len(out) == 100 + 120 + 100


def test_compress_pauses_keeps_short_silence():
    rate = 1000
    sound = np.concatenate([np.full(100, 0.5), np.zeros(80), np.full(100, 0.5)])
    assert len(compress_pauses(sound, rate, max_pause=0.12)) == 280


def test_trim_edges_keeps_small_margin():
    rate = 1000
    sound = np.concatenate([np.zeros(200), np.full(100, 0.5), np.zeros(300)])
    out = trim_edges(sound, rate, keep=0.03)
    assert len(out) == 30 + 100 + 30


def test_trim_edges_all_silent_unchanged():
    sound = np.zeros(50)
    assert len(trim_edges(sound, 1000, keep=0.03)) == 50
