from pathlib import Path

import numpy as np
import pytest

from stt import MAX_GAIN, TAIL_PAD, model_ready, prepare

MODEL = Path(__file__).resolve().parent.parent / "models" / "parakeet"


def test_prepare_adds_silent_tail():
    out = prepare(np.full(1000, 0.5, dtype=np.float32), 16000)
    assert len(out) == 1000 + int(16000 * TAIL_PAD)
    assert not out[1000:].any()


def test_prepare_clips_and_removes_bad_values():
    out = prepare(np.array([2.0, -3.0, np.nan, np.inf], dtype=np.float32), 16000)[:4]
    assert out.min() >= -1 and out.max() <= 1 and np.isfinite(out).all()


def test_prepare_boosts_quiet_audio():
    out = prepare(np.full(10, 0.05, dtype=np.float32), 16000)[:10]
    assert out.max() == pytest.approx(0.4)  # 0.05 -> 0.5 would need 10x; gain is capped


def test_prepare_does_not_blow_up_near_silence():
    out = prepare(np.full(10, 0.001, dtype=np.float32), 16000)[:10]
    assert out.max() == pytest.approx(0.001 * MAX_GAIN)


def test_prepare_leaves_normal_audio_alone():
    x = np.linspace(-0.6, 0.6, 50, dtype=np.float32)
    assert np.array_equal(prepare(x, 16000)[:50], x)


@pytest.mark.skipif(not model_ready(MODEL), reason="speech-to-text model not downloaded")
def test_transcribes_sample_word_for_word():
    import soundfile as sf
    from stt import STT

    audio, rate = sf.read(MODEL / "test_wavs" / "0.wav", dtype="float32")
    stt = STT(MODEL)
    text = stt.transcribe(audio, rate).lower()
    assert "i don't wish to see it any more" in text
    # Same speech at the browser's usual 48 kHz must give the same words (the server resamples).
    up = np.interp(np.arange(len(audio) * 3) / 3, np.arange(len(audio)), audio).astype(np.float32)
    assert stt.transcribe(up, 48000).lower() == text
    assert stt.transcribe(np.zeros(16000, dtype=np.float32), 16000) == ""


VAD_MODEL = MODEL.parent / "silero_vad.onnx"


def _blocks(detector, audio, size=1600):
    return [detector.feed(audio[i:i + size]) for i in range(0, len(audio), size)]


@pytest.mark.skipif(not (model_ready(MODEL) and VAD_MODEL.is_file()), reason="models not downloaded")
def test_voice_detector_hears_speech_through_loud_noise_but_not_noise_alone():
    import soundfile as sf
    from stt import SpeechDetector

    speech, rate = sf.read(MODEL / "test_wavs" / "0.wav", dtype="float32")
    assert rate == 16000
    rng = np.random.default_rng(0)
    # A laptop fan: steady low-heavy noise at half the voice's level, which fools a loudness test.
    noise = np.convolve(rng.standard_normal(len(speech) + 3 * rate), np.ones(8) / 8, "same").astype(np.float32)
    noise *= np.sqrt(np.mean(speech ** 2) / np.mean(noise ** 2)) / 2
    detector = SpeechDetector(VAD_MODEL)
    assert not any(_blocks(detector, noise[:3 * rate])), "noise alone counted as speech"
    clean = sum(_blocks(SpeechDetector(VAD_MODEL), speech))
    assert sum(_blocks(detector, speech + noise[3 * rate:])) >= 0.9 * clean, "speech missed under noise"
    detector.reset()
    assert not any(_blocks(detector, np.zeros(rate, np.float32)))
