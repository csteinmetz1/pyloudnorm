"""Tests for streaming loudness measurement (Meter.stream).

Reference: EBU Tech 3341 V4 (November 2023) - "Loudness Metering: 'EBU Mode'
metering to supplement EBU R 128 loudness normalization"
https://tech.ebu.ch/docs/tech/tech3341.pdf

The test signals are synthesized from Table 1, "Minimum requirements test
signals": stereo 1 kHz sines whose levels are per-channel peak levels in dBFS,
with accepted tolerances of +/-0.1 LU.
"""

import numpy as np
import pytest
import soundfile as sf

import pyloudnorm as pyln

RATE = 48000
TOLERANCE = 0.1


def tone(level: float, duration: float, channels: int = 2) -> np.ndarray:
    """1 kHz sine at a per-channel peak level in dBFS, as in Tech 3341 case 1."""
    t = np.arange(int(round(duration * RATE))) / RATE
    return np.tile(10.0 ** (level / 20.0) * np.sin(2 * np.pi * 1000.0 * t)[:, None], (1, channels))


def silence(duration: float, channels: int = 2) -> np.ndarray:
    """Digital silence of the given duration in seconds."""
    return np.zeros((int(round(duration * RATE)), channels))


def push_in_chunks(stream: pyln.meter.LoudnessStream, data: np.ndarray, chunk_size: int) -> list:
    """Push data in chunks and return (end sample, momentary, short-term) after each push."""
    readings = []
    for start in range(0, len(data), chunk_size):
        stream.push(data[start:start + chunk_size])
        readings.append((start + chunk_size, stream.momentary, stream.short_term))
    return readings


@pytest.mark.parametrize("path", [
    "tests/data/1770-2_Conf_Stereo_VinL+R-23LKFS.wav",
    "tests/data/1770-2_Conf_Mono_Voice+Music-24LKFS.wav",
    "tests/data/piano.wav",
])
def test_stream_matches_integrated_loudness(path: str) -> None:
    """Any chunking gives the same readings, equal to integrated_loudness() on the whole signal.

    The signal is cut to a whole number of 100 ms steps, so that
    integrated_loudness() measures only complete blocks. The stream sums each
    block as four 100 ms partial sums, so it agrees with integrated_loudness()
    to rounding error rather than bit for bit.
    """
    data, rate = sf.read(path)
    step = rate // 10
    data = data[:len(data) // step * step]
    channels = 1 if data.ndim == 1 else data.shape[1]
    meter = pyln.Meter(rate)
    loudness = meter.integrated_loudness(data)
    blocks = np.array(meter.blockwise_loudness)
    gated = blocks[blocks >= -70.0]
    relative_threshold = -0.691 + 10.0 * np.log10(np.mean(10.0 ** ((gated + 0.691) / 10.0))) - 10.0

    rng = np.random.default_rng(0)
    readings = []
    for chunk_sizes in ([len(data)], [rate // 20] * len(data), rng.integers(1, 3 * step, size=len(data))):
        stream = meter.stream(channels)
        start = 0
        for size in chunk_sizes:
            if start >= len(data):
                break
            stream.push(data[start:start + size])
            start += size
        readings.append((stream.integrated, stream.relative_threshold, stream.momentary, stream.short_term))

    assert readings[1] == readings[0]
    assert readings[2] == readings[0]
    assert np.isclose(readings[0][0], loudness, rtol=0.0, atol=1e-9)
    assert np.isclose(readings[0][1], relative_threshold, rtol=0.0, atol=1e-9)
    assert np.isclose(readings[0][2], blocks[-1], rtol=0.0, atol=1e-9)


def test_stream_before_first_block() -> None:
    """Before the first complete block, the time before the first push counts as silence."""
    stream = pyln.Meter(RATE).stream(2)
    assert stream.integrated == -np.inf
    assert np.isnan(stream.relative_threshold)
    stream.push(tone(-23.0, 0.2))
    assert stream.integrated == -np.inf
    assert np.isclose(stream.momentary, -23.0 + 10.0 * np.log10(0.2 / 0.4), atol=TOLERANCE)


@pytest.mark.parametrize("level", [-23.0, -33.0])
def test_ebu_cases_1_and_2(level: float) -> None:
    """Cases 1 and 2: M, S, I = level +/-0.1 LUFS for a 20 s stereo sine."""
    stream = pyln.Meter(RATE).stream(2)
    push_in_chunks(stream, tone(level, 20.0), RATE // 20)
    for loudness in (stream.momentary, stream.short_term, stream.integrated):
        assert abs(loudness - level) <= TOLERANCE


@pytest.mark.parametrize("segments", [
    [(-36.0, 10.0), (-23.0, 60.0), (-36.0, 10.0)],
    [(-72.0, 10.0), (-36.0, 10.0), (-23.0, 60.0), (-36.0, 10.0), (-72.0, 10.0)],
    [(-26.0, 20.0), (-20.0, 20.1), (-26.0, 20.0)],
], ids=["case3", "case4", "case5"])
def test_ebu_cases_3_to_5(segments: list) -> None:
    """Cases 3 to 5: I = -23.0 +/-0.1 LUFS for tone sequences that exercise the gates."""
    stream = pyln.Meter(RATE).stream(2)
    push_in_chunks(stream, np.concatenate([tone(level, duration) for level, duration in segments]), RATE // 20)
    assert abs(stream.integrated + 23.0) <= TOLERANCE


def test_ebu_case_6() -> None:
    """Case 6: I = -23.0 +/-0.1 LUFS for a 5.0 sine at -28 (L, R), -24 (C) and -30 (Ls, Rs) dBFS."""
    data = np.concatenate([tone(level, 20.0, channels=1) for level in (-28.0, -28.0, -24.0, -30.0, -30.0)], axis=1)
    stream = pyln.Meter(RATE).stream(5)
    push_in_chunks(stream, data, RATE // 20)
    assert abs(stream.integrated + 23.0) <= TOLERANCE


def test_ebu_case_9() -> None:
    """Case 9: S = -23.0 +/-0.1 LUFS, constant after 3 s, for 5 x (1.34 s at -20; 1.66 s at -30 dBFS)."""
    data = np.concatenate([tone(-20.0, 1.34), tone(-30.0, 1.66)] * 5)
    readings = push_in_chunks(pyln.Meter(RATE).stream(2), data, RATE // 100)
    short_term = np.array([s for end, _, s in readings if end >= 3 * RATE])
    assert np.all(np.abs(short_term + 23.0) <= TOLERANCE)


def test_ebu_case_10() -> None:
    """Case 10: max S = -23.0 +/-0.1 LUFS for each of 20 files (i * 0.15 s silence; 3 s at -23 dBFS; 1 s silence)."""
    for i in range(20):
        data = np.concatenate([silence(i * 0.15), tone(-23.0, 3.0), silence(1.0)])
        readings = push_in_chunks(pyln.Meter(RATE).stream(2), data, RATE // 100)
        assert abs(max(s for _, _, s in readings) + 23.0) <= TOLERANCE


def test_ebu_case_11() -> None:
    """Case 11: max S = -38, ..., -19 +/-0.1 LUFS for (i * 0.15 s silence; 3 s at -38 + i dBFS; 3 - i * 0.15 s silence)."""
    data = np.concatenate([np.concatenate([silence(i * 0.15), tone(-38.0 + i, 3.0), silence(3.0 - i * 0.15)])
                           for i in range(20)])
    readings = push_in_chunks(pyln.Meter(RATE).stream(2), data, RATE // 100)
    for i in range(20):
        segment = [s for end, _, s in readings if i * 6 * RATE < end <= (i + 1) * 6 * RATE]
        assert abs(max(segment) - (-38.0 + i)) <= TOLERANCE


def test_ebu_case_12() -> None:
    """Case 12: M = -23.0 +/-0.1 LUFS, constant after 1 s, for 25 x (0.18 s at -20; 0.22 s at -30 dBFS)."""
    data = np.concatenate([tone(-20.0, 0.18), tone(-30.0, 0.22)] * 25)
    readings = push_in_chunks(pyln.Meter(RATE).stream(2), data, RATE // 100)
    momentary = np.array([m for end, m, _ in readings if end >= RATE])
    assert np.all(np.abs(momentary + 23.0) <= TOLERANCE)


def test_ebu_case_13() -> None:
    """Case 13: max M = -23.0 +/-0.1 LUFS for each of 20 files (i * 20 ms silence; 400 ms at -23 dBFS; 1 s silence)."""
    for i in range(20):
        data = np.concatenate([silence(i * 0.02), tone(-23.0, 0.4), silence(1.0)])
        readings = push_in_chunks(pyln.Meter(RATE).stream(2), data, RATE // 100)
        assert abs(max(m for _, m, _ in readings) + 23.0) <= TOLERANCE


def test_ebu_case_14() -> None:
    """Case 14: max M = -38, ..., -19 +/-0.1 LUFS for (i * 20 ms silence; 400 ms at -38 + i dBFS; 400 - i * 20 ms silence)."""
    data = np.concatenate([np.concatenate([silence(i * 0.02), tone(-38.0 + i, 0.4), silence(0.4 - i * 0.02)])
                           for i in range(20)])
    readings = push_in_chunks(pyln.Meter(RATE).stream(2), data, RATE // 100)
    for i in range(20):
        segment = [m for end, m, _ in readings if i * 0.8 * RATE < end <= (i + 1) * 0.8 * RATE]
        assert abs(max(segment) - (-38.0 + i)) <= TOLERANCE


def test_stream_rejects_fractional_step() -> None:
    """At 11025 Hz a 100 ms step is not a whole number of samples."""
    with pytest.raises(ValueError):
        pyln.Meter(11025).stream()
