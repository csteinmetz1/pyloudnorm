"""
Tests for true-peak measurement.

Reference: EBU Tech 3341 - "'EBU Mode' metering to supplement loudness
normalisation", Table 1, test signals 15-23
https://tech.ebu.ch/docs/tech/tech3341.pdf

Every signal must read its expected maximum true-peak level within
+0.2/-0.4 dB TP.
"""
import numpy as np
import pytest
import scipy.signal
import pyloudnorm as pyln


def taper(x, rate, fade=0.010):
    n = int(fade * rate)
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n))
    x = x.copy()
    x[:n] *= ramp
    x[-n:] *= ramp[::-1]
    return x


def sine(rate, freq, amplitude, phase_deg, duration=1.0):
    t = np.arange(int(duration * rate)) / rate
    return taper(amplitude * np.sin(2 * np.pi * freq * t + np.deg2rad(phase_deg)), rate)


def single_period_burst(rate, offset, duration=1.0):
    """fs/6 sine at 0.5 FS containing one phase-continuous period of an fs/4
    sine at 1.0 FS, synthesized at 4*fs and downsampled with `offset` samples."""
    high_rate = 4 * rate
    n = int(duration * high_rate)
    burst_start = n // 2
    burst_length = 16 # one period of fs/4 at 4*fs
    freq = np.full(n, rate / 6.0)
    amplitude = np.full(n, 0.5)
    freq[burst_start:burst_start + burst_length] = rate / 4.0
    amplitude[burst_start:burst_start + burst_length] = 1.0
    phase = np.concatenate([[0.0], np.cumsum(2 * np.pi * freq[:-1] / high_rate)])
    phase -= phase[burst_start] # start the burst at a zero crossing
    signal = taper(amplitude * np.sin(phase), high_rate)
    return scipy.signal.resample_poly(signal[offset:], 1, 4, window=("kaiser", 12.0))


def ebu_tech_3341_signals(rate):
    return [
        (15, sine(rate, rate / 4, 0.50, 0.0), -6.0),
        (16, sine(rate, rate / 4, 0.50, 45.0), -6.0),
        (17, sine(rate, rate / 6, 0.50, 60.0), -6.0),
        (18, sine(rate, rate / 8, 0.50, 67.5), -6.0),
        (19, sine(rate, rate / 4, 1.41, 45.0), 3.0),
        (20, single_period_burst(rate, 0), 0.0),
        (21, single_period_burst(rate, 1), 0.0),
        (22, single_period_burst(rate, 2), 0.0),
        (23, single_period_burst(rate, 3), 0.0),
    ]


@pytest.mark.parametrize("rate", [44100, 48000])
def test_true_peak_ebu_tech_3341(rate):
    meter = pyln.Meter(rate)
    for case, signal, expected in ebu_tech_3341_signals(rate):
        stereo = np.stack([signal, signal], axis=1)
        true_peak = meter.true_peak(stereo)
        assert expected - 0.4 <= true_peak <= expected + 0.2, (case, true_peak)


def test_true_peak_exceeds_sample_peak():
    # EBU Tech 3341 signal 19: a 12 kHz sine whose samples all sit at 1.0 FS
    # but whose waveform peaks at +3 dB TP.
    rate = 48000
    signal = sine(rate, rate / 4, 1.41, 45.0)
    sample_peak = 20 * np.log10(np.max(np.abs(signal)))
    assert sample_peak <= 0.0
    assert np.isclose(pyln.Meter(rate).true_peak(signal), 3.0, atol=0.05)


def test_true_peak_matches_unblocked_oversampling():
    # Longer than one processing block, with the largest inter-sample peak
    # straddling a block boundary and the loudest channel second.
    rate = 48000
    rng = np.random.default_rng(0)
    data = 0.1 * rng.standard_normal((3 * 2**16 + 123, 2))
    boundary = 2**16
    data[boundary - 1:boundary + 1, 1] = [0.9, -0.9]

    oversampled = scipy.signal.resample_poly(data, 4, 1, axis=0)
    expected = 20 * np.log10(np.max(np.abs(oversampled)))
    assert np.isclose(pyln.Meter(rate).true_peak(data), expected, atol=1e-9)


def test_true_peak_short_mono_and_silence():
    meter = pyln.Meter(48000)
    assert np.isclose(meter.true_peak(np.array([0.5])), 20 * np.log10(0.5), atol=0.1)
    assert meter.true_peak(np.zeros(1000)) == -np.inf


def test_true_peak_invalid_input():
    meter = pyln.Meter(48000)
    with pytest.raises(ValueError):
        meter.true_peak(np.zeros(100, dtype=np.int16))
    with pytest.raises(ValueError):
        meter.true_peak(np.zeros(0))
