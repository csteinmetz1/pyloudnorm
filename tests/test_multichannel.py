import numpy as np
import pytest
import pyloudnorm as pyln


def test_multichannel_accepts_up_to_five_channels():
    rate = 48000
    duration = 1.0
    t = np.linspace(0, duration, int(rate * duration), endpoint=False)
    sine = 0.1 * np.sin(2 * np.pi * 1000 * t)
    meter = pyln.Meter(rate)

    for num_channels in range(1, 6):
        audio = np.tile(sine[:, np.newaxis], (1, num_channels))
        loudness = meter.integrated_loudness(audio)
        assert np.isfinite(loudness)


def test_surround_channels_apply_weighting():
    rate = 48000
    duration = 1.0
    t = np.linspace(0, duration, int(rate * duration), endpoint=False)
    sine = 0.1 * np.sin(2 * np.pi * 1000 * t)
    meter = pyln.Meter(rate)

    front_only = np.zeros((len(sine), 5))
    front_only[:, 0] = sine
    front_lufs = meter.integrated_loudness(front_only)

    surround_only = np.zeros((len(sine), 5))
    surround_only[:, 3] = sine
    surround_lufs = meter.integrated_loudness(surround_only)

    expected_diff = 10.0 * np.log10(1.41)
    assert np.isclose(surround_lufs - front_lufs, expected_diff, atol=1e-6)


def test_six_channels_rejected_with_lfe_guidance():
    rate = 48000
    audio_5_1 = np.zeros((rate, 6), dtype=np.float64)
    meter = pyln.Meter(rate)

    with pytest.raises(ValueError, match="LFE"):
        meter.integrated_loudness(audio_5_1)
