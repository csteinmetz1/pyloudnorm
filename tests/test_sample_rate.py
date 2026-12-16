import numpy as np
import pytest
import pyloudnorm as pyln


def test_low_sample_rate_meter_raises_value_error():
    """Sample rates below 8000 Hz push shelf filters past Nyquist and overflow."""
    frequency = 997
    sample_rate = 1000
    block_size = 0.4

    signal = np.arange(sample_rate * block_size, dtype=np.float32)
    signal = np.sin(2 * np.pi * frequency * (signal / sample_rate)).astype(np.float32)
    signal = signal / 100000

    with pytest.raises(ValueError, match="8000"):
        meter = pyln.Meter(
            rate=sample_rate, block_size=block_size, filter_class="DeMan"
        )
        meter.integrated_loudness(signal)


@pytest.mark.parametrize("sample_rate", [0, -100, 1000, 3000, 7999])
def test_valid_audio_rejects_low_sample_rate(sample_rate):
    signal = np.zeros(8000, dtype=np.float64)
    with pytest.raises(ValueError, match="8000"):
        pyln.util.valid_audio(signal, sample_rate, block_size=0.4)


def test_iir_filter_rejects_fc_above_nyquist():
    flt = pyln.IIRfilter(4.0, 1 / np.sqrt(2), 1500.0, 1000, "high_shelf")
    with pytest.raises(ValueError, match="Nyquist"):
        _ = flt.b


@pytest.mark.parametrize(
    "filter_class", ["K-weighting", "DeMan", "Fenton/Lee 1", "Dash et al."]
)
def test_minimum_supported_sample_rate_8000_hz(filter_class):
    sample_rate = 8000
    block_size = 0.4
    t = np.arange(int(sample_rate * block_size), dtype=np.float32) / sample_rate
    signal = (np.sin(2 * np.pi * 997 * t).astype(np.float32)) / 100000

    meter = pyln.Meter(
        rate=sample_rate, block_size=block_size, filter_class=filter_class
    )
    loudness = meter.integrated_loudness(signal)
    assert np.isinf(loudness) and loudness < 0
