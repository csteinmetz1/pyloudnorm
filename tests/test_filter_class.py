import numpy as np
import pytest

from pyloudnorm import Meter


def test_rejected_filter_class_does_not_change_loudness():
    rate = 48000
    t = np.arange(rate, dtype=np.float64) / rate
    audio = 0.1 * np.sin(2 * np.pi * 60 * t)
    meter = Meter(rate, filter_class="K-weighting")
    before = meter.integrated_loudness(audio)

    with pytest.raises(ValueError, match="Invalid filter class"):
        meter.filter_class = "not a filter"

    assert meter.integrated_loudness(audio) == pytest.approx(before)
    assert meter.filter_class == "K-weighting"
