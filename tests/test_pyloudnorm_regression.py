import numpy as np
from pyloudnorm.normalize import peak


def test_signed_pcm_peak_preserves_polarity_and_gain():
    samples = np.array([-32768, 16384], dtype=np.int16)
    expected = np.array([-1, 0.5]) * 10 ** (-6 / 20)
    np.testing.assert_allclose(peak(samples, -6), expected)
    np.testing.assert_array_equal(samples, [-32768, 16384])
