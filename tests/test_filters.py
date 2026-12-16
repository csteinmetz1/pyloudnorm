import numpy as np
import pytest
import pyloudnorm as pyln


def test_deman_48khz_matches_itu_bs1770_4():
    """Verify DeMan filter coefficients at 48 kHz match ITU-R BS.1770-4."""
    meter = pyln.Meter(48000, filter_class="DeMan")

    hpf = meter._filters["high_pass_DeMan"]
    expected_hpf_b = np.array([1.0, -2.0, 1.0])
    expected_hpf_a = np.array([1.0, -1.99004745483398, 0.99007225036621])
    np.testing.assert_allclose(hpf.b, expected_hpf_b, atol=1e-12)
    np.testing.assert_allclose(hpf.a, expected_hpf_a, atol=1e-12)

    shelf = meter._filters["high_shelf_DeMan"]
    expected_shelf_b = np.array(
        [1.53512485958697, -2.69169618940638, 1.19839281085285]
    )
    expected_shelf_a = np.array([1.0, -1.69065929318241, 0.73248077421585])
    np.testing.assert_allclose(shelf.b, expected_shelf_b, atol=1e-11)
    np.testing.assert_allclose(shelf.a, expected_shelf_a, atol=1e-12)


def test_k_weighting_48khz_approximates_itu_bs1770_4():
    """Verify RBJ K-weighting coefficients approximate ITU-R BS.1770-4."""
    meter = pyln.Meter(48000, filter_class="K-weighting")

    hpf = meter._filters["high_pass"]
    expected_hpf_b = np.array([1.0, -2.0, 1.0])
    expected_hpf_a = np.array([1.0, -1.99004745483398, 0.99007225036621])
    np.testing.assert_allclose(hpf.b / hpf.b[0], expected_hpf_b, atol=1e-12)
    np.testing.assert_allclose(hpf.b, expected_hpf_b, atol=1e-2)
    np.testing.assert_allclose(hpf.a, expected_hpf_a, atol=1e-4)

    shelf = meter._filters["high_shelf"]
    expected_shelf_b = np.array(
        [1.53512485958697, -2.69169618940638, 1.19839281085285]
    )
    expected_shelf_a = np.array([1.0, -1.69065929318241, 0.73248077421585])
    np.testing.assert_allclose(shelf.b, expected_shelf_b, atol=2e-4)
    np.testing.assert_allclose(shelf.a, expected_shelf_a, atol=1e-4)


def test_dash_et_al_48khz_coefficients():
    """Verify Dash et al. filter coefficients at 48 kHz match reference values."""
    meter = pyln.Meter(48000, filter_class="Dash et al.")

    hpf = meter._filters["high_pass"]
    expected_hpf_b = np.array([0.97456340, -1.94912680, 0.97456340])
    expected_hpf_a = np.array([1.0, -1.94894143, 0.94931217])
    np.testing.assert_allclose(hpf.b, expected_hpf_b, atol=2e-6)
    np.testing.assert_allclose(hpf.a, expected_hpf_a, atol=2e-6)

    dip = meter._filters["peaking"]
    expected_dip_b = np.array([0.98745685, -1.89627528, 0.92513441])
    expected_dip_a = np.array([1.0, -1.89627528, 0.91259126])
    np.testing.assert_allclose(dip.b, expected_dip_b, atol=2e-4)
    np.testing.assert_allclose(dip.a, expected_dip_a, atol=2e-4)


@pytest.mark.parametrize(
    "filter_type",
    [
        "high_shelf",
        "low_shelf",
        "high_pass",
        "low_pass",
        "peaking",
        "notch",
        "high_shelf_DeMan",
        "high_pass_DeMan",
    ],
)
def test_all_iir_filter_types_stable_and_normalized(filter_type):
    flt = pyln.IIRfilter(4.0, 1 / np.sqrt(2), 1000.0, 48000, filter_type)
    b, a = flt.generate_coefficients()
    assert b.shape == (3,)
    assert a.shape == (3,)
    assert np.all(np.isfinite(b))
    assert np.all(np.isfinite(a))
    assert np.isclose(a[0], 1.0)
    assert np.max(np.abs(np.roots(a))) < 1.0


def test_iir_filter_frequency_responses_and_gain():
    rate = 48000
    t = np.linspace(0, 1.0, rate, endpoint=False)
    dc = np.ones_like(t)
    sine_1k = np.sin(2 * np.pi * 1000 * t)

    hpf = pyln.IIRfilter(0.0, 0.5, 100.0, rate, "high_pass")
    assert np.abs(hpf.apply_filter(dc)[-1000:]).max() < 1e-6

    lpf = pyln.IIRfilter(0.0, 0.5, 1000.0, rate, "low_pass")
    assert np.allclose(lpf.apply_filter(dc)[-1000:], 1.0, atol=1e-6)

    notch = pyln.IIRfilter(0.0, 1.0, 1000.0, rate, "notch")
    assert np.abs(notch.apply_filter(sine_1k)[-2000:]).max() < 1e-4

    scaled = pyln.IIRfilter(0.0, 0.5, 1000.0, rate, "low_pass", passband_gain=0.5)
    assert np.allclose(scaled.apply_filter(dc)[-1000:], 0.5, atol=1e-6)


def test_iir_filter_str_and_invalid_types():
    flt = pyln.IIRfilter(4.0, 0.707, 1500.0, 48000, "high_shelf")
    summary = str(flt)
    assert "high_shelf" in summary
    assert "b0 =" in summary
    assert "a2 =" in summary

    invalid = pyln.IIRfilter(0.0, 0.5, 1000.0, 48000, "band_pass")
    with pytest.raises(ValueError, match="Invalid filter type"):
        _ = invalid.b

    with pytest.raises(ValueError, match="Invalid filter class"):
        pyln.Meter(48000, filter_class="unknown")

    custom = pyln.Meter(48000, filter_class="custom")
    assert custom._filters == {}
