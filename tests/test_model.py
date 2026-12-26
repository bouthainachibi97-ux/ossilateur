from pathlib import Path
import importlib.util
import sys
import numpy as np
import pytest


def _load_app_module():
    """تحميل app.py مباشرة من جذر المستودع دون الاعتماد على تثبيت حزمة."""
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    spec = importlib.util.spec_from_file_location("photonic_app", app_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module spec from {app_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["photonic_app"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def sim_model():
    return _load_app_module()


def test_micro_transfer_printing_loss_reduces_detector_power_and_coupling(sim_model):
    freq = np.logspace(3, 6, 50)

    pn_low, i_low, p_det_low, _, _, _, c_low = sim_model.calculate_phase_noise(
        freq_offset=freq,
        optical_power_mw=40.0,
        transfer_printing_loss_db=0.5,
        responsivity=0.8,
        i_sat_ma=120.0,
        waveguide_loss_db_cm=0.05,
        rin_db_hz=-160.0,
        rf_freq_ghz=10.0,
        load_resistance=50.0,
    )

    pn_high, i_high, p_det_high, _, _, _, c_high = sim_model.calculate_phase_noise(
        freq_offset=freq,
        optical_power_mw=40.0,
        transfer_printing_loss_db=3.0,
        responsivity=0.8,
        i_sat_ma=120.0,
        waveguide_loss_db_cm=0.05,
        rin_db_hz=-160.0,
        rf_freq_ghz=10.0,
        load_resistance=50.0,
    )

    expected_ratio = 10.0 ** (-(3.0 - 0.5) / 10.0)
    assert c_high < c_low
    assert p_det_high == pytest.approx(p_det_low * expected_ratio, rel=1e-6)
    assert i_high < i_low
    assert np.all(np.isfinite(pn_low)) and np.all(np.isfinite(pn_high))
    assert np.mean(pn_high) > np.mean(pn_low)


def test_detector_saturation_limits_photocurrent_and_increases_sat_loss(sim_model):
    freq = np.array([1e4])

    # قدرة منخفضة بعيدة عن التشبع
    _, i_low_p, _, _, _, sat_low_p, _ = sim_model.calculate_phase_noise(
        freq_offset=freq,
        optical_power_mw=10.0,
        transfer_printing_loss_db=0.0,
        responsivity=0.8,
        i_sat_ma=60.0,
        waveguide_loss_db_cm=0.05,
        rin_db_hz=-160.0,
        rf_freq_ghz=10.0,
        load_resistance=50.0,
    )

    # قدرة عالية تتجاوز عتبة التشبع (8 mA -> 120 mA خام مقابل I_sat = 60 mA)
    _, i_high_p, _, _, _, sat_high_p, _ = sim_model.calculate_phase_noise(
        freq_offset=freq,
        optical_power_mw=150.0,
        transfer_printing_loss_db=0.0,
        responsivity=0.8,
        i_sat_ma=60.0,
        waveguide_loss_db_cm=0.05,
        rin_db_hz=-160.0,
        rf_freq_ghz=10.0,
        load_resistance=50.0,
    )

    assert sat_high_p > sat_low_p
    assert i_high_p < 60.0  # tanh يقرّب التيار الفعّال من I_sat دون تجاوزه
    assert i_high_p > i_low_p


def test_power_sweep_saturation_threshold_accounts_for_utp_loss(sim_model):
    utp_loss_db = 2.0
    responsivity = 0.8
    i_sat_ma = 60.0

    (
        power_grid,
        pn_power_10k,
        p_det_grid,
        sat_grid,
        crystal_10k,
        p_sat_input_mw,
        p_sat_det_mw,
        pn_at_sat,
    ) = sim_model.compute_power_sweep_10khz(
        transfer_printing_loss_db=utp_loss_db,
        responsivity=responsivity,
        i_sat_ma=i_sat_ma,
        waveguide_loss_db_cm=0.05,
        rin_db_hz=-160.0,
        rf_freq_ghz=10.0,
        load_resistance=50.0,
    )

    coupling_factor = 10.0 ** (-utp_loss_db / 10.0)
    expected_det_sat = i_sat_ma / responsivity
    expected_input_sat = expected_det_sat / coupling_factor

    assert power_grid.shape == pn_power_10k.shape == p_det_grid.shape == sat_grid.shape
    assert p_sat_det_mw == pytest.approx(expected_det_sat, rel=1e-6)
    assert p_sat_input_mw == pytest.approx(expected_input_sat, rel=1e-6)
    assert np.allclose(p_det_grid, power_grid * coupling_factor, rtol=1e-6)
    assert np.isfinite(pn_at_sat) and np.isfinite(crystal_10k)


def test_loss_sweep_monotonic_trend_at_10khz(sim_model):
    loss_grid, pn_sweep_10k, crystal_10k = sim_model.compute_loss_sweep_10khz(
        optical_power_mw=40.0,
        transfer_printing_loss_db=1.0,
        responsivity=0.8,
        i_sat_ma=60.0,
        rin_db_hz=-160.0,
        rf_freq_ghz=10.0,
        load_resistance=50.0,
    )

    assert loss_grid[0] == pytest.approx(0.01, rel=1e-6)
    assert loss_grid[-1] == pytest.approx(1.0, rel=1e-6)
    assert pn_sweep_10k[-1] > pn_sweep_10k[0]
    assert np.isfinite(crystal_10k)
