from pathlib import Path
import importlib.util
import sys
import numpy as np
import pandas as pd


def load_app():
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    spec = importlib.util.spec_from_file_location("photonic_app", app_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["photonic_app"] = module
    spec.loader.exec_module(module)
    return module


def main():
    sim = load_app()
    freq = np.array([1e4])

    # 1) فحص أثر فقد النقل المجهري (3 dB -> نصف القدرة الواصلة تقريبًا)
    _, _, p_0db, _, _, _, _ = sim.calculate_phase_noise(
        freq, 40.0, 0.0, 0.8, 120.0, 0.05, -160.0, 10.0, 50.0, 10.0
    )
    _, _, p_3db, _, _, _, _ = sim.calculate_phase_noise(
        freq, 40.0, 3.0, 0.8, 120.0, 0.05, -160.0, 10.0, 50.0, 10.0
    )
    utp_ratio = p_3db / p_0db

    # 2) فحص التشبع عند I_sat = 60 mA
    _, i_low, _, _, _, sat_low, _ = sim.calculate_phase_noise(
        freq, 20.0, 0.0, 0.8, 60.0, 0.05, -160.0, 10.0, 50.0, 10.0
    )
    _, i_high, _, _, _, sat_high, _ = sim.calculate_phase_noise(
        freq, 150.0, 0.0, 0.8, 60.0, 0.05, -160.0, 10.0, 50.0, 10.0
    )

    # 3) فحص طول التجويف على Q_eff
    _, _, _, _, q_10, _, _ = sim.calculate_phase_noise(
        freq, 40.0, 1.0, 0.8, 60.0, 0.05, -160.0, 10.0, 50.0, 10.0
    )
    _, _, _, _, q_30, _, _ = sim.calculate_phase_noise(
        freq, 40.0, 1.0, 0.8, 60.0, 0.05, -160.0, 10.0, 50.0, 30.0
    )

    report = pd.DataFrame(
        [
            {"check": "uTP_3dB_power_ratio", "value": round(float(utp_ratio), 4), "expected": "~0.5012"},
            {"check": "sat_loss_20mW_pct", "value": round(float(sat_low), 2), "expected": "low / near 0"},
            {"check": "sat_loss_150mW_pct", "value": round(float(sat_high), 2), "expected": "> 20%"},
            {"check": "i_eff_150mW_mA", "value": round(float(i_high), 2), "expected": "< 60.0"},
            {"check": "q_eff_ratio_30cm_vs_10cm", "value": round(float(q_30 / q_10), 3), "expected": "> 1.0"},
        ]
    )

    out_path = Path(__file__).resolve().parent.parent / "verification_summary.csv"
    report.to_csv(out_path, index=False)
    print(report.to_string(index=False))
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
