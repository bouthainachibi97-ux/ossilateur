import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(
    page_title="Photonic Oscillator Simulator | TU/e Concept",
    page_icon="💡",
    layout="wide",
)

st.title("💡 On-Chip Photonic Oscillator Phase Noise Simulator")
st.markdown(
    "Interactive physics-based model comparing a **heterogeneous InP/SiN photonic oscillator** "
    "(micro-transfer-printed InP laser/modulator/photodetector + ultra-low-loss SiN waveguide) "
    "against a **best-in-class crystal oscillator (OCXO)** reference."
)

# --- الشريط الجانبي للمعاملات ---
st.sidebar.header("⚙️ Device & Heterogeneous Integration")

optical_power_mw = st.sidebar.slider(
    "Laser Optical Power (mW)", min_value=1.0, max_value=150.0, value=40.0, step=1.0
)
transfer_printing_loss_db = st.sidebar.slider(
    "Micro-Transfer Printing Loss (dB)", min_value=0.0, max_value=5.0, value=1.0, step=0.1
)
responsivity = st.sidebar.slider(
    "InP Photodetector Responsivity (A/W)", min_value=0.2, max_value=1.2, value=0.8, step=0.05
)
i_sat_ma = st.sidebar.slider(
    "Detector Saturation Current I_sat (mA)", min_value=10.0, max_value=120.0, value=60.0, step=5.0
)
waveguide_loss_db_cm = st.sidebar.slider(
    "SiN Waveguide Loss (dB/cm)", min_value=0.01, max_value=2.0, value=0.05, step=0.01
)
rin_db_hz = st.sidebar.slider(
    "Laser RIN (dBc/Hz)", min_value=-175.0, max_value=-130.0, value=-160.0, step=1.0
)
rf_freq_ghz = st.sidebar.slider(
    "Target RF Output Frequency (GHz)", min_value=1.0, max_value=40.0, value=10.0, step=1.0
)
load_resistance = st.sidebar.number_input(
    "Load Resistance (Ω)", min_value=25.0, max_value=100.0, value=50.0, step=5.0
)


def calculate_phase_noise(
    freq_offset,
    optical_power_mw,
    transfer_printing_loss_db,
    responsivity,
    i_sat_ma,
    waveguide_loss_db_cm,
    rin_db_hz,
    rf_freq_ghz,
    load_resistance,
):
    q_electron = 1.602e-19
    k_b = 1.380649e-23
    temp = 300.0  # K

    # فقد الدمج غير المتجانس (micro-transfer printing) قبل الكاشف
    coupling_factor = 10.0 ** (-max(transfer_printing_loss_db, 0.0) / 10.0)
    p_det_mw = optical_power_mw * coupling_factor

    # التيار الضوئي الخام ثم تطبيق نموذج تشبع ناعم (soft saturation)
    i_raw_ma = p_det_mw * responsivity
    i_sat_safe = max(i_sat_ma, 1e-6)
    i_eff_ma = i_sat_safe * np.tanh(i_raw_ma / i_sat_safe)
    i_eff_a = i_eff_ma * 1e-3

    # القدرة الكهربائية عند الحمل (RF power in Watts)
    p_rf = max(0.5 * (i_eff_a ** 2) * load_resistance, 1e-18)

    # كثافة الضوضاء الحرارية وضوضاء الطلقة لكل 1 Hz
    s_thermal = 4.0 * k_b * temp
    s_shot = 2.0 * q_electron * i_eff_a * load_resistance
    floor_linear = 0.5 * (s_thermal + s_shot) / p_rf

    # عامل الجودة الفعال مرتبط بفقد دليل الموجة SiN
    loss_factor = max(waveguide_loss_db_cm, 0.01)
    q_eff = 1e6 / loss_factor
    f_corner = (rf_freq_ghz * 1e9) / (2.0 * q_eff)

    # نموذج Leeson المعدل
    l_f_linear = floor_linear * (1.0 + (f_corner / freq_offset) ** 2)

    # مساهمة RIN
    rin_linear = 10.0 ** (rin_db_hz / 10.0)
    total_linear = l_f_linear + 0.25 * rin_linear

    total_db = 10.0 * np.log10(np.maximum(total_linear, 1e-24))
    p_rf_dbm = 10.0 * np.log10(p_rf * 1e3)
    saturation_pct = max(0.0, (1.0 - (i_eff_ma / max(i_raw_ma, 1e-9))) * 100.0)

    return total_db, i_eff_ma, p_det_mw, p_rf_dbm, q_eff, saturation_pct, coupling_factor


def crystal_oscillator_baseline(freq_offset):
    """منحنى مرجعي تقريبي لمذبذب بلوري عالي الجودة (OCXO)"""
    return -135.0 + 10.0 * np.log10(1.0 + (1e3 / freq_offset) ** 2.5)


def compute_loss_sweep_10khz(
    optical_power_mw,
    transfer_printing_loss_db,
    responsivity,
    i_sat_ma,
    rin_db_hz,
    rf_freq_ghz,
    load_resistance,
):
    loss_grid = np.logspace(-2, 0, 120)  # 0.01 إلى 1.0 dB/cm
    target_freq = np.array([1e4])
    pn_values = []

    for loss_val in loss_grid:
        pn_arr, _, _, _, _, _, _ = calculate_phase_noise(
            freq_offset=target_freq,
            optical_power_mw=optical_power_mw,
            transfer_printing_loss_db=transfer_printing_loss_db,
            responsivity=responsivity,
            i_sat_ma=i_sat_ma,
            waveguide_loss_db_cm=float(loss_val),
            rin_db_hz=rin_db_hz,
            rf_freq_ghz=rf_freq_ghz,
            load_resistance=load_resistance,
        )
        pn_values.append(float(pn_arr[0]))

    crystal_10k = float(crystal_oscillator_baseline(target_freq)[0])
    return loss_grid, np.array(pn_values), crystal_10k


def compute_power_sweep_10khz(
    transfer_printing_loss_db,
    responsivity,
    i_sat_ma,
    waveguide_loss_db_cm,
    rin_db_hz,
    rf_freq_ghz,
    load_resistance,
):
    power_grid = np.linspace(1.0, 150.0, 150)  # 1 إلى 150 mW
    target_freq = np.array([1e4])
    pn_values = []
    p_det_values = []
    sat_values = []

    for p_val in power_grid:
        pn_arr, _, p_det_val, _, _, sat_pct_val, coupling_factor = calculate_phase_noise(
            freq_offset=target_freq,
            optical_power_mw=float(p_val),
            transfer_printing_loss_db=transfer_printing_loss_db,
            responsivity=responsivity,
            i_sat_ma=i_sat_ma,
            waveguide_loss_db_cm=waveguide_loss_db_cm,
            rin_db_hz=rin_db_hz,
            rf_freq_ghz=rf_freq_ghz,
            load_resistance=load_resistance,
        )
        pn_values.append(float(pn_arr[0]))
        p_det_values.append(float(p_det_val))
        sat_values.append(float(sat_pct_val))

    crystal_10k = float(crystal_oscillator_baseline(target_freq)[0])
    p_sat_det_mw = i_sat_ma / max(responsivity, 1e-6)
    p_sat_input_mw = p_sat_det_mw / max(coupling_factor, 1e-12)

    pn_at_sat, _, _, _, _, _, _ = calculate_phase_noise(
        freq_offset=target_freq,
        optical_power_mw=float(p_sat_input_mw),
        transfer_printing_loss_db=transfer_printing_loss_db,
        responsivity=responsivity,
        i_sat_ma=i_sat_ma,
        waveguide_loss_db_cm=waveguide_loss_db_cm,
        rin_db_hz=rin_db_hz,
        rf_freq_ghz=rf_freq_ghz,
        load_resistance=load_resistance,
    )
    return (
        power_grid,
        np.array(pn_values),
        np.array(p_det_values),
        np.array(sat_values),
        crystal_10k,
        p_sat_input_mw,
        p_sat_det_mw,
        float(pn_at_sat[0]),
    )


freq_offset = np.logspace(2, 7, 500)  # 100 Hz إلى 10 MHz

pn_user, i_pd_ma, p_det_mw, p_rf_dbm, q_eff, sat_pct, coupling_factor = calculate_phase_noise(
    freq_offset=freq_offset,
    optical_power_mw=optical_power_mw,
    transfer_printing_loss_db=transfer_printing_loss_db,
    responsivity=responsivity,
    i_sat_ma=i_sat_ma,
    waveguide_loss_db_cm=waveguide_loss_db_cm,
    rin_db_hz=rin_db_hz,
    rf_freq_ghz=rf_freq_ghz,
    load_resistance=load_resistance,
)

pn_standard, i_std_ma, _, _, _, _, _ = calculate_phase_noise(
    freq_offset=freq_offset,
    optical_power_mw=5.0,
    transfer_printing_loss_db=1.5,
    responsivity=0.8,
    i_sat_ma=60.0,
    waveguide_loss_db_cm=1.0,
    rin_db_hz=-155.0,
    rf_freq_ghz=rf_freq_ghz,
    load_resistance=load_resistance,
)

pn_crystal = crystal_oscillator_baseline(freq_offset)

idx_10k = int(np.argmin(np.abs(freq_offset - 1e4)))
pn_at_10k = float(pn_user[idx_10k])
crystal_at_10k = float(pn_crystal[idx_10k])
delta_vs_crystal = pn_at_10k - crystal_at_10k

col1, col2, col3, col4 = st.columns(4)
col1.metric("Effective Photocurrent", f"{i_pd_ma:.1f} mA", f"Sat. loss: {sat_pct:.1f}%")
col2.metric("Power at Detector", f"{p_det_mw:.1f} mW", f"Link: {100.0 * coupling_factor:.1f}%")
col3.metric("RF Output Power", f"{p_rf_dbm:.1f} dBm", f"Q_eff: {q_eff / 1e6:.2f} M")
col4.metric(
    "Phase Noise @ 10 kHz",
    f"{pn_at_10k:.1f} dBc/Hz",
    delta=f"{delta_vs_crystal:.1f} dB vs Crystal",
    delta_color="inverse",
)

# --- الرسم 1: طيف ضوضاء الطور ---
plt.style.use("seaborn-v0_8-darkgrid")
fig, ax = plt.subplots(figsize=(10, 4.8))

ax.semilogx(
    freq_offset,
    pn_crystal,
    "k--",
    linewidth=2.2,
    label="Best-in-Class Crystal Oscillator (OCXO Ref)",
)
ax.semilogx(
    freq_offset,
    pn_standard,
    color="#e67e22",
    linewidth=1.8,
    alpha=0.85,
    label=f"Standard PIC (SiN 1.0 dB/cm, µTP 1.5 dB, I_pd={i_std_ma:.1f} mA)",
)
ax.semilogx(
    freq_offset,
    pn_user,
    color="#2980b9",
    linewidth=2.8,
    label=f"Heterogeneous InP/SiN (µTP {transfer_printing_loss_db:.1f} dB, I_pd={i_pd_ma:.1f} mA)",
)

ax.set_title(
    "Simulated Phase Noise L(f): Heterogeneous InP/SiN Oscillator vs. Crystal Reference",
    fontsize=13,
    fontweight="bold",
)
ax.set_xlabel("Offset Frequency (Hz)", fontsize=11)
ax.set_ylabel("Phase Noise L(f) [dBc/Hz]", fontsize=11)
ax.set_ylim(-185, -75)
ax.legend(loc="upper right", frameon=True)
fig.tight_layout()

st.pyplot(fig)

# --- الرسم 2: مسح فقد دليل الموجة SiN عند 10 kHz ---
st.subheader("📉 SiN Waveguide Loss Sensitivity Sweep (at 10 kHz Offset)")
loss_grid, pn_sweep_10k, crystal_10k = compute_loss_sweep_10khz(
    optical_power_mw=optical_power_mw,
    transfer_printing_loss_db=transfer_printing_loss_db,
    responsivity=responsivity,
    i_sat_ma=i_sat_ma,
    rin_db_hz=rin_db_hz,
    rf_freq_ghz=rf_freq_ghz,
    load_resistance=load_resistance,
)

fig_sweep, ax_sweep = plt.subplots(figsize=(10, 4.4))
ax_sweep.semilogx(
    loss_grid,
    pn_sweep_10k,
    color="#1f77b4",
    linewidth=2.6,
    label="InP/SiN Phase Noise @ 10 kHz",
)
ax_sweep.axhline(
    crystal_10k,
    color="k",
    linestyle="--",
    linewidth=1.8,
    label=f"OCXO Reference ({crystal_10k:.1f} dBc/Hz)",
)

if 0.01 <= waveguide_loss_db_cm <= 1.0:
    ax_sweep.scatter(
        [waveguide_loss_db_cm],
        [pn_at_10k],
        color="#d62728",
        s=90,
        zorder=5,
        label=f"Current Design ({waveguide_loss_db_cm:.2f} dB/cm, {pn_at_10k:.1f} dBc/Hz)",
    )

ax_sweep.set_title("Phase Noise @ 10 kHz vs. SiN Propagation Loss", fontsize=12, fontweight="bold")
ax_sweep.set_xlabel("SiN Waveguide Loss (dB/cm) [log scale]", fontsize=11)
ax_sweep.set_ylabel("Phase Noise @ 10 kHz [dBc/Hz]", fontsize=11)
ax_sweep.set_xlim(0.01, 1.0)
ax_sweep.legend(loc="best", frameon=True)
fig_sweep.tight_layout()

st.pyplot(fig_sweep)

# --- الرسم 3: مسح قدرة الليزر ونقطة تشبع الكاشف عند 10 kHz ---
st.subheader("⚡ Optical Power Sweep & Detector Saturation (at 10 kHz Offset)")
(
    power_grid,
    pn_power_10k,
    p_det_grid,
    sat_grid,
    crystal_10k_p,
    p_sat_input_mw,
    p_sat_det_mw,
    pn_at_sat,
) = compute_power_sweep_10khz(
    transfer_printing_loss_db=transfer_printing_loss_db,
    responsivity=responsivity,
    i_sat_ma=i_sat_ma,
    waveguide_loss_db_cm=waveguide_loss_db_cm,
    rin_db_hz=rin_db_hz,
    rf_freq_ghz=rf_freq_ghz,
    load_resistance=load_resistance,
)

fig_pwr, ax_pwr = plt.subplots(figsize=(10, 4.4))
ax_pwr.plot(
    power_grid,
    pn_power_10k,
    color="#0f766e",
    linewidth=2.6,
    label="InP/SiN Phase Noise @ 10 kHz",
)
ax_pwr.axhline(
    crystal_10k_p,
    color="k",
    linestyle="--",
    linewidth=1.8,
    label=f"OCXO Reference ({crystal_10k_p:.1f} dBc/Hz)",
)

if 1.0 <= p_sat_input_mw <= 150.0:
    ax_pwr.axvline(
        p_sat_input_mw,
        color="#d97706",
        linestyle="-.",
        linewidth=2.0,
        label=(
            f"Detector Saturation Input (~{p_sat_input_mw:.1f} mW, "
            f"P_det={p_sat_det_mw:.1f} mW)"
        ),
    )
    ax_pwr.scatter(
        [p_sat_input_mw],
        [pn_at_sat],
        color="#d97706",
        marker="D",
        s=75,
        zorder=5,
    )

ax_pwr.scatter(
    [optical_power_mw],
    [pn_at_10k],
    color="#dc2626",
    s=90,
    zorder=6,
    label=f"Current Design ({optical_power_mw:.0f} mW, {pn_at_10k:.1f} dBc/Hz)",
)

ax_pwr.set_title("Phase Noise @ 10 kHz vs. Laser Input Power (µTP Adjusted)", fontsize=12, fontweight="bold")
ax_pwr.set_xlabel("Laser Optical Power (mW)", fontsize=11)
ax_pwr.set_ylabel("Phase Noise @ 10 kHz [dBc/Hz]", fontsize=11)
ax_pwr.set_xlim(1.0, 150.0)
ax_pwr.legend(loc="best", frameon=True)
fig_pwr.tight_layout()

st.pyplot(fig_pwr)

# --- تصدير CSV ---
results_df = pd.DataFrame(
    {
        "offset_freq_hz": freq_offset,
        "pic_design_dbc_hz": pn_user,
        "standard_pic_dbc_hz": pn_standard,
        "ocxo_ref_dbc_hz": pn_crystal,
        "delta_vs_ocxo_db": pn_user - pn_crystal,
        "micro_transfer_printing_loss_db": transfer_printing_loss_db,
    }
)

sweep_df = pd.DataFrame(
    {
        "sin_waveguide_loss_db_cm": loss_grid,
        "phase_noise_10khz_dbc_hz": pn_sweep_10k,
        "ocxo_ref_10khz_dbc_hz": crystal_10k,
        "delta_vs_ocxo_db": pn_sweep_10k - crystal_10k,
        "micro_transfer_printing_loss_db": transfer_printing_loss_db,
    }
)

power_df = pd.DataFrame(
    {
        "laser_power_mw": power_grid,
        "detector_power_mw": p_det_grid,
        "phase_noise_10khz_dbc_hz": pn_power_10k,
        "saturation_loss_pct": sat_grid,
        "micro_transfer_printing_loss_db": transfer_printing_loss_db,
        "detector_sat_input_power_mw": p_sat_input_mw,
        "detector_sat_power_mw": p_sat_det_mw,
        "ocxo_ref_10khz_dbc_hz": crystal_10k_p,
        "delta_vs_ocxo_db": pn_power_10k - crystal_10k_p,
    }
)

dl_col1, dl_col2, dl_col3 = st.columns(3)
with dl_col1:
    st.download_button(
        label="📥 Download Phase Noise Spectrum (CSV)",
        data=results_df.to_csv(index=False).encode("utf-8"),
        file_name="photonic_oscillator_phase_noise.csv",
        mime="text/csv",
    )
with dl_col2:
    st.download_button(
        label="📥 Download SiN Loss Sweep @ 10 kHz (CSV)",
        data=sweep_df.to_csv(index=False).encode("utf-8"),
        file_name="loss_sweep_10khz.csv",
        mime="text/csv",
    )
with dl_col3:
    st.download_button(
        label="📥 Download Power Sweep @ 10 kHz (CSV)",
        data=power_df.to_csv(index=False).encode("utf-8"),
        file_name="power_sweep_10khz.csv",
        mime="text/csv",
    )

with st.expander("📊 Preview Power Sweep Dataset"):
    st.dataframe(power_df.head(20), use_container_width=True)
