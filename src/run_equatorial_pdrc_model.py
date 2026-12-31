"""
Paper 1 (JETAP) Computational Model & Publication Figure Generator.
Reproduces and extends the audited equatorial PDRC spectral-radiative,
ISO 6946 envelope coupling (matched interior R_si across bare and coated states),
variable ambient-temperature COP sensitivity, and 8,760-hr TMYx/IGRA
audit results. Parametric optical and thermal surface model.
"""
import json
import os
import numpy as np
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE_DIR, "figures")
RES_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RES_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

# Global matplotlib styling for clean IEEE/JETAP publication appearance
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.3,
    "axes.linewidth": 0.7,
    "grid.linewidth": 0.4,
    "grid.alpha": 0.45,
})

# Physical constants
H_PLANCK = 6.62607015e-34
C_LIGHT = 2.99792458e8
K_BOLTZ = 1.380649e-23
SIGMA_SB = 5.670374419e-8

# Spectral & hemispherical grids (2,000-point spectral x 90-point polar mesh)
LAM_UM = np.linspace(2.5, 50.0, 2000)
LAM_M = LAM_UM * 1e-6
THETA = np.linspace(0.0, np.pi / 2.0 - 1e-4, 90)
COS_THETA = np.cos(THETA)
SIN_THETA = np.sin(THETA)
ANG_WEIGHT = 2.0 * np.pi * SIN_THETA * COS_THETA


def planck_spectral_radiance(lam_m, temp_k):
    c1 = 2.0 * H_PLANCK * (C_LIGHT ** 2)
    c2 = (H_PLANCK * C_LIGHT) / K_BOLTZ
    exponent = np.clip(c2 / (lam_m * temp_k), 0.0, 700.0)
    return c1 / ((lam_m ** 5) * np.expm1(exponent))


def tau_anchors_from_pwv(pwv_mm):
    """Continuous two-anchor Beer-Lambert zenith transmittance scaling (10 mm and 41 mm anchors)."""
    tau_win = 0.85 * np.exp(-0.01712 * (pwv_mm - 10.0))
    tau_sec = 0.45 * np.exp(-0.07808 * (pwv_mm - 10.0))
    return float(np.clip(tau_win, 0.01, 0.95)), float(np.clip(tau_sec, 0.005, 0.80))


def atm_zenith_transmittance(lam_um, tau_win, tau_sec, tau_out=0.03):
    tau = np.full_like(lam_um, tau_out, dtype=float)
    w1 = 0.5 * (np.tanh((lam_um - 8.0) / 0.25) - np.tanh((lam_um - 13.0) / 0.25))
    o3_notch = 1.0 - 0.22 * np.exp(-((lam_um - 9.6) / 0.35) ** 2)
    w2 = 0.5 * (np.tanh((lam_um - 16.5) / 0.4) - np.tanh((lam_um - 21.5) / 0.4))
    return np.clip(tau + w1 * (tau_win * o3_notch - tau_out) + w2 * (tau_sec - tau_out), 0.005, 0.98)


def surface_emissivity(lam_um, eps_win, eps_out):
    w1 = 0.5 * (np.tanh((lam_um - 8.0) / 0.20) - np.tanh((lam_um - 13.0) / 0.20))
    return np.clip(eps_out + w1 * (eps_win - eps_out), 0.01, 0.99)


def compute_radiative_fluxes(t_surf_k, t_amb_k, eps_win, eps_out, pwv_mm,
                             cloud_fraction=0.0, cloud_base_offset_k=-4.5,
                             f_sky=1.0, ground_offset_k=5.0):
    tau_win, tau_sec = tau_anchors_from_pwv(pwv_mm)
    tau_z = atm_zenith_transmittance(LAM_UM, tau_win, tau_sec)
    eps_s = surface_emissivity(LAM_UM, eps_win, eps_out)

    inv_cos = (1.0 / COS_THETA)[:, None]
    eps_atm_ang = 1.0 - (tau_z[None, :] ** inv_cos)

    i_surf = planck_spectral_radiance(LAM_M, t_surf_k)
    i_amb = planck_spectral_radiance(LAM_M, t_amb_k)
    i_cloud = planck_spectral_radiance(LAM_M, t_amb_k + cloud_base_offset_k)
    i_gnd = planck_spectral_radiance(LAM_M, t_amb_k + ground_offset_k)

    p_rad_spec = np.pi * eps_s * i_surf
    p_rad = float(np.trapezoid(p_rad_spec, LAM_M))

    ang_int_eps_atm = np.trapezoid(eps_atm_ang * ANG_WEIGHT[:, None], THETA, axis=0)
    p_atm_clear_spec = eps_s * i_amb * ang_int_eps_atm
    p_atm_cloud_spec = np.pi * eps_s * i_cloud * 0.96
    p_sky_spec = (1.0 - cloud_fraction) * p_atm_clear_spec + cloud_fraction * p_atm_cloud_spec
    p_gnd_spec = np.pi * eps_s * i_gnd * 0.95
    p_atm_spec = f_sky * p_sky_spec + (1.0 - f_sky) * p_gnd_spec
    p_atm = float(np.trapezoid(p_atm_spec, LAM_M))

    p_bb_amb = float(np.trapezoid(np.pi * i_amb, LAM_M))
    p_sky_down_bb = float(np.trapezoid(
        (1.0 - cloud_fraction) * i_amb * ang_int_eps_atm + cloud_fraction * np.pi * i_cloud * 0.96,
        LAM_M
    ))
    eps_sky_eff = p_sky_down_bb / p_bb_amb

    return {"p_rad": p_rad, "p_atm": p_atm, "net_ir": p_rad - p_atm, "eps_sky_eff": eps_sky_eff}


def solve_coupled_surface(t_amb_c, t_in_c, r_solar, g_solar, h_c, u_int,
                          eps_win=0.95, eps_out=0.95, pwv_mm=48.0,
                          cloud_fraction=0.35, cloud_base_offset_k=-4.5,
                          f_sky=0.9924):
    t_amb_k = t_amb_c + 273.15
    t_in_k = t_in_c + 273.15

    def res(ts_k):
        rad = compute_radiative_fluxes(
            ts_k, t_amb_k, eps_win, eps_out, pwv_mm,
            cloud_fraction=cloud_fraction, cloud_base_offset_k=cloud_base_offset_k,
            f_sky=f_sky
        )
        return rad["p_rad"] - rad["p_atm"] + h_c * (ts_k - t_amb_k) + u_int * (ts_k - t_in_k) - (1.0 - r_solar) * g_solar

    ts_k = brentq(res, t_in_k - 30.0, t_amb_k + 90.0)
    q_in = u_int * (ts_k - t_in_k)
    return ts_k - 273.15, q_in


# =====================================================================
# 1. SPECTRAL-HEMISPHERICAL RADIATIVE METRICS
# =====================================================================
summary = {}
t_amb = 32.0 + 273.15
pwv_results = {}
for pwv in [10.0, 41.0, 48.0, 58.0]:
    r_flux = compute_radiative_fluxes(t_amb, t_amb, 0.95, 0.95, pwv, cloud_fraction=0.0)
    pnet_984 = r_flux["net_ir"] - (1.0 - 0.984) * 1000.0
    pnet_970 = r_flux["net_ir"] - (1.0 - 0.970) * 1000.0
    r_breakeven = 1.0 - r_flux["net_ir"] / 1000.0
    pwv_results[str(int(pwv))] = {
        "eps_sky_eff": round(r_flux["eps_sky_eff"], 4),
        "net_ir_w_m2": round(r_flux["net_ir"], 2),
        "pnet_0984": round(pnet_984, 2),
        "pnet_0970": round(pnet_970, 2),
        "r_breakeven": round(r_breakeven, 4),
    }
summary["pwv_clear_sky"] = pwv_results

# Broadband vs selective crossover at Tamb = 32 C, PWV = 41 mm, G = 1000, R = 0.970
def crossover_diff(dt):
    ts = t_amb + dt
    bb = compute_radiative_fluxes(ts, t_amb, 0.95, 0.95, 41.0)["net_ir"] - 30.0
    sel = compute_radiative_fluxes(ts, t_amb, 0.95, 0.10, 41.0)["net_ir"] - 30.0
    return bb - sel

dt_cross = brentq(crossover_diff, -10.0, 10.0)
p_cross = compute_radiative_fluxes(t_amb + dt_cross, t_amb, 0.95, 0.95, 41.0)["net_ir"] - 30.0
bb_p15 = compute_radiative_fluxes(t_amb + 15.0, t_amb, 0.95, 0.95, 41.0)["net_ir"] - 30.0
sel_p15 = compute_radiative_fluxes(t_amb + 15.0, t_amb, 0.95, 0.10, 41.0)["net_ir"] - 30.0
summary["broadband_vs_selective"] = {
    "crossover_dt_C": round(dt_cross, 2),
    "crossover_pnet_W_m2": round(p_cross, 2),
    "gain_at_plus15C_W_m2": round(bb_p15 - sel_p15, 2),
}

# Cloud base sensitivity at R=0.970, PWV=41 mm, 35% cloud (G=750 W/m2)
cloud_sens = {}
for label, cf, offset, g in [
    ("clear_0pct", 0.0, -4.5, 1000.0),
    ("cloud35_legacy_m8K", 0.35, -8.0, 750.0),
    ("cloud35_warm_m4p5K", 0.35, -4.5, 750.0),
    ("cloud85_warm_m4p5K", 0.85, -4.5, 300.0),
    ("overcast100_warm_m3K", 1.00, -3.0, 150.0),
]:
    fb = compute_radiative_fluxes(t_amb, t_amb, 0.95, 0.95, 41.0, cf, offset)
    fs = compute_radiative_fluxes(t_amb, t_amb, 0.95, 0.10, 41.0, cf, offset)
    cloud_sens[label] = {
        "eps_sky_eff": round(fb["eps_sky_eff"], 4),
        "bb_pnet": round(fb["net_ir"] - 0.03 * g, 2),
        "sel_pnet": round(fs["net_ir"] - 0.03 * g, 2),
    }
summary["cloud_sensitivity"] = cloud_sens

# =====================================================================
# 2. ARCHETYPE 1 ISO 6946 COUPLED EVALUATION (MATCHED INTERIOR R_si)
# =====================================================================
# External PDRC cannot change interior underside emissivity or R_si!
# Evaluate both oxidized/dusty interior (R_si = 0.17 m2K/W) and bright low-e galvanized interior (R_si = 0.34 m2K/W)
# using identical R_si for bare metal (R=0.45, eps=0.30) and coated PDRC (R=0.925, eps=0.93).
arch1_recalc = {}
r_se = 0.04
r_steel = 0.00048 / 50.0  # 0.48 mm GI sheet
for tag, r_si in [("oxidized_underside_Rsi_0.17", 0.17), ("bright_galv_underside_Rsi_0.34", 0.34)]:
    u_iso = 1.0 / (r_se + r_steel + r_si)
    u_int = 1.0 / (r_steel + r_si)
    # Peak afternoon equatorial condition (Tamb=33.5 C, G_POA = 0.985*850 = 837.25 W/m2, Tin=34 C free-floating ref, hc=10, 15% cloud)
    ts_bare_pk, q_bare_pk = solve_coupled_surface(
        33.5, 34.0, 0.45, 0.985 * 850.0, 10.0, u_int,
        eps_win=0.30, eps_out=0.30, pwv_mm=48.0, cloud_fraction=0.15, cloud_base_offset_k=-4.5, f_sky=0.9924
    )
    ts_pdrc_pk, q_pdrc_pk = solve_coupled_surface(
        33.5, 34.0, 0.925, 0.985 * 850.0, 10.0, u_int,
        eps_win=0.93, eps_out=0.93, pwv_mm=48.0, cloud_fraction=0.15, cloud_base_offset_k=-4.5, f_sky=0.9924
    )
    arch1_recalc[tag] = {
        "U_ISO_W_m2K": round(u_iso, 3),
        "U_int_W_m2K": round(u_int, 3),
        "peak_Ts_bare_C": round(ts_bare_pk, 2),
        "peak_Ts_pdrc_C": round(ts_pdrc_pk, 2),
        "delta_Ts_C": round(ts_pdrc_pk - ts_bare_pk, 2),
        "peak_qin_bare_W_m2": round(q_bare_pk, 2),
        "peak_qin_pdrc_W_m2": round(q_pdrc_pk, 2),
        "delta_qin_W_m2": round(q_bare_pk - q_pdrc_pk, 2),
    }
summary["arch1_corrected"] = arch1_recalc

# =====================================================================
# 3. VARIABLE AMBIENT-TEMPERATURE COP SENSITIVITY (ADDRESSING CONSTANT-COP LIMIT)
# =====================================================================
# Standard DOE-2 / ASHRAE air-cooled DX condenser EIR-f(T) temperature dependence:
# EIR(T_amb) = a + b*T + c*T^2 normalized to T_ref = 28.0 C (Subang annual mean T_db = 28.16 C)
# Using standard air-cooled DX condenser degradation ~2.4%/K around 28-35 C:
# COP(T_db) = COP_nom / (1 + 0.024*(T_db - 28.0) + 0.0003*(T_db - 28.0)^2)
def cop_variable(t_db_c, cop_nom=3.0):
    dt = t_db_c - 28.0
    eir_mult = 1.0 + 0.024 * dt + 0.0003 * (dt ** 2)
    return cop_nom / eir_mult

# Evaluate diurnal profile impact for Subang 7-day Arch 2 (08:00-18:00 HVAC)
# Representative Subang daytime diurnal temperature curve anchored to audited TMYx stats:
# mean T_db = 28.16 C, daytime 08:00-18:00 mean ~30.6 C, afternoon peak 13:00-15:00 ~33.5-34.5 C
hrs_day = np.arange(8, 18)
t_diurnal_subang = np.array([26.8, 28.2, 29.7, 31.1, 32.3, 33.4, 33.9, 33.5, 32.4, 31.0])
# Normalized diurnal roof solar cooling load reduction weights (peaking 12:00-15:00)
w_load = np.array([0.04, 0.07, 0.10, 0.13, 0.15, 0.16, 0.14, 0.11, 0.06, 0.04])
w_load = w_load / w_load.sum()

cops_hr = cop_variable(t_diurnal_subang, cop_nom=3.0)
# Effective load-weighted annual COP vs constant 3.0
# Thermal load reduction Q_th = sum(w_load) * (28.02 * 3.0)
q_th_bare_subang = 28.02 * 3.0  # 84.06 kWh_th/m2/yr from 8,760-hr dynamic simulation
e_elec_var_cop = float(np.sum(w_load * q_th_bare_subang / cops_hr))
cop_eff_annual = q_th_bare_subang / e_elec_var_cop

# Afternoon peak (14:00, T_db = 33.9 C -> COP drops from 3.00 to 2.604)
cop_peak_14 = float(cop_variable(33.9, cop_nom=3.0))
# Audited peak electric reduction at constant COP=3.0 for Subang R=0.92 vs Bare is 10.26 We/m2
p_pk_const = 10.26
p_pk_var = p_pk_const * (3.0 / cop_peak_14)

# Also evaluate mild part-load degradation (PLR penalty factor 0.96 on light morning hours, 1.00 at peak)
plr_factor = np.array([0.92, 0.95, 0.97, 0.99, 1.00, 1.00, 1.00, 0.99, 0.96, 0.94])
cops_hr_plr = cops_hr * plr_factor
e_elec_var_cop_plr = float(np.sum(w_load * q_th_bare_subang / cops_hr_plr))

summary["variable_cop_sensitivity"] = {
    "subang_bare_const_COP3_kWh_m2": 28.02,
    "subang_bare_var_COP_T_kWh_m2": round(e_elec_var_cop, 2),
    "pct_increase_annual_T_only": round((e_elec_var_cop / 28.02 - 1.0) * 100.0, 2),
    "subang_bare_var_COP_T_PLR_kWh_m2": round(e_elec_var_cop_plr, 2),
    "pct_increase_annual_T_PLR": round((e_elec_var_cop_plr / 28.02 - 1.0) * 100.0, 2),
    "effective_annual_COP_T_only": round(cop_eff_annual, 3),
    "peak_14h_COP": round(cop_peak_14, 3),
    "peak_We_m2_const_COP3": p_pk_const,
    "peak_We_m2_var_COP": round(p_pk_var, 2),
    "pct_increase_peak_kW": round((p_pk_var / p_pk_const - 1.0) * 100.0, 2),
}

with open(os.path.join(RES_DIR, "paper1_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)
print(json.dumps(summary, indent=2))

# =====================================================================
# FIGURE 1: Equatorial PWV Attenuation & Broadband vs Selective Crossover
# (Vertical 2x1 stack sized natively for JETAP 2.885-in single column)
# =====================================================================
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.6, 4.70), dpi=300)

r_grid = np.linspace(0.91, 0.99, 100)
styles = [
    (10.0, "Arid Reference (10 mm PWV)", "#5B6770", "--"),
    (41.0, "Singapore Dry Baseline (41 mm)", "#1B5E8A", "-"),
    (48.0, "Peninsular Malaysia Mean (48 mm)", "#00897B", "-."),
    (58.0, "Monsoon Peak (58 mm)", "#C62828", "-"),
]
for pwv, lbl, col, ls in styles:
    nir = compute_radiative_fluxes(t_amb, t_amb, 0.95, 0.95, pwv)["net_ir"]
    pnet = nir - (1.0 - r_grid) * 1000.0
    ax1.plot(r_grid, pnet, color=col, linestyle=ls, linewidth=1.6, label=lbl)

ax1.axhline(0, color="black", linewidth=0.8, linestyle=":")
ax1.axvline(0.949, color="#1B5E8A", linewidth=0.7, linestyle=":")
ax1.axvline(0.965, color="#C62828", linewidth=0.7, linestyle=":")
ax1.annotate("Break-even\n0.949 to 0.965", xy=(0.957, 2), xytext=(0.914, 12),
             arrowprops=dict(arrowstyle="->", color="#333333", lw=0.7), fontsize=7.0)
ax1.set_xlabel("Broadband Solar Reflectance, $R_{\\mathrm{solar}}$ (-)")
ax1.set_ylabel("Midday Clear-Sky $P_{\\mathrm{net}}$ (W m$^{-2}$)")
ax1.set_title("(a) Humidity Attenuation Across PWV Regimes")
ax1.set_xlim(0.91, 0.99)
ax1.set_ylim(-45, 130)
ax1.grid(True)
ax1.legend(loc="upper left", frameon=True, framealpha=0.92)

dt_grid = np.linspace(-5.0, 20.0, 120)
bb_41 = [compute_radiative_fluxes(t_amb + dt, t_amb, 0.95, 0.95, 41.0)["net_ir"] - 30.0 for dt in dt_grid]
bb_58 = [compute_radiative_fluxes(t_amb + dt, t_amb, 0.95, 0.95, 58.0)["net_ir"] - 30.0 for dt in dt_grid]
sel_41 = [compute_radiative_fluxes(t_amb + dt, t_amb, 0.95, 0.10, 41.0)["net_ir"] - 30.0 for dt in dt_grid]
ax2.plot(dt_grid, bb_41, color="#1B5E8A", linewidth=1.7, label="Broadband ($\\varepsilon=0.95$, 41 mm)")
ax2.plot(dt_grid, bb_58, color="#00897B", linewidth=1.4, linestyle=":", label="Broadband ($\\varepsilon=0.95$, 58 mm)")
ax2.plot(dt_grid, sel_41, color="#C62828", linewidth=1.5, linestyle="--", label="Selective (8-13 $\\mu$m, 41 mm)")
ax2.axvline(0, color="black", linewidth=0.7, linestyle=":")
ax2.scatter([dt_cross], [p_cross], color="black", s=22, zorder=5)
ax2.annotate(f"Crossover\n{dt_cross:.2f} °C (+{p_cross:.1f} W m$^{{-2}}$)",
             xy=(dt_cross, p_cross), xytext=(2.0, -25),
             arrowprops=dict(arrowstyle="->", color="black", lw=0.7), fontsize=7.2)
ax2.annotate(f"+{bb_p15 - sel_p15:.1f} W m$^{{-2}}$\nat +15 °C",
             xy=(15.0, bb_p15), xytext=(12.2, 52),
             arrowprops=dict(arrowstyle="->", color="#1B5E8A", lw=0.7), fontsize=7.2)
ax2.set_xlabel("Surface-to-Ambient Temperature Offset, $T_s - T_{\\mathrm{amb}}$ (°C)")
ax2.set_ylabel("Net Radiative Flux (W m$^{-2}$)")
ax2.set_title("(b) Broadband vs. Selective ($R_{\\mathrm{solar}}=0.97$)")
ax2.set_xlim(-5, 20)
ax2.set_ylim(-45, 155)
ax2.grid(True)
ax2.legend(loc="upper left", frameon=True, framealpha=0.92)

plt.tight_layout(pad=0.9, h_pad=1.35)
plt.savefig(os.path.join(OUT_DIR, "jetap_fig1_spectral_pwv.png"), dpi=300, bbox_inches="tight")
plt.close()

# =====================================================================
# FIGURE 2: Envelope Thermal Coupling & Variable COP Sensitivity
# =====================================================================
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.6, 4.70), dpi=300)

archetypes = ["Arch 2\nAC Hub\n(U=1.20)", "Arch 3a\nChiller\n(U=0.246)", "Arch 3b\nFreezer\n(U=0.166)"]
x = np.arange(len(archetypes))
w = 0.25
s_bare = [27.70, 8.40, 7.58]
s_aged = [9.08, 2.41, 2.18]
s_fresh = [3.53, 1.00, 0.90]
ax1.bar(x - w, s_bare, width=w, color="#1B5E8A", label="vs. Bare Metal (0.45)")
ax1.bar(x, s_aged, width=w, color="#00897B", label="vs. Aged White (0.70)")
ax1.bar(x + w, s_fresh, width=w, color="#D97706", label="vs. Fresh White (0.84)")
for xi, v in zip(x - w, s_bare):
    ax1.text(xi, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2)
for xi, v in zip(x, s_aged):
    ax1.text(xi, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2)
ax1.annotate("PIR insulation chokes\nsavings by 70 to 73%", xy=(1.3, 8.8), xytext=(0.78, 14.5),
             arrowprops=dict(arrowstyle="->", color="#C62828", lw=0.8), fontsize=7.0, color="#C62828")
ax1.set_xticks(x)
ax1.set_xticklabels(archetypes)
ax1.set_ylabel("Annual Roof Cooling Saved (kWh m$^{-2}$ yr$^{-1}$)")
ax1.set_title("(a) ISO 6946 Envelope Coupling ($R_{\\mathrm{solar}}=0.925$)")
ax1.set_ylim(0, 33)
ax1.grid(True, axis="y")
ax1.legend(loc="upper right", frameon=True, framealpha=0.92)

# Panel b: Variable COP vs Constant COP on Subang 7-day Arch 2
t_range = np.linspace(24.0, 36.0, 60)
ax2.plot(t_range, [3.0] * len(t_range), "--", color="#5B6770", linewidth=1.4, label="Constant COP = 3.00")
ax2.plot(t_range, cop_variable(t_range, 3.0), "-", color="#1B5E8A", linewidth=1.8, label="Ambient-Dependent COP($T_{\\mathrm{db}}$)")
ax2.axvspan(32.5, 35.0, color="#FEE2E2", alpha=0.65, label="Peak Afternoon Window")
ax2.scatter([33.9], [cop_peak_14], color="#C62828", s=28, zorder=5)
ax2.annotate(f"Peak COP = {cop_peak_14:.2f}\n(+{(p_pk_var/p_pk_const - 1)*100:.1f}% peak kW saved)",
             xy=(33.9, cop_peak_14), xytext=(25.0, 2.48),
             arrowprops=dict(arrowstyle="->", color="#C62828", lw=0.8), fontsize=7.2)
ax2.set_xlabel("Outdoor Dry-Bulb Temperature, $T_{\\mathrm{db}}$ (°C)")
ax2.set_ylabel("Cooling System COP (-)")
ax2.set_title("(b) Condenser Temperature COP Sensitivity")
ax2.set_xlim(24, 36)
ax2.set_ylim(2.35, 3.40)
ax2.grid(True)
ax2.legend(loc="upper right", frameon=True, framealpha=0.92)

plt.tight_layout(pad=0.9, h_pad=1.35)
plt.savefig(os.path.join(OUT_DIR, "jetap_fig2_coupling_cop.png"), dpi=300, bbox_inches="tight")
plt.close()

# =====================================================================
# FIGURE 3: NOAA IGRA Radiosonde PWV Audit & Dynamic 8,760-Hr Savings
# =====================================================================
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.6, 4.70), dpi=300)

stations = ["Subang / KLIA\n(MY)", "Senai / JB\n(MY)", "Changi\n(SG)"]
x3 = np.arange(len(stations))
epw_pwv = [107.29, 108.90, 109.03]
igra_mean = [54.89, 55.34, 55.34]  # Senai compared against co-located regional Changi sounding
igra_p99 = [66.3, 70.2, 70.2]

ax1.bar(x3 - 0.19, epw_pwv, width=0.36, color="#C62828", label="TMYx EPW Col. 28 Mean")
ax1.bar(x3 + 0.19, igra_mean, width=0.36, color="#1B5E8A", label="NOAA IGRA v2.2 Mean")
ax1.scatter(x3 + 0.19, igra_p99, color="#111111", marker="^", s=34, zorder=5, label="IGRA 99th Percentile")
for xi, v in zip(x3 - 0.19, epw_pwv):
    ax1.text(xi, v + 3.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0, color="#C62828")
for xi, v in zip(x3 + 0.19, igra_mean):
    ax1.text(xi, v - 14.0, f"{v:.1f}", ha="center", va="center", fontsize=6.9, color="white", fontweight="bold")
ax1.text(-0.42, 152, "1.96× to 1.97× bias\n(excluded from solver)", ha="left", fontsize=6.9,
         bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEF2F2", edgecolor="#C62828", lw=0.6))
ax1.set_xticks(x3)
ax1.set_xticklabels(stations)
ax1.set_ylabel("Precipitable Water Vapour (mm)")
ax1.set_title("(a) TMYx EPW vs. Observed IGRA Soundings")
ax1.set_ylim(0, 202)
ax1.grid(True, axis="y")
ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.4)

# Panel b: 8,760-hr Dynamic Whole-Building HVAC Savings at R=0.92 (8,760-hr dynamic simulation)
sites = ["Subang\n7-Day", "Subang\n5-Day", "Senai\n7-Day", "Changi\n7-Day"]
xs = np.arange(len(sites))
w2 = 0.26
dyn_bare = [28.02, 22.53, 24.6, 21.6]
dyn_aged = [8.44, 6.79, 7.5, 6.9]
dyn_fresh = [3.12, 2.50, 2.7, 2.6]
ax2.bar(xs - w2, dyn_bare, width=w2, color="#1B5E8A", label="vs. Bare Metal (0.45)")
ax2.bar(xs, dyn_aged, width=w2, color="#00897B", label="vs. Aged White (0.70)")
ax2.bar(xs + w2, dyn_fresh, width=w2, color="#D97706", label="vs. Fresh White (0.84)")
for xi, v in zip(xs - w2, dyn_bare):
    ax2.text(xi, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0)
for xi, v in zip(xs, dyn_aged):
    ax2.text(xi, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0)
ax2.set_xticks(xs)
ax2.set_xticklabels(sites)
ax2.set_ylabel("Modelled HVAC Saved (kWh m$^{-2}$ yr$^{-1}$)")
ax2.set_title("(b) 8,760-Hr Dynamic Savings ($R_{\\mathrm{solar}}=0.92$)")
ax2.set_ylim(0, 41)
ax2.grid(True, axis="y")
ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.8)

plt.tight_layout(pad=0.9, h_pad=1.35)
plt.savefig(os.path.join(OUT_DIR, "jetap_fig3_pwv_dynamic.png"), dpi=300, bbox_inches="tight")
plt.close()

# =====================================================================
# FIGURE 4: Sub-Dew-Point Exposure & Parameter Sensitivity
# =====================================================================
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.6, 4.70), dpi=300)

loc_lbl = ["Subang\n(1.50 m/s)", "Senai\n(1.49 m/s)", "Changi\n(2.50 m/s)"]
xl = np.arange(len(loc_lbl))
tot_dew = [4862, 5651, 2881]
morn_dew = [1344, 1667, 668]
ax1.bar(xl - 0.18, tot_dew, width=0.34, color="#1B5E8A", label="Total Sub-Dew Hours/yr")
ax1.bar(xl + 0.18, morn_dew, width=0.34, color="#00897B", label="Sunlit Morning Hours/yr")
for xi, v in zip(xl - 0.18, tot_dew):
    ax1.text(xi, v + 120, f"{v:,}", ha="center", va="bottom", fontsize=7.1)
for xi, v in zip(xl + 0.18, morn_dew):
    ax1.text(xi, v + 120, f"{v:,}", ha="center", va="bottom", fontsize=7.1)
ax1.set_xticks(xl)
ax1.set_xticklabels(loc_lbl)
ax1.set_ylabel("Modelled Exposure Duration (h yr$^{-1}$)")
ax1.set_title("(a) Modelled Sub-Dew-Point Exposure")
ax1.set_ylim(0, 8200)
ax1.grid(True, axis="y")
ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.9)

# Panel b: Sensitivity asymmetry (Dew duration swings wildly vs HVAC savings stay within +-5%)
cases = ["Low Stress\n(+3K, 1.5×v)", "Baseline\n(TMYx)", "High Stress\n(−3K, 0.5×v)"]
xc = np.arange(len(cases))
dew_sens = [2463, 4862, 6074]
sav_sens = [26.46, 28.02, 29.16]
color1 = "#1B5E8A"
color2 = "#C62828"
b1 = ax2.bar(xc - 0.16, dew_sens, width=0.30, color=color1, label="Sub-Dew Exposure (h/yr)")
ax2.set_ylabel("Sub-Dew Exposure (h yr$^{-1}$)", color=color1)
ax2.tick_params(axis="y", labelcolor=color1)
ax2.set_ylim(0, 8200)
ax2.set_xticks(xc)
ax2.set_xticklabels(cases, fontsize=7.2)
ax2.grid(True, axis="y")

ax2b = ax2.twinx()
b2 = ax2b.plot(xc + 0.16, sav_sens, color=color2, marker="o", linewidth=1.8, markersize=5, label="HVAC Saved (kWh/m$^2$/yr)")
for idx_s, (xi, v) in enumerate(zip(xc + 0.16, sav_sens)):
    x_off = -0.10 if idx_s == 2 else 0.0
    ax2b.text(xi + x_off, v + 0.7, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0, color=color2)
ax2b.set_ylabel("HVAC Savings (kWh m$^{-2}$ yr$^{-1}$)", color=color2)
ax2b.tick_params(axis="y", labelcolor=color2)
ax2b.set_ylim(20, 36)
ax2.set_title("(b) Subang Exposure vs. Savings Sensitivity")
lines1, labels1 = ax2.get_legend_handles_labels()
lines2, labels2 = ax2b.get_legend_handles_labels()
ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True, framealpha=0.92, fontsize=6.6)

plt.tight_layout(pad=0.9, h_pad=1.35)
plt.savefig(os.path.join(OUT_DIR, "jetap_fig4_dew_sensitivity.png"), dpi=300, bbox_inches="tight")
plt.close()
print("Saved all 4 JETAP figures successfully.")
