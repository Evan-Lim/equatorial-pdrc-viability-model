# Equatorial PDRC Physical Viability Model

Reproducible computational code accompanying the manuscript:

> *Equatorial Viability Boundaries of Passive Daytime Radiative Cooling for Metallic Enclosures and Industrial Roofs in Malaysia and Singapore* (submitted to the *Journal of Engineering Technology and Applied Physics*, MMU Press).

## Overview

This repository provides the deterministic Python solver and plotting suite used to evaluate:

1. **Spectral-Hemispherical Radiative Transfer (2.5 to 50.0 µm, 90 polar angles)** across continuous Beer-Lambert precipitable water vapour (PWV) scaling from 10 to 58 mm, Kirchhoff thermal emission-absorption balance, broadband versus selective crossover, warm equatorial cloud-base calibration, and mesh-convergence verification.
2. **ISO 6946 Coupled Roof and Enclosure Screening** comparing uninsulated single-skin metal warehouses (holding identical interior surface resistance across bare and coated states), lightly insulated air-conditioned metal hubs, polyisocyanurate (PIR) cold-chain roofs, and separated roof-and-wall 75 m² active shells for containerised 40-foot battery storage enclosures.
3. **Ambient-Dependent Chiller COP Sensitivity** using a quadratic condenser-temperature modifier to quantify peak afternoon electrical demand and annual HVAC cooling-savings shifts relative to constant-COP baselines.
4. **Regional TMYx / NOAA IGRA v2.2 Meteorological Summaries** and sub-dew-point exposure sensitivity across Subang (Kuala Lumpur), Senai (Johor Bahru), and Changi (Singapore).

## Quick Start

```bash
pip install -r requirements.txt
python src/run_equatorial_pdrc_model.py
```

Running the script deterministically regenerates `results/paper1_summary.json` and all four 300-DPI manuscript figures inside `figures/`.

## Repository Structure

```text
equatorial-pdrc-viability-model/
├── src/
│   └── run_equatorial_pdrc_model.py
├── results/
│   └── paper1_summary.json
├── figures/
│   ├── jetap_fig1_spectral_pwv.png
│   ├── jetap_fig2_coupling_cop.png
│   ├── jetap_fig3_pwv_dynamic.png
│   └── jetap_fig4_dew_sensitivity.png
├── requirements.txt
├── LICENSE
└── README.md
```

## License

Released under the MIT License.
