# Balancing Participation and Incentives in Queue-Aware Traffic Routing

Official simulation code, experimental data, and figure generation scripts for the preprint:
> **Vlad Kapitsa (2026).** *Balancing Participation and Incentives in Queue-Aware Traffic Routing.* Zenodo.  
> **DOI:** [10.5281/zenodo.25448338](https://zenodo.org/records/25448338)


---

## Overview

This repository provides a discrete-time mesoscopic traffic simulator built on `NetworkX` to study **mixed-autonomy routing** on signalized street networks with finite link capacities and spatial queue spillbacks.

We evaluate the two-dimensional trade-off between:
* **Participation rate (\(\alpha \in [0.0, 1.0]\)):** the fraction of compliant drivers (e.g., taxi or ride-hailing fleets) responding to congestion incentives.
* **Incentive sensitivity (\(k \in [1.0, 3.0]\)):** the multiplier amplifying perceived queue delays to encourage detours onto uncongested streets.

### Key Findings
1. **Pareto-Improving Congestion Relief:** On a \(6 \times 6\) signalized grid under peak demand (\(\lambda = 5.0\), 20 seeds), queue-aware incentives reduce censored mean travel time by **14.1%** (\(40.35 \to 34.66\) ticks) and increase trip completion from **67% to 78%**, benefiting both motivated (\(37.55\) ticks) and selfish (\(38.63\) ticks) cohorts.
2. **Operational Isoquants (\(\alpha \leftrightarrow k\) Substitution):** Motivating **20%** of drivers with a strong multiplier (\(k = 3.0\), mean time \(38.19\)) achieves nearly the same relief as motivating **80%** of drivers with a weak multiplier (\(k = 1.3\), mean time \(38.16\)).
3. **Queue Awareness vs. Blind Dispersion:** A random-detour baseline degrades mean travel time to **\(66.08\) ticks** (\(29\%\) completion), proving that gains require real-time queue feedback.
4. **Topological Boundaries:** On a two-bridge bottleneck network, routing incentives yield only a **1.7%** travel-time reduction (\(61.23 \to 60.21\) ticks), demonstrating that minimum-cut capacity constrains routing-based interventions.

![Performance Heatmaps](figures/fig2_heatmaps.png)

---

## Repository Structure

```text
.
├── simulation.py          # Main simulation engine, parameter sweeps, and plotting
├── requirements.txt       # Python dependencies
├── data/                  # Cached CSV results across 20 random seeds
│   ├── res_grid.csv
│   ├── res_base.csv
│   └── res_bridges_lam5.csv
└── figures/               # Generated publication figures (PDF & PNG)
    ├── fig1_topologies.png
    ├── fig2_heatmaps.png
    └── fig3_comparison.png
```

---

## Quick Start

### 1. Installation
```bash
git clone https://github.com/ProphetSunboy/queue-aware-routing-sim.git
cd queue-aware-routing-sim
pip install -r requirements.txt
```

### 2. Reproduce Figures from Cached Data (< 2 seconds)
If the `data/` directory contains the precomputed CSV files, run:
```bash
python simulation.py
```

### 3. Re-run Full Simulations from Scratch (~8–10 minutes)
To execute the entire parameter grid (`alpha` $\times$ `k` $\times$ 20 seeds) and regenerate all CSVs and plots:
```bash
python simulation.py --run
```

---

## Citation

If you use this code or data in your research, please cite:
```bibtex
@misc{kapitsa2026routing,
  author       = {Kapitsa, Vlad},
  title        = {Balancing Participation and Incentives in Queue-Aware Traffic Routing},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25448338}
}
```
