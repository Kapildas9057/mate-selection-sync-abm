# Empirically Calibrated Hybrid Path A + Path B Mate-Selection & Synchronization Pipeline

Modular, deterministic Python 3.11+ research codebase coupling archival speed-dating econometric calibration (**Stage 1: Path A**) with a 24-month multi-attachment neurobiological Agent-Based Model (**Stage 2: Path B**) and a 500-draw ±30% Latin Hypercube sensitivity suite.

## Scientific Integrity Guardrails
1. **Local Archival Data Only:** `src/data_loader.py` recursively searches `.`, `data/`, `raw/`, and `datasets/` for Fisman & Iyengar's `Speed Dating Data.csv` (`ISO-8859-1` encoding, `8,378 × 195`). It **never** performs silent network downloads and **never** generates synthetic speed-dating rows.
2. **Zero P-Hacking / Locked Parameters:** All regression specifications, acquaintance-decay constants, regime vectors, and adult attachment matrices are locked in `src/config.py`.
3. **Bit-for-Bit Reproducibility:** Every stochastic draw uses explicit `np.random.SeedSequence` / `np.random.default_rng` seeds (`100..129` across 30 Monte Carlo seeds; `500` QMC Latin Hypercube draws) verified by `pytest tests/test_integrity.py`.

## Repository Layout
```text
├── data/
│   └── README_DATA.md            # Archival CSV placement & schema documentation
├── src/
│   ├── __init__.py
│   ├── config.py                 # Locked constants, regime profiles, attachment matrix, seeds
│   ├── data_loader.py            # Local Speed Dating Data.csv discovery & SHA-256 audit
│   ├── path_a_calibration.py     # Stage 1: Clustered Logit (Models 1-3), LOO, VIF, 4-Archetypes
│   ├── bridge_entry_gate.py      # Hybrid Path A -> Path B calibrated Month-0 gate & looks decay
│   ├── path_b_simulation.py      # Stage 2: Exp 1 (240k) & Exp 2 (540k) + Mann-Whitney/Holm/Cliff's d
│   ├── sensitivity_lhs.py        # Demographic/cultural prior sweeps + 500-draw ±30% LHS audit
│   ├── plotting.py               # 6 publication-ready 300-DPI PNG figures
│   └── results_exporter.py       # Generates RESULTS_OBTAINED.md, RESULTS_OBTAINED.xlsx, results_all.json
├── tests/
│   └── test_integrity.py         # Pytest integrity checks (LOO zero-leakage, dyad totals, determinism, LHS)
├── outputs/                      # Auto-generated JSON, CSV, XLSX, MD, and 300-DPI PNG deliverables
├── run_all.py                    # Single CLI entrypoint executing the entire pipeline end-to-end
├── requirements.txt
└── README.md
```

## Quickstart
1. Place `Speed Dating Data.csv` into `data/Speed Dating Data.csv` (see `data/README_DATA.md`).
2. Activate the virtual environment and run the integrity test suite:
   ```powershell
   .\.venv\Scripts\python.exe -m pytest tests/test_integrity.py -v
   ```
3. Execute the full end-to-end empirical + simulation + sensitivity pipeline:
   ```powershell
   .\.venv\Scripts\python.exe run_all.py
   ```
4. Launch the interactive **SyncLab Mathematical Love Calculator, Present Status Review & Duration Forecaster** website locally:
   ```powershell
   .\.venv\Scripts\python.exe run_web.py
   ```
   *(Live Firebase Hosting: https://synclab-love-abm.web.app | GitHub Pages: https://kapildas9057.github.io/mate-selection-sync-abm/)*

