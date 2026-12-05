# RESULTS OBTAINED — Empirically Calibrated Mate-Selection & Synchronization Study

## Executive Hypothesis Scorecard

| Hypothesis | Description | Verdict | Exact Empirical / Simulation Evidence |
| :--- | :--- | :--- | :--- |
| **H1** | Empirical Stage-1 Behavioral Sync, Selectivity & Real Male Archetypes | **PARTIALLY SUPPORTED** | Model 1 fun/shared-interest sync slopes positive & significant=True (β_fun=+0.465, p=1.12e-21; β_shar=+0.457, p=6.58e-26); LOO penalty sig in M1=True (β_LOO=-0.183, p=1.03e-06; β_LOO²=-0.011, p=0.7161), M3(no prob_o)=True; 4-min cold-date Archetype tests: Arch3>Arch2=False (Δ=-6.31 pp, p=0.1206), Arch3>Arch4=True (Δ=+15.12 pp, p=0.0009). |
| **H2** | 24-Month Dyadic Survival Superiority of Perfect Synchronization | **SUPPORTED** | Perfect vs Hypo M24 Δ=+24.68 pp (Holm p=2.42e-12, Cliff's δ=+1.000); Perfect vs Hyper M24 Δ=+24.68 pp (Holm p=2.42e-12, Cliff's δ=+1.000); 500-draw ±30% LHS joint pass rate=100.0% (threshold ≥90.0%). |
| **H3** | Acquaintance-Duration Crossover (Sub-5 + Perfect Overtakes Top-Decile + Hypo/Hyper at t_pre=9) | **SUPPORTED** | At t_pre=9 mo: Sub-5+Perfect vs Top-Decile+Hypo M24 Δ=+2.73 pp (Holm p=2.33e-12, Cliff's δ=+1.000); Sub-5+Perfect vs Top-Decile+Hyper M24 Δ=+2.73 pp (Holm p=2.33e-12, Cliff's δ=+1.000); 500-draw ±30% LHS joint pass rate=94.8% (threshold ≥90.0%). |

## Archival Dataset & Pre-Processing Integrity Audit

- **Detected Local File:** `data/Speed Dating Data.csv`
- **SHA-256 Checksum:** `fda9a924b18880fabe6c7a71961cff20aa3c7cc2a5aa8d6e823c2fc41893814c`
- **Raw Shape:** `8,378 rows × 195 columns` | Unique `iid`: `551` | Waves: `21` (Archival Match: `True`)
- **Clean Listwise Analytic Sample (`N_clean`):** `6,962` dyads (`83.10%` retained) across `551` participant clusters; Baseline Partner Acceptance (`dec_o`) = `43.16%`.
- **Gender Coding Audit:** `0 = Female (n=274)`, `1 = Male (n=277)`, Opposite-gender dyad share = `100.00%`.
- **Additional Raw/Key Files Logged:** `None`

## Table R1: Stage 1 Participant-Clustered Logistic Regressions (`dec_o`)

| Predictor | M1 β (SE) | M1 OR [95% CI] | M1 p-value | Linear VIF | M2 (Wave FE) β (p) | M3 (No `prob_o`) β (p) | Suppressor Flag |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `const` | -0.3226 (0.0611) | 0.724 [0.643, 0.816] | 1.28e-07 | — | +0.087 (0.6366) | -0.321 (7.47e-08) | None |
| `z_attr_o` | +1.0574 (0.0492) | 2.879 [2.614, 3.170] | 1.33e-102 | 1.68 | +1.074 (4.17e-104) | +1.029 (2.31e-100) | None |
| `z_fun_o` | +0.4647 (0.0486) | 1.591 [1.447, 1.750] | 1.12e-21 | 2.25 | +0.464 (3.18e-22) | +0.506 (6.51e-26) | None |
| `z_shar_o` | +0.4566 (0.0434) | 1.579 [1.450, 1.719] | 6.58e-26 | 1.91 | +0.473 (9.66e-27) | +0.596 (6.57e-47) | None |
| `z_sinc_o` | -0.2594 (0.0496) | 0.772 [0.700, 0.850] | 1.68e-07 | 2.01 | -0.241 (1.16e-06) | -0.194 (7.94e-05) | SIG SUPPRESSOR (r_biv=+0.207) |
| `z_intel_o` | +0.0753 (0.0525) | 1.078 [0.973, 1.195] | 0.1516 | 2.39 | +0.084 (0.1116) | +0.057 (0.2681) | None |
| `z_amb_o` | -0.2807 (0.0441) | 0.755 [0.693, 0.823] | 1.98e-10 | 1.84 | -0.288 (7.73e-11) | -0.266 (8.04e-10) | SIG SUPPRESSOR (r_biv=+0.184) |
| `z_prob_o` | +0.4312 (0.0383) | 1.539 [1.428, 1.659] | 2.05e-29 | 1.34 | +0.454 (1.07e-30) | Excluded | None |
| `z_LOO` | -0.1832 (0.0375) | 0.833 [0.774, 0.896] | 1.03e-06 | 1.08 | -0.192 (1.78e-07) | -0.168 (4.91e-06) | None |
| `z_LOO_sq` | -0.0113 (0.0311) | 0.989 [0.930, 1.051] | 0.7161 | 1.12 (quad) | -0.036 (0.2480) | -0.014 (0.6358) | None |
| `gender` | -0.2894 (0.0736) | 0.749 [0.648, 0.865] | 8.36e-05 | 1.09 | -0.297 (2.61e-05) | -0.280 (8.63e-05) | None |

- **Model Fit Summary:** M1 McFadden Pseudo-$R^2$ = `0.2796` (LL = `-3429.16`, AIC = `6880.31`); M2 (+20 Wave FEs) Pseudo-$R^2$ = `0.2875` (LL = `-3391.66`); M3 (No `prob_o`) Pseudo-$R^2$ = `0.2644` (LL = `-3501.75`).
- **Max Linear VIF:** `2.386` (Predictors with VIF ≥ 5.0: `None`).
- **Suppressor Audit:** Sign-reversed predictors vs. positive bivariate correlation: `['z_sinc_o', 'z_amb_o']`; Statistically significant partial suppressors ($p < 0.05$): `['z_sinc_o', 'z_amb_o']`.

## Table R2: Empirical Male 4-Archetype Discovery (Columbia Speed Dating, `gender == 1`)

*Male Sample Cutoffs:* Median `attr_o` = `6.000`, Median `social_sync` = `-0.029`, Total Male Initiators Classified = `277 / 277` (100.0%).

| Archetype | n (% Males) | Mean `attr_o` | Mean Social Sync (z) | Mean Yes Rate (`dec` %) | Empirical Acceptance (`dec_o` % [95% CI]) | Mutual Match % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Arch1_HighLooks_OptSync` | 82 (29.6%) | 7.01 | +0.413 | 41.6% | **56.60%** [53.00%, 60.20%] | 23.09% |
| `Arch2_HighLooks_HypoSync` | 31 (11.2%) | 6.44 | -0.256 | 44.2% | **38.20%** [32.87%, 43.52%] | 17.78% |
| `Arch3_Sub5_OptSync` | 16 (5.8%) | 5.36 | +0.129 | 45.8% | **31.89%** [24.42%, 39.36%] | 15.84% |
| `Arch4_Sub5_HyperSync` | 40 (14.4%) | 4.90 | -0.379 | 86.4% | **16.77%** [12.68%, 20.86%] | 14.08% |
| `Other_Unclassified` | 108 (39.0%) | 5.44 | -0.208 | 40.3% | **30.42%** [26.15%, 34.69%] | 13.20% |

- **Mann-Whitney U (`Arch 3` vs `Arch 2`):** $\Delta = -6.31$ pp, $U = 178.5$, two-sided $p = 0.1206$ (Holm $p = 0.1206$), Cliff's $\delta = -0.280$.
- **Mann-Whitney U (`Arch 3` vs `Arch 4`):** $\Delta = +15.12$ pp, $U = 504.0$, two-sided $p = 0.0009$ (Holm $p = 0.0017$), Cliff's $\delta = +0.575$.

## Table R3: Stage 2 Experiment 1 — 24-Month Survival & Attachment Breakdown (`240,000` Dyads)

| Regime | M0 Gate Entry % | M3 Survival % | M12 Survival % | M24 Survival % [95% CI] | Cond. M24 Given M0 % | Secure M24 % | Dismissing M24 % | Anxious M24 % | Fearful M24 % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hypo** | 33.94% | 3.03% | 0.00% | **0.00%** [0.00%, 0.00%] | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| **Perfect** | 47.67% | 24.69% | 24.68% | **24.68%** [24.24%, 25.11%] | 51.76% | 25.46% | 14.47% | 39.85% | 19.81% |
| **Hyper** | 44.44% | 0.57% | 0.00% | **0.00%** [0.00%, 0.00%] | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| **IR** | 47.11% | 0.00% | 0.00% | **0.00%** [0.00%, 0.00%] | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |

- **H2 Contrast (`Perfect` vs `Hypo`):** $\Delta_{M24} = +24.68$ pp, $U = 900.0$, raw $p = 1.21e-12$, Holm $p = 3.62e-12$, Cliff's $\delta = +1.000$.
- **H2 Contrast (`Perfect` vs `Hyper`):** $\Delta_{M24} = +24.68$ pp, $U = 900.0$, raw $p = 1.21e-12$, Holm $p = 3.62e-12$, Cliff's $\delta = +1.000$.
- **H2 Contrast (`Perfect` vs `IR`):** $\Delta_{M24} = +24.68$ pp, $U = 900.0$, raw $p = 1.21e-12$, Holm $p = 3.62e-12$, Cliff's $\delta = +1.000$.
- **Month-3 Active Anxious-Preoccupied Passion Check (`IR` vs `Perfect`):** `IR` Mean $P_3 = 1.0000$ (`n=106` active entering M3; `0` surviving end-of-M3 conflict gate) vs. `Perfect` Mean $P_3 = 0.6817$ (`n=3323` active entering M3; `3323` surviving end-of-M3 gate); seed-level MWU $U = 840.0$, $p = 4.25e-12$, Cliff's $\delta = +1.000$.

## Table R4: Stage 2 Experiment 2 — Full `3 × 3 × 4` Factorial Crossover Matrix (`540,000` Dyads)

| Attractiveness Tier (`z_attr`) | Regime | `t_pre = 0` M24 % [95% CI] | `t_pre = 3` M24 % [95% CI] | `t_pre = 6` M24 % [95% CI] | `t_pre = 9` M24 % [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Sub-5** (`-1.0`) | `Hypo` | 0.00% [0.00%, 0.00%] | 0.00% [0.00%, 0.00%] | 0.00% [0.00%, 0.00%] | 0.00% [0.00%, 0.00%] |
| **Sub-5** (`-1.0`) | `Perfect` | 1.12% [0.96%, 1.28%] | 1.87% [1.64%, 2.11%] | 2.38% [2.13%, 2.63%] | 2.73% [2.46%, 3.00%] |
| **Sub-5** (`-1.0`) | `Hyper` | 0.00% [0.00%, 0.00%] | 0.00% [0.00%, 0.00%] | 0.00% [0.00%, 0.00%] | 0.00% [0.00%, 0.00%] |
| **Average** (`+0.0`) | `Hypo` | 0.00% [0.00%, 0.00%] | 0.00% [0.00%, 0.00%] | 0.00% [0.00%, 0.00%] | 0.00% [0.00%, 0.00%] |
| **Average** (`+0.0`) | `Perfect` | 15.15% [14.57%, 15.74%] | 15.73% [15.20%, 16.25%] | 15.77% [15.25%, 16.29%] | 16.48% [15.73%, 17.23%] |
| **Average** (`+0.0`) | `Hyper` | 0.00% [0.00%, 0.00%] | 0.00% [0.00%, 0.00%] | 0.00% [0.00%, 0.00%] | 0.00% [0.00%, 0.00%] |
| **Top-Decile** (`+1.3`) | `Hypo` | 0.00% [0.00%, 0.00%] | 0.00% [0.00%, 0.00%] | 0.00% [0.00%, 0.00%] | 0.00% [0.00%, 0.00%] |
| **Top-Decile** (`+1.3`) | `Perfect` | 67.93% [66.99%, 68.86%] | 57.99% [57.22%, 58.77%] | 53.58% [52.74%, 54.42%] | 50.63% [49.64%, 51.61%] |
| **Top-Decile** (`+1.3`) | `Hyper` | 0.00% [0.00%, 0.00%] | 0.00% [0.00%, 0.00%] | 0.00% [0.00%, 0.00%] | 0.00% [0.00%, 0.00%] |

### H3 Crossover Hypothesis Tests Across `t_pre = 0, 3, 6, 9`

| `t_pre` (Months) | Contrast | `Sub-5 + Perfect` M24 % | Comparator M24 % | Δ M24 (pp) | MWU U | Raw p | Holm p (8-Grid) | Focal t=9 Holm p | Cliff's δ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | `Sub-5+Perfect` vs `Top-Decile + Hypo` | 1.12% | 0.00% | **+1.12** | 900.0 | 1.08e-12 | 8.68e-12 | — | +1.000 |
| `0` | `Sub-5+Perfect` vs `Top-Decile + Hyper` | 1.12% | 0.00% | **+1.12** | 900.0 | 1.08e-12 | 8.68e-12 | — | +1.000 |
| `3` | `Sub-5+Perfect` vs `Top-Decile + Hypo` | 1.87% | 0.00% | **+1.87** | 900.0 | 1.17e-12 | 8.68e-12 | — | +1.000 |
| `3` | `Sub-5+Perfect` vs `Top-Decile + Hyper` | 1.87% | 0.00% | **+1.87** | 900.0 | 1.17e-12 | 8.68e-12 | — | +1.000 |
| `6` | `Sub-5+Perfect` vs `Top-Decile + Hypo` | 2.38% | 0.00% | **+2.38** | 900.0 | 1.17e-12 | 8.68e-12 | — | +1.000 |
| `6` | `Sub-5+Perfect` vs `Top-Decile + Hyper` | 2.38% | 0.00% | **+2.38** | 900.0 | 1.17e-12 | 8.68e-12 | — | +1.000 |
| `9` | `Sub-5+Perfect` vs `Top-Decile + Hypo` | 2.73% | 0.00% | **+2.73** | 900.0 | 1.16e-12 | 8.68e-12 | 2.33e-12 | +1.000 |
| `9` | `Sub-5+Perfect` vs `Top-Decile + Hyper` | 2.73% | 0.00% | **+2.73** | 900.0 | 1.16e-12 | 8.68e-12 | 2.33e-12 | +1.000 |

## Table R5: Anti-Circularity Sensitivity Sweeps & 500-Draw ±30% Latin Hypercube Audit

### 5A. Cultural & Demographic Attachment Prior Sweeps

| Population Prior | Exp1 `Perfect` M24 % | Exp1 `Hypo` M24 % | Exp1 `Hyper` M24 % | Exp2 (`t_pre=9`) `Sub-5+Perf` % | Exp2 (`t_pre=9`) `Top+Hypo` % | Exp2 (`t_pre=9`) `Top+Hyper` % | H2 & H3 Holm p < 0.05? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `NCS_Baseline` (58/22/14/6) | 24.68% | 0.00% | 0.00% | 2.73% | 0.00% | 0.00% | H2=True, H3=True |
| `Young_Cohort_15_24` | 25.15% | 0.00% | 0.00% | 2.97% | 0.00% | 0.00% | H2=True, H3=True |
| `Higher_Preoccupied_Cultural` | 26.31% | 0.00% | 0.00% | 3.54% | 0.00% | 0.00% | H2=True, H3=True |

### 5B. 500-Draw ±30% 5D Latin Hypercube Perturbation (`[0.70, 1.30]` Simultaneous Scaling)

| Contrast (`Δ_M24`) | Median (pp) | IQR (pp) | Min (pp) | Max (pp) | % Draws > 0 | ≥ 90% Threshold Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `H2_Perfect_minus_Hypo` | +24.95 | 19.62 | +6.80 | +44.40 | **100.0%** | **PASS** |
| `H2_Perfect_minus_Hyper` | +24.95 | 19.62 | +6.80 | +44.40 | **100.0%** | **PASS** |
| `H3_Sub5Perf_minus_TopHypo_t9` | +2.55 | 8.00 | +0.00 | +23.50 | **94.8%** | **PASS** |
| `H3_Sub5Perf_minus_TopHyper_t9` | +2.55 | 8.00 | +0.00 | +23.50 | **94.8%** | **PASS** |

- **Joint H2 Robustness Pass Rate (`Perfect > Hypo` & `Perfect > Hyper`):** `100.00%` (PASS vs. 90.0% pre-registered criterion).
- **Joint H3 Robustness Pass Rate (`Sub-5+Perfect > Top-Decile+Hypo` & `> Top-Decile+Hyper` at `t_pre=9`):** `94.80%` (PASS vs. 90.0% pre-registered criterion).

## Ready-to-Paste Abstract Snippet (`[PENDING EMPIRICAL RUN]` Replacement)

> Calibrating participant-clustered logistic regressions on archival Columbia Speed Dating encounters (N = 6,962 dyadic observations across 551 participants; McFadden R² = 0.280), partner-perceived attractiveness (β = +1.057, OR = 2.88, p = 1.33e-102), conversational playfulness (β = +0.465, OR = 1.59, p = 1.12e-21), shared interests (β = +0.457, OR = 1.58, p = 6.58e-26), and expected reciprocity (β = +0.431, OR = 1.54, p = 2.05e-29) jointly governed initial entry, alongside initiator selectivity (β_LOO = -0.183, p = 1.03e-06; H1: PARTIALLY SUPPORTED). Propagating these calibrated entry gates across 780,000 simulated 24-month dyads (30 Monte Carlo seeds), Perfect behavioral synchronization achieved 24.68% unconditional 24-month survival versus 0.00% under Hypo-sync, 0.00% under Hyper-sync, and 0.00% under Intermittent Reinforcement (H2: SUPPORTED; 500-draw ±30% LHS pass rate = 100.0%). At 9 months of pre-dating acquaintance, Sub-5 + Perfect synchronization reached 2.73% Month-24 survival compared to 0.00% for Top-Decile + Hypo-sync and 0.00% for Top-Decile + Hyper-sync (H3: SUPPORTED; LHS pass rate = 94.8%).

## 300-DPI Matplotlib Publication Figures

### Figure 1 — Stage 1 Empirical Standardized Betas (Model 1 Forest Plot)
![Figure 1](outputs/fig1_empirical_betas.png)

### Figure 1b — Stage 1 Real Columbia Male 4-Archetype Acceptance Rates
![Figure 1b](outputs/fig1b_empirical_archetypes.png)

### Figure 2 — Stage 2 (Exp 1) 24-Month Survival Curves & Month-12 Cliff
![Figure 2](outputs/fig2_24month_survival.png)

### Figure 3 — Stage 2 (Exp 1) Regime × Adult Attachment Month-24 Heatmap
![Figure 3](outputs/fig3_attachment_heatmap.png)

### Figure 4 — Stage 2 (Exp 2) Acquaintance Gate Crossover & Month-24 Survival
![Figure 4](outputs/fig4_sub5_crossover.png)

### Figure 5 — 500-Draw ±30% 5D Latin Hypercube Robustness Distributions
![Figure 5](outputs/fig5_lhs_robustness.png)
