# Final CTR fit and stationary-scan predictions for the paper (3 Dec 2026)

What the paper reports from the SXRD (plan agreed 3 Dec): the 7 nm CTRs fitted, with the 4.1 nm film kept for structure
only (its potential control is not assumed); the stationary scans at (0 ±1 2.75) and (0 ±1 3.16) on 3.3 and 7 nm with the
OH-blind controls; the sign of the change that the fitted model predicts at those reflections. L 3.25 is dropped. No CUS OH
coverage is reported. Potentials: V vs Ag/AgCl in the data, SHE = Ag/AgCl + 0.197 V.

| File | What it is |
|---|---|
| `final_fit.py` → `final_fit.ctrproj.json`, `final_fit_summary.json`, `final_fit.log` | the two-step fit (film, then surface) |
| `oh_trend_test.py` → `oh_trend_test.json` | does the 7 nm CTR series resolve a potential-dependent OH share? |
| `predict_cv.py` → `predictions.json`, `plot_data/` | model predictions at the stationary-scan reflections, plot data for the figure |
| `fig_check_final_fit.png` | quick look: 7 nm (0 1 L) data and fit at the lowest and highest potential; model rods near the two reflections |

Run from the repository: `python analysis/2026-12-03_final_fits/final_fit.py 2` (about 18 min on 2 cores), then
`oh_trend_test.py 2` and `predict_cv.py`. Measured stationary-scan values come from `../2026-11-06_stationary_cv/sync_abs.json`
and `curves_sync.json` (after the 3 Dec ROI correction; the controls 126 and 356 were added there).

## Fit settings (differences from `../2026-11-05_oh_fits/oh_fit.py`)

- Bridging O height dz_Obr = 0 in both steps (variant B), never linked between films. `oh_fit.py` linked dz_Obr of the two
  films by potential label in its film step, which treats the 4.1 nm potentials as applied.
- The films share only potential-independent parameters: z_H2O (both steps) and dz_Ru6f (film step). Each 4.1 nm block of
  scans has its own x_OH; its labels are not used as potentials. theta = 1, b_surf_O = 1, x_OH in [0, 1].
- Thickness bounds widened (4.1 nm 7-17 TL, 7 nm 17-30 TL, spread up to 4 TL): the earlier fit ended on them (4.1 nm at
  10.0 TL = minimum, 7 nm at 24.0 TL = maximum). Two thickness-fringe hops each way in the film step.
- Rods: film step on (0 ±1), (-1 0), (-2 0) (19 scans); OH step on (0 ±1) (13 scans); points within 0.03 of a TiO2
  Bragg peak left out. The 7 nm (0 2) and (2 0) rods are not used (the spot left the ROI, as before).
- Every rod is a segment around a Bragg peak: 7 nm (0 1) L 2.73-3.33; 4.1 nm (0 -1) L 2.37-3.40; even rods L 1.40-2.68.

## Results

**Film step:** reduced chi2 17.711 (previous 18.14), the same minimum from all three starting OH shares.

| | 7 nm | 4.1 nm (structure only) |
|---|---|---|
| thickness (TL) | 24.233 ± 0.188 | 9.339 ± 0.172 |
| eps_perp (%) | 0.507 ± 0.021 | 1.162 ± 0.051 |
| roughness (TL) | 1.295 ± 0.081 | 0.584 ± 0.035 |
| thickness spread (TL) | 1.465 ± 0.128 | 2.293 ± 0.105 |
| interface spacing (Å) | 3.360 ± 0.016 | 3.000 ± 0.020 |

7 nm: 7.87 nm; 4.1 nm film: 3.03 nm (1 TL = 3.248 Å). The 4.1 nm interface spacing ends on its
lower bound (3.0 Å). Shared: z_H2O 2.655 ± 0.117 Å, dz_Ru6f 0.042 ± 0.008 Å. The 7 nm film is unchanged from
the previous fit within errors (previous: 24.0 TL, eps_perp 0.504 %).

**OH step:** reduced chi2 11.415 (previous variant B 14.47), z_H2O 2.638 ± 0.058 Å.
The fitted x_OH values are kept in `final_fit_summary.json` for the model only; they are not reported.

**No potential dependence of the 7 nm OH share is resolved by the CTR series** (`oh_trend_test.json`): one shared x_OH for
the five controlled potentials instead of one each raises chi2 by 13.6, 1.19 after scaling by the reduced chi2,
p = 0.88 (chi2, 4 dof); shared value 0.00 ± 0.06. The rise of x_OH with potential in the previous
variant B fit (0.00 to 0.44) came from its film step, fitted with dz_Obr free and linked across films. The 7 nm rods at
0.7 and -0.1 V still differ beyond repeat level in the model-free comparison (rms 0.077-0.080 vs 0.039-0.040,
`../2026-11-06_stationary_cv/README.md`), so that change is not captured by x_OH in this model.

**Stationary scans against the model** (`plot_data/d_measured_vs_predicted.csv`; change from 0 to 0.7 V Ag/AgCl = 0.197 to
0.897 V SHE; model: coherent intensity, 7 nm = fitted 7 nm film, 3.3 nm = fitted 4.1 nm film at 10.2 TL; signs only):

| Film | Reflection | Scans | Measured (%) | Model CUS H2O → OH (%) | Model bridging O 0.35 → 0 Å (%) | Sign agrees |
|---|---|---|---|---|---|---|
| 7 nm | (0 1 2.75) | 311, 341, 343 | -20.3 ± 0.7 | -38.2 | -21.2 | yes |
| 7 nm | (0 1 3.16) | 314 | +15.1 ± 1.0 | +51.4 | +33.2 | yes |
| 7 nm | (2 0 1.75) | 356 | -0.0 ± 0.2 | +0.0 | +0.0 | control |
| 3.3 nm | (0 -1 2.75) | 120 | -25.4 ± 3.6 | -26.6 | -10.7 | yes |
| 3.3 nm | (0 -1 3.16) | 222, 223 | +11.7 ± 0.5 | +24.5 | +2.4 | yes |
| 3.3 nm | (-2 0 1.75) | 126 | -1.6 ± 0.5 | +0.6 | +3.7 | control |

- The measured sign agrees with a CUS H2O → OH change at both reflections in both films, and the predicted sign holds for
  every thickness tried (7 nm 20-27 TL, 3.3 nm 8.5-12 TL).
- A bridging-O shift from Rao's protonated height to 0 (CUS unchanged) gives the same signs. The sign test therefore
  identifies a deprotonation-type change of the surface layer; it does not separate CUS H2O → OH from bridging OH → O.
- Controls: 7 nm (2 0 1.75) is blind in the model (0.0 %) and flat in the data. 3.3 nm (-2 0 1.75) changes by
  -1.6 ± 0.5 %, where the model gives +0.6 % (CUS) and +3.7 % (bridging O): small, but not exactly blind.
- Magnitudes are not claimed. The 7 nm fitted CTR states give only -3.3 % (-9.5 to +8.5) at L 2.75 and
  +3.0 % (-6.8 to +9.0) at L 3.16 between 0 and 0.7 V, against -20 % and +15 % measured: the CTR series at fixed
  potentials changes far less than the cycled stationary scans (as noted before: about a third of the CV change in ln).
- L 3.25 (dropped): the model gives a positive change at every thickness tried for both films
  (3.3 nm +42 to +62 %), against -20 % measured on 3.3 nm. With this film structure (thickness spread
  2.3 TL) the fringe explanation is not reproduced; the earlier grid found that sign only with a sharp thickness (spread 0.5 TL).

## Plot data (`plot_data/`)

- `a_model_rod_01.csv`: model |F| on (0 ±1 L) for CUS H2O and OH, 7 nm and 3.3 nm structures.
- `b_rods_7nm_01.csv`: 7 nm (0 1 L) data and fit per potential, Ag/AgCl and SHE, with the skipped near-Bragg points flagged.
- `c_stationary_curves.csv`: binned stationary-scan curves (both sweeps and their mean) vs E, Ag/AgCl and SHE, both films, with controls.
- `d_measured_vs_predicted.csv`: the table above with the fitted-state values.
