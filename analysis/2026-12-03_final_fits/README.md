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

## Which surface or film changes give the stationary-scan pattern? (`alternatives.json`)

Model change (%) at the stationary-scan reflections and the metal rods, final fit, from a CUS-H2O surface:

| Change | 7 nm L 2.75 | 7 nm L 3.16 | 7 nm metal rod | 3.3 nm L 2.75 | 3.3 nm L 3.16 | 3.3 nm metal rod |
|---|---|---|---|---|---|---|
| CUS H2O -> OH (x_OH 0 -> 1) | -38.2 | +51.4 | +0.0 | -26.6 | +24.5 | +0.6 |
| bridging OH -> O (dz_Obr 0.35 -> 0 A) | -21.2 | +33.2 | +0.0 | -10.7 | +2.4 | +3.7 |
| CUS water lost (theta 1 -> 0.7) | -10.4 | +9.3 | +0.0 | -10.0 | +7.8 | +1.5 |
| CUS water up 0.2 A | +3.3 | +2.9 | +0.0 | -3.6 | +14.0 | +0.5 |
| electrolyte onset out 0.5 A | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 |
| in-plane O out 0.05 A | +3.5 | -3.2 | +0.0 | +2.5 | -3.3 | +1.0 |
| film lattice +0.1 % (eps_perp) | +12.0 | +13.5 | -0.0 | +1.1 | -12.5 | +1.2 |
| near-surface O u +0.01 | +21.2 | +27.3 | +0.0 | +14.7 | +8.8 | +3.2 |
| measured (step fit) | -20.3 | +15.1 | -0.0 | -25.4 | +11.7 | -1.6 |

Only changes of the CUS adsorbate (H2O -> OH, partial CUS water loss) give L 2.75 down and L 3.16 up in both films with the
metal rods near zero. For reporting these two are one mechanism: switching of the CUS surface species. A bridging-O shift does
so on 7 nm but barely moves 3.3 nm L 3.16. Film strain, water height, in-plane or near-surface O and the electrolyte layer do
not. X-rays see the O density, not H. (Bi)sulfate on CUS was also computed (in `alternatives.json`) but is not considered for
the paper.

## CTR series vs stationary scans at the same L (`figures/ctr_vs_stationary_ratio.csv`)

I(3.16) / I(2.75) relative to 0.20 V SHE, 7 nm. CTR rods, read in L 2.75-2.77 and 3.15-3.17: 1.15 (0.35 V SHE), 1.36 (0.55 V),
1.52 (0.90 V); stationary scans 1.42 at 0.55 V and 1.66 at the top bin (0.87 V). Wider windows (2.75-2.80 / 3.13-3.19) give
only 1.15 at 0.90 V, because these points sit on steep fringe flanks. So the fixed-potential rods show nearly the stationary-scan
change where the stationary scans were taken; the whole-segment fit does not assign it to x_OH (see the trend test above).

## Figures (`figures/`)

- `fig_sxrd_main.png` (180 mm): a three stacked plots on one L axis: measured 7 nm (0 1 L) rod at the five
  controlled potentials (lines, open circuit left out; linear zoom insets at L 2.75 and 3.16), the 7 nm model and the
  3.3 nm model for CUS H2O vs OH, each on its own |F| scale; b stationary scans against potential and c against time
  (EC-Lab clock, t = 0 at the EC sequence start, one scan per film and reflection, no drift removed, applied potential in
  grey; `panel_c_time_traces.csv`, `panel_c_potential_trace.csv`), three stacked plots each (metal rod, L 3.16, L 2.75)
  with the same y-range per reflection in b and c; d I(3.16) / I(2.75) vs potential, CTRs at L 2.75-2.77 / 3.15-3.17
  against the stationary scans. The measured-change summary panel was dropped; its numbers are in the text.
  Built panel by panel (outline.json; review in figure5_review_r1.json, round 2 accepted; rounds 3-4 restyled to the paper's
  look: DejaVu Sans, boxed frames with inward ticks, the draft's greens (3.3 nm dark green, 7 nm tab:green, thinner darker as
  in its Fig. 2a), open circles / squares; no titles, reflections named inside the axes, the rest left to the caption). Panel b: drift-corrected curves, each scan relative to its value at 0.22 V SHE. Panel c: fit linear in E with
  quadratic drift (`sync_abs.json`, "linear").
- `fig_sxrd_SI_ctr.png` (183 mm): all 7 nm rod segments (five potentials and open circuit) with the CTR fit.
- The CSV files are the tables each panel was drawn from.

## Plot data (`plot_data/`)

- `a_model_rod_01.csv`: model |F| on (0 ±1 L) for CUS H2O and OH, 7 nm and 3.3 nm structures.
- `b_rods_7nm_01.csv`: 7 nm (0 1 L) data and fit per potential, Ag/AgCl and SHE, with the skipped near-Bragg points flagged.
- `c_stationary_curves.csv`: binned stationary-scan curves (both sweeps and their mean) vs E, Ag/AgCl and SHE, both films, with controls.
- `d_measured_vs_predicted.csv`: the table above with the fitted-state values.
