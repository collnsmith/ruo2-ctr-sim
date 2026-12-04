"""Stationary-scan predictions from the final CTR fit, and plot data for the paper's SXRD figure (2026-12-03).
No fitting here, model evaluations only (coherent intensity |F|^2; scale and absorption cancel in a relative change).

1. Full CUS H2O -> OH swing (x_OH 0 -> 1) at the stationary-scan reflections (0 +-1 2.75), (0 +-1 3.16) and the
   OH-blind controls (+-2 0 1.75), for
     7 nm:   the fitted 7 nm film;
     3.3 nm: the fitted 4.1 nm film with its thickness set to the 3.3 nm nominal, 10.2 TL (no 3.3 nm CTR is used).
   Sign check over thickness: 7 nm 20-27 TL, 3.3 nm 8.5-12 TL (L 3.25, dropped from the paper, shown for the fringe note).
2. 7 nm: the change between the fitted surface states at 0 V and at 0.15 / 0.35 / 0.7 V (Ag/AgCl), with the x_OH errors.
3. Measured: clock-synced step amplitudes, 0 to 0.7 V, from ../2026-11-06_stationary_cv/sync_abs.json (corrected 2026-12-03),
   and the binned curves from curves_sync.json.
Potentials are V vs Ag/AgCl in the data; SHE = Ag/AgCl + 0.197 V (nominal, saturated KCl).
Run: python analysis/2026-12-03_final_fits/predict_cv.py   (after final_fit.py)
Writes predictions.json and plot_data/*.csv next to itself."""
import csv
import itertools
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.modules["xraydb"] = None
import numpy as np

from ctrfit.fit import workflow
from ctrfit.fit.global_fit import film_of
from ctrfit.project.project import Project

SHE = 0.197
SCV = HERE.parent / "2026-11-06_stationary_cv"
T_33 = 10.2                                              # 3.3 nm in (110) trilayers (3.249 A each)
REFL = {"7 nm": [(0, 1, 2.75), (0, 1, 3.16), (2, 0, 1.75)], "3.3 nm": [(0, -1, 2.75), (0, -1, 3.16), (-2, 0, 1.75)]}
SCANS = {("7 nm", 2.75): [311, 341, 343], ("7 nm", 3.16): [314], ("7 nm", 1.75): [356],
         ("3.3 nm", 2.75): [120], ("3.3 nm", 3.16): [222, 223], ("3.3 nm", 1.75): [126]}
PD = HERE / "plot_data"


def write(name, header, rows, note):
    PD.mkdir(exist_ok=True)
    with open(PD / name, "w", newline="") as f:
        for line in note.strip().splitlines():
            f.write(f"# {line}\n")
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def main():
    p = Project.load(str(HERE / "final_fit.ctrproj.json"))
    S = json.load(open(HERE / "final_fit_summary.json"))
    m, P = p.model, p.model.params
    lead = S["film_leads"]
    xoh = S["step2"]["x_OH_internal_not_reported"]

    def values(film, x, thickness=None):
        src = "7 nm" if film == "7 nm" else "4.1 nm"
        v = dict(P.view(lead[src]), theta=1.0, dz_Obr=0.0, x_OH=float(x))
        if film == "3.3 nm":
            v["thickness_mean_tl"] = T_33
        if thickness is not None:
            v["thickness_mean_tl"] = thickness
        return v

    def I(film, H, K, L, x, thickness=None):
        return float(m.intensity(H, K, [L], values(film, x, thickness))[0])

    # ---- 1. full swing, and its sign over thickness
    swing, sens, obr = {}, {}, {}
    for film, refl in REFL.items():
        for H, K, L in refl:
            swing[f"{film} ({H} {K} {L:g})"] = I(film, H, K, L, 1.0) / I(film, H, K, L, 0.0) - 1
            # alternative surface change with the same potential window: bridging O from Rao's protonated height
            # (dz_Obr 0.35 A) to 0, CUS unchanged (x_OH 0), and both together
            v0 = values(film, 0.0); v0["dz_Obr"] = 0.35
            vb = values(film, 0.0); vc = values(film, 1.0)
            i0 = float(m.intensity(H, K, [L], v0)[0])
            obr[f"{film} ({H} {K} {L:g})"] = dict(bridging_O_only=float(m.intensity(H, K, [L], vb)[0]) / i0 - 1,
                                                   bridging_O_and_CUS_OH=float(m.intensity(H, K, [L], vc)[0]) / i0 - 1)
        grid = np.arange(20.0, 27.01, 0.25) if film == "7 nm" else np.arange(8.5, 12.01, 0.1)
        for H, K, L in [r for r in refl if r[0] == 0] + [(0, refl[0][1], 3.25)]:
            ch = [I(film, H, K, L, 1.0, t) / I(film, H, K, L, 0.0, t) - 1 for t in grid]
            sens[f"{film} ({H} {K} {L:g})"] = dict(thickness_tl=grid.tolist(), change=ch,
                                                  frac_negative=float(np.mean(np.array(ch) < 0)))
    # ---- 2. 7 nm fitted-state path
    path = {}
    x0, e0 = xoh["7 nm 0 V"]
    for E in (0.15, 0.35, 0.7):
        x, e = xoh[f"7 nm {E:g} V"]
        for H, K, L in REFL["7 nm"]:
            base = I("7 nm", H, K, L, x0)
            pred = I("7 nm", H, K, L, x) / base - 1
            corners = [I("7 nm", H, K, L, np.clip(xa, 0, 1)) / I("7 nm", H, K, L, np.clip(xb, 0, 1)) - 1
                       for xa, xb in itertools.product((x - e, x + e), (x0 - e0, x0 + e0))]
            path.setdefault(f"7 nm ({H} {K} {L:g})", []).append(dict(E_AgAgCl=E, E_SHE=E + SHE, pred=pred,
                                                                     lo=min(corners), hi=max(corners)))
    # ---- 3. measured (clock-synced step amplitude, 0 to 0.7 V)
    sy = json.load(open(SCV / "sync_abs.json"))["response"]
    meas = {}
    for (film, L), ns in SCANS.items():
        a = np.array([sy[str(n)]["logistic"]["A"] for n in ns]); e = np.array([sy[str(n)]["logistic"]["err"] for n in ns])
        w = 1 / e ** 2
        meas[(film, L)] = (float(np.sum(w * a) / w.sum()), float(1 / np.sqrt(w.sum())), ns)
    table = []
    for film, refl in REFL.items():
        for H, K, L in refl:
            key = f"{film} ({H} {K} {L:g})"
            mA, mE, ns = meas[(film, L)]
            sw = swing[key]
            pth = next((q for q in path.get(key, []) if q["E_AgAgCl"] == 0.7), None)
            table.append(dict(film=film, H=H, K=K, L=L, control=H != 0, scans=ns, measured=mA, measured_err=mE,
                              full_swing=sw, sign_agrees=bool(np.sign(sw) == np.sign(mA)) if H == 0 else None,
                              bridging_O_only=obr[key]["bridging_O_only"], bridging_O_and_CUS_OH=obr[key]["bridging_O_and_CUS_OH"],
                              fitted_states_0_to_0p7=None if pth is None else pth["pred"],
                              fitted_states_range=None if pth is None else (pth["lo"], pth["hi"])))
    for r in table:
        print(f"{r['film']:7s} ({r['H']:2d} {r['K']:2d} {r['L']:4.2f}) measured {100*r['measured']:+6.1f} +- {100*r['measured_err']:.1f} %  "
              f"full swing {100*r['full_swing']:+6.1f} %  sign agrees {r['sign_agrees']}  "
              f"| bridging O only {100*r['bridging_O_only']:+6.1f} %, both {100*r['bridging_O_and_CUS_OH']:+6.1f} %"
              + ("" if r["fitted_states_0_to_0p7"] is None else
                 f"  fitted states 0->0.7 V {100*r['fitted_states_0_to_0p7']:+6.1f} % "
                 f"[{100*r['fitted_states_range'][0]:+.1f}, {100*r['fitted_states_range'][1]:+.1f}]"))
    for k, v in sens.items():
        print(f"  sign over thickness {k}: negative in {100*v['frac_negative']:.0f} % of {len(v['thickness_tl'])} thicknesses "
              f"({v['thickness_tl'][0]:g}-{v['thickness_tl'][-1]:g} TL)")
    json.dump(dict(she_offset=SHE, t_33_tl=T_33, full_swing=swing, bridging_O_alternative=obr, sign_over_thickness=sens,
                   fitted_state_path_7nm=path,
                   table=table), open(HERE / "predictions.json", "w"), indent=1, default=float)

    # ---- plot data
    Lg = np.round(np.arange(0.3, 3.951, 0.005), 3)
    rows = []
    for L in Lg:
        row = [L]
        for film, K in (("7 nm", 1), ("3.3 nm", -1)):
            for x in (0.0, 1.0):
                row.append(float(np.sqrt(m.intensity(0, K, [L], values(film, x))[0])))
        rows.append(row)
    write("a_model_rod_01.csv", ["L", "F_7nm_xOH0", "F_7nm_xOH1", "F_3p3nm_xOH0", "F_3p3nm_xOH1"], rows,
          "Model |F| (no scale) on the (0 +-1) rod: 7 nm = fitted 7 nm film; 3.3 nm = fitted 4.1 nm film at 10.2 TL.\n"
          "x_OH 0 = all CUS H2O, 1 = all CUS OH; dz_Obr 0, theta 1. Stationary-scan reflections: L 2.75, 3.16. From final_fit.ctrproj.json.")
    D, _ = workflow.skip_bragg(p.datasets, 0.0, m)
    rows = []
    for d in p.datasets:
        if film_of(d).split("|")[0] != "7 nm" or d.rod_labels[0] != "0 1":
            continue
        pot = d.meta.get("potential_V")
        near = workflow.near_bragg(d, 0.03, m)
        Fm = m.F(d.H[0], d.K[0], d.L, scope=d.scope)
        for i in range(len(d.L)):
            rows.append(["OCV" if pot is None else pot, "" if pot is None else round(pot + SHE, 3), d.scope, d.L[i], d.F[i],
                         d.sigma[i], float(Fm[i]), int(near[i])])
    write("b_rods_7nm_01.csv", ["E_V_AgAgCl", "E_V_SHE", "dataset", "L", "F", "sigma", "F_model", "near_bragg_skipped"], rows,
          "7 nm (0 1 L) data and final-fit model |F| (scale included) per potential. near_bragg_skipped = 1: within 0.03 of a\n"
          "TiO2 Bragg peak, left out of the fit. Model: final_fit.ctrproj.json (film step 1, surface step 2).")
    cs = json.load(open(SCV / "curves_sync.json"))
    mid = 0.5 * (np.linspace(0, 0.7, 15)[1:] + np.linspace(0, 0.7, 15)[:-1])
    rows = []
    for (film, L), ns in SCANS.items():
        for n in ns:
            c = cs["scans"].get(str(n))
            if c is None:
                continue
            for i, e in enumerate(mid):
                rows.append([n, film, L, round(e, 4), round(e + SHE, 4), c["raw"]["curve"]["anodic"][i], c["raw"]["curve"]["cathodic"][i], c["raw"]["curve"]["mean"][i]])
    write("c_stationary_curves.csv", ["scan", "film", "L", "E_V_AgAgCl", "E_V_SHE", "dI_anodic", "dI_cathodic", "dI_mean"], rows,
          "Stationary scans: X-ray signal relative to the 30 s hold at 0 V Ag/AgCl, binned in E per sweep (14 bins), clock-synced\n"
          "potential. Signal ROIs only, background-subtracted images, divided by monitor x transm. From curves_sync.json.\n"
          "L 1.75 rows are the OH-blind controls ((2 0) on 7 nm, (-2 0) on 3.3 nm).")
    write("d_measured_vs_predicted.csv",
          ["film", "H", "K", "L", "control", "scans", "measured_0_to_0p7V", "measured_err", "model_full_swing", "sign_agrees",
           "model_bridging_O_only", "model_bridging_O_and_CUS_OH",
           "model_fitted_states_0_to_0p7V", "fitted_states_lo", "fitted_states_hi"],
          [[r["film"], r["H"], r["K"], r["L"], int(r["control"]), " ".join(map(str, r["scans"])), r["measured"], r["measured_err"],
            r["full_swing"], "" if r["sign_agrees"] is None else int(r["sign_agrees"]),
            r["bridging_O_only"], r["bridging_O_and_CUS_OH"],
            "" if r["fitted_states_0_to_0p7"] is None else r["fitted_states_0_to_0p7"],
            "" if r["fitted_states_range"] is None else r["fitted_states_range"][0],
            "" if r["fitted_states_range"] is None else r["fitted_states_range"][1]] for r in table],
          "Measured: clock-synced step amplitude from 0 to 0.7 V Ag/AgCl (0.197 to 0.897 V SHE), weighted over scans (sync_abs.json).\n"
          "model_full_swing: CUS H2O -> OH (x_OH 0 -> 1), coherent intensity; only its sign is compared.\n"
          "model_bridging_O_only: bridging O 0.35 -> 0 A (Rao's protonated height to 0), CUS H2O kept; _and_CUS_OH: both changes.\n"
          "model_fitted_states: 7 nm, fitted surface at 0.7 V vs at 0 V, range from the x_OH errors (not used as a coverage).")
    print("plot data written:", sorted(x.name for x in PD.iterdir()))


if __name__ == "__main__":
    main()
