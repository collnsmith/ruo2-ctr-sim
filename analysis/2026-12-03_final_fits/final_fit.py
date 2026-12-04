"""Final CTR fit for the paper (2026-12-03): 7 nm film, with the 4.1 nm film kept only for structure.

Same two steps as ../2026-11-05_oh_fits/oh_fit.py, restricted to what is reported:
  1. film structure per film on the well-behaved rods ((0 +-1), (-1 0), (-2 0)), surface free;
  2. the CUS OH share on the (0 +-1) rods only, film fixed.
Differences from oh_fit.py:
  - bridging O height dz_Obr = 0 in both steps (variant B), never linked between the films. oh_fit.py linked dz_Obr
    of the two films by potential label in step 1, which treats the 4.1 nm potentials as applied; potential control of
    the 4.1 nm film is no longer assumed. The films now share only potential-independent parameters (z_H2O; dz_Ru6f in
    step 1). Each 4.1 nm group of scans keeps its own x_OH (grouped by measurement block, labels not used as potentials).
  - wider thickness bounds (the earlier fit ended on them: 4.1 nm at 10.0 TL = min, 7 nm at 24.0 TL = max) and
    two thickness-fringe hops each way in step 1.
  - no x_OH profiles: coverage values are not reported.
Run: python analysis/2026-12-03_final_fits/final_fit.py [cores]   (reads ../2026-11-05_oh_fits/both_films_autofit.ctrproj.json)
Writes final_fit_summary.json and final_fit.ctrproj.json next to itself."""
import json
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))                  # the repository
sys.modules["xraydb"] = None
import numpy as np

from ctrfit.fit import workflow
from ctrfit.fit.fit import Fit
from ctrfit.fit.global_fit import film_of
from ctrfit.project.project import Project

START = HERE.parent / "2026-11-05_oh_fits" / "both_films_autofit.ctrproj.json"
OLD = HERE.parent / "2026-11-05_oh_fits" / "oh_rods_fit_summary.json"
CORES = int(sys.argv[1]) if len(sys.argv) > 1 else 2
T0 = time.time()
GOOD = {"0 1", "0 -1", "-1 0", "-2 0"}
OH_RODS = {"0 1", "0 -1"}
FILM = ("thickness_mean_tl", "eps_perp", "roughness_tl", "thickness_spread_tl", "interface_A")
BOUNDS = {"4.1 nm": dict(thickness_mean_tl=(7.0, 17.0), thickness_spread_tl=(0.3, 4.0)),
          "7 nm": dict(thickness_mean_tl=(17.0, 30.0), thickness_spread_tl=(0.3, 4.0))}
X0 = (0.1, 0.5, 0.9)


def log(*a):
    print(f"[{time.time() - T0:6.0f} s]", *a, flush=True)


def fname(ds):
    return film_of(ds).split("|")[0]


def pkey(ds):
    v = ds.meta.get("potential_V")
    return "OCV" if v is None else f"{v:g} V"


def at_bound(P, names):
    out = []
    for n in names:
        q = P[n]
        span = q.max - q.min
        if np.isfinite(span) and span > 0 and min(q.value - q.min, q.max - q.value) < 0.01 * span:
            out.append(n)
    return out


def main():
    p = Project.load(str(START))
    m, P = p.model, p.model.params
    D, notes = workflow.skip_bragg(p.datasets, 0.03, m)
    good = [d for d in D if d.rod_labels[0] in GOOD]
    ohr = [d for d in D if d.rod_labels[0] in OH_RODS]
    log(f"{len(good)} well-behaved scans, {len(ohr)} OH scans, cores {CORES}")
    lead, films = {}, {}
    for d in D:
        q = P[f"{d.scope}.x_OH"]
        lead.setdefault((fname(d), pkey(d)), q.expr.split(".")[0] if q.linked else d.scope)
        e = P[f"{d.scope}.eps_perp"]
        films.setdefault(fname(d), e.expr.split(".")[0] if e.linked else d.scope)
    log("film leads", films, "| surface groups", {f"{f} {k}": sc for (f, k), sc in sorted(lead.items())})
    # surface: theta 1, b_surf_O 1, dz_Obr 0 everywhere (variant B), x_OH in [0, 1]; nothing linked between films
    P["b_surf_O"].value = 1.0
    for n in P.names:
        if n.rpartition(".")[2] == "dz_Obr" and not P[n].linked:
            P[n].value = 0.0
    for sc in lead.values():
        P[f"{sc}.theta"].value, P[f"{sc}.theta"].fit = 1.0, False
        P[f"{sc}.x_OH"].min, P[f"{sc}.x_OH"].max = 0.0, 1.0
    for f, sc in films.items():
        for n, (lo, hi) in BOUNDS[f].items():
            P[f"{sc}.{n}"].min, P[f"{sc}.{n}"].max = lo, hi
    film_free = [f"{sc}.{n}" for sc in films.values() for n in FILM]
    x_free = [f"{sc}.x_OH" for sc in lead.values()]

    def scales(ds):
        return [f"{d.scope}.scale" for d in ds]

    # ---------------- 1. film on the well-behaved rods, surface free, three starting OH shares, fringe hops
    start = {n: P[n].value for n in P.names}
    best = None
    for x0 in X0:
        for n, v in start.items():
            P[n].value = v
        for n in x_free:
            P[n].value = x0
        P.fit_only(film_free + x_free + ["z_H2O", "dz_Ru6f"] + scales(good))
        f = Fit(m, good, cores=CORES)
        f.refine(starts=1, hops=2)
        r = f.report()
        log(f"1 film + surface on {len(good)} scans, x_OH from {x0}: red chi2 {r.fom['red_chi2']:.3f} | "
            + " ".join(f"{fl} {r.values[f'{sc}.thickness_mean_tl']:.2f} TL" for fl, sc in films.items()))
        if best is None or r.fom["chi2"] < best[0]:
            best = (r.fom["chi2"], {n: P[n].value for n in P.names}, r, x0)
    for n, v in best[1].items():
        P[n].value = v
    r1 = best[2]
    film = {fl: {n: (r1.values[f"{sc}.{n}"], r1.errors.get(f"{sc}.{n}")) for n in FILM} for fl, sc in films.items()}
    for fl in film:
        log("  film", fl, {n: (round(v, 3), None if e is None else round(e, 3)) for n, (v, e) in film[fl].items()})
    b1 = at_bound(P, film_free + ["z_H2O", "dz_Ru6f"])
    log("  at a bound after step 1:", b1 or "none")
    # ---------------- 2. OH on the (0 +-1) rods only, film fixed
    base = {n: P[n].value for n in P.names}
    best2 = None
    for x0 in X0:
        for n, v in base.items():
            P[n].value = v
        for n in x_free:
            P[n].value = x0
        P.fit_only(x_free + ["z_H2O"] + scales(ohr))
        g = Fit(m, ohr, cores=CORES)
        g.refine(starts=1)
        rr = g.report()
        log(f"2 OH on {len(ohr)} scans, x_OH from {x0}: red chi2 {rr.fom['red_chi2']:.3f}, z_H2O {rr.values['z_H2O']:.3f}")
        if best2 is None or rr.fom["chi2"] < best2[0]:
            best2 = (rr.fom["chi2"], {n: P[n].value for n in P.names}, rr)
    for n, v in best2[1].items():
        P[n].value = v
    rr = best2[2]
    xoh = {f"{f} {k}": (rr.values[f"{sc}.x_OH"], rr.errors.get(f"{sc}.x_OH")) for (f, k), sc in sorted(lead.items())}
    for k, (v, e) in xoh.items():
        log(f"   {k:16s} x_OH {v:.3f} +- {np.nan if e is None else e:.3f}")
    b2 = at_bound(P, x_free + ["z_H2O"])
    old = json.load(open(OLD))
    summary = dict(
        start=str(START.relative_to(HERE.parents[1])), cores=CORES, skip_bragg_half_width=0.03,
        n_scans=dict(film_step=len(good), oh_step=len(ohr)),
        settings=dict(theta=1.0, b_surf_O=1.0, dz_Obr=0.0, linked_between_films="none",
                      shared=["z_H2O (both steps)", "dz_Ru6f (step 1)"], bounds=BOUNDS, x0_starts=X0, hops=2),
        step1=dict(red_chi2=r1.fom["red_chi2"], chi2=r1.fom["chi2"], best_x0=best[3], film=film,
                   z_H2O=(r1.values["z_H2O"], r1.errors.get("z_H2O")), dz_Ru6f=(r1.values["dz_Ru6f"], r1.errors.get("dz_Ru6f")),
                   at_bound=b1),
        step2=dict(red_chi2=rr.fom["red_chi2"], chi2=rr.fom["chi2"], z_H2O=(rr.values["z_H2O"], rr.errors.get("z_H2O")),
                   x_OH_internal_not_reported=xoh, at_bound=b2),
        groups={f"{f} {k}": sc for (f, k), sc in sorted(lead.items())}, film_leads=films,
        previous_variant_B=dict(film=old["film"], red_chi2=old["results"]["B fixed 0"]["red_chi2"],
                                x_OH=old["results"]["B fixed 0"]["x_OH"]))
    json.dump(summary, open(HERE / "final_fit_summary.json", "w"), indent=1, default=float)
    p.results.append(r1.to_dict())
    p.results.append(rr.to_dict())
    p.save(str(HERE / "final_fit.ctrproj.json"))
    log("done")


if __name__ == "__main__":
    main()
