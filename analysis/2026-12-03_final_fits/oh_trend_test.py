"""Does the 7 nm CTR series resolve a potential-dependent OH share in the final fit? (2026-12-03)

From final_fit.ctrproj.json (film fixed), refit step 2 on the (0 +-1) rods with the five controlled 7 nm potentials
(-0.1 to 0.7 V Ag/AgCl) sharing one x_OH (4.1 nm groups and the 7 nm OCV group as before, z_H2O and scales free), and
compare chi2 with the final fit, where each potential has its own x_OH. Delta chi2 is judged after dividing by the
final fit's reduced chi2 (errors scaled to the misfit), against chi2 with 4 degrees of freedom.
Writes oh_trend_test.json."""
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.modules["xraydb"] = None
from scipy import stats

from ctrfit.fit import workflow
from ctrfit.fit.fit import Fit
from ctrfit.project.project import Project

CORES = int(sys.argv[1]) if len(sys.argv) > 1 else 2


def main():
    p = Project.load(str(HERE / "final_fit.ctrproj.json"))
    S = json.load(open(HERE / "final_fit_summary.json"))
    m, P = p.model, p.model.params
    D, _ = workflow.skip_bragg(p.datasets, 0.03, m)
    ohr = [d for d in D if d.rod_labels[0] in ("0 1", "0 -1")]
    groups = S["groups"]
    x_free = [f"{sc}.x_OH" for sc in groups.values()]
    free = x_free + ["z_H2O"] + [f"{d.scope}.scale" for d in ohr]

    P.fit_only(free)
    f = Fit(m, ohr, cores=CORES); f.refine()
    r_free = f.report()
    seven = [groups[f"7 nm {k}"] for k in ("-0.1 V", "0 V", "0.15 V", "0.35 V", "0.7 V")]
    for sc in seven[1:]:
        P.link(f"{sc}.x_OH", f"{seven[0]}.x_OH")
    best = None
    for x0 in (0.0, 0.1, 0.3):
        P[f"{seven[0]}.x_OH"].value = x0
        P.fit_only([n for n in free if n.split(".")[0] not in seven[1:] or not n.endswith("x_OH")])
        g = Fit(m, ohr, cores=CORES); g.refine()
        rr = g.report()
        if best is None or rr.fom["chi2"] < best.fom["chi2"]:
            best = rr
    d_chi2 = best.fom["chi2"] - r_free.fom["chi2"]
    scaled = d_chi2 / r_free.fom["red_chi2"]
    pval = float(stats.chi2.sf(scaled, 4))
    out = dict(chi2_free=r_free.fom["chi2"], red_chi2_free=r_free.fom["red_chi2"], chi2_shared=best.fom["chi2"],
               red_chi2_shared=best.fom["red_chi2"], x_OH_shared=(best.values[f"{seven[0]}.x_OH"], best.errors.get(f"{seven[0]}.x_OH")),
               delta_chi2=d_chi2, delta_chi2_scaled=scaled, dof=4, p_value=pval)
    print(json.dumps(out, indent=1, default=float))
    json.dump(out, open(HERE / "oh_trend_test.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
