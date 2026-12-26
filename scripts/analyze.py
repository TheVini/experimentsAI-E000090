"""Pre-registered analysis: results/final/*.json -> results/summary.{json,md}, results/curves.png.
Metric: test nRMSE (from step 100 of a fresh test sequence), log scale; ratio = desn / gru (below 1: the reservoir is better).
Confirmatory family (6 tests, one Holm), tasks mackey_glass and lorenz:
  C1 (size 1): non-inferiority of the reservoir, H0: ln ratio >= ln 1.15, one-sided Welch;
  C2 (size 16) and C3 (size 32): the GRU overtakes, two-sided Welch, 'GRU overtakes' if Holm p < 0.05 and ratio >= 1.10.
Task verdict: 'supported' if C1 is non-inferior (Holm p < 0.05) and C2 and C3 both show the GRU overtaking; H1 is supported if both tasks are supported, 'partly' if one.
Exploratory (uncorrected): all other sizes and tasks (NARMA-10 included), the learning curves, the smallest size at which the GRU median is below the reservoir median."""
import json, math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
ALPHA, NI, MARGIN = 0.05, math.log(1.15), math.log(1.10)
SIZES = [1, 2, 4, 8, 16, 32]
TASKS = ["mackey_glass", "lorenz", "narma10"]
CONF_TASKS = ["mackey_glass", "lorenz"]


def load(task, arm, size, key="nrmse"):
    return np.array([json.loads(p.read_text(encoding="utf-8"))[key] for p in sorted((RES / "final").glob(f"{task}_{arm}_k{size}_seed*.json"))], dtype=float)


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


def compare(a, b):
    la, lb = np.log(a), np.log(b)
    na, nb = len(la), len(lb)
    va, vb = la.var(ddof=1), lb.var(ddof=1)
    diff = la.mean() - lb.mean()
    se = math.sqrt(va / na + vb / nb)
    df = se ** 4 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    tc = stats.t.ppf(1 - ALPHA / 2, df)
    sp = math.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    return {"ratio": math.exp(diff), "ratio_ci95": [math.exp(diff - tc * se), math.exp(diff + tc * se)], "cohens_d": diff / sp,
            "p_two": 2 * stats.t.sf(abs(diff / se), df), "p_ni": stats.t.cdf((diff - NI) / se, df), "beyond_margin": bool(abs(diff) >= MARGIN)}


def main():
    cmp = {(t, k): compare(load(t, "desn", k), load(t, "gru", k)) for t in TASKS for k in SIZES}
    fam = [(t, k) for t in CONF_TASKS for k in (1, 16, 32)]
    ps = [cmp[(t, k)]["p_ni"] if k == 1 else cmp[(t, k)]["p_two"] for t, k in fam]
    adj = holm(np.array(ps))
    out = {"conf": [], "curves": {}, "tasks": {}}
    L = ["Learning curves: test nRMSE median [min, max] over 10 seeds (arm desn / gru) by number of training sequences (length 1000 each)", "",
         "| Task | arm | " + " | ".join(f"k={k}" for k in SIZES) + " |", "|---|---|" + "---|" * len(SIZES)]
    for t in TASKS:
        for arm in ("desn", "gru"):
            cells = []
            for k in SIZES:
                x = load(t, arm, k); dv = int(load(t, arm, k, "diverged").sum())
                out["curves"][f"{t}_{arm}_{k}"] = {"median": float(np.median(x)), "min": float(x.min()), "max": float(x.max()), "diverged": dv}
                cells.append(f"{np.median(x):.3g} [{x.min():.2g}, {x.max():.2g}]" + (f" ({dv} div.)" if dv else ""))
            L.append(f"| {t} | {arm} | " + " | ".join(cells) + " |")
    L += ["", "Confirmatory (Holm over 6): ratio desn / gru; C1 = non-inferiority within 15% at 1 sequence (H0: ratio >= 1.15, one-sided), C2 and C3 = the GRU overtakes at 16 and 32 sequences (two-sided)", "",
          "| Task | size | test | ratio (95% CI) | Cohen's d | p (raw) | p (Holm) | result |", "|---|---|---|---|---|---|---|---|"]
    for (t, k), ph, p in zip(fam, adj, ps):
        c = cmp[(t, k)]
        if k == 1:
            res = "non-inferior (reservoir within 15% or better)" if ph < ALPHA else "non-inferiority not shown"
            nm = "C1 non-inferiority"
        else:
            res = "GRU overtakes (reservoir worse)" if (ph < ALPHA and c["ratio"] >= 1.10) else ("reservoir better" if (ph < ALPHA and c["ratio"] <= 1 / 1.10) else "GRU does not overtake")
            nm = "C2 two-sided" if k == 16 else "C3 two-sided"
        out["conf"].append({"task": t, "size": k, "test": nm, "ratio": c["ratio"], "ratio_ci95": c["ratio_ci95"], "d": c["cohens_d"], "p_raw": float(p), "p_holm": float(ph), "result": res})
        L.append(f"| {t} | {k} | {nm} | {c['ratio']:.3g} [{c['ratio_ci95'][0]:.3g}, {c['ratio_ci95'][1]:.3g}] | {c['cohens_d']:+.2f} | {p:.4f} | {ph:.4f} | {res} |")
    nsup = 0
    L += ["", "Task verdicts (rule fixed in advance)", ""]
    for t in CONF_TASKS:
        r = {x["size"]: x for x in out["conf"] if x["task"] == t}
        ok = r[1]["result"].startswith("non-inferior (") and r[16]["result"].startswith("GRU overtakes") and r[32]["result"].startswith("GRU overtakes")
        out["tasks"][t] = "supported" if ok else "not supported"; nsup += ok
        L.append(f"- {t}: **{'supported' if ok else 'not supported'}** (size 1: {r[1]['result']}; size 16: {r[16]['result']}; size 32: {r[32]['result']})")
    out["H1"] = "supported" if nsup == 2 else ("partly supported" if nsup == 1 else "not supported")
    L += ["", f"H1: **{out['H1']}** ({nsup} of 2 tasks supported)", "",
          "Exploratory (uncorrected): ratio desn / gru at every size and task (ratio < 1: the reservoir is better); crossing = smallest size at which the GRU median is below the reservoir median", "",
          "| Task | " + " | ".join(f"k={k}" for k in SIZES) + " | crossing |", "|---|" + "---|" * (len(SIZES) + 1)]
    for t in TASKS:
        cells = [f"{cmp[(t, k)]['ratio']:.3g} [{cmp[(t, k)]['ratio_ci95'][0]:.3g}, {cmp[(t, k)]['ratio_ci95'][1]:.3g}]" for k in SIZES]
        cross = next((k for k in SIZES if np.median(load(t, "gru", k)) < np.median(load(t, "desn", k))), None)
        out.setdefault("crossing", {})[t] = cross
        L.append(f"| {t} | " + " | ".join(cells) + f" | {cross if cross else 'none'} |")
    (RES / "summary.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    (RES / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 3, figsize=(11, 3.2))
        for ax, t in zip(axs, TASKS):
            for arm in ("desn", "gru"):
                ax.plot(SIZES, [np.median(load(t, arm, k)) for k in SIZES], marker="o", label=arm)
            ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_title(t); ax.set_xlabel("training sequences")
        axs[0].set_ylabel("test nRMSE (median)"); axs[0].legend(); fig.tight_layout(); fig.savefig(RES / "curves.png", dpi=150)
    except Exception as e:
        print("plot skipped", e)


if __name__ == "__main__":
    main()
