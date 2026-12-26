"""E000090 training entry point: learning curves of a deep reservoir (desn) and a trained GRU over the number of training sequences.

python -m src.main --stage tune|final|smoke --arm desn|gru [--task T] [--size K]
"""
import argparse, json, math, time, zlib
from pathlib import Path

import numpy as np
import torch
import yaml

from . import runlog, tasks
from .models import GRUNet, Reservoir, fit_ridge, predict_ridge

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SPACE = yaml.safe_load(open(ROOT / "configs" / "search_space.yaml", encoding="utf-8"))
DEV = "cuda"
W0 = tasks.WASHOUT


def _q(spec, u):
    lo, hi = spec["low"], spec["high"]
    if spec["dist"] == "uniform":
        return float(lo + u * (hi - lo))
    return float(math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo))))


def sample_trials(task, arm, size):
    """INDEPENDENT draws: every (task, arm, size) has its own random stream."""
    names = SPACE["hyper"][arm]
    u = np.random.default_rng([SPACE["sampler_seed"], zlib.crc32(f"{task}|{arm}|{size}".encode())]).uniform(size=(SPACE["n_trials"], len(names)))
    return [{k: _q(SPACE["ranges"][k], row[i]) for i, k in enumerate(names)} for row in u]


def tune_data(task, size):
    return tasks.build(task, [SPACE["tune_pool_seed_base"] + j for j in range(size)], SPACE["tune_val_seed"], None, SPACE["fallback_base"])


def final_data(task, size, seed):
    b = SPACE["final_pool_seed_base"] + 100 * seed
    return tasks.build(task, [b + j for j in range(size)], None, b + 99, SPACE["fallback_base"])


def run_arm(arm, cfg, seed, data, eval_on):
    """Trains on data['train'] (list of sequences), returns nRMSE on data[eval_on] from step WASHOUT."""
    t0 = time.monotonic()
    ev_u, ev_y = data[eval_on]
    if arm == "desn":
        cfg = {"inter_scale": 1.0, **cfg}
        res = Reservoir(cfg, 3, 100, seed)
        feats = [res.features(u) for u, _ in data["train"]]
        w = fit_ridge(feats, [y for _, y in data["train"]], W0, cfg["ridge"])
        pred = predict_ridge(res.features(ev_u), w)
        n_params = len(w)
    else:
        torch.manual_seed(seed)
        din = data["train"][0][0].shape[1]
        net = GRUNet(din).to(DEV)
        n_params = sum(p.numel() for p in net.parameters())
        opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        steps, bs, W = SPACE["gru_steps"], SPACE["gru_batch"], SPACE["gru_window"]
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        U = torch.tensor(np.stack([u for u, _ in data["train"]]), dtype=torch.float32, device=DEV)     # (k, L, d)
        Y = torch.tensor(np.stack([y for _, y in data["train"]]), dtype=torch.float32, device=DEV)
        k, L = U.shape[0], U.shape[1]
        g = torch.Generator(device=DEV); g.manual_seed(seed)
        for _ in range(steps):
            si = torch.randint(0, k, (bs,), device=DEV, generator=g)
            st = torch.randint(0, L - W, (bs,), device=DEV, generator=g)
            idx = st[:, None] + torch.arange(W, device=DEV)[None]
            xb, yb = U[si[:, None], idx], Y[si[:, None], idx]
            loss = ((net(xb) - yb)[:, 20:] ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["clip"])
            opt.step(); sched.step()
        with torch.no_grad():
            pred = net(torch.tensor(ev_u, dtype=torch.float32, device=DEV)[None])[0].cpu().numpy().astype(np.float64)
    dt = time.monotonic() - t0
    score = tasks.nrmse(pred[W0:], ev_y[W0:])
    div = not math.isfinite(score)
    if div:
        score = 1.0          # predicting the mean
    return {"nrmse": score, "train_seconds": dt, "params": int(n_params), "diverged": div}


def tune_trial(task, arm, size, cfg, data):
    rs = [run_arm(arm, cfg, sd, data, "val") for sd in SPACE["tune_seeds"]]
    return {"val_nrmse": float(np.mean([r["nrmse"] for r in rs])), "val_nrmse_by_seed": [r["nrmse"] for r in rs],
            "train_seconds": float(sum(r["train_seconds"] for r in rs)), "params": rs[0]["params"], "diverged": any(r["diverged"] for r in rs)}


def run_logged(name, fn):
    info = runlog.start_info()
    t0 = time.monotonic()
    status, result = 0, {}
    try:
        result = fn()
    except Exception as exc:
        status, result = 1, {"error": repr(exc)}
        raise
    finally:
        runlog.write({"name": name, **info, "duration_s": round(time.monotonic() - t0, 3), "status": status,
                      **{k: v for k, v in result.items() if k in ("test_nrmse", "val_nrmse", "diverged", "error")}})
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tune", "final", "smoke"], required=True)
    ap.add_argument("--arm", choices=list(SPACE["arms"]), required=True)
    ap.add_argument("--task", choices=tasks.TASKS)
    ap.add_argument("--size", type=int, choices=SPACE["sizes"])
    a = ap.parse_args()
    task_list = [a.task] if a.task else tasks.TASKS
    sizes = [a.size] if a.size else SPACE["sizes"]
    (RES / "tune").mkdir(parents=True, exist_ok=True); (RES / "final").mkdir(parents=True, exist_ok=True)
    for task in task_list:
        for size in sizes:
            if a.stage == "smoke":
                if size not in (SPACE["sizes"][0], SPACE["sizes"][-1]):
                    continue
                cfg = sample_trials(task, a.arm, size)[0]
                d = tune_data(task, size)
                r = run_logged(f"smoke-{task}-{a.arm}-k{size}", lambda: run_arm(a.arm, cfg, 0, d, "val"))
                print(task, a.arm, size, cfg, r, flush=True)
            elif a.stage == "tune":
                d = tune_data(task, size)
                for i, cfg in enumerate(sample_trials(task, a.arm, size)):
                    out = RES / "tune" / f"{task}_{a.arm}_k{size}_trial{i:02d}.json"
                    if out.exists():
                        continue
                    r = run_logged(f"tune-{task}-{a.arm}-k{size}-t{i}", lambda: tune_trial(task, a.arm, size, cfg, d))
                    out.write_text(json.dumps({"task": task, "arm": a.arm, "size": size, "trial": i, "cfg": cfg, **r}, indent=1), encoding="utf-8")
                    print(task, a.arm, size, i, round(r["val_nrmse"], 4), flush=True)
            else:
                trials = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((RES / "tune").glob(f"{task}_{a.arm}_k{size}_trial*.json"))]
                best = min(trials, key=lambda t: t["val_nrmse"])
                cfg = best["cfg"]
                (ROOT / "configs" / f"best_{task}_{a.arm}_k{size}.yaml").write_text(yaml.safe_dump({"task": task, "arm": a.arm, "size": size, "val_nrmse": best["val_nrmse"],
                    "median_val_nrmse": float(np.median([t["val_nrmse"] for t in trials])), **cfg}), encoding="utf-8")
                for seed in SPACE["final_seeds"]:
                    out = RES / "final" / f"{task}_{a.arm}_k{size}_seed{seed}.json"
                    if out.exists():
                        continue
                    d = final_data(task, size, seed)
                    r = run_logged(f"final-{task}-{a.arm}-k{size}-s{seed}", lambda: run_arm(a.arm, cfg, seed, d, "test"))
                    out.write_text(json.dumps({"task": task, "arm": a.arm, "size": size, "seed": seed, "cfg": cfg, **r}, indent=1), encoding="utf-8")
                    print(task, a.arm, size, seed, round(r["nrmse"], 4), flush=True)


if __name__ == "__main__":
    main()
