"""Three synthetic sequence tasks of E000018-r2 (NARMA-10, Mackey-Glass, Lorenz-63), generated in SHORT independent sequences.
A training set of size k is the first k of a pool of 32 independent sequences of length SEQ_LEN; validation and test are further independent sequences."""
import functools

import numpy as np

SEQ_LEN, VAL_LEN, TEST_LEN = 1000, 2000, 3000
WASHOUT = 100           # scored from step 100 of every evaluation sequence; the first 100 rows of every training sequence are not used by the reservoir readout
POOL = 32


def narma10(seed, n):
    rng = np.random.default_rng(seed)
    u = rng.uniform(0, 0.5, n + 50)
    y = np.zeros(n + 50)
    for t in range(9, n + 49):
        y[t + 1] = 0.3 * y[t] + 0.05 * y[t] * y[t - 9:t + 1].sum() + 1.5 * u[t - 9] * u[t] + 0.1
    return u[50:, None], y[50:]


def mackey_glass(seed, n, horizon=40, tau=17.0):
    rng = np.random.default_rng(seed)
    dt, sub = 0.1, 10
    hist = int(tau / dt)
    n_steps = (n + horizon + 1000) * sub
    x = np.zeros(n_steps + hist)
    x[:hist] = 1.2 + 0.05 * rng.standard_normal(hist)
    for i in range(hist, n_steps + hist - 1):
        xt = x[i - hist]
        x[i + 1] = x[i] + dt * (0.2 * xt / (1 + xt ** 10) - 0.1 * x[i])
    s = x[hist::sub][1000:1000 + n + horizon]
    return s[:n, None], s[horizon:horizon + n]


def lorenz(seed, n, horizon=16):
    rng = np.random.default_rng(seed)
    f = lambda v: np.array([10 * (v[1] - v[0]), v[0] * (28 - v[2]) - v[1], v[0] * v[1] - 8 / 3 * v[2]])
    v = np.array([1.0, 1.0, 1.0]) + 0.1 * rng.standard_normal(3)
    out = np.zeros((n + horizon + 1000, 3))
    dt = 0.01
    for i in range(len(out)):
        for _ in range(5):
            k1 = f(v); k2 = f(v + dt / 2 * k1); k3 = f(v + dt / 2 * k2); k4 = f(v + dt * k3)
            v = v + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out[i] = v
    s = out[1000:]
    return s[:n], s[horizon:horizon + n, 0]


GEN = {"narma10": narma10, "mackey_glass": mackey_glass, "lorenz": lorenz}
TASKS = list(GEN)


@functools.lru_cache(maxsize=None)
def seq(task, seed, n, fallback_base=None):
    """One independent sequence. If it is not finite and a fallback base is given, the sequence of seed + fallback_base is used instead (rule fixed in advance)."""
    with np.errstate(all="ignore"):
        u, y = GEN[task](seed, n)
        if fallback_base is not None and not (np.isfinite(u).all() and np.isfinite(y).all()):
            u, y = GEN[task](seed + fallback_base, n)
    return u, y


def build(task, train_seeds, val_seed, test_seed, fallback_base=None):
    """Returns standardized (train list, val, test); statistics from the concatenated training sequences."""
    tr = [seq(task, s, SEQ_LEN, fallback_base) for s in train_seeds]
    U = np.concatenate([u for u, _ in tr]); Y = np.concatenate([y for _, y in tr])
    mu, sd, ym, ys = U.mean(0), U.std(0) + 1e-9, Y.mean(), Y.std() + 1e-9
    norm = lambda uy: (((uy[0] - mu) / sd).astype(np.float64), ((uy[1] - ym) / ys).astype(np.float64))
    out = {"train": [norm(x) for x in tr]}
    if val_seed is not None:
        out["val"] = norm(seq(task, val_seed, VAL_LEN, fallback_base))
    if test_seed is not None:
        out["test"] = norm(seq(task, test_seed, TEST_LEN, fallback_base))
    return out


def nrmse(pred, y):
    return float(np.sqrt(np.mean((pred - y) ** 2) / np.var(y)))
