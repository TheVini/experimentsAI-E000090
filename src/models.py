import numpy as np
import torch
import torch.nn as nn


def esn_features(u, hp, layers, units, seed):
    """Leaky deep echo state network (as E000018-r2): the state starts at zero for every sequence; the weights depend only on `seed`."""
    rng = np.random.default_rng(seed)
    T, din = u.shape
    a = hp["leak"]
    Ws, Wins, xs = [], [], []
    for l in range(layers):
        W = rng.uniform(-1, 1, (units, units)) * (rng.random((units, units)) < 0.1)
        rad = np.max(np.abs(np.linalg.eigvals(W))) if W.any() else 1.0
        Ws.append(W * (hp["rho"] / max(rad, 1e-6)))
        k = din if l == 0 else units
        Wins.append(rng.uniform(-1, 1, (units, k)) * (hp["in_scale"] if l == 0 else hp["inter_scale"]))
        xs.append(np.zeros(units))
    out = np.zeros((T, layers * units))
    for t in range(T):
        z = u[t]
        for l in range(layers):
            xs[l] = (1 - a) * xs[l] + a * np.tanh(Wins[l] @ z + Ws[l] @ xs[l])
            z = xs[l]
        out[t] = np.concatenate(xs)
    return out


class Reservoir:
    """Deep reservoir with the weights fixed by the seed; features of any sequence are computed by esn_features with the same seed (same weights)."""

    def __init__(self, hp, layers=3, units=100, seed=0):
        self.hp, self.layers, self.units, self.seed = hp, layers, units, seed

    def features(self, u):
        return esn_features(u, self.hp, self.layers, self.units, self.seed)


def fit_ridge(feats, ys, washout, lam):
    X = np.concatenate([np.concatenate([F[washout:], np.ones((len(F) - washout, 1))], 1) for F in feats])
    y = np.concatenate([y[washout:] for y in ys])
    w = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)
    return w


def predict_ridge(F, w):
    return np.concatenate([F, np.ones((len(F), 1))], 1) @ w


class GRUNet(nn.Module):
    def __init__(self, din, hidden=64):
        super().__init__()
        self.rnn = nn.GRU(din, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x):
        return self.out(self.rnn(x)[0]).squeeze(-1)
