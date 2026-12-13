"""Verify the actual checked-in optimizer and physical invariance on small cases."""

import torch, json
from src.optimizers import OptimizerConfig, PreconditionedOptimizer
import numpy as np
from factor import setup

torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
torch.set_default_dtype(torch.float64)


def test(name):
    sign = name.startswith("sign")
    s = torch.tensor([[1.0, -1.0], [-1.0, 1.0]]) if sign else torch.eye(2)
    H = (
        torch.tensor([[2.0, 0.8], [0.8, 3.0]])
        if not sign
        else torch.diag(torch.tensor([2.0, 3.0]))
    )
    lr = 0.9
    v = s.numpy().ravel()
    scaled = name.endswith("_scaled")

    def step(x):
        w = torch.nn.Parameter(torch.tensor(x.reshape(2, 2)))
        g = H @ w
        opt = PreconditionedOptimizer([w], OptimizerConfig(name=name, lr=lr))
        opt.step([g.detach()])
        return w.detach().numpy().ravel()

    def fd(f, x):
        return np.stack([(f(x + h) - f(x - h)) / (2e-6) for h in np.eye(4) * 1e-6], 1)

    Q = np.eye(4) - np.outer(v, v) / (v @ v)

    # H is a left multiplier. Derivative of polar(H W) is the P-metric tangent projection.
    def der(x):
        z = H.numpy() @ x.reshape(2, 2)
        return ((z - z.T) / 5).flatten()

    T = np.zeros((4, 4)) if sign else np.stack(list(map(der, np.eye(4))), 1)
    if not scaled:
        J = np.eye(4) - 2 * T
        return np.linalg.norm(fd(lambda x: step(step(x)), lr * v / 2) - J @ J)
    f = 1 - lr * (10 if sign else 5)

    def chart(x):
        a = step(v + Q @ x)
        return (Q @ a) * (v @ v) / (a @ v)

    return np.linalg.norm(fd(chart, v * 0) - Q @ (np.eye(4) - (1 - f) * T) @ Q / f)


def invariant(seed, theta, b):
    w, rot, e, h, upd, _ = setup(seed, theta)
    arr = []
    for t in range(100):
        E, g = e(w)
        u, _ = upd(g, None, b)
        w = w - (0.45 if b == "gd" else 0.025) * rot(u)
        arr.append(w[1] @ w[0])
    return np.array(arr)


out = {
    s: test(s)
    for s in ["signgd_unscaled", "signgd_scaled", "muon_unscaled", "muon_scaled"]
}
for b, angle in [("gd", 1.57), (0, -1)]:
    out["symmetry" + str(b)] = max(
        np.linalg.norm(invariant(i, 0, b) - invariant(i, angle, b), axis=(1, 2)).max()
        for i in range(8)
    )
print(out)
with open("results/source.json", "w") as f:
    json.dump(out, f)
