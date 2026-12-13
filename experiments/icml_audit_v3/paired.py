"""Cross both oracles on identical checkpoints, plus a common linear teacher."""

from twin import *
import multiprocessing as mp


def paired(job):
    case, seed = job
    x, y = X, Y
    if case == 1:
        y = Yp
    if case == 2:
        x = Xg
    if case in [5, 6]:
        if case == 6:
            x = Xg
        y = x.flatten(1) @ teacher + noise
    out = []
    for mode in ["sign", "polar"]:
        torch.manual_seed(seed)
        m = [CompactTanhMLP] * 3 + [
            CompactDepth6ChaoticMLP,
            CompactConvNet,
            CompactTanhMLP,
            CompactTanhMLP,
        ]
        model = m[case]()
        p = list(model.parameters())
        blocks = [(w.shape[0], w.numel() // w.shape[0]) for w in p]
        sh = blocks if mode == "polar" else []
        lr = 0.004 if case == 3 else 0.008
        for t in range(161):
            if t == 0 and case in [0, 1]:
                _, G0, _ = compute_exact_H_and_G(model, x, y)
            if t == 160:
                H, G, g = compute_exact_H_and_G(model, x, y)
                record = dict(case=case, seed=seed, mode=mode)
                if case in [0, 1]:
                    _, G1, _ = compute_exact_H_and_G(model, x, Yp if case == 0 else Y)
                    record["permutation"] = np.linalg.norm(G - G1)
                    record["gInit"] = np.trace(G0)
                for key, M in [("G", G), ("H", H)]:
                    record[key] = audit(M, g, [] if sh else blocks, seed)
                if case >= 5:
                    record["own"] = audit(G, g, sh, seed)
                out.append(record)
                break
            gs = torch.autograd.grad(0.5 * F.mse_loss(model(x), y), p)
            u = project(
                torch.cat([a.flatten() for a in gs]).numpy()[:, None], sh
            ).ravel()
            with torch.no_grad():
                for w, v in zip(
                    p, torch.split(torch.from_numpy(u), [w.numel() for w in p])
                ):
                    w.add_(v.view_as(w), alpha=-lr)
    with open(f"results/cross{case}_{seed}.json", "w") as f:
        json.dump(out, f, allow_nan=False)


if __name__ == "__main__":
    X, Y = inputs(MNIST)
    r = torch.Generator().manual_seed(999)
    Yp = Y[torch.randperm(1000, generator=r)]
    x = X.flatten(1)
    e, v = torch.linalg.eigh(torch.cov(x.T) + 1e-5 * torch.eye(64))
    Xg = (x.mean(0) + torch.randn(x.shape, generator=r) @ (v * e.sqrt()) @ v.T).view_as(
        X
    )
    teacher = torch.randn(64, 10, generator=r) / 16
    noise = 0.02 * torch.randn(1000, 10, generator=r)
    with mp.get_context("fork").Pool(10) as pool:
        list(pool.imap_unordered(paired, [(c, s) for s in range(8) for c in range(7)]))
