"""Match the first update's global Frobenius norm to the unmodified .008 step."""

import scale as s
import json, torch, os

if __name__ == "__main__":
    s.x, s.y, s.xt, s.yt = s.load_cifar10_subset(
        "../../data", 2048, 1000, False, 32, 0, torch.device("cuda")
    )
    for b in [0.0, 0.7]:
        for seed in range(3):

            def norm(tau):
                return json.load(
                    open(f"results/scale_ModernResNet9GN_{seed}_{b}_0.008_{tau}.json")
                )["relative"][0]

            name = f"results/match_{seed}_{b}.json"
            if os.path.exists(name):
                continue
            row = s.experiment(
                s.ModernResNet9GN, seed, b, 0.05, 0.008 * norm(0.0) / norm(0.05)
            )
            assert abs(row["relative"][0] / norm(0.0) - 1) < 1e-4
            with open(name, "w") as f:
                json.dump(row, f, allow_nan=False)
