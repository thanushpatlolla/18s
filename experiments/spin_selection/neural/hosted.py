"""Optional GPU runner. Send two source modules and public image subsets."""
from pathlib import Path
import subprocess
import tempfile

import modal

HERE = Path(__file__).resolve().parent
app = modal.App("spin-selection-neural")
image = (modal.Image.from_registry("pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime")
         .add_local_file(HERE / "probe.py", "/root/probe.py")
         .add_local_file(HERE / "images.py", "/root/images.py"))


@app.function(image=image, gpu="A100", timeout=600, max_containers=1, scaledown_window=2)
def run(payload: bytes, seeds: int, n: int, eta: float, first: int, transfer: bool, ranks: bool):
    import io
    import json
    import numpy as np
    import torch
    import probe
    torch.set_num_threads(1)
    print(torch.cuda.get_device_name(), torch.__version__, np.__version__, flush=True)
    rows = []
    with np.load(io.BytesIO(payload)) as inputs:
        for i in range(seeds):
            for name in ("mnist", "cifar10"):
                data = [inputs[f"{name}_{i}_{j}"] for j in range(4)]
                rows.extend(probe.trial(data, name, first+i, "cuda", n=n, eta=eta, transfer=transfer,
                                        points=(256,) if ranks else (32, 256), ranks=ranks))
                print(name, first+i, flush=True)
    return json.dumps(list(probe.summary(rows)), allow_nan=False)


@app.local_entrypoint()
def main(root: str = "data/spin", seeds: int = 12, n: int = 4, eta: float = .001,
         first: int = 1200, transfer: bool = False, ranks: bool = False, out: str = "checkpoints.csv"):
    import csv
    import json
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "inputs.npz"
        subprocess.run(["python", str(HERE / "images.py"), root, str(seeds), str(first),
                        str(path)], check=True)
        payload = path.read_bytes()
        print(f"Sending {len(payload)/1e6:.1f} MB of compressed public image subsets")
        rows = json.loads(run.remote(payload, seeds, n, eta, first, transfer, ranks))
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
