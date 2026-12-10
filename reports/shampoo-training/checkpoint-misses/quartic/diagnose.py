"""Replay the exact-first-error intervention and audit the forecast's constant drift."""
import argparse
import csv
import gzip
import itertools
from pathlib import Path

import numpy as np

from sweep import BETAS, HORIZON, RATES, ROOT, SCALES, TEST, forecast_vectors, run


def crossing(curve, tolerance=1.0):
    hits = np.flatnonzero(curve > tolerance)
    return int(hits[0]) if len(hits) else HORIZON + 1


def diagnose(files, out):
    out.mkdir(parents=True, exist_ok=True)
    with gzip.open(out / "quartic-updates.csv.gz", "wt", newline="") as time_file, (out / "quartic-drift.csv").open("w", newline="") as drift_file:
        times = csv.writer(time_file, lineterminator="\n")
        cases = csv.writer(drift_file, lineterminator="\n")
        key = ["seed", "scale", "beta", "rate"]
        times.writerow(key + ["update", "measured_pct", "predicted_pct", "corrected_pct"])
        cases.writerow(key + ["actual_time", "original_time", "corrected_time", "first_vector_error_pct",
                              "assumed_drift_norm_pct", "observed_drift_norm_pct", "drift_cosine",
                              "observed_over_assumed", "final_vector_error_pct"])
        included = 0
        for seed, scale in itertools.product(TEST, SCALES):
            c,t,prev,raw,state,damp,_,_,_,_ = run.checkpoint(seed,.9,scale,'common')
            for beta, rate in itertools.product(BETAS, RATES):
                file = files / f"{seed}-a{scale:g}-b{beta:g}-lr{rate:g}.npz"
                with np.load(file, allow_pickle=False) as z:
                    if 'actual' not in z:
                        continue
                    error = z['observed'] - z['flow']
                    unit = 100 / float(z['norm'])
                    first, velocity = forecast_vectors(raw,prev,state,damp,beta,rate,c,t)
                    offsets = np.arange(HORIZON)[:,None] * velocity
                    predicted = first + offsets
                    correct_first = error[1] + offsets
                    observed_miss = np.linalg.norm(error, axis=1) * unit
                    predicted_miss = np.r_[0, np.linalg.norm(predicted, axis=1)] * unit
                    corrected_miss = np.r_[0, np.linalg.norm(correct_first, axis=1)] * unit
                    np.testing.assert_allclose(predicted_miss,z['predicted']*unit,atol=1e-10)
                    np.testing.assert_allclose(observed_miss,z['actual']*unit,atol=1e-12)
                    first_error = np.linalg.norm(first-error[1])*unit
                    assert max(abs(predicted_miss-corrected_miss)) <= first_error + 1e-10
                    assumed = offsets[-1]
                    observed = error[-1] - error[1]
                    assumed_norm, observed_norm = np.linalg.norm(assumed), np.linalg.norm(observed)
                    assert assumed_norm > 0 and observed_norm > 0
                    cosine = assumed @ observed / (assumed_norm * observed_norm)
                    ident = [seed,scale,beta,rate]
                    for h in range(HORIZON+1):
                        times.writerow(ident + [h,observed_miss[h],predicted_miss[h],corrected_miss[h]])
                    cases.writerow(ident + [crossing(observed_miss),crossing(predicted_miss),crossing(corrected_miss),
                                            first_error,assumed_norm*unit,observed_norm*unit,cosine,
                                            observed_norm/assumed_norm,np.linalg.norm(error[-1]-predicted[-1])*unit])
                    included += 1
        print(f"Scored {included} eligible checkpoint settings.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--paths", type=Path, default=ROOT/"paths")
    p.add_argument("--out", type=Path, default=ROOT/"recomputed")
    args = p.parse_args()
    diagnose(args.paths,args.out)
