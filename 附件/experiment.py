"""FastLloyd Iris utility replication and paired missing-field experiment."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
from contextlib import redirect_stderr
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t

EPS = (0.1, 0.25, 0.5, 0.75, 1.0)
CONFIG = {
    "Lloyd": ("none", "none", "none"),
    "SuLloyd": ("none", "laplace", "none"),
    "GLloyd": ("none", "gaussiananalytic", "none"),
    "FastLloyd": ("diagonal_then_frac", "gaussiananalytic", "fold"),
}


def mean_ci(values):
    values = np.asarray(values, dtype=float)
    return float(values.mean()), float(t.ppf(.975, len(values)-1) *
                                       values.std(ddof=1) / np.sqrt(len(values)))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_results(out, base, missing):
    fig, ax = plt.subplots(figsize=(6.6, 3.1), layout="constrained")
    for name, marker in [("SuLloyd", "s"), ("GLloyd", "^"), ("FastLloyd", "o")]:
        points = [row for row in base if row["method"] == name]
        ax.errorbar([row["epsilon"] for row in points], [row["mean_nicv"] for row in points],
                    yerr=[row["ci95_half"] for row in points], marker=marker,
                    capsize=3, label=name)
    ax.axhline(base[0]["mean_nicv"], color="0.3", linestyle="--", label="Lloyd (non-private)")
    ax.set(xlabel="Privacy budget (epsilon)", ylabel="NICV", xticks=EPS)
    ax.grid(alpha=.25)
    ax.legend(frameon=False, ncol=2)
    fig.savefig(out / "iris_partial.png", dpi=240)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.6, 2.9), layout="constrained")
    points = missing[1:]
    ax.errorbar([row["masked_rows"] for row in points], [row["paired_delta"] for row in points],
                yerr=[row["paired_ci95_half"] for row in points], marker="o", capsize=4)
    ax.axhline(0, color="0.35", linestyle="--")
    ax.set(xlabel="Rows imputed at site B (out of 75)", ylabel="Paired change in NICV",
           xticks=[row["masked_rows"] for row in points])
    ax.grid(alpha=.25)
    fig.savefig(out / "missing_field.png", dpi=240)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", type=Path, required=True,
                        help="FastLloyd repository with data/iris.txt")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--seeds", type=int, default=100)
    args = parser.parse_args()
    if args.seeds < 2:
        parser.error("Use at least two seeds.")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    upstream = args.upstream.resolve()
    sys.path.insert(0, str(upstream))
    os.chdir(upstream)  # The authors' configs import lists files in data/.
    from configs import Params
    from data_io import normalize
    from utils.protocols import local_proto

    iris = upstream / "data" / "iris.txt"
    raw = np.loadtxt(iris)
    if raw.shape != (150, 4) or not np.isfinite(raw).all():
        raise ValueError(f"Unexpected Iris data: {raw.shape}")
    reference = normalize(raw, fixed=False)

    def score(sites, name, epsilon, seed):
        method, dp, post = CONFIG[name]
        params = Params(num_clients=2, k=3, dim=4, data_size=150, dp=dp,
                        eps=epsilon, method=method, post=post, fixed=False,
                        alpha=.8 if name == "FastLloyd" else 0, seed=seed)
        with redirect_stderr(io.StringIO()):
            centers, _ = local_proto(sites, params)
        if centers.shape != (3, 4) or not np.isfinite(centers).all():
            raise ValueError(f"Non-finite or malformed centers: {name}, {epsilon}, {seed}")
        squared = ((reference[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        return float(squared.min(axis=1).mean())

    baselines = [("Lloyd", 0.0)] + [(name, eps) for name in CONFIG if name != "Lloyd" for eps in EPS]
    copies = {key: [] for key in baselines}
    missing = {count: [] for count in (0, 8, 23)}
    raw_rows = []
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always", RuntimeWarning)
        for seed in range(args.seeds):
            rng = np.random.default_rng(seed)
            split = rng.permutation(len(reference))
            sites = [reference[split[:75]], reference[split[75:]]]
            mask_order = rng.permutation(75)
            for name, epsilon in baselines:
                result = score(sites, name, epsilon, seed)
                copies[name, epsilon].append(result)
                raw_rows.append(dict(experiment="paper", seed=seed, method=name,
                                     epsilon=epsilon, masked_rows=0, nicv=result))
            for count in missing:
                if count == 0:
                    result = copies["FastLloyd", .5][-1]
                else:
                    changed = sites[1].copy()
                    changed[mask_order[:count], 2] = 0.0
                    result = score([sites[0], changed], "FastLloyd", .5, seed)
                missing[count].append(result)
                raw_rows.append(dict(experiment="missing", seed=seed, method="FastLloyd",
                                     epsilon=.5, masked_rows=count, nicv=result))

    base_rows = []
    for (name, epsilon), values in copies.items():
        mean, ci = mean_ci(values)
        base_rows.append(dict(method=name, epsilon=epsilon, n=len(values),
                              mean_nicv=mean, ci95_half=ci))
    missing_rows = []
    for count, values in missing.items():
        mean, ci = mean_ci(values)
        delta, delta_ci = mean_ci(np.asarray(values) - missing[0])
        missing_rows.append(dict(masked_rows=count, site_rate=count/75,
                                 n=len(values), mean_nicv=mean, ci95_half=ci,
                                 paired_delta=delta, paired_ci95_half=delta_ci))
    write_csv(out / "runs.csv", raw_rows)
    write_csv(out / "iris_summary.csv", base_rows)
    write_csv(out / "missing_summary.csv", missing_rows)
    plot_results(out, base_rows, missing_rows)
    evidence = {
        "python": sys.version.split()[0], "seeds": args.seeds,
        "iris_sha256": hashlib.sha256(iris.read_bytes()).hexdigest(),
        "rows": len(raw_rows), "computed_runs": len(raw_rows)-args.seeds,
        "delta_for_gaussian": 1/(150*math.log(150)),
        "runtime_warnings": {msg: sum(str(item.message) == msg for item in captured)
                             for msg in sorted({str(item.message) for item in captured})},
    }
    (out / "execution.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
