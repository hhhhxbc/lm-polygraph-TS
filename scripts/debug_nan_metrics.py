#!/usr/bin/env python3
import argparse
import csv
import math
import os
from collections import defaultdict

import numpy as np
import torch


def read_estimations_tsv(path):
    data = defaultdict(list)
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            key = (row["level"], row["estimator"])
            try:
                v = float(row["ue_value"])
            except Exception:
                v = float("nan")
            data[key].append(v)
    return data


def read_gen_tsv(path):
    data = defaultdict(list)
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            key = (row["level"], row["generation_metric"])
            try:
                v = float(row["value"])
            except Exception:
                v = float("nan")
            data[key].append(v)
    return data


def summarize_vec(name, arr):
    a = np.asarray(arr, dtype=float)
    finite = a[np.isfinite(a)]
    n = len(a)
    n_nan = np.sum(~np.isfinite(a))
    if len(finite) == 0:
        return f"{name}: n={n}, finite=0, nan_or_inf={n_nan}"
    unique_vals = np.unique(np.round(finite, 10))
    var = float(np.var(finite))
    return (
        f"{name}: n={n}, finite={len(finite)}, nan_or_inf={n_nan}, "
        f"var={var:.6e}, unique~={len(unique_vals)}, min={np.min(finite):.6g}, max={np.max(finite):.6g}"
    )


def check_pairwise_corr_reason(ue, target):
    ue = np.asarray(ue, dtype=float)
    target = np.asarray(target, dtype=float)
    mask = np.isfinite(ue) & np.isfinite(target)
    ue = ue[mask]
    target = target[mask]
    if len(ue) < 2:
        return "too_few_valid_points"
    if np.isclose(np.std(ue), 0.0):
        return "ue_constant_or_almost_constant"
    if np.isclose(np.std(target), 0.0):
        return "target_constant_or_almost_constant"
    return "should_be_finite_if_no_other_issue"


def inspect_pt(path):
    obj = torch.load(path, map_location="cpu", weights_only=False)
    est = obj.get("estimations", {})
    gen = obj.get("gen_metrics", {})
    stats = obj.get("stats", {})

    print("\n[PT] estimations summary")
    for k, v in est.items():
        print("  " + summarize_vec(str(k), v))

    print("\n[PT] generation metrics summary")
    for k, v in gen.items():
        print("  " + summarize_vec(str(k), v))

    if "sample_texts" in stats:
        print("\n[PT] sample diversity quick check (first 3 inputs)")
        sample_texts = stats["sample_texts"]
        for i, samples in enumerate(sample_texts[:3]):
            # samples: [num_samples, prediction_length]
            arr = np.asarray(samples, dtype=float)
            if arr.ndim != 2:
                print(f"  idx={i}: unexpected shape={arr.shape}")
                continue
            uniq = np.unique(np.round(arr, 6), axis=0)
            print(
                f"  idx={i}: samples={arr.shape[0]}, pred_len={arr.shape[1]}, unique_series={len(uniq)}"
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", required=True, help="Directory containing tsv/pt outputs")
    parser.add_argument("--result_name", required=True)
    args = parser.parse_args()

    est_tsv = os.path.join(args.output_dir, f"estimations_{args.result_name}.tsv")
    gen_tsv = os.path.join(args.output_dir, f"generation_metrics_{args.result_name}.tsv")
    pt_path = os.path.join(args.output_dir, f"ue_manager_{args.result_name}.pt")

    if os.path.exists(est_tsv) and os.path.exists(gen_tsv):
        est = read_estimations_tsv(est_tsv)
        gen = read_gen_tsv(gen_tsv)

        print("[TSV] estimations summary")
        for k, v in est.items():
            print("  " + summarize_vec(str(k), v))

        print("\n[TSV] generation metrics summary")
        for k, v in gen.items():
            print("  " + summarize_vec(str(k), v))

        # focus on sequence-level MAE
        target = gen.get(("sequence", "MAE"), None)
        if target is not None:
            print("\n[TSV] correlation-NaN reason check against ('sequence','MAE')")
            for (lvl, est_name), ue in est.items():
                if lvl != "sequence":
                    continue
                reason = check_pairwise_corr_reason(ue, target)
                print(f"  estimator={est_name}: {reason}")

    else:
        print("TSV files not found; skipping TSV diagnostics")

    if os.path.exists(pt_path):
        inspect_pt(pt_path)
    else:
        print("PT file not found; skipping PT diagnostics")


if __name__ == "__main__":
    main()
