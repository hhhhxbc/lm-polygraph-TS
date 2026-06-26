import argparse
import numpy as np
import hydra
from omegaconf import OmegaConf
from pathlib import Path

from contender_manager import manager as run_manager


def summarize_tsv(path):
    import csv
    data = {}
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            est = row["estimator"]
            val = float(row["ue_value"])
            data.setdefault(est, []).append(val)

    print("\n[Estimator UE summary]")
    for est, vals in data.items():
        arr = np.asarray(vals, dtype=float)
        uniq = np.unique(np.round(arr, 12))
        print(
            f"{est:35s} n={arr.size:4d} mean={arr.mean(): .6g} std={arr.std(): .6g} "
            f"min={arr.min(): .6g} max={arr.max(): .6g} unique~={uniq.size}"
        )
        if np.isclose(arr.std(), 0.0):
            print(f"  -> constant UE detected for {est} (correlation => NaN)")


def summarize_sample_count(path):
    import csv
    from collections import defaultdict
    counts = defaultdict(int)
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            est = row["estimator"]
            counts[est] += 1
    print("\n[Estimator sample count]")
    for est, c in counts.items():
        print(f"{est:35s} count={c}")


def summarize_gen_tsv(path):
    import csv
    vals = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            vals.append(float(row["value"]))
    arr = np.asarray(vals, dtype=float)
    print("\n[Generation metric summary]")
    print(
        f"MAE n={arr.size} mean={arr.mean():.6g} std={arr.std():.6g} "
        f"min={arr.min():.6g} max={arr.max():.6g}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/test.yaml")
    parser.add_argument("--overrides", nargs="*", default=[])
    args = parser.parse_args()

    config_dir = str(Path(__file__).resolve().parent / "config")
    with hydra.initialize_config_dir(config_dir=config_dir, version_base=None):
        cfg = hydra.compose(config_name="test", overrides=args.overrides)

    print("[Running with cfg]")
    print(OmegaConf.to_yaml(cfg))

    run_manager(cfg)

    import glob, os
    out_dir = cfg.output_dir
    est_files = sorted(glob.glob(os.path.join(out_dir, "estimations_*.tsv")))
    gen_files = sorted(glob.glob(os.path.join(out_dir, "generation_metrics_*.tsv")))
    met_files = sorted(glob.glob(os.path.join(out_dir, "metrics_*.tsv")))

    if est_files:
        summarize_tsv(est_files[-1])
        summarize_sample_count(est_files[-1])
    if gen_files:
        summarize_gen_tsv(gen_files[-1])

    if met_files:
        print("\n[Final metrics]")
        with open(met_files[-1], "r", encoding="utf-8") as f:
            print(f.read())


if __name__ == "__main__":
    main()
