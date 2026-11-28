"""Command-line entry point: ``python -m transforming_dialogue`` (or ``td``)."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import os
import sys
import time

DATA_ONLY_STAGES = ["linkage", "attacks"]
ANNOTATION_STAGES = ["observability", "joint", "confirmation", "evidence", "robustness", "deep_dive"]
# Execution order matters: joint reads observability and attacks outputs.
ALL_STAGES = ["linkage", "attacks", "observability", "joint", "confirmation", "evidence", "robustness", "deep_dive"]


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd_verify_data(_args) -> int:
    import pandas as pd

    from . import config, materials

    ref = pd.read_csv(config.DESIGN_DIR / "raw_checksums.csv", dtype=str)
    bad = 0
    for _, r in ref.iterrows():
        top, name = r.file.split("/", 1)[0], r.file.split("/")[-1]
        if top == "qatd2k":
            path = config.resolve_raw("qatd")
        else:
            path = config.resolve_raw("bridge" if top == "bridge" else "talkmoves") / name
        if not path.exists():
            print(f"MISSING  {r.file}")
            bad += 1
        elif _sha256(path) != r.sha256:
            print(f"MISMATCH {r.file}")
            bad += 1
    rel, tx = materials.select_bridge()
    design = pd.read_csv(config.DESIGN_DIR / "bridge_episodes.csv", dtype=str).episode_id.tolist()
    if [r["c_id"] for r in tx] != design:
        print("MISMATCH Bridge seeded selection differs from design/bridge_episodes.csv")
        bad += 1
    print("raw data verified" if not bad else f"{bad} problem(s) found")
    return 1 if bad else 0


def cmd_materials(_args) -> int:
    from . import config, materials

    keys = materials.build_all()
    for ds, key in keys.items():
        print(f"{ds}: {key.item_id.nunique()} items -> {config.materials_dir(ds)}")
    return 0


def cmd_pairs(_args) -> int:
    from . import annotations, config

    for ds, df in annotations.build_all_pairs().items():
        print(f"{ds}: {len(df)} paired episodes -> {config.pairs_path(ds)}")
    return 0


def cmd_run(args) -> int:
    from . import annotations

    stages = args.stages or ALL_STAGES
    if not annotations.annotations_available():
        stages = [s for s in stages if s in DATA_ONLY_STAGES]
        print("annotation sheets not found: running data-only stages", stages)
    for name in ALL_STAGES:
        if name not in stages:
            continue
        t = time.time()
        print(f"== {name}", flush=True)
        importlib.import_module(f"transforming_dialogue.{name}").main()
        print(f"== {name} finished in {time.time() - t:.1f}s", flush=True)
    return 0


def cmd_all(args) -> int:
    from . import annotations

    cmd_verify_data(args)
    cmd_materials(args)
    if annotations.annotations_available():
        cmd_pairs(args)
    args.stages = None
    return cmd_run(args)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="td", description=__doc__)
    parser.add_argument("--data-dir", help="directory containing qatd2k/, talkmoves/, bridge/")
    parser.add_argument("--annotations-dir", help="directory with returned annotation sheets")
    parser.add_argument("--work-dir", help="output directory (default: ./work)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("verify-data", help="check raw corpora against frozen checksums and the seeded Bridge selection")
    sub.add_parser("materials", help="regenerate blank coder sheets and item keys")
    sub.add_parser("pairs", help="join annotation sheets with item keys into paired episode tables")
    p_run = sub.add_parser("run", help="run analysis stages")
    p_run.add_argument("stages", nargs="*", choices=ALL_STAGES, help="subset of stages (default: all)")
    sub.add_parser("all", help="verify data, build materials and pairs, run every stage")
    args = parser.parse_args(argv)

    if args.data_dir:
        os.environ["TD_DATA_DIR"] = args.data_dir
    if args.annotations_dir:
        os.environ["TD_ANNOTATIONS_DIR"] = args.annotations_dir
    if args.work_dir:
        os.environ["TD_WORK_DIR"] = args.work_dir

    handler = {
        "verify-data": cmd_verify_data,
        "materials": cmd_materials,
        "pairs": cmd_pairs,
        "run": cmd_run,
        "all": cmd_all,
    }[args.command]
    return handler(args)


if __name__ == "__main__":
    sys.exit(main())
