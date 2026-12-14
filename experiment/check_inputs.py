"""Check locally supplied model inputs against the archived study digests."""
import argparse
import hashlib
import json
from pathlib import Path

import benchmark as bm


def validate(dataset, input_dir):
    path = input_dir / f"{dataset}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Supply {path.name} in the input directory first.")
    manifest = json.loads((Path(__file__).resolve().parents[1] / "input-hashes.json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[path.name]:
        raise ValueError(f"{path.name} differs from the archived experiment input. "
                         "Check dates, column order, missing values and CSV serialization.")
    data = bm.read(dataset, input_dir)
    if list(data.columns[:3]) != bm.TARGETS:
        raise ValueError("Unexpected meter names or order")
    print(f"PASS {dataset} SHA-256, {len(data)} hours, {data.index[0]} through {data.index[-1]}")
    for label, part in zip(("train", "validation", "test"), bm.parts(data)):
        print(f"  {label}: {len(part)} hours, {part.index[0]} through {part.index[-1]}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("datasets", nargs="+", choices=("BDG2", "ASU"))
    cli.add_argument("--input-dir", type=Path, default=bm.ROOT / "inputs")
    args = cli.parse_args()
    for dataset in args.datasets:
        validate(dataset, args.input_dir)
