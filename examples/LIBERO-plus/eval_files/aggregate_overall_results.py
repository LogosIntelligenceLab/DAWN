#!/usr/bin/env python3
# python examples/LIBERO-plus/eval_files/aggregate_overall_results.py
"""Aggregate overall_results.json files under log subdirectories."""

import argparse
import json
from pathlib import Path


DEFAULT_LOGS_DIR = Path("results/libero_plus/logs")

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Sum total_count and success_count from overall_results.json files "
            "inside each child directory of a logs directory."
        )
    )
    parser.add_argument(
        "--logs-dir",
        type=Path,
        default=DEFAULT_LOGS_DIR,
        help=f"Parent logs directory. Default: {DEFAULT_LOGS_DIR}",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON path. Default: <logs-dir>/overall_results.json",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Search recursively below logs-dir instead of only direct child dirs.",
    )
    return parser.parse_args()


def find_result_files(logs_dir: Path, output_path: Path, recursive: bool) -> list[Path]:
    pattern = "**/overall_results.json" if recursive else "*/overall_results.json"
    output_path = output_path.resolve()
    result_files = []

    for path in sorted(logs_dir.glob(pattern)):
        if path.resolve() == output_path:
            continue
        if path.parent.resolve() == logs_dir.resolve():
            continue
        result_files.append(path)

    return result_files


def aggregate(result_files: list[Path]) -> dict[str, dict[str, float | int]]:
    totals: dict[str, dict[str, int]] = {}

    for result_file in result_files:
        with result_file.open("r", encoding="utf-8") as f:
            data = json.load(f)

        for category, values in data.items():
            if not isinstance(values, dict):
                continue
            if "total_count" not in values or "success_count" not in values:
                continue

            if category not in totals:
                totals[category] = {"total_count": 0, "success_count": 0}

            totals[category]["total_count"] += int(values["total_count"])
            totals[category]["success_count"] += int(values["success_count"])

    overall_results: dict[str, dict[str, float | int]] = {}
    for category, values in totals.items():
        total_count = values["total_count"]
        success_count = values["success_count"]
        overall_results[category] = {
            "total_count": total_count,
            "success_count": success_count,
            "success_rate": success_count / total_count if total_count else 0.0,
        }

    return overall_results


def main() -> None:
    args = parse_args()
    logs_dir = args.logs_dir.expanduser().resolve()
    output_path = (
        args.output.expanduser().resolve()
        if args.output is not None
        else logs_dir / "overall_results.json"
    )

    if not logs_dir.is_dir():
        raise FileNotFoundError(f"logs-dir does not exist: {logs_dir}")

    result_files = find_result_files(logs_dir, output_path, args.recursive)
    if not result_files:
        raise FileNotFoundError(f"No child overall_results.json files found in {logs_dir}")

    overall_results = aggregate(result_files)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(overall_results, f, indent=2)
        f.write("\n")

    overall = overall_results.get("overall", {})
    print(f"Read {len(result_files)} files")
    print(f"Wrote {output_path}")
    if overall:
        print(
            "Overall: "
            f"{overall['success_count']}/{overall['total_count']} "
            f"= {overall['success_rate']:.6f}"
        )


if __name__ == "__main__":
    main()
