import os
import json
from pathlib import Path


def main() -> None:
    log_dir = os.environ.get("LOG_DIR")
    if not log_dir:
        raise ValueError("Please set LOG_DIR before running aggregate_results.py.")

    log_path = Path(log_dir)
    result_files = sorted(
        path
        for path in log_path.glob("*.json")
        if path.name != "overall_results.json"
    )
    if not result_files:
        raise FileNotFoundError(f"No worker result JSON files found in {log_path}.")

    overall_results = {"overall": {"total_count": 0, "success_count": 0}}
    for result_file in result_files:
        with result_file.open() as f:
            results = json.load(f)

        for category, values in results.items():
            if not isinstance(values, dict):
                continue
            if "total_count" not in values or "success_count" not in values:
                continue

            total_count = int(values["total_count"])
            success_count = int(values["success_count"])
            overall_results["overall"]["total_count"] += total_count
            overall_results["overall"]["success_count"] += success_count

            if category not in overall_results:
                overall_results[category] = {"total_count": 0, "success_count": 0}
            overall_results[category]["total_count"] += total_count
            overall_results[category]["success_count"] += success_count

    for category in overall_results:
        total_count = overall_results[category]["total_count"]
        success_count = overall_results[category]["success_count"]
        overall_results[category]["success_rate"] = (
            float(success_count) / float(total_count)
            if total_count
            else 0.0
        )

    output_path = log_path / "overall_results.json"
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(overall_results, f, indent=2)
    print(f"Wrote aggregated results to {output_path}")


if __name__ == "__main__":
    main()
