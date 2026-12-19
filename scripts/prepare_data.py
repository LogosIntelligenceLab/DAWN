"""Build a local LeRobot v2.1 training view without editing the source datasets."""
import argparse
from pathlib import Path
import json
import shutil

ROOT = Path(__file__).resolve().parents[1]


def prepare(benchmark, source, dest):
    source = source.resolve(strict=True)
    dest = dest.resolve()
    if source == dest or source in dest.parents:
        raise ValueError("Choose a separate output directory outside the source")
    robotwin = benchmark == "robotwin"
    template = ROOT / "examples" / ("Robotwin" if robotwin else "LIBERO") / "train_files/modality.json"
    count = 0
    for task in sorted(source.iterdir()):
        if not task.is_dir() or task.name.startswith("."):
            continue
        ds = task / "aloha-agilex_clean_50" if robotwin and (task / "aloha-agilex_clean_50").is_dir() else task
        if not (ds / "meta/info.json").is_file():
            continue
        info = json.loads((ds / "meta/info.json").read_text())
        out = dest / task.name
        meta = out / "meta"
        meta.mkdir(parents=True, exist_ok=True)
        for kind in ("data", "videos"):
            target = (ds / kind).resolve(strict=True)
            link = out / kind
            if link.is_symlink() and link.resolve() == target:
                continue
            link.symlink_to(target, target_is_directory=True)
        for name in ("info.json", "episodes.jsonl", "tasks.jsonl", "stats.json", "episodes_stats.jsonl", "modality.json", "stats_gr00t.json"):
            item = ds / "meta" / name
            if name == "modality.json" and not item.exists():
                item = template
            if item.is_file():
                if (meta / name).exists() and (meta / name).read_bytes() != item.read_bytes():
                    raise FileExistsError(meta / name)
                if not (meta / name).exists():
                    shutil.copyfile(item, meta / name)
        keys = json.loads((meta / "modality.json").read_text())["video"]
        for key, spec in keys.items():
            if spec["original_key"] not in info["features"]:
                raise ValueError(f"{ds}: missing video {key}")
        count += 1
    if not count:
        raise ValueError("No LeRobot v2.1 datasets found")
    print(f"Prepared {count} {benchmark} datasets in {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=["robotwin", "libero"])
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    prepare(args.benchmark, args.source, args.dest)
