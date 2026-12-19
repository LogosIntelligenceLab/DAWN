"""Fetch selected public model files and verify the release manifest (Python 3.10+)."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
QWEN = "models/Qwen3-VL-4B-Instruct/"
LTX = "models/LTX-Video/"
TEACHER = "models/RobotLTX/RobotLTX-Video.pt"
WAM = "models/RobotLTX/RobotLTX-WAM.pt"
EDITOR = "models/instruct-pix2pix/checkpoints/instruct-pix2pix-00-22000.ckpt"
UPSTREAM = {
    QWEN: ("Qwen/Qwen3-VL-4B-Instruct", "ebb281ec70b05090aa6165b016eac8ec08e71b17"),
    LTX: ("Lightricks/LTX-Video", "8984fa25007f376c1a299016d0957a37a2f797bb"),
}
SCOPES = {
    "libero": (QWEN, "policies/libero/"),
    "libero-plus": (QWEN, "policies/libero/"),
    "robotwin": (QWEN, "policies/robotwin/"),
    "train": (QWEN, LTX, TEACHER, EDITOR),
    "video": (LTX, TEACHER),
    "wam": (LTX, TEACHER, WAM),
    "release": ("policies/", "models/RobotLTX/"),
    "all": ("",),
}


def manifest():
    files = {}
    for line in (ROOT / "docs/models.sha256").read_text(encoding="utf8").splitlines():
        digest, name = line.split(maxsplit=1)
        if name in files or Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(name)
        files[name] = digest
    return files


def verify(path, digest):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(8 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {path}. Preserve your file and check the revision.")


def fetch_editor(path, digest):
    url = "https://instruct-pix2pix.eecs.berkeley.edu/" + path.name
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        part = Path(tmp) / path.name
        with urllib.request.urlopen(url, timeout=120) as src, part.open("wb") as dest:
            shutil.copyfileobj(src, dest, 8 << 20)
        verify(part, digest)
        os.link(part, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=SCOPES)
    parser.add_argument("--root", type=Path, default=os.getenv("DAWN_ASSETS"))
    parser.add_argument("--fetch", action="store_true", help="Download missing files before checking them")
    parser.add_argument("--repo", default=os.getenv("DAWN_WEIGHTS_REPO", "zbzzbz/DAWN"), help="DAWN model repository on Hugging Face")
    parser.add_argument("--revision", default="main", help="DAWN weights revision")
    args = parser.parse_args()
    if not args.root:
        parser.error("Set DAWN_ASSETS or pass --root")
    selected = {k: v for k, v in manifest().items() if k.startswith(SCOPES[args.scope])}
    if not selected:
        raise RuntimeError("Empty selection")
    missing = []
    for name, digest in selected.items():
        path = args.root / name
        if not path.exists() and args.fetch:
            if name == EDITOR:
                fetch_editor(path, digest)
                print("OK", name)
                continue
            from huggingface_hub import hf_hub_download
            repo, revision, dest, remote = args.repo, args.revision, args.root, name
            for prefix, source in UPSTREAM.items():
                if name.startswith(prefix):
                    repo, revision = source
                    dest, remote = args.root / prefix, name[len(prefix):]
                    break
            if repo:
                hf_hub_download(repo_id=repo, revision=revision, filename=remote, local_dir=dest)
        if not path.is_file():
            missing.append(name)
            continue
        verify(path, digest)
        print("OK", name)
    if missing:
        raise SystemExit("Supply local files or use --fetch to download missing weights. Missing:\n" + "\n".join(missing))


if __name__ == "__main__":
    main()
