"""Rebuild all temporal comparisons in a new local work directory."""
import argparse, hashlib, json, os, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Folder containing three annual ZIPs")
    parser.add_argument("--work", type=Path, required=True, help="A new directory outside the repository")
    args = parser.parse_args()
    data, work = args.data.resolve(), args.work.resolve()
    if not __debug__:
        raise RuntimeError("Run without -O")
    if work.is_relative_to(ROOT.parent):
        raise ValueError("Choose a new directory outside this repository")
    files = json.loads((ROOT/"annual.json").read_text(encoding="utf8"))
    for name, expected in files.items():
        with (data/name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError("Archive differs from study version: " + name)
    work.mkdir(parents=True, exist_ok=False)
    for name in ("source.py","core.py","fit.py","score.py","boot.py","verify.py","audit.py",
                 "train.py","sample.py","summarize.py","verify_results.py","plan.md"):
        shutil.copyfile(ROOT/name, work/name)
    env = dict(os.environ, CMS_DATA=str(data), PYTHONUTF8="1", MPLBACKEND="Agg")
    # Complete both score freezes before opening evaluation endpoints.
    for step in ("fit.py","train.py","score.py","verify.py","audit.py","sample.py all",
                 "summarize.py","verify_results.py"):
        print("Running", step, flush=True)
        subprocess.run([sys.executable, "-B", *step.split()], cwd=work, env=env, check=True)
    subprocess.run([sys.executable, "-B", str(ROOT/"check.py"), "--work", str(work)], env=env, check=True)

if __name__ == "__main__":
    main()
