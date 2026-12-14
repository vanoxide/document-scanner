"""Re-run every project's benchmark from a clean clone (regenerates results/ and docs/ in each folder).

    python run_all.py            # all ten projects, about 10-15 minutes on a laptop
    python run_all.py 04 07      # only the projects whose folder starts with these numbers
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent
STEPS = {
    "01-document-scanner": [["make_dataset.py", "--n", "60", "--seed", "2026", "--out", "data/heldout"],
                            ["evaluate.py", "--data", "data/heldout", "--out", "results/heldout"]],
}


def main():
    only = sys.argv[1:]
    projects = sorted(p for p in ROOT.iterdir() if p.is_dir() and p.name[:2].isdigit())
    failed = []
    for p in projects:
        if only and not any(p.name.startswith(o) for o in only):
            continue
        print(f"\n=== {p.name} ===", flush=True)
        t = time.time()
        for args in STEPS.get(p.name, [["evaluate.py"]]):
            r = subprocess.run([sys.executable, *args], cwd=p)
            if r.returncode:
                failed.append(p.name)
                break
        print(f"--- {p.name}: {time.time() - t:.0f} s", flush=True)
    print("\nall passed" if not failed else f"\nFAILED: {failed}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
