"""Launch one worker.py subprocess per config, all in parallel.

Run this script with:
    python run.py
    python run.py --no-rerun        # skip models already saved
    python run.py --test            # quick test (stage 1 only, 100 yr)
    python run.py --workers 3       # set concurrency (default 6)

Each config is saved to its own file: data/figure_g_L<Lstar>.h5
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Model configurations
# ---------------------------------------------------------------------------
# Each entry: (Lstar [Lsun], rout [pc], n0 [cm^-3], density_scale_radius [pc])
CONFIGS = [
    (1e1, 0.015, 1e8, 5e-3),
    (1e2, 0.03,  1e8, 5e-3),
    (1e3, 0.06,  1e7, 5e-2),
    (1e4, 0.1,   1e7, 5e-2),
    (1e5, 0.2,   1e7, 5e-2),
    (1e6, 0.5,   1e7, 5e-2),
]

WORKER   = Path(__file__).parent / "worker.py"
DATA_DIR = Path("data").resolve()
SCRATCH  = DATA_DIR / "scratch"

parser = argparse.ArgumentParser(description="Run all figure-G configs in parallel")
parser.add_argument("--no-rerun", action="store_true")
parser.add_argument("--test",     action="store_true")
parser.add_argument(
    "--workers",
    type=int,
    default=6,
    help="Max concurrent subprocesses (default: 6)",
)
args = parser.parse_args()


def build_cmd(Lstar, rout, n0, density_scale_radius):
    scratch_dir = SCRATCH / f"L{Lstar:.0e}"
    cmd = [
        sys.executable, str(WORKER),
        "--Lstar",                str(Lstar),
        "--rout",                 str(rout),
        "--n0",                   str(n0),
        "--density-scale-radius", str(density_scale_radius),
        "--data-dir",             str(DATA_DIR),
        "--workdir",              str(scratch_dir),
    ]
    if args.no_rerun:
        cmd.append("--no-rerun")
    if args.test:
        cmd.append("--test")
    return cmd


if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    SCRATCH.mkdir(exist_ok=True)

    procs = []
    pending = list(CONFIGS)
    max_concurrent = args.workers

    env = os.environ.copy()

    def launch_next():
        if not pending:
            return
        Lstar, rout, n0, density_scale_radius = pending.pop(0)
        cmd = build_cmd(Lstar, rout, n0, density_scale_radius)
        stderr_log = DATA_DIR / f"figure_g_L{Lstar:.0e}.stderr"
        print(f"Launching: Lstar={Lstar:.0e}")
        procs.append(subprocess.Popen(cmd, env=env, stderr=open(stderr_log, "w")))
        time.sleep(60)

    for _ in range(min(max_concurrent, len(pending))):
        launch_next()

    while procs:
        p = procs.pop(0)
        p.wait()
        launch_next()

    print("\nData generation complete. Models saved to:")
    for Lstar, *_ in CONFIGS:
        f = DATA_DIR / f"figure_g_L{Lstar:.0e}.h5"
        if f.exists():
            print(" -", f)
