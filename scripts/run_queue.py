#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""run_queue.py -- run the GPU runs listed in one experiment config (configs/0*_*.json) with the Tent bridge.

For every row it creates  <runs-root>/<YYYYMMDD-HHMMSS>_<variant>_s<seed>/  and runs
    python -W ignore workspace/scripts/rakip_kos.py <args> --out <run_dir>/metrics.json
(the CIFAR-100-C pilot config 12_P01_cifar100c_pilot.json names its own bridge, workspace/scripts/rakip_kos_c100.py,
 in the field "bridge_script"; it needs CIFAR-100-C in workspace/data/CIFAR-100-C: python scripts/download_cifar100c.py)
writing the same bookkeeping files as the original queue runner, so that the original analysis scripts (which select
runs by config.json fields and a .done stamp) work on the new runs:
    config.json  {"run_id", "varyant", "seed", "kuyruk", "asama", "komut", "cwd", "baslangic"}
    stdout.log   console output of the bridge
    .done        {"rc", "sure_sn", "bitis"}   (wall-clock seconds; rc = exit code)
The original queue runner (part of the authors' private tooling) also enforced time limits and expectation gates;
this public runner only executes and stamps the runs (optionally with the original per-row time limit).

Requirements: CUDA GPU (the bridge refuses to fall back to CPU), the environment in environment.yml /
requirements.txt, `bash scripts/setup_tent.sh`, and the full CIFAR-10-C data in workspace/data/CIFAR-10-C
(`python scripts/download_cifar10c.py`). Estimated GPU time per config: README, "Full reproduction".

Usage: python scripts/run_queue.py configs/06_D01_H05_validation_seeds4-7.json [--stage 3] [--seeds 4,5]
                                   [--runs-root workspace/runs] [--enforce-time-limit] [--dry-run]
"""
import argparse
import datetime
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BRIDGE = REPO / "workspace" / "scripts" / "rakip_kos.py"

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("config")
ap.add_argument("--stage", type=int, default=None, help="only rows of this stage (1 smoke, 2 pre-flight, 3 full)")
ap.add_argument("--seeds", default=None, help="comma-separated subset of seeds")
ap.add_argument("--runs-root", default=str(REPO / "workspace" / "runs"))
ap.add_argument("--enforce-time-limit", action="store_true", help="kill a run after the original per-row time limit")
ap.add_argument("--dry-run", action="store_true", help="print the commands only")
A = ap.parse_args()

cfg = json.loads(Path(A.config).read_text(encoding="utf-8"))
if cfg.get("type") != "gpu":
    sys.exit(f"{A.config} is not a GPU config (type={cfg.get('type')!r}); offline analyses: see README")
if cfg.get("bridge_script"):
    BRIDGE = REPO / cfg["bridge_script"]
rows = cfg.get("queue_rows") or [{"queue": None, "variant": r["variant"], "seed": r["seed"], "stage": r["stage"],
                                  "time_limit_min": None, "args": r["args"]} for r in cfg["runs"]]
seen, todo = set(), []
for r in rows:   # rows re-queued after an interruption (same variant/seed/arguments) are run once, under the first queue
    k = (r["variant"], r["seed"], r["stage"], tuple(r["args"]))
    if k in seen:
        continue
    seen.add(k)
    if A.stage is not None and r["stage"] != A.stage:
        continue
    if A.seeds and str(r["seed"]) not in A.seeds.split(","):
        continue
    todo.append(r)
print(f"{cfg['id']}: {len(todo)} run(s)")
root = Path(A.runs_root).resolve()
for r in todo:
    rid = f"{datetime.datetime.now():%Y%m%d-%H%M%S}_{r['variant']}_s{r['seed']}"
    rd = root / rid
    cmd = [sys.executable, "-W", "ignore", str(BRIDGE), *r["args"], "--out", str(rd / "metrics.json")]
    print(("[dry-run] " if A.dry_run else "") + " ".join(cmd), flush=True)
    if A.dry_run:
        continue
    rd.mkdir(parents=True)
    (rd / "config.json").write_text(json.dumps(
        {"run_id": rid, "varyant": r["variant"], "seed": str(r["seed"]), "kuyruk": r["queue"], "asama": r["stage"],
         "komut": cmd, "cwd": str(REPO / "workspace"), "baslangic": datetime.datetime.now().isoformat(timespec="seconds")},
        indent=2, ensure_ascii=False), encoding="utf-8")
    t0 = time.time()
    limit = 60 * r["time_limit_min"] if (A.enforce_time_limit and r.get("time_limit_min")) else None
    with open(rd / "stdout.log", "w", encoding="utf-8") as log:
        try:
            rc = subprocess.run(cmd, cwd=REPO / "workspace", stdout=log, stderr=subprocess.STDOUT, timeout=limit).returncode
        except subprocess.TimeoutExpired:
            rc = 98   # same code the original runner used for a time-limit stop
    (rd / ".done").write_text(json.dumps({"rc": rc, "sure_sn": round(time.time() - t0, 1),
                                          "bitis": datetime.datetime.now().isoformat(timespec="seconds")}, indent=2))
    print(f"  -> {rid}: rc={rc}, {time.time() - t0:.0f} s", flush=True)
    time.sleep(1.1)   # distinct timestamps
