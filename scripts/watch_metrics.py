#!/usr/bin/env python3
"""Read pilot progress and current metrics without touching the running jobs."""

import argparse
import json
import sys
import time
from pathlib import Path


def read_json(path):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {}


def latest_row(path):
    try:
        with path.open("rb") as stream:
            end = stream.seek(0, 2)
            offset = max(0, end - 16384)
            stream.seek(offset)
            data = stream.read()
    except FileNotFoundError:
        return {}
    if offset and b"\n" in data:
        data = data.split(b"\n", 1)[1]
    # The bytes after the final newline can still be in the writer's buffer.
    for line in reversed(data.split(b"\n")[:-1]):
        if line.strip():
            return json.loads(line)
    return {}


def number(value, digits=3):
    return "—" if value is None else f"{value:,.{digits}f}"


def show(root):
    plan = read_json(root / "preflight" / "pilot_plan.json")
    target = plan.get("target_input_tokens")
    print(f"{root}   N*={number(target, 0)}   {time.strftime('%H:%M:%S')}")
    event = latest_row(root / "phase_events.jsonl")
    if event:
        print(f"Slurm progress: {event['status']}  {Path(event['output']).relative_to(root.resolve())}")
    print("Run   stage      status       step        tokens     K      loss       NLL NAT   NLL SYN   tok/s    peak GiB")
    for exp in ("E0", "E1", "E2", "E3", "E4"):
        main, profile = root / exp, root / "preflight" / exp
        if main.is_dir():
            directory, stage = main, "train"
        else:
            directory, stage = profile, "preflight"
        status = read_json(directory / "status.json")
        metric = latest_row(directory / "metrics.jsonl")
        allocated = metric.get("peak_allocated_bytes")
        print(f"{exp:<5} {stage:<10} {status.get('status', 'waiting'):<10}"
              f" {number(metric.get('optimizer_step', status.get('optimizer_step')), 0):>6}"
              f" {number(metric.get('input_tokens_seen'), 0):>13} {number(metric.get('K'), 0):>4}"
              f" {number(metric.get('loss')):>9} {number(metric.get('natural_nll')):>10}"
              f" {number(metric.get('synthetic_nll')):>9} {number(metric.get('input_tokens_per_second'), 0):>8}"
              f" {number(None if allocated is None else allocated / 2**30, 2):>11}")
        if status.get("status") in {"error", "partial"}:
            print(f"      {status.get('reason')}")
    statuses = sorted((root / "eval").glob("*/*/eval_status.json"), key=lambda path: path.stat().st_mtime)
    for path in statuses[-5:]:
        row = read_json(path)
        print(f"Eval {path.relative_to(root).parent}  {row.get('status')} "
              f"{number(row.get('completed_examples'), 0)}/{number(row.get('requested_examples'), 0)}")
    if plan.get("warning"):
        print(plan["warning"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--interval", type=float, default=5)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if args.interval <= 0:
        parser.error("--interval must be positive")
    try:
        while True:
            if sys.stdout.isatty() and not args.once:
                print("\033[H\033[J", end="")
            show(args.run_dir.resolve())
            sys.stdout.flush()
            if args.once:
                return
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
