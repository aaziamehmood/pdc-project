"""
Tiny helper used by the sweep scripts: checks whether a results CSV already
has a row matching the given key=value filters, so a sweep that crashed or
got interrupted partway through doesn't redo work that's already recorded.

Usage:
    python3 scripts/skip_if_done.py <csv_path> model=vgg16 strategy=ddp
    python3 scripts/skip_if_done.py <csv_path> model=resnet50 strategy=ps_staleness_bounded max_staleness=2

Exit code 0  -> a matching row already exists (caller should skip this run)
Exit code 1  -> no matching row (file missing, empty, or no match) -> run it

Deliberately dependency-free (stdlib csv only) so it works on a bare VM/Colab
without needing pandas installed first.
"""
from __future__ import annotations

import csv
import sys


def main() -> int:
    if len(sys.argv) < 3:
        print("usage: skip_if_done.py <csv_path> key=value [key=value ...]", file=sys.stderr)
        return 1

    csv_path = sys.argv[1]
    filters = dict(arg.split("=", 1) for arg in sys.argv[2:])

    try:
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if all(row.get(k) == v for k, v in filters.items()):
                    return 0  # found a matching row -> already done
    except FileNotFoundError:
        return 1  # no results file yet -> definitely not done

    return 1  # file exists but no matching row -> not done yet


if __name__ == "__main__":
    sys.exit(main())
