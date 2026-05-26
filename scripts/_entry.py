from __future__ import annotations

import sys


def dispatch(subcommand: str) -> None:
    argv = sys.argv[1:]
    if len(argv) >= 2 and argv[0] == "--config":
        forwarded = argv[:2] + [subcommand] + argv[2:]
    else:
        forwarded = [subcommand] + argv
    sys.argv = [sys.argv[0], *forwarded]

