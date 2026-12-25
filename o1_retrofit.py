#!/usr/bin/env python3
"""Unified CLI entrypoint: `python o1_retrofit.py {inspect,auto,audit} ...`."""
from o1_engram_retrofit.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
