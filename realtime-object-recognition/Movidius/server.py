#!/usr/bin/env python3
"""Movidius NCS v1 entry point for the shared object-recognition server."""

from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

from server import main  # noqa: E402


if __name__ == "__main__":
    if "--target" not in sys.argv and not any(
        argument.startswith("--target=") for argument in sys.argv
    ):
        sys.argv.extend(["--target", "MYRIAD"])
    main()
