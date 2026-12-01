#!/usr/bin/env python3
"""Run the project's single-image test using the Movidius target."""

from pathlib import Path
import runpy
import sys

project = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project))
sys.argv[0] = str(project / "test-image.py")
if "--target" not in sys.argv and not any(
    argument.startswith("--target=") for argument in sys.argv
):
    sys.argv.extend(["--target", "MYRIAD"])
runpy.run_path(str(project / "test-image.py"), run_name="__main__")
