"""eflomal as a separate program: we run its command `eflomal-align` with files in and files out, and never import it.

eflomal (https://github.com/robertostling/eflomal) is GPL-3.0 software by its own authors. It is not part of this package: install it
yourself (`pip install eflomal`, see docs/align-your-own-text.md). Keep it that way: no `import eflomal` anywhere in our code
(tests/test_eflomal_cmd.py checks this).

The command is looked for in this order: `$ALIGNER_EFLOMAL` (a path or a name), the folder of the running Python (a venv's `bin`),
then `PATH`.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

COMMAND = "eflomal-align"
ENV = "ALIGNER_EFLOMAL"
MODEL_ENV = "ALIGNER_EFLOMAL_MODEL"   # 1 = IBM1 (no word-order model), 2 = + HMM, 3 = + fertility; unset = eflomal's own default
_HELP = ("The statistical step needs the program `eflomal-align`. It is separate software (GPL-3.0); install it with "
         "`pip install eflomal` into this Python environment, or set $ALIGNER_EFLOMAL to its path. "
         "See docs/align-your-own-text.md, section 1.")


class EflomalMissing(SystemExit):
    """The command is not installed. A SystemExit, so a command-line run ends with the instruction and no traceback."""


def find_command() -> str:
    """Path of the eflomal command, or EflomalMissing with what to do."""
    named = os.environ.get(ENV)
    if named:
        found = shutil.which(named)
        if not found:
            raise EflomalMissing(f"${ENV} = {named}: no such program. {_HELP}")
        return found
    found = shutil.which(COMMAND, path=str(Path(sys.executable).parent)) or shutil.which(COMMAND)
    if not found:
        raise EflomalMissing(_HELP)
    return found


class Aligner:
    """One run of the command with its default settings. Inputs are open named files, already flushed; the two link files may exist
    (they are overwritten)."""

    def align(self, src_input, trg_input, links_filename_fwd, links_filename_rev, priors_input=None, quiet=True) -> None:
        cmd = [find_command(), "--overwrite", "-s", src_input.name, "-t", trg_input.name,
               "-f", str(links_filename_fwd), "-r", str(links_filename_rev)]
        if priors_input is not None:
            cmd += ["-p", priors_input.name]
        model = os.environ.get(MODEL_ENV)
        if model:
            if model not in ("1", "2", "3"):
                raise ValueError(f"${MODEL_ENV} = {model}: must be 1, 2 or 3")
            cmd += ["-m", model]
        if not quiet:
            cmd.append("-v")
        done = subprocess.run(cmd)
        if done.returncode:
            raise RuntimeError(f"eflomal-align failed (exit {done.returncode}): {' '.join(cmd)}")
