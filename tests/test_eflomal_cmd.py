"""eflomal is run as a separate program (lexeme_aligner.eflomal_cmd). A small stand-in script plays the command, so eflomal itself
is not needed here."""
import re
import stat
import sys
from pathlib import Path

import pytest

from lexeme_aligner import eflomal_cmd as ec

ROOT = Path(__file__).resolve().parents[1]
STAND_IN = """#!{py}
import json, sys
a = sys.argv[1:]
opt = {{a[i]: a[i + 1] for i in range(len(a) - 1) if a[i] in ("-s", "-t", "-f", "-r", "-p")}}
if "BOOM" in open(opt["-s"]).read():
    sys.exit(3)
open(opt["-f"], "w").write("0-0\\n")
open(opt["-r"], "w").write("0-1\\n")
json.dump(dict(args=a, priors=open(opt["-p"]).read() if "-p" in opt else None), open({log!r}, "w"))
"""


@pytest.fixture
def command(tmp_path, monkeypatch):
    log, exe = tmp_path / "log.json", tmp_path / "my-eflomal"
    exe.write_text(STAND_IN.format(py=sys.executable, log=str(log)))
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv(ec.ENV, str(exe))
    return log


def _files(tmp_path, src="a\n"):
    for name, text in (("s", src), ("t", "b c\n"), ("p", "LEX\ta\tb\t2.0\n"), ("f", "old"), ("r", "old")):
        (tmp_path / name).write_text(text)
    return tmp_path


def test_files_in_files_out(command, tmp_path):
    import json
    d = _files(tmp_path)
    with open(d / "s") as s, open(d / "t") as t, open(d / "p") as p:
        ec.Aligner().align(s, t, links_filename_fwd=d / "f", links_filename_rev=d / "r", priors_input=p)
    assert (d / "f").read_text() == "0-0\n" and (d / "r").read_text() == "0-1\n"
    seen = json.loads(command.read_text())
    assert seen["priors"] == "LEX\ta\tb\t2.0\n"
    assert "--overwrite" in seen["args"] and "-v" not in seen["args"]


def test_no_priors_option_without_priors(command, tmp_path):
    d = _files(tmp_path)
    with open(d / "s") as s, open(d / "t") as t:
        ec.Aligner().align(s, t, d / "f", d / "r")
    assert '"-p"' not in command.read_text()


def test_a_failed_run_is_an_error(command, tmp_path):
    d = _files(tmp_path, "BOOM\n")
    with open(d / "s") as s, open(d / "t") as t, pytest.raises(RuntimeError, match="exit 3"):
        ec.Aligner().align(s, t, d / "f", d / "r")


def test_missing_command_says_what_to_do(monkeypatch, tmp_path):
    monkeypatch.setenv(ec.ENV, str(tmp_path / "nothing"))
    with pytest.raises(SystemExit, match="pip install eflomal"):
        ec.find_command()
    monkeypatch.delenv(ec.ENV)
    monkeypatch.setattr(ec.shutil, "which", lambda *a, **k: None)
    with pytest.raises(SystemExit, match="pip install eflomal"):
        ec.find_command()


def test_our_code_never_imports_eflomal():
    """eflomal is GPL; our code is MIT and only runs its command."""
    bad = [str(f.relative_to(ROOT)) for d in ("pipeline/lexeme_aligner", "pipeline/scripts", "pipeline/split_engine", "tests")
           for f in (ROOT / d).rglob("*.py") if re.search(r"^\s*(from|import)\s+eflomal\b(?!_)", f.read_text(encoding="utf-8"), re.M)]
    assert bad == []


def test_model_only_when_asked(command, tmp_path, monkeypatch):
    import json
    d = _files(tmp_path)
    monkeypatch.delenv(ec.MODEL_ENV, raising=False)
    with open(d / "s") as s, open(d / "t") as t:
        ec.Aligner().align(s, t, d / "f", d / "r")
    assert "-m" not in json.loads(command.read_text())["args"]
    monkeypatch.setenv(ec.MODEL_ENV, "1")
    with open(d / "s") as s, open(d / "t") as t:
        ec.Aligner().align(s, t, d / "f", d / "r")
    a = json.loads(command.read_text())["args"]
    assert a[a.index("-m") + 1] == "1"
    monkeypatch.setenv(ec.MODEL_ENV, "4")
    with open(d / "s") as s, open(d / "t") as t, pytest.raises(ValueError):
        ec.Aligner().align(s, t, d / "f", d / "r")
