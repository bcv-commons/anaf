"""target_parts with a joined-units table (align-text --join, 2026-12-30): runs of tokens become one unit of the view, written in a letter
code the tokenizer never cuts; fold maps a unit back to all its tokens and writes no t_parts. Without a table nothing changes."""
import json
from pathlib import Path

import pytest

from lexeme_aligner.target_parts import load_joins, unit_tokens


def _usj(path, verses):
    content = [{"type": "book", "marker": "id", "code": "MAT", "content": []}, {"type": "chapter", "marker": "c", "number": "1"},
               {"type": "para", "marker": "p", "content": [x for v, t in verses for x in ({"type": "verse", "marker": "v", "number": v}, t)]}]
    path.write_text(json.dumps({"type": "USJ", "version": "3.0", "content": content}, ensure_ascii=False), encoding="utf-8")


def _table(tmp_path, rows):
    p = tmp_path / "units.tsv"
    p.write_text("verse\tfirst\tlast\n" + "".join(f"{v}\t{a}\t{b}\n" for v, a, b in rows), encoding="utf-8")
    return p


def test_load_joins_and_unit_tokens(tmp_path):
    j = load_joins(_table(tmp_path, [("MAT 1:1", 3, 4), ("MAT 1:1", 0, 1)]))
    assert j == {("MAT", 1, 1): [(0, 1), (3, 4)]}
    assert unit_tokens([3, None, 5]) == [(3, None), (4, None), (5, None)] and unit_tokens([2, 1]) == [(2, 1)]
    with pytest.raises(SystemExit):
        load_joins(_table(tmp_path, [("MAT 1:1", 2, 2)]))                 # a unit is two tokens or more
    with pytest.raises(SystemExit):
        load_joins(_table(tmp_path, [("MAT 1:1", 0, 2), ("MAT 1:1", 2, 3)]))   # no overlaps


def test_joined_view_and_fold(tmp_path):
    from lexeme_aligner.target_parts import JOIN_LETTERS, JOIN_MAP, fold, write_view
    from lexeme_aligner.usj_source import read_verses, tokenize
    real, view, vout, out = (tmp_path / d for d in ("real", "view", "vout", "out"))
    real.mkdir()
    _usj(real / "40-MAT.json", [("1", "ab cd ef gh "), ("2", "ij kl ")])
    maps = write_view(real, view, {}, load_joins(_table(tmp_path, [("MAT 1:1", 1, 2)])))
    assert maps["MAT"]["1:1"] == [[0, None], [1, None, 2], [3, None]] and maps["MAT"]["1:2"] == [[0, None], [1, None]]
    code = json.loads((view / JOIN_LETTERS).read_text(encoding="utf-8"))
    units = tokenize(read_verses(view / "40-MAT.json")[(1, 1)])
    assert len(units) == 3 and units[1] == "".join(code[c] for c in "cdef")      # one unit, in the letter code
    assert json.loads((view / JOIN_MAP).read_text()) == {"units": 5, "joined": 1}
    vout.mkdir()
    rec = {"ref": "MAT 1:1", "book": "MAT", "chapter": 1, "verse": 1, "pairs": [
        {"h_idx": 0, "t_idx": [1], "target": units[1], "method": "gloss", "prior": "spanext_x:1"},
        {"h_idx": 1, "t_idx": [0, 2], "target": "x", "method": "gloss"}]}
    (vout / "align_gloss_t_MAT.jsonl").write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
    fold("t", vout, out, view, real, methods=("gloss",), trefs={("MAT", 1, 1): (1, 1)})
    got = [json.loads(line) for line in (out / "align_gloss_t_MAT.jsonl").read_text(encoding="utf-8").splitlines()][0]["pairs"]
    assert [(p["t_idx"], p["target"]) for p in got] == [([1, 2], "cd ef"), ([0, 3], "ab gh")]
    assert all("t_parts" not in p and "t_units" not in p for p in got)          # no part channel, no code letters leave the view
    assert got[0]["prior"] == "spanext_x:1"


def test_a_table_for_another_text_is_refused(tmp_path):
    from lexeme_aligner.target_parts import write_view
    real = tmp_path / "real"
    real.mkdir()
    _usj(real / "40-MAT.json", [("1", "ab cd ")])
    with pytest.raises(SystemExit):
        write_view(real, tmp_path / "v1", {}, load_joins(_table(tmp_path, [("MAT 1:1", 1, 2)])))     # past the verse's tokens
    with pytest.raises(SystemExit):
        write_view(real, tmp_path / "v2", {}, load_joins(_table(tmp_path, [("MAT 1:9", 0, 1)])))     # a verse the text lacks


def test_plan_parts_with_join_and_unchanged_without():
    from lexeme_aligner.align_text import plan_parts
    j = plan_parts(Path("/u"), "mnwpdv", "mnw", Path("/o"), "--all", False, "X", None, Path("/ix"), Path("/w.db"), "", None, join=Path("/t.tsv"))
    by = dict((s[0], s[1]) for s in j)
    assert by["parts-view"][-4:-2] == ["--join", "/t.tsv"] and "--split" not in by["part-priors"]
    assert "--morphed" not in by["compact"] and "mnw-jpdv" in by["compact"] and "mnw-jpdv" in by["part-alignments"]
    s = dict((x[0], x[1]) for x in plan_parts(Path("/u"), "xx_ed", "xx", Path("/o"), "--all", False, "X", Path("/s.parquet"), Path("/ix"),
                                              Path("/w.db"), "", None))
    assert "--morphed" in s["compact"] and "--split" in s["parts-view"] and "xx-m_ed" in s["part-alignments"]
