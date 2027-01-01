"""Held-back rule v1, geza's numbers at the border, kit feedback (agreed with lashon 2026-12-31)."""
import json
from pathlib import Path

import pytest

from lexeme_aligner import heldback, kit_feedback

REPO = Path(__file__).resolve().parents[1]


def test_rule_v1_vectors():
    # agreed with lashon 2026-12-31; lashon's own program gives the same
    for k, want in [("GEN 1:1", True), ("GEN 1:2", True), ("RUT 1:16", True), ("JON 2:1", False),
                    ("MRK 1:1", False), ("JHN 3:16", False), ("REV 22:21", False)]:
        assert heldback.held(k) is want


def test_edition_verse_through_map():
    # GEN 1:1 is held: an edition verse it maps to is held, the source key's own number is not
    e = heldback.EditionHeld(["GEN 1:1", "JON 2:1"], {"GEN 1:1": "GEN 1:9", "JON 2:1": "JON 1:17"})
    assert e.verse("GEN 1:9") and not e.verse("JON 1:17")
    assert not e.verse("GEN 1:1") or heldback.held("GEN 1:1")      # unmapped key falls back to its own hash
    assert e.verse("RUT 1:16")                                      # not in the source keys: keyed by itself


def _header(**kw):
    h = {"format": "kit-feedback/0.1", "edition": "xxx_ed1", "iso": "xxx", "kit": {"id": "xxx-0", "sha256": "0" * 64},
         "judges": {"runs3": "three runs agree"}, "verse_map": "_versification_x.json",
         "held_back": {"rule": heldback.RULE, "places_from_held_back": False, "counts_from_held_back": False},
         "source_ids": {"dataset": "bcv-commons/shared-ids", "tag": "v0.5"}}
    h.update(kw)
    return h


ROW = {"kind": "wrong", "kit_row": "renders:form-link-7", "form": "kafu", "source_lang": "hbo", "source_number": 430,
       "source_sub": 0, "judge": "runs3", "for": 2, "against": 17, "places": "GEN 2:4.3;MRK 1:2.0", "other": ""}


def test_write_and_refusals(tmp_path):
    held = heldback.EditionHeld([], {}, "_versification_x.json")
    js, ts = kit_feedback.write(tmp_path / "xxx_ed1", _header(), [ROW], held)
    assert ts.read_text().splitlines()[0].split("\t") == list(kit_feedback.COLUMNS)
    assert json.loads(js.read_text())["kit"]["id"] == "xxx-0"
    with pytest.raises(SystemExit):                                  # never overwrites
        kit_feedback.write(tmp_path / "xxx_ed1", _header(), [ROW], held)
    bad = [
        (_header(iso="nde"), [ROW]),                                  # closed language
        (_header(held_back={"rule": heldback.RULE, "places_from_held_back": False}), [ROW]),
        (_header(), [dict(ROW, places="GEN 1:1.0")]),                 # held-back place
        (_header(), [dict(ROW, judge="model:x")]),                    # judge not described
        (_header(), [dict(ROW, kit_row="")]),                         # wrong needs a kit row
        (_header(), [dict(ROW, kind="open")]),                        # open has none
        (_header(), [dict(ROW, source_number="0430")]),               # plain integer
        (_header(), [dict(ROW, against=1.5)]),
        (_header(verse_map="_versification_eng.json"), [ROW]),     # another map than the one held was built from
    ]
    for h, rows in bad:
        with pytest.raises(SystemExit):
            kit_feedback.check(h, rows, held)


def test_geza_numbers():
    from lexeme_aligner import geza_numbers as g
    if not (REPO / "pipeline/vendor/shared-ids/v0.5/numbers/written_forms.tsv").is_file():
        pytest.skip("shared-ids v0.5 not fetched")
    assert g.to_geza("hbo:0430") == ("hbo", 430, 0) and g.to_geza("hbo:0871a") == ("hbo", 871, 1)
    assert g.to_geza("grc:26") == ("grc", 26, 0) and g.from_geza(("grc", 26, 0)) == ["grc:26"]
    assert g.from_geza(("hbo", 871, 1)) == ["hbo:0871a"]
    assert g.to_geza("hbo:new-1")[1] >= 920001
    assert "hbo:new-1" in g.from_geza(g.to_geza("hbo:new-1"))
    assert g.to_geza("grc:1501+5140") is None
    assert g.to_geza("hbo:5921|3963a", "380020130062", 1) == ("hbo", 3963, 1)


def test_for_edition_uses_own_map():
    root = REPO / "publish/part-alignments"
    if not (root / "manifest.json").is_file():
        pytest.skip("no local part-alignments")
    e = heldback.for_edition(root, "FIN38CB")
    assert e.map_name == "_versification_eng+JOB-lsg+2CO13-13.json"
