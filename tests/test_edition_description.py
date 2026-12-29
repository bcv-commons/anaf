from lexeme_aligner import edition_description as D


def test_hebrew_sourced_nt_by_stems():
    e = {"books": {b: "x" for b in ("MAT", "MRK", "LUK", "JHN", "ACT", "ROM", "1CO", "2CO", "GAL", "EPH", "PHP", "COL", "1TH", "2TH", "1TI",
                                     "2TI", "TIT", "PHM", "HEB", "JAS", "1PE", "2PE", "1JN", "2JN", "3JN", "JUD", "REV")},
         "index": "_index-heb_scg", "nt_source": {"edition": "heb_scg"}, "parts": {"link": "stems"}, "source": {}}
    d = D.describe("xyz", "xyz-hm_a", e)
    assert "The New Testament (27 books)" in d and "Salkinson-Ginsburg" in d and "not to the Greek" in d and "stems only" in d


def test_whole_words_and_layer_and_carried():
    assert "by whole words" in D.describe("xyz", "a", {"books": {"GEN": "x"}, "source": {}})
    assert "language model" in D.describe("heb", "heb_scg+llm", {"source": "llm"})
    d = D.describe("ben", "b2", {"books": {"GEN": "x"}, "source": {}, "verb_complex": "rule; CARRIED: measured on b1, not on this edition; the meta channel `vcx` lists ..."})
    assert "carried: measured on b1" in d
    d = D.describe("eng", "e2", {"books": {"GEN": "x"}, "source": {}, "reattach": "r; CARRIED: measured on eng_BSB, not on this edition",
                                 "trust_score": "t; carried from eng_BSB: UNTESTED on this edition"})
    assert "Carried rules (measured on eng_BSB, not on this edition): small words moved to the word they belong to, the trust score." in d


def test_editions_file_carries_description():
    import importlib.util, sys
    from pathlib import Path
    p = Path(__file__).resolve().parents[1] / "pipeline/scripts/publish_safe.py"
    spec = importlib.util.spec_from_file_location("ps_desc", p); ps = importlib.util.module_from_spec(spec); sys.modules["ps_desc"] = ps
    spec.loader.exec_module(ps)
    out = ps.editions_file({"editions": {"a": {"verse_map": None, "tokenizer_version": 3, "description": "words"}}})
    assert out["a"]["description"] == "words" and out["a"]["index"] == "_index"


def test_stamp_ignores_description():
    import importlib.util, sys
    from pathlib import Path
    p = Path(__file__).resolve().parents[1] / "pipeline/scripts/publish_safe.py"
    spec = importlib.util.spec_from_file_location("ps_stamp", p); ps = importlib.util.module_from_spec(spec); sys.modules["ps_stamp"] = ps
    spec.loader.exec_module(ps)
    a = {"editions": {"x": {"tag": "x"}}}
    b = {"editions": {"x": {"tag": "x", "description": "words"}}}
    assert ps.entry_sha(a) == ps.entry_sha(b) and ps.entry_sha(a) != ps.entry_sha({"editions": {"x": {"tag": "y"}}})


def test_a_paid_reference_layer_says_what_it_is_and_how_much_it_covers():
    e = {"source": "llm", "name": "jev2", "made_by": "an LLM service", "text": {"edition": "xxx_bib", "source": {}},
         "coverage": {"verses": 1999, "kind": "a sample of verses; every other verse has an empty row"},
         "index": "_index-heb_scg", "nt_source": {"edition": "heb_scg"}, "licence": "CC BY-SA 4.0"}
    d = D.describe("xxx", "xxx-hm_bib+llm+jev2", e)
    assert "REFERENCE alignment made by an LLM service; no person has checked it" in d
    assert "A sample of 1,999 New Testament verses" in d and "Salkinson-Ginsburg" in d and "CC BY-SA 4.0" in d
    e["coverage"] = {"verses": 7951, "kind": "whole New Testament"}
    assert "The whole New Testament" in D.describe("xxx", "xxx-hm_bib+llm+jev2", e)
    assert "language model" in D.describe("heb", "heb_scg+llm", {"source": "llm"})      # an older layer keeps its line



def test_a_full_letters_layer_by_a_model_says_how_it_was_made_and_checked():
    entry = {"source": "llm", "name": "letters", "made_by": "made by a model (Claude); no person has checked it",
             "text": {"edition": "xyz_bib", "source": {}}, "books": {f"B{i}": "" for i in range(66)}, "licence": "CC BY-SA 4.0"}
    d = D.describe("swh", "xyz_bib+llm+letters", entry)
    assert "made by a model (Claude)" in d and "no person has checked it" in d
    assert "whole Bible (66 books)" in d and "meta channel `letters`" in d and "CC BY-SA 4.0" in d
