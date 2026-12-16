"""ja_split: Japanese word parts as a bcv-split file; tokens and fingerprints untouched, kana runs divided, Han tokens never."""
import json

import pytest

pytest.importorskip("fugashi")
pytest.importorskip("unidic_lite")

from lexeme_aligner import ja_split                                    # noqa: E402
from lexeme_aligner.usj_source import tokenize                         # noqa: E402

JHN_3_16 = "神は世をこれほどまでに愛し、そのひとり子をお与えになりました。それは、この方を信じる者がだれも滅びることなく、永遠の命を持つためです。"


@pytest.fixture(scope="module")
def seg():
    return ja_split.Segmenter("fugashi")


def test_tokens_stay_as_they_are_and_only_kana_runs_are_divided(seg):
    toks, words, parts, _units = ja_split.split_verse(JHN_3_16, seg)
    assert toks == tokenize(JHN_3_16)                                    # positions are tokenizer v3's, unchanged
    k = toks.index("がだれも")
    assert parts[k] == [("suffix", "が"), ("stem", "だれ"), ("suffix", "も")]
    assert [t for _s, t in parts[toks.index("びることなく")]] == ["びる", "こと", "なく"]
    for t, p in zip(toks, parts):
        if p:
            assert "".join(x for _s, x in p) == t                        # the parts rebuild the token
        if len(t) == 1 and ja_split.ud.name(t).startswith("CJK UNIFIED"):
            assert p is None                                             # a Han character is never divided


def test_units_name_the_tokens_a_word_spans(seg):
    _toks, _w, _p, units = ja_split.split_verse("滅びることなく", seg)
    assert units[0][:2] == (0, 1)                                        # 滅びる = token 0 (滅) + the start of token 1 (びることなく)


def _usj(path, verses):
    content = [{"type": "book", "marker": "id", "code": "JHN", "content": []}, {"type": "chapter", "marker": "c", "number": "3"},
               {"type": "para", "marker": "p", "content": [x for v, t in verses for x in ({"type": "verse", "marker": "v", "number": v}, t)]}]
    path.write_text(json.dumps({"type": "USJ", "version": "3.0", "content": content}, ensure_ascii=False), encoding="utf-8")


def test_export_passes_the_split_check_and_the_chain_reads_it(tmp_path):
    from lexeme_aligner import split_format
    from lexeme_aligner.target_parts import load_parts, view_verse
    usj = tmp_path / "usj"
    usj.mkdir()
    _usj(usj / "43-JHN.json", [("16", JHN_3_16), ("17", "神が御子を世に遣わされたのは")])
    stats = ja_split.export("t_jpn", "jpn", usj, tmp_path / "out")
    assert stats["divided"] > 0 and stats["suffix"] > 0
    head = json.loads((tmp_path / "out" / "split" / "_split.json").read_text(encoding="utf-8"))
    assert head["spec"] == "bcv-split/0.1" and "UniDic" in head["segmenter"] and set(head["text_fp"]) == {"JHN"}
    assert split_format.check(tmp_path / "out" / "split", usj) == 0       # rebuild rule, token i, text fingerprint
    parts = load_parts(tmp_path / "out" / "split" / "words.parquet", 0.9)
    text, umap = view_verse("JHN", 3, 16, JHN_3_16, parts)
    assert tokenize(text) == text.split(" ")                             # the view keeps its units (no whole-token fallback)
    assert len(umap) > len(tokenize(JHN_3_16))
    assert all(isinstance(t, int) for t, _p in umap)


def test_only_for_japanese(tmp_path):
    with pytest.raises(SystemExit):
        ja_split.export("eng_x", "eng", tmp_path, tmp_path / "out")
