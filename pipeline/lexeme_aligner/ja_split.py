"""Japanese word parts: a bcv-split/0.1 file for a Japanese edition, cut by a morphological analyser (2026-12-15).

WHY. Tokenizer v3 (bcv_tokenize._split_unspaced) has no dictionary on purpose: in Japanese it makes every Han character a token
and keeps each hiragana or katakana run whole. In running text a hiragana run holds okurigana, particles and the next words
together: Jhn 3:16 in jpnm reads `信 / じる / 者 / がだれも / 滅 / びることなく / 永 / 遠`. eflomal can only take or leave the
whole run, so a link to ἀπόληται carries が and だれ (πᾶς's word), and びることなく (the rest of 滅びる) lands on αἰώνιον.

WHAT. The tokens, their positions and the text fingerprints stay exactly as they are (tokenizer v3, no change in bibles, lashon
or tokenize.js). This module writes a split file in the standard format (docs/split-format.md): a token that a dictionary
analysis cuts inside is given as its parts (がだれも -> が + だれ + も, びることなく -> びる + こと + なく), every other token is one
`whole` row. The chain then aligns the parts view and folds the links back to the written tokens (target_parts.py), as it
does for heb_scg and the Bantu editions. Nothing changes for an edition unless config/target_parts.json pins a split for it.

HOW. Per verse (the chain's own verse text, read_verse_ranges): the analyser cuts the mark-stripped verse into short units
(UniDic short units with fugashi + unidic-lite, or Sudachi mode A); the cut points that fall strictly inside a token divide
that token. Parts never cross a token, so they always rebuild it (the split_format rebuild rule) and a v3 token's script class
is never mixed. Han characters are already one token each, so only kana runs (and the rare mixed run) are divided.
Slot per part, from the unit the part starts in: particle (助詞), auxiliary verb (助動詞) and suffix (接尾辞) -> `suffix`,
prefix (接頭辞) -> `prefix`, anything else -> `stem`. So the chain reads particles and auxiliaries as function parts
(target_parts.FUNCTION_CLASSES: `affix`).

What it cannot do: join Han tokens into one word (永 / 遠 stay two tokens, 滅 / びる stay two tokens). A link to 滅 and びる
is two token links in the published data, as before; a reader that wants whole words can group them with the `unit` record
this module also writes (units.jsonl, not part of bcv-split).

Only for Japanese: `--iso` must be jpn (the switch is per edition, in config/target_parts.json, as for every split).

    python -m lexeme_aligner.ja_split --usj DIR --tag jpnm --iso jpn --out DIR [--segmenter fugashi|sudachi] [--books MAT,JHN]
    python -m lexeme_aligner.split_format check DIR/split --usj DIR      (the rebuild and token check)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import unicodedata as ud
from collections import Counter
from datetime import date
from pathlib import Path

VERSION = "0.1"
ISOS = ("jpn",)                      # the only languages this producer is for
SEGMENTERS = ("fugashi", "sudachi")

# The analysers' part-of-speech names (UniDic and Sudachi share them) -> bcv-split slot.
SUFFIX_POS = ("助詞", "助動詞", "接尾辞")
PREFIX_POS = ("接頭辞",)


class Segmenter:
    """Short-unit analysis of a string: [(start, end, pos1, lemma)] covering it in order. `name` and `version` name the
    analyser and its dictionary, so a split file says exactly what cut it (another dictionary is another split)."""

    def __init__(self, kind: str = "fugashi"):
        if kind not in SEGMENTERS:
            raise SystemExit(f"[ja_split] segmenter {kind!r}: one of {SEGMENTERS}")
        self.kind = kind
        if kind == "fugashi":
            import fugashi
            import unidic_lite
            self._t = fugashi.Tagger("-d " + unidic_lite.DICDIR + " -r " + str(Path(unidic_lite.DICDIR) / "mecabrc"))
            dic_version = (Path(unidic_lite.DICDIR) / "version").read_text(encoding="utf-8").strip()
            self.name = f"fugashi {fugashi.__version__ if hasattr(fugashi, '__version__') else _dist_version('fugashi')} + " \
                        f"unidic-lite {_dist_version('unidic-lite')} (UniDic {dic_version})"
        else:
            from sudachipy import Dictionary, SplitMode
            self._t = Dictionary(dict="core").create()
            self._mode = SplitMode.A
            self.name = f"SudachiPy {_dist_version('SudachiPy')} + sudachidict-core {_dist_version('sudachidict-core')} (mode A)"

    def units(self, s: str) -> list[tuple[int, int, str, str]]:
        out, at = [], 0
        if self.kind == "fugashi":
            items = [(w.surface, w.feature.pos1 or "", w.feature.lemma or "") for w in self._t(s)]
        else:
            items = [(m.surface(), m.part_of_speech()[0], m.dictionary_form()) for m in self._t.tokenize(s, self._mode)]
        for surface, pos, lemma in items:
            if not surface:
                continue
            i = s.find(surface, at)
            if i < 0:                              # the analyser changed the text (never seen): give up on this verse
                return []
            out.append((i, i + len(surface), pos, lemma))
            at = i + len(surface)
        return out


def _dist_version(name: str) -> str:
    from importlib.metadata import version
    return version(name)


def _written():
    """bibles' tokenize_written (the tokens with their marks put back, same count), from the vendored copy, as split_export reads it."""
    vendor = str(Path(__file__).resolve().parents[1] / "vendor" / "bibles")
    if vendor not in sys.path:
        sys.path.insert(0, vendor)
    import bcv_written
    return bcv_written.tokenize_written


def slot_of(pos: str) -> str:
    return "suffix" if pos in SUFFIX_POS else "prefix" if pos in PREFIX_POS else "stem"


def token_offsets(stripped: str, toks: list[str]) -> list[tuple[int, int]] | None:
    """Where each token sits in the mark-stripped verse text (tokens are its letter runs, in order), or None if they do not."""
    out, at = [], 0
    for t in toks:
        i = stripped.find(t, at)
        if i < 0:
            return None
        out.append((i, i + len(t)))
        at = i + len(t)
    return out


def split_verse(text: str, seg: Segmenter) -> tuple[list[str], list[str], list[list[tuple[str, str]] | None], list]:
    """(tokens, written words, parts per token, units). Parts: [(slot, text)] for a token the analysis divides, None for a
    token kept whole (one cut-free unit, a written form that differs from the token, or no analysis). Units: the analyser's
    units as (first token, last token, pos1, lemma), for a reader that wants to group tokens into words."""
    from lexeme_aligner.usj_source import strip_marks, tokenize
    toks = tokenize(text)
    words = _written()(text)
    s = strip_marks(text)
    offs = token_offsets(s, toks)
    units = seg.units(s) if offs is not None else []
    parts: list = [None] * len(toks)
    if not units or len(words) != len(toks):
        return toks, words, parts, []
    cuts = {a for a, _b, _p, _l in units} | {b for _a, b, _p, _l in units}
    starts = sorted(units)
    for k, (a, b) in enumerate(offs):
        inner = sorted(x for x in cuts if a < x < b)
        if not inner or ud.normalize("NFC", words[k]) != toks[k]:
            continue
        bounds = [a, *inner, b]
        ps = []
        for x, y in zip(bounds, bounds[1:]):
            pos = next((p for ua, ub, p, _l in starts if ua <= x < ub), "")
            ps.append((slot_of(pos), s[x:y]))
        parts[k] = ps
    tok_units = []
    for ua, ub, pos, lemma in units:
        covered = [k for k, (a, b) in enumerate(offs) if a < ub and ua < b]
        if covered:
            tok_units.append((covered[0], covered[-1], pos, lemma))
    return toks, words, parts, tok_units


def export(tag: str, iso: str, usj: Path, out: Path, segmenter: str = "fugashi", books: list[str] | None = None,
           text_licence: str = "see the edition's licence pointer") -> dict:
    """Write OUT/split/words.parquet + OUT/split/_split.json (bcv-split/0.1) and OUT/units.jsonl for the edition's USJ books."""
    if iso not in ISOS:
        raise SystemExit(f"[ja_split] --iso {iso}: this producer is for Japanese only ({', '.join(ISOS)})")
    import pyarrow as pa
    import pyarrow.parquet as pq
    from lexeme_aligner.text_fingerprint import book_file_hash
    from lexeme_aligner.usj_source import TOKENIZER_VERSION, read_verse_ranges
    seg = Segmenter(segmenter)
    rows, stats, fps, done = [], Counter(), {}, []
    out = Path(out)
    (out / "split").mkdir(parents=True, exist_ok=True)
    with (out / "units.jsonl").open("w", encoding="utf-8") as uf:
        for f in sorted(Path(usj).glob("*.json")):
            num, _, rest = f.stem.partition("-")
            if not num.isdigit():
                continue
            book = rest[:3]
            if books and book not in books:
                continue
            done.append(book)
            fps[book] = book_file_hash(f)
            for (ch, vs), info in sorted(read_verse_ranges(f).items()):
                toks, words, parts, units = split_verse(info["text"], seg)
                if units:
                    uf.write(json.dumps({"book": book, "chapter": ch, "verse": vs, "units": units}, ensure_ascii=False) + "\n")
                for i, (tok, word) in enumerate(zip(toks, words)):
                    base = dict(book=book, chapter=ch, verse=vs, i=i, token=tok, word=ud.normalize("NFC", word))
                    stats["tokens"] += 1
                    ps = parts[i]
                    if not ps:
                        rows.append({**base, "part": 0, "slot": "whole", "text": base["word"], "p_split": None})
                        continue
                    stats["divided"] += 1
                    for k, (slot, t) in enumerate(ps):
                        stats[slot] += 1
                        rows.append({**base, "part": k, "slot": slot, "text": t, "p_split": 1.0 if k == 0 else None})
    pq.write_table(pa.Table.from_pylist(rows), out / "split" / "words.parquet")
    sha = hashlib.sha256((out / "split" / "words.parquet").read_bytes()).hexdigest()
    head = {"spec": "bcv-split/0.1", "edition": tag, "tokenizer_version": TOKENIZER_VERSION,
            "source": f"lexeme_aligner.ja_split {VERSION}: {seg.name}, {date.today().isoformat()}",
            "basis": "external",
            "numbering": "cut points of the analyser's short units inside each tokenizer-v3 token; part = order within the token",
            "segmenter": seg.name, "sha256": sha, "text_licence": text_licence, "books": done, "text_fp": fps,
            "text_fp_version": 1, "date": date.today().isoformat()}
    (out / "split" / "_split.json").write_text(json.dumps(head, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return {**dict(stats), "rows": len(rows), "sha256": sha, "segmenter": seg.name}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--usj", type=Path, required=True, help="the edition's USJ folder (NN-BOOK.json)")
    ap.add_argument("--tag", required=True, help="the edition id, e.g. jpnm")
    ap.add_argument("--iso", required=True, help="must be jpn")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--segmenter", choices=SEGMENTERS, default="fugashi")
    ap.add_argument("--books", default=None, help="only these books (comma-separated)")
    ap.add_argument("--text-licence", default="see the edition's licence pointer")
    a = ap.parse_args(argv)
    print(json.dumps(export(a.tag, a.iso, a.usj, a.out, a.segmenter, a.books.split(",") if a.books else None, a.text_licence),
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
