"""Target word PARTS: run the alignment chain on a target word's prefixes, stem and suffixes instead of the whole word.

WHY (2026-10-23). The chain aligns whole target tokens. In a Hebrew translation one token often carries several source words:
ובני = ו (καί) + בני (υἱοί), בבית = ב (ἐν) + ה (τῷ) + בית (οἴκῳ), אביו = אב (πατήρ) + יו (αὐτοῦ). The aligners then let those source
words compete for one token and link at most a part of them.

HOW. For an edition with a part analysis pinned in config/target_parts.json (`for_edition`), full_chain writes a PARTS VIEW of the
edition (`write_view`: the same books and verses, each analysed word written as its parts, the verse-number token left out, plus
`_units.json` mapping every unit to (token, part)), runs eflomal, gloss (on `content_priors`), span extension, gap-fill and residual on the
view unchanged in a private out dir, and `fold`s their links back to the edition's real tokens: `t_idx` = tokens as everywhere else, plus
`t_parts` = [[token, part], ...] (part None = whole word) for the exports that can say which part a link covers. Everything after
(exports, compact) reads the folded files and needs no change. Measurements: full_chain's comment at this step, `content_priors`.

The analysis is a `words.parquet` in bcv-commons/hebrew-nt-analysis's shape: one row per part, `i` = our token number in the edition's
verse (tokenizer v2), `part`, `text` (pointed letters; empty for the article hidden after a preposition), `lemma`, `class`, `source`
(macula | model), `p_split` (the tagger's confidence in the split, on part 0). A word is used whole when the tagger is unsure
(`p_split` below the threshold), when it has one part, or when its token differs from ours. A word of class `verse-number` (Salkinson
writes each verse's number as Hebrew letters, א, יז ..., as its first token) is left out of the view altogether, so it never gets a link.

Since 2026-10-26 the analysis may also be a split file in the standard format (`bcv-split/0.1`, docs/split-format.md; first: bsb-add-books'
Zinza, pinned as a local file with `"format": "bcv-split"`). There a part's class comes from its `slot` (prefix/suffix/infix -> `affix`,
a function part for `content_priors`; stem -> `stem`), a tone part has no letters and is left out, a `whole` row (also the never-split
words, `p_split` 0) keeps the word whole, and `p_split`, when the file has it, is the threshold as above.

JOINED UNITS (2026-12-30, lashon's request on the owner's yes; first text Mon, mnwpdv). The other way round: for a text whose tokens are
SHORTER than its words (Mon writes U+200B at syllables, and the tokenizer cuts Myanmar script per syllable), a joined-units table
(`units.tsv`: verse "GEN 1:1" as usj_source reads it, before any verse mapping; first, last = token places from 0, both ends included,
neighbours only; only units of two tokens or more) makes each listed run of tokens ONE unit of the view, and the steps run on it as on
any parts view. Since the tokenizer would cut a unit written together again, every unit of a joined view is written in a private
one-to-one letter code (`_join_letters.json`: each letter of the text -> a Yi syllable, U+A000 on, a script the tokenizer never cuts;
for a text of more than 1,165 letters, Japanese, a Hangul syllable, U+AC00 on, also never cut);
the code never leaves the view: `fold` maps a unit back to all its tokens (t_idx = first..last, written as a span "4-6" downstream) and
re-renders the target from the real tokens; no `t_parts` (no part channel: joining and parts exclude each other for an edition).
`_units.json` keeps [token, null] for a single token and gains [first, null, last] for a joined unit. Without a table nothing changes.

PIECES (2026-12-31, owner's word; first text Japanese, jpn_loc). Both ways at once, for a text whose words both cut tokens and join them
(the tokenizer gives each kanji its own token and keeps a run of hiragana whole: 与 + えになった, the word 与え = 与 + the first piece of
the second token). A split file (as for the parts route) cuts tokens into pieces, and a joined-units table names first and last as
"token.part" (part numbers of the split; part 0 of an uncut token = the whole token): each listed run of PIECES becomes one unit. The view
is written in the letter code as above; `_units.json` gains [[token, part], ...] for a joined run (part null = a whole token); fold gives
t_idx and, unlike a token-joined view, t_parts, so a link names the pieces inside a token as in the parts route (`parts` channel).
`_joined.json` says "pieces": true. The table's `units.json` names the split it was counted on (`split_sha256`); align-text checks it.
"""
from __future__ import annotations

import collections
import json
import os
import re
import unicodedata as ud
import sys
from pathlib import Path

from lexeme_aligner.usj_source import strip_marks

CONFIG = Path(__file__).resolve().parents[2] / "config/target_parts.json"
VENDOR = Path(__file__).resolve().parents[2] / "pipeline/vendor/hebrew-nt-analysis"


def for_edition(tag: str, config: Path = CONFIG, vendor: Path = VENDOR) -> tuple[Path, dict] | None:
    """The part analysis config/target_parts.json pins for this edition tag: (local file, entry), fetched once from HF at the
    pinned tag into pipeline/vendor/ and checked against the pinned sha256 (a mismatch is an error, never silently used).
    None when the edition has no entry."""
    import hashlib
    entry = json.loads(Path(config).read_text(encoding="utf-8")).get(tag) if Path(config).exists() else None
    if not entry or entry.get("chain") is False:          # chain: false = pinned for parts_pin / hand runs, not used by the chain
        return None
    if "vendor" in entry:                                 # another vendored dataset, e.g. "language-analysis" (make-tanakh's splits)
        vendor = Path(__file__).resolve().parents[2] / "pipeline/vendor" / entry["vendor"]
    local = Path(vendor) / entry["revision"] / entry["file"] if "local" not in entry else Path(__file__).resolve().parents[2] / entry["local"]
    if not local.exists() and "local" in entry:
        raise SystemExit(f"[target_parts] {tag}: the pinned local file {entry['local']} is missing ({config})")
    if not local.exists():
        from huggingface_hub import hf_hub_download
        local.parent.mkdir(parents=True, exist_ok=True)
        got = Path(hf_hub_download(entry["dataset"], entry["file"], repo_type="dataset", revision=entry["revision"]))
        local.write_bytes(got.read_bytes())
    sha = hashlib.sha256(local.read_bytes()).hexdigest()
    if sha != entry["sha256"]:
        raise SystemExit(f"[target_parts] {local}: sha256 {sha[:12]}… is not the pinned {entry['sha256'][:12]}… ({config})")
    return local, entry


PIN_KEYS = ("dataset", "revision", "file", "sha256", "format", "segmenter", "numbering", "credit", "link", "specification", "delivery")
LINKS = ("parts", "stems")       # what of a divided word the aligner sees: every part, or its content parts only (the stem)


def parts_pin(tag: str, config: Path = CONFIG) -> dict | None:
    """What a published `parts` channel's part numbers refer to (compact manifest entry `parts`): the pinned analysis (dataset,
    revision, file, sha256) or segmenter (+ numbering rule). A local-only file's path and sha are left out (`local`): its sha names
    a file no reader can get. None when the edition has no entry."""
    entry = json.loads(Path(config).read_text(encoding="utf-8")).get(tag) if Path(config).exists() else None
    if not entry:
        return None
    return {k: entry[k] for k in PIN_KEYS if k in entry and not (k == "sha256" and "local" in entry)}


def _plain(s: str) -> str:
    return strip_marks(ud.normalize("NFC", s or ""))


SLOT_CLASS = {"prefix": "affix", "suffix": "affix", "infix": "affix", "stem": "stem", "whole": "whole", "tone": "tone"}


def _rows(words_parquet: Path | str) -> list[dict]:
    """The analysis rows with `class`, `lemma`, `source`, `p_split` filled for both formats: hebrew-nt-analysis as is; a bcv-split file
    (has `slot`) with class from the slot (unless it has its own `class`), lemma = `chain_id` or `form`, source = `basis`."""
    import pyarrow.parquet as pq
    t = pq.read_table(words_parquet)
    rows = t.to_pylist()
    if "slot" not in t.column_names:
        return rows
    for r in rows:
        r["class"] = r.get("class") or SLOT_CLASS.get(r["slot"], r["slot"])
        r["lemma"] = r.get("lemma") or r.get("chain_id") or r.get("form") or ""
        r["source"] = r.get("basis")
        r.setdefault("p_split", None)
    return rows


def load_parts(words_parquet: Path | str, min_p_split: float = 0.9, link: str | None = None) -> dict[tuple, dict]:
    """(book, chapter, verse, i) -> {"token": str, "parts": [(part, letters, lemma, class)]} for every word that splits into at least
    two parts with letters and that the threshold lets through. Parts without letters are left out (eflomal has nothing to see).

    `link` (config entry `link`, align-text --link; default "parts", or $ALIGNER_TARGET_LINK): "stems" shows a divided word to the
    aligner as its content parts only (class not in FUNCTION_CLASSES), so nothing is linked to a prefix or suffix; the part numbers
    stay the split's. Measured 2026-12-01/02 on four Bantu editions against a reference alignment of the New Testament (content
    links, precision / recall): all parts .874/.820 .802/.761 .849/.768 .853/.789, stems only .867/.845 .806/.794 .847/.792
    .857/.813, whole words .810/.805 .771/.752 .781/.741 .803/.769 (swh lug nde sna). The Bantu default since 2026-12-02 (owner)."""
    link = link or os.environ.get("ALIGNER_TARGET_LINK") or "parts"
    if link not in LINKS:
        raise SystemExit(f"[target_parts] link {link!r}: one of {LINKS}")
    words: dict[tuple, list] = collections.defaultdict(list)
    for r in _rows(words_parquet):
        words[(r["book"], r["chapter"], r["verse"], r["i"])].append(r)
    out = {}
    for k, rows in words.items():
        rows.sort(key=lambda r: r["part"])
        head = rows[0]
        if head["class"] == "verse-number":
            out[k] = {"token": head["token"], "parts": []}
            continue
        if head["source"] == "model" and (head["p_split"] or 0.0) < min_p_split:
            continue
        if head["class"] == "whole" or (head["p_split"] is not None and head["p_split"] < min_p_split and head["source"] != "macula"):
            continue
        parts = [(r["part"], _plain(r["text"]), _plain(r["lemma"]), r["class"]) for r in rows if _plain(r["text"])]
        if len(parts) >= 2:
            if link == "stems":
                core = [p for p in parts if p[3] not in FUNCTION_CLASSES]
                parts = core or parts                       # a word of function parts only stays as it is cut
            out[k] = {"token": head["token"], "parts": parts}
    return out


# ---------------------------------------------------------------- the parts view: the whole chain on parts

VIEW_MAP = "_units.json"
VIEW_ROOT = Path("pipeline/work/parts-view")      # <tag>/usj (the view) and <tag>/out (the steps' raw output, folded into OUT)


JOIN_MAP, JOIN_LETTERS, JOIN_BASE = "_joined.json", "_join_letters.json", 0xA000   # Yi syllables A000-A48C: letters, never cut
JOIN_BIG = (0xAC00, 0xD7A3)       # Hangul syllables (11,172), also never cut: the code for a text of more letters than Yi holds (Japanese)


def _place(x: str):
    """A table place: "4" -> 4 (a token), "4.1" -> (4, 1) (a piece: token 4, part 1 of the split)."""
    t, dot, pt = x.partition(".")
    return (int(t), int(pt)) if dot else int(t)


def load_joins(table: Path | str) -> dict[tuple, list[tuple]]:
    """A joined-units table -> {(book, chapter, verse): [(first, last), ...]} (lashon's units.tsv; see the module's docstring).
    Places are tokens (ints) or, in a pieces table, (token, part) pairs; one table uses one kind."""
    out: dict[tuple, list[tuple[int, int]]] = collections.defaultdict(list)
    lines = Path(table).read_text(encoding="utf-8").splitlines()
    kind = None
    if not lines or lines[0].split("\t")[:3] != ["verse", "first", "last"]:
        raise SystemExit(f"target_parts: {table} is not a joined-units table (header verse, first, last)")
    for n, line in enumerate(lines[1:], 2):
        if not line.strip():
            continue
        verse, first, last = line.split("\t")[:3]
        book, _, cv = verse.partition(" ")
        ch, _, vs = cv.partition(":")
        f, l = _place(first), _place(last)
        kind = kind or type(f)
        if type(f) is not kind or type(l) is not kind:
            raise SystemExit(f"target_parts: {table} line {n}: tokens and pieces mixed (one table uses one kind)")
        if l <= f:
            raise SystemExit(f"target_parts: {table} line {n}: a unit is two places or more (first < last)")
        out[(book, int(ch), int(vs))].append((f, l))
    for k, us in out.items():
        us.sort()
        if any(a[1] >= b[0] for a, b in zip(us, us[1:])):
            raise SystemExit(f"target_parts: {table}: overlapping units in {k}")
    return dict(out)


def view_verse_joined(book: str, ch: int, vs: int, text: str, joins: dict[tuple, list], code: dict[str, str]) -> tuple[str, list[list]]:
    """One verse of a joined view: (text whose tokens are the units, each written in the letter code; unit -> [token, None] or
    [first, None, last]). Refuses a unit outside the verse's tokens: the table was made for another text or tokenizer."""
    from lexeme_aligner.usj_source import tokenize
    toks = tokenize(text)
    runs = {f: l for f, l in joins.get((book, ch, vs), ())}
    if runs and max(runs.values()) >= len(toks):
        raise SystemExit(f"target_parts: joined unit past the end of {book} {ch}:{vs} ({len(toks)} tokens): another text or tokenizer")
    units, umap, i = [], [], 0
    while i < len(toks):
        l = runs.get(i, i)
        units.append("".join(code[c] for c in "".join(toks[i:l + 1])))
        umap.append([i, None] if l == i else [i, None, l])
        i = l + 1
    if tokenize(" ".join(units)) != units:
        raise SystemExit(f"target_parts: the joined view of {book} {ch}:{vs} does not tokenize back to its units")
    return " ".join(units), umap


def unit_tokens(entry) -> list[tuple[int, int | None]]:
    """A `_units.json` entry -> [(token, part), ...]: [t, part] is one, [first, None, last] a joined unit's tokens (part None),
    [[t, part], ...] a joined run of pieces."""
    if entry and isinstance(entry[0], list):
        return [(t, pt) for t, pt in entry]
    return [(t, None) for t in range(entry[0], entry[2] + 1)] if len(entry) == 3 else [(entry[0], entry[1])]


def view_verse_pieces(book: str, ch: int, vs: int, text: str, parts: dict[tuple, dict], joins: dict[tuple, list],
                      code: dict[str, str]) -> tuple[str, list[list]]:
    """One verse of a PIECES view (split + joined table): the tokens cut into the split's parts, then each listed run of pieces joined,
    every unit written in the letter code; unit -> [token, part] (part None = a whole token) or [[token, part], ...] for a joined run.
    Refuses a run whose ends are not pieces of this verse in order: the table was made for another split, text or tokenizer."""
    from lexeme_aligner.usj_source import tokenize
    toks = tokenize(text)
    pieces = []                                           # (token, part or None, letters) in reading order
    for i, w in enumerate(toks):
        p = parts.get((book, ch, vs, i))
        if p and p["token"] == w and not p["parts"]:
            continue                                      # verse number
        if p and p["token"] == w:
            pieces += [(i, part, letters) for part, letters, _lemma, _cls in p["parts"]]
        else:
            pieces.append((i, None, w))
    at = {(t, 0 if pt is None else pt): k for k, (t, pt, _l) in enumerate(pieces)}
    units, umap, k = [], [], 0
    starts = {}
    for f, l in joins.get((book, ch, vs), ()):
        if f not in at or l not in at or at[l] <= at[f]:
            raise SystemExit(f"target_parts: joined run {f}-{l} of {book} {ch}:{vs} is not a run of this verse's pieces: another split or text")
        starts[at[f]] = at[l]
    while k < len(pieces):
        e = starts.get(k, k)
        units.append("".join(code[c] for _t, _pt, letters in pieces[k:e + 1] for c in letters))
        umap.append([pieces[k][0], pieces[k][1]] if e == k else [[t, pt] for t, pt, _l in pieces[k:e + 1]])
        k = e + 1
    if tokenize(" ".join(units)) != units:
        raise SystemExit(f"target_parts: the pieces view of {book} {ch}:{vs} does not tokenize back to its units")
    return " ".join(units), umap


def view_verse(book: str, ch: int, vs: int, text: str, parts: dict[tuple, dict]) -> tuple[str, list[tuple[int, int | None]]]:
    """One verse of the parts view: (text whose tokens are the units, unit -> (token, part)). A word with a split becomes its parts,
    others stay whole, a verse number is left out. Falls back to the whole tokens when the units would not tokenize back to
    themselves (never seen on heb_scg; a guard, not a path)."""
    from lexeme_aligner.usj_source import tokenize
    toks = tokenize(text)
    units, umap = [], []
    for i, w in enumerate(toks):
        p = parts.get((book, ch, vs, i))
        if p and p["token"] == w and not p["parts"]:
            continue                                      # verse number
        if p and p["token"] == w:
            for part, letters, _lemma, _cls in p["parts"]:
                units.append(letters)
                umap.append((i, part))
        else:
            units.append(w)
            umap.append((i, None))
    if tokenize(" ".join(units)) != units:
        return " ".join(toks), [(i, None) for i in range(len(toks))]
    return " ".join(units), umap


def unit_words(view_dir: Path, parts: dict[tuple, dict]) -> dict[tuple, list[dict]]:
    """(book, ch, v) of the target verse -> per unit of the view: {"in_word": the written word, "word_index": its token position,
    "part": prefix|stem|suffix|infix, or None for a word that is not divided}. Data for a reader (the LLM check), so it can be shown
    the text as written and told which word each unit is part of; the split itself is never displayed."""
    maps = json.loads((Path(view_dir) / VIEW_MAP).read_text(encoding="utf-8"))
    out = {}
    for book, verses in maps.items():
        for cv, umap in verses.items():
            ch, v = map(int, cv.split(":"))
            row = []
            for i, part in umap:
                p = parts.get((book, ch, v, i))
                if part is None or not p:
                    row.append({"word_index": i, "in_word": None, "part": None})
                    continue
                core = [pt for pt, _l, _m, c in p["parts"] if c not in FUNCTION_CLASSES]
                cls = next((c for pt, _l, _m, c in p["parts"] if pt == part), None)
                kind = ("stem" if cls not in FUNCTION_CLASSES or not core else
                        "prefix" if part < min(core) else "suffix" if part > max(core) else "infix")
                row.append({"word_index": i, "in_word": p["token"], "part": kind})
            out[(book, ch, v)] = row
    return out


def write_view(usj_dir: Path, view_dir: Path, parts: dict[tuple, dict], joins: dict[tuple, list] | None = None) -> dict:
    """Write the parts view of an ingested edition: one USJ per book with the same file name and verse structure, whose verse
    texts are the units (view_verse), plus `_units.json` {BOOK: {"C:V": [[token, part|null], ...]}} to fold links back with.
    Every per-edition step of the chain runs on it unchanged; `fold()` maps their output to the real tokens.
    With `joins` (load_joins) the view is a JOINED view instead (view_verse_joined; `parts` unused): `_join_letters.json` holds the
    letter code, `_joined.json` the count of units, and the table's every verse must be a verse of the text. With `joins` whose places
    are pieces, `parts` cuts the tokens first (view_verse_pieces; `_joined.json` "pieces": true)."""
    from lexeme_aligner.usj_source import read_verse_ranges, tokenize
    view_dir = Path(view_dir)
    view_dir.mkdir(parents=True, exist_ok=True)
    maps: dict = {}
    code: dict[str, str] = {}
    if joins is not None:
        texts = {}
        for usj in sorted(Path(usj_dir).glob("*.json")):
            num, _, rest = usj.stem.partition("-")
            if num.isdigit():
                texts.update({(rest[:3], ch, vs): info["text"] for (ch, vs), info in read_verse_ranges(usj).items()})
        if missing := sorted(set(joins) - set(texts)):
            raise SystemExit(f"target_parts: the joined-units table names verses the text does not have: {missing[:5]}")
        pieces = any(isinstance(f, tuple) for us in joins.values() for f, _l in us)
        letters = sorted({c for t in texts.values() for w in tokenize(t) for c in w}
                         | ({c for p in parts.values() for _pt, letters, _m, _c in p["parts"] for c in letters} if pieces else set()))
        base = JOIN_BASE if len(letters) <= 0xA48C - JOIN_BASE + 1 else JOIN_BIG[0]
        if len(letters) > JOIN_BIG[1] - JOIN_BIG[0] + 1:
            raise SystemExit(f"target_parts: {len(letters)} letters do not fit the joined view's letter code")
        code = {c: chr(base + i) for i, c in enumerate(letters)}
    for usj in sorted(Path(usj_dir).glob("*.json")):
        num, _, rest = usj.stem.partition("-")
        if not num.isdigit():
            continue
        book = rest[:3]
        content: list = [{"type": "book", "marker": "id", "code": book, "content": []}]
        cur_ch, para = None, None
        bmap = maps.setdefault(book, {})
        for (ch, vs), info in sorted(read_verse_ranges(usj).items()):
            if ch != cur_ch:
                content.append({"type": "chapter", "marker": "c", "number": str(ch)})
                para = {"type": "para", "marker": "p", "content": []}
                content.append(para)
                cur_ch = ch
            text, umap = (view_verse_pieces(book, ch, vs, info["text"], parts, joins, code) if joins is not None and pieces
                          else view_verse_joined(book, ch, vs, info["text"], joins, code) if joins is not None
                          else view_verse(book, ch, vs, info["text"], parts))
            ve = info["verse_end"]
            para["content"] += [{"type": "verse", "marker": "v", "number": str(vs) if ve == vs else f"{vs}-{ve}"}, " " + text + " "]
            bmap[f"{ch}:{vs}"] = [list(u) for u in umap]
        (view_dir / usj.name).write_text(json.dumps({"type": "USJ", "version": "3.0", "content": content}, ensure_ascii=False),
                                         encoding="utf-8")
    (view_dir / VIEW_MAP).write_text(json.dumps(maps, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    if joins is not None:
        (view_dir / JOIN_LETTERS).write_text(json.dumps({c: x for c, x in code.items()}, ensure_ascii=False), encoding="utf-8")
        (view_dir / JOIN_MAP).write_text(json.dumps({"units": sum(len(u) for v in maps.values() for u in v.values()),
                                                     "joined": sum(1 for v in maps.values() for u in v.values() for e in u
                                                                   if len(e) == 3 or (e and isinstance(e[0], list))),
                                                     **({"pieces": True} if pieces else {})}),
                                         encoding="utf-8")
    return maps


_PRIOR_POS = re.compile(r":(\d+)$")


def fold(tag: str, view_out: Path, out: Path, view_dir: Path, usj_dir: Path, methods: tuple[str, ...] = ("eflomal", "gloss", "spanext",
         "gapfill", "residual", "fnrule"), trefs: dict | None = None) -> collections.Counter:
    """Map every align_<method>_<tag>_<BOOK>.jsonl(.gz) a parts-view run wrote into `view_out` back to the edition's real tokens,
    written to `out` under the same names: `t_idx` = the tokens the units belong to, `t_parts` = [[token, part], ...] (part None =
    whole word), `t_units` = the linked units' own letters where a part is among them, `target` re-rendered from the real tokens, a span-extension prior's target position (`spanext_x:<n>`) mapped too.
    Every existing align_<method>_<tag>_* file of these methods in `out` (either spelling) is removed first: a book a method wrote
    nothing for in the view must not keep an older whole-word file beside the folded ones (align_files.unlink_stale_gz)."""
    import gzip
    from lexeme_aligner.align_files import tag_files
    from lexeme_aligner.hebrew_source import HebrewSource
    from lexeme_aligner.run_pilot import build_corpus
    from lexeme_aligner.usj_source import read_verse_ranges, tokenize
    from lexeme_aligner.versification import remapper
    maps = json.loads((Path(view_dir) / VIEW_MAP).read_text(encoding="utf-8"))
    joined = (Path(view_dir) / JOIN_MAP).exists()         # a joined view: units are runs of whole tokens, no t_parts
    pieces = joined and bool(json.loads((Path(view_dir) / JOIN_MAP).read_text(encoding="utf-8")).get("pieces"))   # ... or of pieces: t_parts
    uncode = ({x: c for c, x in json.loads((Path(view_dir) / JOIN_LETTERS).read_text(encoding="utf-8")).items()} if pieces else {})
    books = sorted(maps)
    if trefs is None:                                     # spine verse -> the edition verse each jsonl record was aligned against
        trefs = {(r.book, r.ch, r.v): r.tref for r in build_corpus(books, Path(view_dir), HebrewSource(), remapper(tag, Path(view_dir)))}
    real = {}
    for usj in Path(usj_dir).glob("*.json"):
        num, _, rest = usj.stem.partition("-")
        if num.isdigit() and rest[:3] in maps:
            real[rest[:3]] = {k: tokenize(v["text"]) for k, v in read_verse_ranges(usj).items()}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    stats = collections.Counter()
    for m in methods:
        for old in tag_files(out, m, tag):
            Path(str(old)).unlink()
            stats["replaced"] += 1
    for m in methods:
        for fp in tag_files(Path(view_out), m, tag):
            src = Path(str(fp))
            opener = gzip.open if src.name.endswith(".gz") else open
            dest = out / src.name.removesuffix(".gz")
            with opener(src, "rt", encoding="utf-8") as fh, dest.open("w", encoding="utf-8") as w:
                for line in fh:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    tref = trefs.get((r["book"], r["chapter"], r["verse"]))
                    umap = maps.get(r["book"], {}).get(f"{tref[0]}:{tref[1]}") if tref else None
                    toks = real.get(r["book"], {}).get(tuple(tref)) if tref else None
                    pairs, held = [], []
                    for src_list, dst in ((r["pairs"], pairs), (r.get("held", []), held)):   # held: gloss function links (claims only)
                        for p in src_list:
                            if umap is None or toks is None or any(u >= len(umap) for u in p.get("t_idx") or ()):
                                stats["dropped"] += 1
                                continue
                            units = ([tp for u in p["t_idx"] for tp in unit_tokens(umap[u])] if joined
                                     else [tuple(umap[u]) for u in p["t_idx"]])
                            through_part = any(pt is not None for _t, pt in units)
                            p = dict(p, t_idx=sorted({t for t, _ in units}),
                                     **({} if joined and not pieces else {"t_parts": sorted([t, pt] for t, pt in units)}),
                                     # the units as the aligner saw them (the parts' letters): what `pairs` counts (part_alignments)
                                     **({"t_units": "".join(uncode.get(c, c) for c in p["target"])}
                                        if through_part and isinstance(p.get("target"), str) else {}),
                                     target=" ".join(toks[t] for t in sorted({t for t, _ in units})))
                            if isinstance(p.get("prior"), str) and p["prior"].startswith("spanext") and (mm := _PRIOR_POS.search(p["prior"])):
                                u = int(mm.group(1))
                                if u < len(umap):
                                    p["prior"] = p["prior"][:mm.start()] + f":{unit_tokens(umap[u])[0][0]}"   # a joined unit: its first token
                            dst.append(p)
                            stats[m if dst is pairs else m + "_held"] += 1
                    if r.get("llm_none") and umap is not None:      # an LLM cell's target units that render nothing (jev_check):
                        nones = {u for u in r["llm_none"] if u < len(umap)}  # a token only when every unit of it was said to
                        units_of_tok = collections.defaultdict(set)
                        for u, e in enumerate(umap):
                            for t, _pt in (unit_tokens(e) if joined else [tuple(e)]):
                                units_of_tok[t].add(u)
                        r = dict(r, llm_none=sorted(t for t, us in units_of_tok.items() if us <= nones))
                    w.write(json.dumps(dict(r, pairs=pairs, **({"held": held} if held else {})), ensure_ascii=False) + "\n")
    return stats


FUNCTION_CLASSES = frozenset({"cj", "prep", "art", "rel", "pron", "om", "verse-number", "ptcl", "ij", "x", "-", "affix"})


def content_priors(tag: str, publish_iso: str, view_out: Path, view_dir: Path, analysis: Path, lex_root: Path,
                   trefs: dict | None = None) -> collections.Counter:
    """Gloss priors for the parts view: a lexeme-alignments-shaped `<lex_root>/iso=<publish_iso>/data.parquet` built from the view's own
    eflomal links, keeping a link only when the Greek lexeme is a content word (prior-pack keyness not null) and every linked unit is a
    content part (analysis class not in FUNCTION_CLASSES). BootstrapPriors reads it when ALIGNER_LEX_ROOT points at `lex_root`.
    Measured on heb_scg (2026-10-23, pipeline/work/parts-ab arm CVQ): against the language's whole-word priors, gloss content coverage
    56% -> 75%, coverage, stability and class fit of the final links unchanged, hand check of changed links 8:6 (content) and ~9:3
    (function, mostly μή no longer forced onto the preposition אל); unfiltered part priors (every link) added coverage but lost the hand
    check badly (content 3:7, function 5:13)."""
    import gzip
    import pyarrow as pa
    import pyarrow.parquet as pq
    from lexeme_aligner.align_files import tag_files
    from lexeme_aligner.config import PRIOR_PACK
    maps = json.loads((Path(view_dir) / VIEW_MAP).read_text(encoding="utf-8"))
    if trefs is None:
        from lexeme_aligner.hebrew_source import HebrewSource
        from lexeme_aligner.run_pilot import build_corpus
        from lexeme_aligner.versification import remapper
        trefs = {(r.book, r.ch, r.v): r.tref for r in build_corpus(sorted(maps), Path(view_dir), HebrewSource(), remapper(tag, Path(view_dir)))}
    cls: dict[tuple, str] = {}
    word_cls: dict[tuple, set] = collections.defaultdict(set)
    for r in (_rows(analysis) if analysis is not None else ()):      # a joined view has no analysis: every unit is content
        cls[(r["book"], r["chapter"], r["verse"], r["i"], r["part"])] = r["class"]
        word_cls[(r["book"], r["chapter"], r["verse"], r["i"])].add(r["class"])
    content = {r["lexeme"] for r in pq.read_table(PRIOR_PACK, columns=["lexeme", "keyness"]).to_pylist() if r["keyness"] is not None}
    counts, stats = collections.Counter(), collections.Counter()
    for fp in tag_files(Path(view_out), "eflomal", tag):
        src = Path(str(fp))
        with (gzip.open if src.name.endswith(".gz") else open)(src, "rt", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                tref = trefs.get((r["book"], r["chapter"], r["verse"]))
                umap = maps.get(r["book"], {}).get(f"{tref[0]}:{tref[1]}") if tref else None
                for p in r["pairs"]:
                    if p.get("lexeme") not in content or umap is None or any(u >= len(umap) for u in p["t_idx"]):
                        stats["skipped"] += 1
                        continue
                    key = (r["book"],) + tuple(tref)
                    # per unit, the classes of its pieces; a unit is a function unit only when every piece of it is (a joined word
                    # of a stem and an ending counts as content; a single piece or token is judged as before)
                    fn = [all((k & FUNCTION_CLASSES) if isinstance(k, set) else (k in FUNCTION_CLASSES)
                              for k in (cls.get(key + (t, pt)) if pt is not None else (word_cls.get(key + (t,)) or {"noun"})
                                        for t, pt in unit_tokens(umap[u])))
                          for u in p["t_idx"]]
                    if any(fn):
                        stats["skipped"] += 1
                        continue
                    counts[(p["lexeme"], p["strong"], p["target"])] += 1
                    stats["kept"] += 1
    rows = [dict(surface=t, lexeme=lx, strong=s, method="eflomal", base_text=tag, count=n) for (lx, s, t), n in counts.items()]
    part = Path(lex_root) / f"iso={publish_iso}"
    part.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=pa.schema([("surface", pa.string()), ("lexeme", pa.string()), ("strong", pa.string()),
                                                              ("method", pa.string()), ("base_text", pa.string()), ("count", pa.int64())])),
                   part / "data.parquet")
    stats["rows"] = len(rows)
    return stats


def split_mismatch(split: Path, usj_dir: Path) -> dict[str, tuple[str | None, str]]:
    """{BOOK: (the split's text fingerprint, the text's)} for every book of `usj_dir` the split covers whose text is not the one the split
    was made from (`_split.json` beside it, `text_fp`). Books the split does not cover are not listed (they stay whole words). Empty when
    they agree, or when the split has no `_split.json` (then nothing can be checked)."""
    from lexeme_aligner.text_fingerprint import book_file_hash
    meta = Path(split).with_name("_split.json")
    if not meta.exists():
        return {}
    fps = json.loads(meta.read_text(encoding="utf-8")).get("text_fp") or {}
    out = {}
    for fp in sorted(Path(usj_dir).glob("*.json")):
        num, _, rest = fp.stem.partition("-")
        if num.isdigit() and rest[:3] in fps and (h := book_file_hash(fp)) != fps[rest[:3]]:
            out[rest[:3]] = (fps.get(rest[:3]), h)
    return out


def main(argv: list[str] | None = None) -> int:
    """The parts route's own steps, for align-text to run under the write guard:
        view   --usj REAL --split FILE --view DIR           write the parts view of the text
        view   --usj REAL --join TABLE --view DIR           write a JOINED view (joined-units table of tokens)
        view   --usj REAL --split FILE --join TABLE --view DIR   a PIECES view (joined-units table of token.part places)
        priors --tag T --iso ISO --view-out D --view DIR --split FILE --lex-root DIR    gloss priors from the view's eflomal links
        fold   --tag T --view-out D --out OUT --view DIR --usj REAL [--methods a,b]      map the view's links back to the real tokens"""
    import argparse
    ap = argparse.ArgumentParser(prog="python -m lexeme_aligner.target_parts")
    ap.add_argument("cmd", choices=["view", "priors", "fold"])
    for f in ("--usj", "--split", "--join", "--view", "--view-out", "--out", "--lex-root"):
        ap.add_argument(f, type=Path)
    ap.add_argument("--tag"); ap.add_argument("--iso"); ap.add_argument("--methods", default="eflomal,gloss,spanext,gapfill,residual,fnrule")
    ap.add_argument("--min-p-split", type=float, default=0.9)
    ap.add_argument("--link", choices=LINKS, default=None, help="view: every part (default) or the content parts only")
    a = ap.parse_args(argv)
    if a.cmd == "view" and a.join:
        joins = load_joins(a.join)
        pieces = any(isinstance(f, tuple) for us in joins.values() for f, _l in us)
        if pieces != bool(a.split):
            raise SystemExit("target_parts view: a table of token.part places needs --split, a table of tokens takes none")
        maps = write_view(a.usj, a.view, load_parts(a.split, a.min_p_split, a.link) if pieces else {}, joins)
        print(f"[target_parts] joined view: {sum(len(v) for v in maps.values())} verses -> {a.view}", file=sys.stderr)
    elif a.cmd == "view":
        maps = write_view(a.usj, a.view, load_parts(a.split, a.min_p_split, a.link))
        print(f"[target_parts] view: {sum(len(v) for v in maps.values())} verses -> {a.view}", file=sys.stderr)
    elif a.cmd == "priors":
        print(f"[target_parts] priors: {dict(content_priors(a.tag, a.iso, a.view_out, a.view, a.split, a.lex_root))}", file=sys.stderr)
    else:
        print(f"[target_parts] fold: {dict(fold(a.tag, a.view_out, a.out, a.view, a.usj, tuple(a.methods.split(','))))}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
