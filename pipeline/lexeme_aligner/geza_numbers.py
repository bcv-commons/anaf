"""Our lexeme ids <-> geza's dictionary numbers, at the border (kits and feedback files; owner 2026-12-31, level a).

geza names a dictionary word by three numbers, as its numbered trees do (fields 5-7): the language, the Strong's number as MACULA
gives it (a plain integer), and the letter after it (0 none, 1 a, 2 b ...). Our lexeme ids are the same Strong's number written with
the language in front: `hbo:0430` = (hbo, 430, 0), `hbo:0871a` = (hbo, 871, 1), `grc:26` = (grc, 26, 0). Two kinds need geza's
pinned tables (config/geza_numbers.json, shared-ids v0.5):
- Hebrew-NT words outside the lexicon: ours are written forms, `hbo:new-<n>` (= form number 900000 + n); geza joins the 3,771 forms
  into 3,444 dictionary words, 920001 on (`written_forms.tsv`). Many to one: going back gives every form of the word.
- 13 MACULA words with 0 or a compound number (`grc:1501+5140`, `hbo:1886a|0725`): geza gives the number per WORD id
  (`macula_number_fixes.tsv`; geza's id = text digit, 1 Tanakh, 2 Greek NT, then MACULA's id = our index's word id). A compound
  lexeme without its word id has no number (None).
Our ids stay as they are inside the builds and in published files; only the border speaks geza's numbers.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "config/geza_numbers.json"

Number = tuple[str, int, int]          # (language, number, letter: 0 none, 1 a, 2 b ...)

_PLAIN = re.compile(r"^(hbo|grc|arc):(\d+)([a-z]?)$")
_NEW = re.compile(r"^hbo:new-(\d+)$")


def _letter(s: str) -> int:
    return ord(s) - ord("a") + 1 if s else 0


@lru_cache(maxsize=None)
def tables(config: Path = CONFIG) -> dict[str, Any]:
    """The pinned tables, each file checked against its sha256: {"forms": {form number: dictionary number},
    "words": {dictionary number: row}, "fixes": {geza id: (macula value, number)}, "pin": the config}."""
    pin = json.loads(Path(config).read_text(encoding="utf-8"))
    root = REPO / pin["local"]
    rows = {}
    for f, sha in pin["files"].items():
        p = root / f
        if not p.is_file():
            raise SystemExit(f"geza_numbers: {p} is missing (fetch {pin['dataset']} {pin['tag']}, see config/PROVENANCE.txt)")
        if (got := hashlib.sha256(p.read_bytes()).hexdigest()) != sha:
            raise SystemExit(f"geza_numbers: {p} is not the pinned file (sha256 {got[:12]}…, pinned {sha[:12]}…)")
        rows[f.split("/")[-1].split(".")[0]] = list(csv.DictReader(p.read_text(encoding="utf-8").splitlines(), delimiter="\t"))
    return {"forms": {int(r["form_number"]): int(r["number"]) for r in rows["written_forms"]},
            "words": {int(r["number"]): r for r in rows["dictionary_words"]},
            "fixes": {r["id"]: (r["macula_strong"], r["number"]) for r in rows["macula_number_fixes"]},
            "pin": pin}


def to_geza(lexeme: str, word_id: str | None = None, text: int | None = None) -> Number | None:
    """Our lexeme id -> geza's (language, number, letter). `word_id` (our index's word id) + `text` (1 Tanakh, 2 Greek NT) are
    needed only for the 13 MACULA words with 0 or a compound number. None where geza has no number for it."""
    if m := _PLAIN.match(lexeme):
        return (m.group(1), int(m.group(2)), _letter(m.group(3)))
    if m := _NEW.match(lexeme):
        n = tables()["forms"].get(900000 + int(m.group(1)))
        return ("hbo", n, 0) if n else None
    if word_id is not None and text is not None and (fix := tables()["fixes"].get(f"{text}{word_id}")):
        num = fix[1]
        mm = re.match(r"^(\d+)([a-z]?)$", num)
        return (lexeme.split(":")[0], int(mm.group(1)), _letter(mm.group(2))) if mm else None
    return None


def from_geza(n: Number) -> list[str]:
    """geza's (language, number, letter) -> our lexeme ids: one for a word with a Strong's number (Hebrew zero-padded to four
    digits as MACULA writes it, Greek not), every written form for a Hebrew-NT dictionary word (920001 on)."""
    lang, num, letter = n
    if lang == "hbo" and num >= 920001:
        return sorted(f"hbo:new-{f - 900000}" for f, d in tables()["forms"].items() if d == num)
    suffix = chr(ord("a") + letter - 1) if letter else ""
    return [f"{lang}:{num:04d}{suffix}" if lang in ("hbo", "arc") else f"{lang}:{num}{suffix}"]
