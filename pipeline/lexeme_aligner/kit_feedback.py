"""Kit feedback: what an edition's build says about a language kit, written for lashon (agreed 2026-12-31; format kit-feedback/0.1).

The owner decided the split of roles: lashon makes the language kit, anaf applies it to editions and tells lashon, per edition and kit
version, where the kit was wrong or lacking. One feedback = two files: `<edition>.kit-feedback.json` (header) and
`<edition>.kit-feedback.tsv` (rows), aggregated per form, never per verse text, no text of the edition. The agreed sample:
pipeline/work/kit-feedback/sample/.

This module WRITES a feedback and refuses what lashon's reader refuses, so a refused file never leaves here:
- a place or a count from the held-back tenth (lexeme_aligner.heldback, rule v1, through the edition's OWN verse map, which the
  header must name: heldback.for_edition reads it from the manifest);
- a closed language (CLOSED: the exam languages and the two languages lashon keeps closed);
- a judge that is not described in the header, a kind it does not know, a `wrong` / `unused` row without a kit row, a `missing` /
  `open` row with one, counts that are not whole numbers, more than five places.
Feedback is a witness for lashon, never a command; lashon answers each file with the next kit version.
"""
from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path
from typing import Any, NoReturn

from lexeme_aligner import heldback

FORMAT = "kit-feedback/0.1"
COLUMNS = ("kind", "kit_row", "form", "source_lang", "source_number", "source_sub", "judge", "for", "against", "places", "other")
KINDS = ("wrong", "missing", "open", "cut", "clash", "unused")
NEED_ROW, NO_ROW = ("wrong", "unused"), ("missing", "open")
# Closed for lashon's joint work (owner 2026-12-29): the exam languages, and Ndebele / Shona, which lashon keeps closed on its side.
CLOSED = frozenset({"tgk", "mhr", "mhl", "gaw", "nde", "sna"})
CLOSED_EDITIONS = frozenset({"nya_bib", "nynbsu", "TGKIBT", "TGKWBT", "MHRIBT"})
_PLACE = re.compile(r"^([1-4A-Z][A-Z0-9]{2} \d+:\d+)\.(\d+)(?:\.(\d+))?$")


def check(header: dict[str, Any], rows: list[dict[str, Any]], held: heldback.EditionHeld) -> None:
    """Raise SystemExit on anything lashon's reader would refuse (see the module's docstring)."""
    def no(why: str) -> NoReturn:
        raise SystemExit(f"kit_feedback: {why}")
    if not str(header.get("format", "")).startswith(FORMAT):
        no(f"format must start with {FORMAT}")
    for k in ("edition", "iso", "kit", "judges", "verse_map", "held_back", "source_ids"):
        if k not in header:
            no(f"header lacks {k!r}")
    if header["iso"] in CLOSED or header["edition"] in CLOSED_EDITIONS:
        no(f"{header['edition']} ({header['iso']}) is closed for the joint work: no feedback")
    if not header["kit"].get("id") or not header["kit"].get("sha256"):
        no("header kit needs id and sha256")
    if header["verse_map"] != held.map_name or not held.map_name:
        no(f"verse_map {header['verse_map']!r} is not the map the held-back verses were taken through ({held.map_name!r})")
    hb = header["held_back"]
    if hb.get("rule") != heldback.RULE or hb.get("places_from_held_back") is not False or hb.get("counts_from_held_back") is not False:
        no(f"held_back must name {heldback.RULE!r} with places_from_held_back and counts_from_held_back false")
    for n, r in enumerate(rows, 1):
        if set(r) - set(COLUMNS):
            no(f"row {n}: unknown columns {sorted(set(r) - set(COLUMNS))}")
        if r.get("kind") not in KINDS:
            no(f"row {n}: kind {r.get('kind')!r} not one of {KINDS}")
        if r["kind"] in NEED_ROW and not r.get("kit_row"):
            no(f"row {n}: a {r['kind']} row needs a kit_row")
        if r["kind"] in NO_ROW and r.get("kit_row"):
            no(f"row {n}: a {r['kind']} row has no kit_row")
        if r.get("judge") and r["judge"] not in header["judges"]:
            no(f"row {n}: judge {r['judge']!r} is not described in the header")
        for c in ("for", "against"):
            if not isinstance(r.get(c, 0), int) or r.get(c, 0) < 0:
                no(f"row {n}: {c} must be a whole number")
        if r.get("source_number") not in (None, "") and not isinstance(r["source_number"], int):
            no(f"row {n}: source_number is geza's plain integer")
        places = [p for p in str(r.get("places") or "").split(";") if p]
        if len(places) > 5:
            no(f"row {n}: at most 5 places")
        for p in places:
            m = _PLACE.match(p)
            if not m:
                no(f"row {n}: place {p!r} is not BOOK C:V.t or BOOK C:V.t.p")
            if held.verse(m.group(1)):
                no(f"row {n}: place {p} is in the held-back tenth ({heldback.RULE})")


def write(stem: Path | str, header: dict[str, Any], rows: list[dict[str, Any]], held: heldback.EditionHeld) -> tuple[Path, Path]:
    """Check, then write `<stem>.kit-feedback.json` + `<stem>.kit-feedback.tsv`. Refuses to overwrite either file. The counts must
    already leave out the held-back tenth (the caller counts; only places can be checked here)."""
    check(header, rows, held)
    js, ts = Path(f"{stem}.kit-feedback.json"), Path(f"{stem}.kit-feedback.tsv")
    if js.exists() or ts.exists():
        raise SystemExit(f"kit_feedback: {js} or {ts} exists; write a new one beside it")
    buf = io.StringIO()
    w = csv.writer(buf, delimiter="\t", lineterminator="\n")
    w.writerow(COLUMNS)
    for r in rows:
        w.writerow(["" if r.get(c) is None else r.get(c) for c in COLUMNS])
    js.parent.mkdir(parents=True, exist_ok=True)
    ts.write_text(buf.getvalue(), encoding="utf-8")
    js.write_text(json.dumps(header, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return js, ts
