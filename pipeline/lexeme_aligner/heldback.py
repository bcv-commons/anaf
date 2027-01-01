"""Held-back rule v1: the tenth of the verses that no kit learns from and no feedback names (agreed with lashon 2026-12-31).

The owner chose a TWIN kit for measuring: the product kit learns from every verse, the twin kit from the other nine tenths, and the
twin is measured on the held-back tenth. Both sides compute the tenth with the same rule; lashon has its own program
(lashon/kitengine/heldback.py) and this one is written apart from it, so that the two check each other.

THE RULE (fixed for good; a change is a new named rule, for both sides at once):
1. Key = the SOURCE verse as the part-alignments index names it ("GEN 1:1", "MRK 1:1": MACULA's Hebrew numbering in the Tanakh, its
   Greek numbering in the NT; the Hebrew-NT-sourced editions use their own index's keys).
2. Held back when int(sha256(key as UTF-8).hexdigest()[:16], 16) % 10 == 0.
3. An EDITION verse is held back when any source verse aligned against it is (through the edition's verse map: spine verse ->
   edition verse where they differ, identity elsewhere); an edition verse no source verse maps to is keyed by its own "BOOK C:V".
Test values: GEN 1:1, GEN 1:2, RUT 1:16 held; JON 2:1, MRK 1:1, JHN 3:16, REV 22:21 not.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

RULE = "held-back rule v1"


def held(key: str) -> bool:
    """Is this source verse ("BOOK C:V") in the held-back tenth?"""
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:16], 16) % 10 == 0


def load_verse_map(path: Path | str | None) -> dict[str, str]:
    """A part-alignments verse map (`_index/_versification_<scheme>.json`) -> {spine verse: edition verse}; {} for none (identity)."""
    if path is None:
        return {}
    return dict(json.loads(Path(path).read_text(encoding="utf-8"))["map"])


class EditionHeld:
    """Held-back rule v1 for the verses of one edition: built once from the source verse keys and the edition's verse map."""

    def __init__(self, source_keys: Iterable[str], verse_map: dict[str, str], map_name: str | None = None):
        self.map_name = map_name                       # the verse map file this was built from (feedback headers name it)
        self._held_edition: set[str] = set()
        self._mapped: set[str] = set()
        for s in source_keys:
            e: str = verse_map.get(s) or s
            self._mapped.add(e)
            if held(s):
                self._held_edition.add(e)

    def verse(self, edition_key: str) -> bool:
        """Is this EDITION verse ("BOOK C:V", the edition's own numbering) held back?"""
        return edition_key in self._held_edition or (edition_key not in self._mapped and held(edition_key))


def source_keys(index_dir: Path | str) -> list[str]:
    """Every source verse key of a part-alignments index folder (`_index`: one <BOOK>.json, or a build's <BOOK>_parts.json, per book)."""
    keys: list[str] = []
    d = Path(index_dir)
    for f in sorted(d.glob("*.json")):
        stem = f.stem
        # published form: <BOOK>.json; a build's own (before the index split): <BOOK>_parts.json, keyed the same
        if stem.endswith("_parts") and not (d / f"{stem[:-6]}.json").exists():
            stem = stem[:-6]
        elif "_" in stem or stem.startswith("_"):
            continue
        keys += list(json.loads(f.read_text(encoding="utf-8")))
    return keys


def for_edition(root: Path | str, edition: str, index: str = "_index") -> EditionHeld:
    """Rule v1 for one edition of a part-alignments folder (published or a build's own), through THE EDITION'S OWN verse map as its
    manifest names it (never a default: two editions of one language can differ, e.g. 2CO 13:13 or Job's chapters 39-41)."""
    root = Path(root)
    m = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    entry = next((v["editions"][edition] for v in m["languages"].values() if edition in v["editions"]), None)
    if entry is None:
        raise SystemExit(f"heldback: {edition} is not in {root}/manifest.json")
    name = entry.get("verse_map")
    if not name:
        raise SystemExit(f"heldback: {edition} names no verse_map in {root}/manifest.json")
    return EditionHeld(source_keys(root / index), load_verse_map(root / index / name), name)
