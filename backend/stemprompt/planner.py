"""Turn a free-text prompt into a separation plan.

The plan is deliberately small: a set of fixed Demucs stems to keep, plus
optional free-text queries to add or remove, each scoped to the Demucs stem it
most likely lives in. The engine (engine.py) executes the plan.

Grammar (case-insensitive, deliberately forgiving):

    prompt   := clause { MARKER clause }
    MARKER   := include markers ("and", ",", "+", "plus", "with", "keep", ...)
              | exclude markers ("except", "without", "minus", "no", ...)

Items after an exclude marker stay excluded until an explicit include-switch
("plus", "with", "but keep", ...) appears, so "no vocals and bass" excludes
both. A bare "and"/"," keeps the current mode.

This is intentionally rule-based so it is fast, offline and predictable. An
LLM-backed planner can implement the same `parse_prompt` signature later.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Literal

DEMUCS_4 = ("drums", "bass", "other", "vocals")
DEMUCS_6 = ("drums", "bass", "other", "vocals", "guitar", "piano")

# Phrases that name a whole Demucs stem.
STEM_SYNONYMS: dict[str, tuple[str, ...]] = {
    "vocals": ("vocal", "vocals", "vox", "voice", "voices", "singing", "singer",
               "lead vocal", "lead vocals", "acapella", "a cappella", "acappella"),
    "drums": ("drum", "drums", "percussion", "drum kit", "kit", "drum track"),
    "bass": ("bass", "bassline", "bass line", "basses"),
    "other": ("other", "other stem", "rest"),
    "guitar": ("guitar", "guitars"),
    "piano": ("piano", "pianos"),
}

# Phrases that name a group of stems: (include, exclude).
GROUP_ALIASES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "everything": (("*",), ()),
    "all": (("*",), ()),
    "full mix": (("*",), ()),
    "mix": (("*",), ()),
    "instrumental": (("*",), ("vocals",)),
    "karaoke": (("*",), ("vocals",)),
    "backing track": (("*",), ("vocals",)),
    "beat": (("drums", "bass"), ()),  # producer slang; overrides the drums synonym
    "rhythm section": (("drums", "bass"), ()),
    "low end": (("bass",), ()),
}

# Keywords that route a free-text query to the stem it probably lives in.
# Searching inside one stem instead of the full mix reduces bleed a lot.
HOST_KEYWORDS: dict[str, tuple[str, ...]] = {
    "drums": ("kick", "snare", "hat", "hats", "hihat", "hi-hat", "hi hat", "cymbal",
              "crash", "ride", "clap", "tom", "toms", "rim", "shaker", "tambourine",
              "conga", "bongo", "808 kick", "perc", "break", "fill"),
    "bass": ("sub", "808", "reese", "bass guitar", "synth bass", "upright bass"),
    "vocals": ("backing vocal", "harmony", "harmonies", "adlib", "ad-lib", "ad lib",
               "choir", "chant", "rap", "verse vocal", "hook vocal", "spoken", "breath"),
    "guitar": ("guitar", "strum", "riff", "lead guitar", "rhythm guitar"),
    "piano": ("piano", "keys", "rhodes", "wurli", "electric piano"),
    "other": ("synth", "pad", "pads", "lead", "pluck", "arp", "arpeggio", "string",
              "strings", "violin", "cello", "horn", "horns", "brass", "sax", "trumpet",
              "flute", "organ", "bell", "bells", "chord", "chords", "fx", "riser",
              "sweep", "vocal chop", "sample"),
}

_FILLER = re.compile(
    r"^(?:(?:please|just|only|isolate|extract|keep|give me|get|get me|i want|"
    r"separate|split out|pull out|the|a|an|some|all of the|all the)\s+)+"
)

# Longest alternatives first so "but not" wins over "not".
_EXCLUDE = ("except for", "except", "without", "but not", "but no", "excluding",
            "exclude", "minus", "remove", "mute", "drop", "no", "not", " - ")
_INCLUDE_SWITCH = ("but keep", "and also", "plus", "with", "keep", "also", "+")
_SEPARATOR = (",", "&", "/", "and", ";")


def _alt(words: tuple[str, ...]) -> str:
    parts = []
    for w in sorted(words, key=len, reverse=True):
        esc = re.escape(w)
        parts.append(rf"\b{esc}\b" if w[0].isalnum() and w[-1].isalnum() else esc)
    return "|".join(parts)


_MARKERS = re.compile(
    rf"(?P<exc>{_alt(_EXCLUDE)})|(?P<inc>{_alt(_INCLUDE_SWITCH)})|(?P<sep>{_alt(_SEPARATOR)})"
)


@dataclass(frozen=True)
class Term:
    kind: Literal["stem", "query"]
    value: str
    # For queries: the Demucs stem to search inside (None = whole mix).
    host: str | None = None


@dataclass
class Plan:
    prompt: str
    keep_stems: list[str] = field(default_factory=list)
    add_queries: list[Term] = field(default_factory=list)
    remove_queries: list[Term] = field(default_factory=list)
    available_stems: tuple[str, ...] = DEMUCS_4

    @property
    def needs_text_model(self) -> bool:
        return bool(self.add_queries or self.remove_queries)

    @property
    def is_passthrough(self) -> bool:
        return (set(self.keep_stems) == set(self.available_stems)
                and not self.needs_text_model)

    def summary(self) -> str:
        """Short human-readable interpretation, shown in the plugin."""
        bits = []
        if set(self.keep_stems) == set(self.available_stems):
            bits.append("keep: full mix")
        elif self.keep_stems:
            bits.append("keep: " + ", ".join(self.keep_stems))
        for t in self.add_queries:
            bits.append(f"add: '{t.value}'" + (f" (from {t.host})" if t.host else ""))
        for t in self.remove_queries:
            bits.append(f"remove: '{t.value}'" + (f" (from {t.host})" if t.host else ""))
        return "; ".join(bits) if bits else "nothing selected"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["summary"] = self.summary()
        d["needs_text_model"] = self.needs_text_model
        return d


class PlanError(ValueError):
    pass


def _clean(term: str) -> str:
    term = term.strip().lower().strip(".!?\"'")
    term = re.sub(r"\s+", " ", term)
    prev = None
    while prev != term:
        prev = term
        term = _FILLER.sub("", term).strip()
    return term


def _match_stem(term: str, available: tuple[str, ...]) -> str | None:
    for stem, names in STEM_SYNONYMS.items():
        if stem in available and term in names:
            return stem
    return None


def _route_query(term: str, available: tuple[str, ...]) -> str | None:
    best, best_len = None, 0
    for stem, keys in HOST_KEYWORDS.items():
        if stem not in available:
            continue
        for k in keys:
            if re.search(rf"\b{re.escape(k)}\b", term) and len(k) > best_len:
                best, best_len = stem, len(k)
    if best is None:
        return None
    # guitar/piano fall back to "other" for the 4-stem model
    return best


def tokenize(prompt: str) -> list[tuple[str, str]]:
    """Return [(mode, raw_term)] where mode is 'include' or 'exclude'."""
    text = " " + prompt.lower() + " "
    out: list[tuple[str, str]] = []
    mode = "include"
    pos = 0
    for m in _MARKERS.finditer(text):
        chunk = text[pos:m.start()]
        if chunk.strip():
            out.append((mode, chunk))
        if m.group("exc"):
            mode = "exclude"
        elif m.group("inc"):
            mode = "include"
        pos = m.end()
    tail = text[pos:]
    if tail.strip():
        out.append((mode, tail))
    return out


def parse_prompt(prompt: str, available: tuple[str, ...] = DEMUCS_4) -> Plan:
    if not prompt or not prompt.strip():
        raise PlanError("Prompt is empty.")

    inc_stems: list[str] = []
    exc_stems: list[str] = []
    inc_q: list[Term] = []
    exc_q: list[Term] = []

    def add(lst, item):
        if item not in lst:
            lst.append(item)

    for mode, raw in tokenize(prompt):
        term = _clean(raw)
        if not term:
            continue
        stems_in: tuple[str, ...] = ()
        stems_out: tuple[str, ...] = ()
        if term in GROUP_ALIASES:
            stems_in, stems_out = GROUP_ALIASES[term]
            stems_in = available if stems_in == ("*",) else stems_in
        elif (s := _match_stem(term, available)) is not None:
            stems_in = (s,)
        else:
            host = _route_query(term, available)
            # Words for a 6-stem-only instrument on a 4-stem model live in "other".
            if host is None and any(w in term for w in ("guitar", "piano", "keys")):
                host = "other"
            q = Term("query", term, host)
            add(inc_q if mode == "include" else exc_q, q)
            continue

        stems_in = tuple(s for s in stems_in if s in available)
        if mode == "include":
            for s in stems_in:
                add(inc_stems, s)
            for s in stems_out:
                add(exc_stems, s)
        else:  # "no instrumental" == keep vocals only is too clever; treat as exclude
            for s in stems_in:
                add(exc_stems, s)

    # Only exclusions ("no vocals", "drop the kick") -> start from the full mix.
    if not inc_stems and not inc_q:
        inc_stems = list(available)

    keep = [s for s in available if s in inc_stems and s not in exc_stems]

    # Adding a query whose host is already kept is a no-op.
    add_q = [q for q in inc_q if q.host is None or q.host not in keep]
    # Removing a query only matters if its host (or the whole mix) is audible.
    rem_q = [q for q in exc_q if (q.host is None and (keep or add_q)) or q.host in keep]

    plan = Plan(prompt=prompt.strip(), keep_stems=keep, add_queries=add_q,
                remove_queries=rem_q, available_stems=tuple(available))
    if not plan.keep_stems and not plan.add_queries:
        raise PlanError(f"Prompt '{prompt}' selects nothing.")
    return plan
