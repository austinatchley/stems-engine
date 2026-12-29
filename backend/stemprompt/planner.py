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

Effects: effect words inside a term ("chipmunk vocals", "drums with reverb",
"vocals up 3 semitones", see fx.py) are taken out before the term is
matched, and attach to what the term names. A term that is only an effect
attaches to the item before it ("drums and bass, lo-fi" -> bass only), or
to the next item if it comes first; with nothing named at all it applies to the
full mix ("chipmunk"). Effects on excluded items are ignored. A key change
("up 2 semitones") that reaches the drums through a group ("instrumental",
"beat", or nothing named) skips them: pitched drums sound wrong. Naming the
drums ("drums up 2 semitones") pitches them.

This is intentionally rule-based so it is fast, offline and predictable. An
LLM-backed planner can implement the same `parse_prompt` signature later.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Literal

from . import fx as FX

DEMUCS_4 = ("drums", "bass", "other", "vocals")
DEMUCS_6 = ("drums", "bass", "other", "vocals", "guitar", "piano")
# DeFormer's order. There is no "other": every sound belongs to a named stem.
DEFORMER_12 = ("drums", "bass", "vocals", "piano", "ac_guitar", "e_guitar",
               "wind", "pitched_perc", "keys", "sitar", "sfx", "strings")

# How stems are shown, where the name isn't readable. Each label also works as
# a prompt (it is one of the stem's synonyms).
STEM_LABELS = {"ac_guitar": "acoustic guitar", "e_guitar": "electric guitar",
               "pitched_perc": "pitched percussion", "sfx": "sound effects"}


def label(stem: str) -> str:
    return STEM_LABELS.get(stem, stem)


# Phrases that name a whole Demucs stem.
STEM_SYNONYMS: dict[str, tuple[str, ...]] = {
    "vocals": ("vocal", "vocals", "vox", "voice", "voices", "singing", "singer",
               "lead vocal", "lead vocals", "acapella", "a cappella", "acappella"),
    "drums": ("drum", "drums", "percussion", "drum kit", "kit", "drum track"),
    "bass": ("bass", "bassline", "bass line", "basses"),
    "other": ("other", "other stem", "rest"),
    "guitar": ("guitar", "guitars"),
    "piano": ("piano", "pianos"),
    # DeFormer only (a name counts only if the model has that stem).
    "ac_guitar": ("ac_guitar", "acoustic guitar", "acoustic guitars", "acoustic"),
    "e_guitar": ("e_guitar", "electric guitar", "electric guitars"),
    "wind": ("wind", "winds", "wind instruments", "horns", "horn section", "brass",
             "woodwind", "woodwinds"),
    "pitched_perc": ("pitched_perc", "pitched percussion", "mallets", "bells"),
    "keys": ("keys", "keyboard", "keyboards", "synth", "synths", "synthesizer",
             "synthesizers"),
    "sitar": ("sitar", "sitars"),
    "sfx": ("sfx", "sound effects", "sound fx"),
    "strings": ("strings", "string section", "orchestral strings"),
}

# Names that mean several stems on models that split them up. Used only when
# the model has no stem of that name but has all of these.
STEM_GROUPS: dict[str, tuple[str, ...]] = {
    "guitar": ("ac_guitar", "e_guitar"),
    # The same fold DeFormer's authors use to compare with 4-stem models.
    "other": tuple(s for s in DEFORMER_12 if s not in ("drums", "bass", "vocals")),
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

# The same for DeFormer, following its training labels (e.g. harp counts as
# acoustic guitar, sax as wind). Its weak spots: bells often land in keys and
# risers in drums, so "riser" is left to search the whole mix.
DEFORMER_HOST_KEYWORDS: dict[str, tuple[str, ...]] = {
    "drums": HOST_KEYWORDS["drums"],
    "bass": HOST_KEYWORDS["bass"],
    "vocals": HOST_KEYWORDS["vocals"] + ("vocal chop",),
    "piano": ("piano",),
    "ac_guitar": ("acoustic guitar", "strum", "nylon", "ukulele", "mandolin", "banjo",
                  "harp", "harpsichord"),
    "e_guitar": ("electric guitar", "lead guitar", "rhythm guitar", "guitar solo", "riff",
                 "slide guitar", "pedal steel"),
    "wind": ("horn", "horns", "brass", "sax", "saxophone", "trumpet", "trombone", "tuba",
             "flute", "clarinet", "oboe", "bassoon", "accordion", "harmonica"),
    "pitched_perc": ("bell", "bells", "marimba", "xylophone", "vibraphone", "glockenspiel",
                     "celesta", "kalimba", "music box", "steel drum"),
    "keys": ("synth", "pad", "pads", "lead", "pluck", "arp", "arpeggio", "organ", "keys",
             "rhodes", "wurli", "electric piano", "clavinet"),
    "sitar": ("sitar",),
    "sfx": ("scratch", "scratches"),
    "strings": ("string", "strings", "violin", "viola", "cello", "pizzicato"),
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
    # Effect chain applied to this sound (added queries only), see fx.py.
    fx: tuple[str, ...] = ()


@dataclass
class Plan:
    prompt: str
    keep_stems: list[str] = field(default_factory=list)
    add_queries: list[Term] = field(default_factory=list)
    remove_queries: list[Term] = field(default_factory=list)
    available_stems: tuple[str, ...] = DEMUCS_4
    # Kept stem -> effect chain (fx.py names, in processing order). Stems
    # without effects are absent.
    stem_fx: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def needs_text_model(self) -> bool:
        return bool(self.add_queries or self.remove_queries)

    @property
    def effects(self) -> tuple[str, ...]:
        """Every effect the plan uses."""
        chains = list(self.stem_fx.values()) + [q.fx for q in self.add_queries]
        return FX.normalize(n for c in chains for n in c)

    def fx_groups(self) -> list[tuple[tuple[str, ...], list[str]]]:
        """Kept stems grouped by effect chain, in stem order: [(chain, stems)]."""
        groups: dict[tuple[str, ...], list[str]] = {}
        for s in self.keep_stems:
            groups.setdefault(self.stem_fx.get(s, ()), []).append(s)
        return list(groups.items())

    @property
    def length_factor(self) -> float:
        """Result length / clip length (tempo effects change it)."""
        chains = [c for c, _ in self.fx_groups()] + [q.fx for q in self.add_queries]
        return max((FX.length_factor(c) for c in chains), default=1.0)

    @property
    def keeps_all(self) -> bool:
        return set(self.keep_stems) == set(self.available_stems)

    @property
    def needs_stems(self) -> bool:
        """Does running this plan need the stem separator? Not when every stem
        is kept with one chain (the mix itself is used) and no query is
        searched inside a stem."""
        return (not self.keeps_all or len(self.fx_groups()) > 1
                or any(q.host for q in self.add_queries + self.remove_queries))

    @property
    def is_passthrough(self) -> bool:
        return self.keeps_all and not self.needs_text_model and not self.stem_fx

    def summary(self) -> str:
        """Short human-readable interpretation, shown in the plugin."""
        def fx(chain):
            return f" ({', '.join(FX.describe(n) for n in chain)})" if chain else ""

        bits = []
        # Stems sharing a chain are joined with "+", so "drums, bass + other
        # (lo-fi)" can't be read as lo-fi drums.
        groups = self.fx_groups()
        if self.keeps_all and len(groups) == 1:
            bits.append("keep: full mix" + fx(groups[0][0]))
        elif self.keep_stems:
            bits.append("keep: " + ", ".join(
                (" + " if chain else ", ").join(map(label, stems)) + fx(chain) for chain, stems in groups))
        for t in self.add_queries:
            bits.append(f"add: '{t.value}'" + (f" (from {label(t.host)})" if t.host else "") + fx(t.fx))
        for t in self.remove_queries:
            bits.append(f"remove: '{t.value}'" + (f" (from {label(t.host)})" if t.host else ""))
        return "; ".join(bits) if bits else "nothing selected"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["summary"] = self.summary()
        d["needs_text_model"] = self.needs_text_model
        d["length_factor"] = self.length_factor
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


def _match_group(term: str, available: tuple[str, ...]) -> tuple[str, ...]:
    """Stems for a name this model splits up: "guitar" on a model with
    acoustic and electric guitar stems. Empty if it isn't one."""
    for name, members in STEM_GROUPS.items():
        if (term in STEM_SYNONYMS[name] and name not in available
                and set(members) <= set(available)):
            return members
    return ()


def _route_query(term: str, available: tuple[str, ...]) -> str | None:
    best, best_len = None, 0
    table = DEFORMER_HOST_KEYWORDS if "keys" in available else HOST_KEYWORDS
    for stem, keys in table.items():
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


def parse_prompt(prompt: str, available: tuple[str, ...] = DEMUCS_4,
                 bpm: float | None = None) -> Plan:
    """`bpm` is the clip's tempo if known (the DAW's), for "at 150 bpm"."""
    if not prompt or not prompt.strip():
        raise PlanError("Prompt is empty.")

    inc_stems: list[str] = []
    exc_stems: list[str] = []
    inc_q: list[Term] = []
    exc_q: list[Term] = []
    stem_fx: dict[str, list[str]] = {}
    last: list = []          # what the previous included term named: stems / query indices
    last_direct = True       # ...and whether it named them directly (not via a group)
    pending: list[str] = []  # effects seen before anything was named

    def add(lst, item):
        if item not in lst:
            lst.append(item)

    def attach(names, targets, direct=True):
        for t in targets:
            if t == "drums" and not direct:
                names_t = [n for n in names if not FX.is_transpose(n)]
                stem_fx.setdefault(t, []).extend(names_t)
                continue
            if isinstance(t, int):
                q = inc_q[t]
                inc_q[t] = Term(q.kind, q.value, q.host, FX.normalize(q.fx + tuple(names)))
            else:
                stem_fx.setdefault(t, []).extend(names)

    for mode, raw in tokenize(prompt):
        term = _clean(raw)
        if not term:
            continue
        try:
            names, term = FX.extract(term, bpm)
        except ValueError as e:
            raise PlanError(str(e)) from None
        term = _clean(term)
        if not term:  # only effect words: they belong to a neighbour
            if mode == "include":
                if last:
                    attach(names, last, last_direct)
                else:
                    pending.extend(names)
            continue
        if mode == "include":
            names = pending + list(names)
            pending = []
        stems_in: tuple[str, ...] = ()
        stems_out: tuple[str, ...] = ()
        if term in GROUP_ALIASES:
            stems_in, stems_out = GROUP_ALIASES[term]
            stems_in = available if stems_in == ("*",) else stems_in
        elif (s := _match_stem(term, available)) is not None:
            stems_in = (s,)
        elif group := _match_group(term, available):
            stems_in = group
        else:
            host = _route_query(term, available)
            # Words for a 6-stem-only instrument on a 4-stem model live in "other".
            if (host is None and "other" in available
                    and any(w in term for w in ("guitar", "piano", "keys"))):
                host = "other"
            q = Term("query", term, host)
            if mode == "include":
                if q.value not in [x.value for x in inc_q]:
                    inc_q.append(q)
                last = [next(i for i, x in enumerate(inc_q) if x.value == q.value)]
                last_direct = True
                attach(names, last)
            else:
                add(exc_q, q)
            continue

        stems_in = tuple(s for s in stems_in if s in available)
        if mode == "include":
            for s in stems_in:
                add(inc_stems, s)
            for s in stems_out:
                add(exc_stems, s)
            last = list(stems_in)
            last_direct = term not in GROUP_ALIASES
            attach(names, last, last_direct)
        else:  # "no instrumental" == keep vocals only is too clever; treat as exclude
            for s in stems_in:
                add(exc_stems, s)

    # Only exclusions ("no vocals", "drop the kick") -> start from the full mix.
    if not inc_stems and not inc_q:
        inc_stems = list(available)
    # Effects with nothing named after them ("chipmunk", "no vocals, reverb")
    # go on everything that is kept.
    if pending:
        attach(pending, [s for s in available if s in inc_stems], direct=False)

    keep = [s for s in available if s in inc_stems and s not in exc_stems]
    fx_of = {s: FX.normalize(stem_fx[s]) for s in keep if stem_fx.get(s)}

    # Adding a query whose host is already kept is a no-op.
    add_q = [q for q in inc_q if q.host is None or q.host not in keep]
    # Removing a query only matters if its host (or the whole mix) is audible.
    rem_q = [q for q in exc_q if (q.host is None and (keep or add_q)) or q.host in keep]

    plan = Plan(prompt=prompt.strip(), keep_stems=keep, add_queries=add_q,
                remove_queries=rem_q, available_stems=tuple(available), stem_fx=fx_of)
    if not plan.keep_stems and not plan.add_queries:
        raise PlanError(f"Prompt '{prompt}' selects nothing.")
    return plan
