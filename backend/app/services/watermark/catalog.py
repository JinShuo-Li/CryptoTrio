"""Instance-local experimental lexicons sharing the default carrier policy."""

import hashlib
import json
import re
import unicodedata
from dataclasses import asdict
from pathlib import Path

from . import lexicon
from .domain_terms import ExpressionGroup

SCHEMA_VERSION = "experimental-lexicon-v1"


class ExperimentalLexicon:
    """Extend the pinned base without changing module-level dictionaries."""

    def __init__(self, extra_groups):
        self.extra_groups = tuple(extra_groups)
        self.extra_group_ids = frozenset(group.group_id for group in self.extra_groups)
        self.GROUPS = lexicon.GROUPS + self.extra_groups
        if len({group.group_id for group in self.GROUPS}) != len(self.GROUPS):
            raise ValueError("Duplicate carrier group IDs")
        if any(not re.fullmatch(r"cx[0-9a-f]{16}", group.group_id) for group in self.extra_groups):
            raise ValueError("Experimental group IDs must use cx plus 16 hexadecimal characters")
        if any(group.kind != "prose" or group.weight != 1 or group.context_cues
               or group.domain != "general" for group in self.extra_groups):
            raise ValueError("Experimental carriers must be unweighted general prose pairs")
        self.WORD_TO_GROUP = {word: group for group in self.GROUPS for word in group.alternatives}
        if len(self.WORD_TO_GROUP) != len(self.GROUPS) * 2:
            raise ValueError("An expression must belong to exactly one group")
        if any(not re.fullmatch(r"[\u4e00-\u9fff]{2,16}", word)
               or unicodedata.normalize("NFKC", word) != word
               for group in self.extra_groups for word in group.alternatives):
            raise ValueError("Experimental alternatives must be normalized 2-16 character Han expressions")
        self.EXPRESSION_PATTERN = re.compile("|".join(
            re.escape(word) for word in sorted(self.WORD_TO_GROUP, key=lambda word: (-len(word), word))))
        payload = json.dumps([SCHEMA_VERSION, lexicon.LEXICON_VERSION,
                              [asdict(group) for group in self.GROUPS]],
                             ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        self.digest = hashlib.new("sm3", payload).hexdigest()
        self.LEXICON_VERSION = f"{lexicon.LEXICON_VERSION}:cilin-experimental:{self.digest}"
        self.SENTENCE_PATTERN = lexicon.SENTENCE_PATTERN

    def canonicalize(self, sentence):
        return lexicon.canonicalize(sentence, catalog=self)

    def carrier_context(self, sentence, start, end):
        return lexicon.carrier_context(sentence, start, end, catalog=self)

    def is_selected_carrier(self, sentence, start, end):
        return lexicon.is_selected_carrier(sentence, start, end, catalog=self)


def group_for_pair(source, target):
    alternatives = tuple(sorted((source, target)))
    digest = hashlib.new("sm3", json.dumps(alternatives, ensure_ascii=False).encode()).hexdigest()
    return ExpressionGroup("cx" + digest[:16], alternatives, kind="prose")


def catalog_document(groups, *, review_status):
    catalog = ExperimentalLexicon(groups)
    return {"schema_version": SCHEMA_VERSION, "base_lexicon_version": lexicon.LEXICON_VERSION,
            "lexicon_version": catalog.LEXICON_VERSION, "catalog_sm3": catalog.digest,
            "review_status": review_status,
            "extra_groups": [asdict(group) for group in catalog.extra_groups]}


def load_experimental_lexicon(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if (not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION
            or data.get("base_lexicon_version") != lexicon.LEXICON_VERSION):
        raise ValueError("Unsupported experimental lexicon schema or base version")
    if not isinstance(data.get("extra_groups"), list):
        raise ValueError("Experimental lexicon must contain an extra_groups list")
    groups = []
    for row in data["extra_groups"]:
        if (not isinstance(row, dict) or not isinstance(row.get("group_id"), str)
                or not isinstance(row.get("alternatives"), list)
                or len(row["alternatives"]) != 2
                or not all(isinstance(word, str) for word in row["alternatives"])):
            raise ValueError("Invalid experimental group")
        try:
            groups.append(ExpressionGroup(
                group_id=row["group_id"], alternatives=tuple(row["alternatives"]),
                domain=row.get("domain", "general"), kind=row.get("kind", "prose"),
                weight=row.get("weight", 1.0), context_cues=tuple(row.get("context_cues", ()))))
        except TypeError as exc:
            raise ValueError("Invalid experimental group fields") from exc
    catalog = ExperimentalLexicon(groups)
    if data.get("catalog_sm3") != catalog.digest or data.get("lexicon_version") != catalog.LEXICON_VERSION:
        raise ValueError("Experimental lexicon content/version digest mismatch")
    return catalog
