"""The candidate agent roster a user reviews before prepare.

A roster row is one graph entity that would become an agent. Rows that look
like the same person or group under two names are flagged for the user. They
are never merged or dropped here, because only the user knows whether "Laura"
and "Laura Djalo" are one character.
"""

import re
from difflib import SequenceMatcher
from typing import Dict, List

from .zep_entity_reader import EntityNode

_PUNCTUATION_RE = re.compile(r'[^\w\s]|_')
_SIMILARITY_THRESHOLD = 0.85


def _tokens(name: str) -> List[str]:
    return _PUNCTUATION_RE.sub(' ', name.lower()).split()


def _likely_same(a: List[str], b: List[str]) -> bool:
    if not a or not b:
        return False
    short, long = sorted((a, b), key=len)
    if set(short) <= set(long):
        return True
    short_text, long_text = sorted((''.join(a), ''.join(b)), key=len)
    # Names written without spaces (CJK) cannot be compared word by word.
    if not short_text.isascii() and len(short_text) >= 2 and short_text in long_text:
        return True
    return SequenceMatcher(None, ' '.join(a), ' '.join(b)).ratio() >= _SIMILARITY_THRESHOLD


def likely_duplicates(entities: List[EntityNode]) -> Dict[str, List[str]]:
    """Map an entity uuid to the names of same-type entities it may duplicate."""
    by_type: Dict[str, List[EntityNode]] = {}
    for entity in entities:
        by_type.setdefault(entity.get_entity_type() or '', []).append(entity)

    duplicates: Dict[str, List[str]] = {}
    for group in by_type.values():
        tokens = [_tokens(entity.name) for entity in group]
        for i, entity in enumerate(group):
            for j in range(i + 1, len(group)):
                if _likely_same(tokens[i], tokens[j]):
                    duplicates.setdefault(entity.uuid, []).append(group[j].name)
                    duplicates.setdefault(group[j].uuid, []).append(entity.name)
    return duplicates


def drop_excluded(entities: List[EntityNode], excluded_uuids: List[str]) -> List[EntityNode]:
    """Remove the entities the user unticked, keeping graph order."""
    excluded = set(excluded_uuids)
    return [entity for entity in entities if entity.uuid not in excluded]


def build_roster(entities: List[EntityNode], excluded_uuids: List[str]) -> List[dict]:
    """Rows for the roster picker, in graph order."""
    duplicates = likely_duplicates(entities)
    excluded = set(excluded_uuids)
    return [
        {
            "uuid": entity.uuid,
            "name": entity.name,
            "type": entity.get_entity_type() or "",
            "summary": entity.summary or "",
            "duplicate_of": duplicates.get(entity.uuid, []),
            "excluded": entity.uuid in excluded,
        }
        for entity in entities
    ]
