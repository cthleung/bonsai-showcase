"""The off-limits parser refuses a list or a mapping used as a key before anything walks it.

It used to call repr() on such a key to look for duplicates. A key that is a YAML alias bomb made
that one call build a string of a billion elements (common/notes.py). The bombs here are small,
so nothing hangs on the old code either.
"""
from __future__ import annotations

import builtins

import pytest
import yaml

from common import notes

SMALL_BOMB = ("---\n"
              "a: &a [x,x,x,x,x,x,x,x,x,x]\n"
              "b: &b [*a,*a,*a,*a,*a,*a,*a,*a,*a,*a]\n"
              "c: &c [*b,*b,*b,*b,*b,*b,*b,*b,*b,*b]\n"
              "? *c\n"
              ": value\n"
              "---\nbody\n")


@pytest.fixture
def repr_calls(monkeypatch):
    """Record the type of everything common/notes.py passes to repr()."""
    seen = []

    def spy(value):
        """Record the value's type, then call the real repr."""
        seen.append(type(value))
        return builtins.repr(value)
    monkeypatch.setattr(notes, "repr", spy, raising=False)
    return seen


def test_a_list_key_is_refused_without_a_repr_of_it(repr_calls):
    """Check a list used as a key is refused, and repr is never called on it."""
    with pytest.raises(yaml.YAMLError, match="used as a key"):
        notes.parse_lenient(SMALL_BOMB)
    assert list not in repr_calls and dict not in repr_calls


def test_a_mapping_key_is_refused_without_a_repr_of_it(repr_calls):
    """Check a mapping used as a key is refused, and repr is never called on it."""
    text = "---\nbase: &m {a: 1, b: 2}\n? *m\n: value\n---\nbody\n"
    with pytest.raises(yaml.YAMLError, match="used as a key"):
        notes.parse_lenient(text)
    assert dict not in repr_calls


def test_a_nested_list_key_is_refused_too():
    """Check a list used as a key inside a nested mapping is refused too."""
    with pytest.raises(yaml.YAMLError, match="used as a key"):
        notes.parse_lenient("---\nouter:\n  ? [a, b]\n  : value\n---\nbody\n")


def test_a_duplicate_plain_key_is_still_named():
    """Check a duplicate plain key is still reported by name."""
    with pytest.raises(yaml.YAMLError, match="duplicate key 'type'"):
        notes.parse_lenient("---\ntype: diary\ntype: note\n---\nbody\n")


def test_plain_keys_of_every_scalar_kind_still_parse():
    """Check plain keys of every scalar kind (string, number, bool, null) still parse."""
    meta, body = notes.parse_lenient(
        "---\ntitle: a\n7: seven\ntrue: a bool\n~: nothing\n---\nbody\n")
    assert meta == {"title": "a", 7: "seven", True: "a bool", None: "nothing"}
    assert body == "body\n"
