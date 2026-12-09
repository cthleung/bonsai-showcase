"""access.resolve() runs the index's own real-path check, so the two can't drift apart.

note_files() drops junctions and paths that lead out of the vault with chunking.real_note_path,
and the gateway must refuse exactly what it drops. Made-up vaults only.
"""
import pytest

from gateway import access
from index import chunking
from tests.gateway.conftest import MEMORY_REL


def test_resolve_refuses_whatever_the_index_check_refuses(vault, monkeypatch):
    """Check resolve refuses whatever the index's real-path check does, with the fixed message."""
    def refuse(vault_root, note_file):
        """Refuse every path, the way a tighter index rule would."""
        raise chunking.PathRefused("a rule the index added")
    monkeypatch.setattr(chunking, "real_note_path", refuse)
    with pytest.raises(access.Refused) as refusal:
        access.resolve(vault, MEMORY_REL)
    assert refusal.value.reason == "a rule the index added"
    assert str(refusal.value) == access.REFUSED


def test_resolve_keeps_the_index_checks_reasons_for_the_call_log(vault):
    """Check resolve keeps the index check's reason for the call log."""
    with pytest.raises(access.Refused) as refusal:
        access.resolve(vault, "2 Areas/no such note.md")
    assert refusal.value.reason == "no such file"


def test_resolve_serves_what_the_index_check_passes(vault):
    """Check resolve serves a note the index check passes."""
    real, note_path = access.resolve(vault, MEMORY_REL)
    assert note_path == MEMORY_REL and real == (vault / MEMORY_REL).resolve()
