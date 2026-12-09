"""Check night/digest_reader.py: a digest and its sidecar are read, and a missing one gives None."""
from __future__ import annotations

from dream import guards
from dream.digest import digest_rel, sidecar_path
from night import digest_reader

DAY = "2026-11-20"


def write_digest(vault_root, dream_state, proposals, held=()):
    """Write a made-up digest note and its sidecar of proposals."""
    note = vault_root / digest_rel(DAY)
    note.parent.mkdir(parents=True, exist_ok=True)
    note.write_text(f"# Digest {DAY}\n", encoding="utf-8")
    guards.save_json(sidecar_path(dream_state, DAY),
                     {"day": DAY, "proposals": proposals, "held": list(held)})


def test_a_digest_with_its_sidecar_is_loaded(tmp_path):
    """Check the digest comes back with its proposals and held items."""
    vault_root, dream_state = tmp_path / "vault", tmp_path / "state" / "dream"
    write_digest(vault_root, dream_state, [{"id": "p01", "line": "- [ ] x ^p01"}],
                 held=[{"id": "p02"}])
    found = digest_reader.load_digest(vault_root, dream_state, DAY)
    assert found.day == DAY and found.path == vault_root / digest_rel(DAY)
    assert found.proposals == [{"id": "p01", "line": "- [ ] x ^p01"}]
    assert found.held == [{"id": "p02"}]


def test_a_missing_note_or_sidecar_gives_none(tmp_path):
    """Check a day with no sidecar, and a day with a sidecar but no note, both give None."""
    vault_root, dream_state = tmp_path / "vault", tmp_path / "state" / "dream"
    vault_root.mkdir()
    assert digest_reader.load_digest(vault_root, dream_state, DAY) is None
    guards.save_json(sidecar_path(dream_state, DAY), {"day": DAY, "proposals": [], "held": []})
    assert digest_reader.load_digest(vault_root, dream_state, DAY) is None


def test_a_sidecar_that_isnt_a_mapping_gives_none(tmp_path):
    """Check a sidecar holding a list instead of a mapping gives None."""
    vault_root, dream_state = tmp_path / "vault", tmp_path / "state" / "dream"
    write_digest(vault_root, dream_state, [])
    guards.save_json(sidecar_path(dream_state, DAY), ["not", "a", "mapping"])
    assert digest_reader.load_digest(vault_root, dream_state, DAY) is None


def test_a_proposal_is_waiting_until_it_is_applied_undone_or_failed():
    """Check only a proposal with a box line and no outcome counts as waiting."""
    assert digest_reader.is_waiting({"line": "- [ ] x"})
    assert not digest_reader.is_waiting({"line": "- [ ] x", "applied": True})
    assert not digest_reader.is_waiting({"line": "- [ ] x", "undone": True})
    assert not digest_reader.is_waiting({"line": "- [ ] x", "failed": True})
    assert not digest_reader.is_waiting({"id": "p01"})
