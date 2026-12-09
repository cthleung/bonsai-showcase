"""A search that races an index build: the build gives a hit's chunk id to new text.

Chunk ids are reused (`INTEGER PRIMARY KEY` with no AUTOINCREMENT), so a build that commits
between a search reading its hits and the gateway reading their rows hands back a row with the new
note's sha256 under the old hit's id. The hit must then come from the file as it is now, never
with the old snippet. Made-up vaults only.
"""
import dataclasses
import hashlib

from gateway import searching
from index import build, search
from tests.gateway.conftest import CHAT_REL
from tests.index.conftest import FakeEmbedder

OLD_WORDS = "Open Storage Manager and create a pool."
NEW_WORDS = "Pick drives carefully and storage is easy."


def quiet(*args, **options) -> None:
    """Drop a log line, so the tests print nothing."""


def _rewrite_the_chat(index_settings) -> None:
    """Change the chat's first answer on disk, the way a capture would."""
    chat = index_settings.vault / CHAT_REL
    chat.write_text(chat.read_text(encoding="utf-8").replace(OLD_WORDS, NEW_WORDS),
                    encoding="utf-8", newline="\n")


def _hash_the_chat(index_settings) -> str:
    """Return the sha256 of the chat as it is on disk now."""
    return hashlib.sha256((index_settings.vault / CHAT_REL).read_bytes()).hexdigest()


def test_a_build_between_the_search_and_the_row_read_never_serves_the_old_snippet(built,
                                                                                  monkeypatch):
    """Check a build between the search and the row read never serves the old snippet."""
    read_rows = searching._read_chunk_rows
    seen = {}

    def read_rows_after_a_build(index_settings, chunk_ids):
        """Rebuild the index with the chat changed, then read the rows, as the race does."""
        _rewrite_the_chat(index_settings)
        build.build(index_settings, FakeEmbedder(), log=quiet)
        rows = read_rows(index_settings, chunk_ids)
        seen.update(rows)
        return rows

    monkeypatch.setattr(searching, "_read_chunk_rows", read_rows_after_a_build)
    answer = searching.run(built, "storage", mode="bm25", log=quiet)

    # The race really happened: the hit's id now holds the new text, under the file's own sha256.
    reused = [row for row in seen.values() if row.path == CHAT_REL]
    assert reused and NEW_WORDS in reused[0].text and OLD_WORDS not in reused[0].text
    assert reused[0].sha256 == _hash_the_chat(built)
    hit = next(hit for hit in answer["hits"] if hit["path"] == CHAT_REL)
    assert "pool" not in hit["snippet"].lower() and "pick drives" in hit["snippet"].lower()


def _find_hit_and_row(index_settings, query: str):
    """Return the chat's hit for the query and its row as the index has it now."""
    result = search.search(index_settings, query, "bm25", 10, log=quiet, log_queries=False)
    hit = next(hit for hit in result.hits if hit.path == CHAT_REL)
    return hit, searching._read_chunk_rows(index_settings, [hit.chunk_id])[hit.chunk_id]


def test_a_hit_that_matches_its_row_comes_back_unchanged(built):
    """Check a hit whose row still matches comes back unchanged."""
    hit, row = _find_hit_and_row(built, "storage manager")
    assert searching._recheck_hit(built, hit, row, search.terms("storage manager")) is hit


def test_a_row_with_other_text_under_the_same_sha256_is_re_read(built):
    """Check a row with other text under the same sha256 makes the hit get re-read."""
    hit, row = _find_hit_and_row(built, "storage manager")
    stale_hit = dataclasses.replace(hit, snippet="text the note no longer has")
    rechecked = searching._recheck_hit(built, stale_hit, row, search.terms("storage manager"))
    assert rechecked is not stale_hit and "storage manager" in rechecked.snippet.lower()


def test_a_row_that_now_belongs_to_another_note_is_re_read_from_the_hits_turn(built):
    """Check a row that now belongs to another note makes the hit get re-read from its turn."""
    hit, row = _find_hit_and_row(built, "storage manager")
    other_note = dataclasses.replace(row, path="1 Projects/Garden/memory/somewhere else.md",
                                     turn=2, part=5)
    rechecked = searching._recheck_hit(built, hit, other_note, search.terms("storage manager"))
    assert rechecked is not hit
    assert rechecked.turn == hit.turn == 1 and "storage manager" in rechecked.snippet.lower()


def test_a_row_from_another_turn_of_the_same_note_is_re_read_from_the_hits_turn(built):
    """Check a row from another turn of the same note makes the hit get re-read from its turn."""
    hit, row = _find_hit_and_row(built, "storage manager")
    other_turn = dataclasses.replace(row, turn=2)
    rechecked = searching._recheck_hit(built, hit, other_turn, search.terms("storage manager"))
    assert rechecked is not hit and "storage manager" in rechecked.snippet.lower()
