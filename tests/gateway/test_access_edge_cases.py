"""Check gateway access edge cases on made-up temp vaults.

They cover odd frontmatter and encodings, one refusal message, hard links, and index rows that
went stale since the build.
"""
import json
import os
import time

import pytest

from common.notes import render
from gateway import access, searching
from index import build, chunking, store
from tests.gateway.conftest import CHAT_REL, PROFILE_META, PROFILE_REL, SECRET
from tests.index.conftest import FakeEmbedder, chat_body, chat_meta, write


# --- what counts as a diary or an excluded note -------------------------------------------------

# Each of these must be refused by the gateway and skipped by the index.
HIDDEN_BY_FRONTMATTER = {
    # dream/reflect.py writes a note like this one.
    "profile-diary.md": "---\ntype: profile-diary\n---\nzebrafish monthly diary\n",
    "link-quoted.md": '---\ntype: "[[diary]]"\n---\nzebrafish diary via link\n',
    "link-bare.md": "---\ntype: [[diary]]\n---\nzebrafish diary via bare link\n",
    "list.md": "---\ntype: [note, Diary]\n---\nzebrafish\n",
    "capital-key.md": "---\nType: diary\n---\nzebrafish capital key\n",
    "types-key.md": "---\ntypes: diary\n---\nzebrafish\n",
    "excluded-empty.md": "---\nexcluded:\n---\nzebrafish excluded empty\n",
    "excluded-false.md": "---\nexcluded: false\n---\nzebrafish excluded false\n",
    "excluded-capital.md": "---\nExcluded: person\n---\nzebrafish\n",
    "bom.md": "\ufeff---\ntype: diary\n---\nzebrafish bom\n",
    "crlf.md": "---\r\ntype: diary\r\n---\r\nzebrafish crlf\r\n",
    "fence-trailing-space.md": "--- \ntype: diary\n---  \nzebrafish trailing space on the fences\n",
    "leading-blank.md": "\n\n---\ntype: diary\n---\nzebrafish leading blank lines\n",
    "dots-close.md": "---\ntype: diary\n...\nzebrafish yaml end marker\n",
    "yaml-tag.md": "---\ntype: !!str diary\n---\nzebrafish\n",
    "unclosed.md": "---\ntype: diary\nzebrafish with no closing fence\n",
    "not-a-mapping.md": "---\n- diary\n---\nzebrafish\n",
}
NOT_UTF8 = {
    "utf16.md": "\ufeff---\ntype: diary\n---\nzebrafish utf16 diary\n".encode("utf-16-le"),
    "latin1.md": "---\ntitle: caf\xe9\n---\nzebrafish\n".encode("latin-1"),
}
FOLDER = "2 Areas/t"


def quiet(*args, **options) -> None:
    """Drop a log line, so the tests print nothing."""


@pytest.fixture
def odd(vault):
    """Write the notes with odd frontmatter or encodings into the vault, and return the vault."""
    for name, text in HIDDEN_BY_FRONTMATTER.items():
        (vault / FOLDER).mkdir(parents=True, exist_ok=True)
        (vault / FOLDER / name).write_bytes(text.encode("utf-8"))
    for name, data in NOT_UTF8.items():
        (vault / FOLDER / name).write_bytes(data)
    return vault


@pytest.mark.parametrize("name", list(HIDDEN_BY_FRONTMATTER) + list(NOT_UTF8))
def test_odd_frontmatter_and_encodings_are_refused(odd, name):
    """Check every note with odd frontmatter or encoding is refused with the one fixed message."""
    with pytest.raises(access.Refused) as refusal:
        access.read_note(odd, f"{FOLDER}/{name}")
    assert str(refusal.value) == access.REFUSED
    assert not access.readable(odd, f"{FOLDER}/{name}")


def test_odd_frontmatter_and_encodings_never_reach_the_index_or_recent(odd, index_settings):
    """Check the odd notes never reach the index, recent or a search for their words."""
    build.build(index_settings, FakeEmbedder(), log=quiet)
    database = store.connect(index_settings.db_path)
    try:
        indexed = {row["path"] for row in database.execute("SELECT path FROM notes")}
    finally:
        database.close()
    assert not {path for path in indexed if path.startswith(FOLDER)}
    recent_notes = access.recent(odd, days=1, limit=100)
    assert not {note.path for note in recent_notes if note.path.startswith(FOLDER)}
    assert searching.run(index_settings, SECRET, mode="bm25", log=quiet)["hits"] == []


def test_ordinary_frontmatter_still_passes():
    """Check ordinary frontmatter, and no frontmatter at all, is not excluded."""
    for meta in ({"type": "user"}, {"type": ["project", "note"]}, {"title": "diary of a wimpy kid"},
                 {"type": None}, {}):
        assert not chunking.excluded_meta(meta)
    assert chunking.skip_reason("no frontmatter at all\n") is None
    assert chunking.skip_reason("---\ntitle: x\n---\nbody\n") is None


def test_a_note_indexed_under_the_old_rules_is_removed_on_the_next_build(index_settings,
                                                                         monkeypatch):
    """Check the next build drops a note indexed under older rules, though its file is unchanged."""
    note_path = "2 Areas/Profile/monthly.md"
    write(index_settings.vault, note_path,
          render({**PROFILE_META, "type": "profile-diary"}, "a month\n"))
    monkeypatch.setattr(chunking, "excluded_meta", lambda meta: False)
    monkeypatch.setattr(chunking, "RULES_VERSION", "1")
    build.build(index_settings, FakeEmbedder(), log=quiet)
    monkeypatch.undo()
    # The file never changed, but the rules did.
    build.build(index_settings, FakeEmbedder(), log=quiet)
    database = store.connect(index_settings.db_path)
    try:
        assert note_path not in {row["path"] for row in database.execute("SELECT path FROM notes")}
    finally:
        database.close()


# --- one refusal message, and trailing dots and spaces taken off first --------------------------

def test_a_refusal_never_says_whether_the_note_exists(vault):
    """Check every refusal gives the same message, whether or not the note exists."""
    messages = set()
    for note_path in ("0 Inbox/win/digest 2026-11-19.md", "0 Inbox/win/no such note.md",
                      "2 Areas/Profile/rejected.md", "2 Areas/Profile/not here.md", "../x.md",
                      "C:/x.md", "nowhere/at/all.md", "2 Areas/Profile"):
        with pytest.raises(access.Refused) as refusal:
            access.read_note(vault, note_path)
        messages.add(str(refusal.value))
    assert messages == {access.REFUSED}


@pytest.mark.parametrize("variant", ["0 Inbox./win/digest 2026-11-19.md",
                                     "0 Inbox /win/digest 2026-11-19.md",
                                     "0 Inbox. . ./win/digest 2026-11-19.md",
                                     "2 Areas/Profile/rejected.md. ",
                                     "2 Areas/Profile/Long view.md...",
                                     "2 Areas/Profile/diary./2026-11-19.md"])
def test_trailing_dots_and_spaces_are_taken_off_before_the_first_check(vault, variant):
    """Check trailing dots and spaces come off before the first check, so they can't dodge it."""
    with pytest.raises(access.Refused) as refusal:
        access.read_note(vault, variant)
    assert refusal.value.reason == "off limits as asked"


# --- hard links ---------------------------------------------------------------------------------

@pytest.mark.parametrize("target", ["2 Areas/Profile/Long view.md", PROFILE_REL])
def test_a_file_with_a_second_hard_link_is_refused_by_both_names(vault, target):
    """Check a file with a second hard link is refused under both names."""
    link = vault / "3 Resources" / "another name.md"
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(vault / target, link)
    except OSError:
        pytest.skip("this file system can't make hard links")
    for note_path in ("3 Resources/another name.md", target):
        with pytest.raises(access.Refused):
            access.read_note(vault, note_path)


# --- stale index rows: no oracle, fresh snippets, and the log holds only what was returned ------

def _last_logged(index_settings) -> dict:
    """Return the newest line of the query log."""
    return json.loads(index_settings.query_log.read_text(encoding="utf-8").splitlines()[-1])


def test_a_dropped_hit_is_never_counted_or_logged(built):
    """Check a hit dropped by the rules is neither counted nor logged."""
    meta = chat_meta("home server plans", "chatgpt", "ab12cd34ef", "2025-03-02", excluded="person")
    body = chat_body("home server plans", "ChatGPT", [("2025-03-02", "nas", "x")])
    write(built.vault, CHAT_REL, render(meta, body))
    answer = searching.run(built, "synology nas", mode="bm25", log=quiet)
    assert answer["hits"] == [] and answer["notes"] == []
    assert _last_logged(built)["top"] == []


def test_a_changed_note_gets_its_snippet_and_title_from_the_file_as_it_is_now(built):
    """Check a changed note's snippet and title come from the file as it is now.

    The chat lost a line after the build. The stale row still matches, but what the client sees
    comes from the current file.
    """
    old = (built.vault / CHAT_REL).read_text(encoding="utf-8")
    new = old.replace("Open Storage Manager and create a pool.", "Pick drives carefully.").replace(
        "title: home server plans", "title: nas notes")
    assert new != old
    (built.vault / CHAT_REL).write_text(new, encoding="utf-8", newline="\n")
    later = time.time() + 5
    os.utime(built.vault / CHAT_REL, (later, later))
    answer = searching.run(built, "storage manager", mode="bm25", log=quiet)
    assert [hit["path"] for hit in answer["hits"]] == [CHAT_REL]
    hit = answer["hits"][0]
    assert ("storage manager" not in hit["snippet"].lower()
            and "pick drives" in hit["snippet"].lower())
    assert hit["title"] == "nas notes"
    assert [hit["path"] for hit in _last_logged(built)["top"]] == [CHAT_REL]


def test_a_changed_note_whose_turn_is_gone_is_dropped(built):
    """Check a hit whose turn is no longer in the changed note is dropped."""
    text = render(chat_meta("home server plans", "chatgpt", "ab12cd34ef", "2025-03-02"),
                  chat_body("home server plans", "ChatGPT",
                            [("2025-03-02", "only one turn now", "ok")]))
    (built.vault / CHAT_REL).write_text(text, encoding="utf-8", newline="\n")
    # The index holds this text as turn 2, which the file no longer has.
    answer = searching.run(built, "hyper backup cloud bucket", mode="bm25", log=quiet)
    assert CHAT_REL not in [hit["path"] for hit in answer["hits"]] and answer["notes"] == []
