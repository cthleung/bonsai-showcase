"""Check the chat note writer's body, front matter, scrubbing and rewrites on made-up chats."""

import json

import pytest

from capture import chatnote
from capture.chatnote import Chat, Turn, push_headings, render_body, write_chat
from common import notes


def make_chat(**options):
    """Build a two-turn ChatGPT chat, with any field replaced by an option."""
    base = dict(
        source="chatgpt",
        chat_id="AbCdEfGh1234567",
        title="best ramen in sapporo",
        url="https://chatgpt.com/c/AbCdEfGh1234567",
        created="2026-11-10",
        updated="2026-11-12",
        turns=[
            Turn(prompt="where's good ramen?", answer="## Picks\n- Kumo", date="2026-11-10"),
            Turn(
                prompt="open late?",
                answer="Yes.",
                date="2026-11-12",
                quote="Kumo",
                sources=[{"url": "https://example.test/kumo", "title": "Kumo [menu]"}],
            ),
        ],
        capture="chatgpt-export",
        model="gpt-test",
    )
    base.update(options)
    return Chat(**base)


def test_push_headings_keeps_order_and_skips_code():
    """push_headings keeps the heading order and skips code blocks."""
    text = "# Top\ntext\n## Sub\n```\n# a comment in code\n```\n### Deeper"
    headings = push_headings(text)
    assert headings.splitlines() == [
        "#### Top",
        "text",
        "##### Sub",
        "```",
        "# a comment in code",
        "```",
        "###### Deeper",
    ]
    assert push_headings("#### already\n##### fine") == "#### already\n##### fine"
    assert push_headings("no headings") == "no headings"


def test_render_body_shape():
    """Render a chat body with its numbered turns, headings and sources."""
    body = render_body(make_chat())
    assert body.startswith("# best ramen in sapporo\n")
    assert (
        "## 1. You (2026-11-10)\n\nwhere's good ramen?\n\n### ChatGPT\n\n#### Picks\n- Kumo"
        in body
    )
    assert "## 2. You (2026-11-12)\n\n> Kumo\n\nopen late?\n\n### ChatGPT\n\nYes." in body
    assert "- [Kumo (menu)](https://example.test/kumo)" in body


def test_write_chat_new_note(settings):
    """Write a new chat note and check its front matter and path."""
    chat = make_chat()
    path, wrote = write_chat(settings, chat, {"x": 1}, today="2026-11-12")
    assert wrote
    assert (
        path
        == settings.vault
        / "3 Resources/chats/chatgpt/2026/2026-11-10 best ramen in sapporo (AbCdEfGh).md"
    )
    meta, body = notes.read_note(path)
    assert list(meta) == [
        "title",
        "source",
        "chat_id",
        "url",
        "created",
        "updated",
        "captured",
        "model",
        "message_count",
        "capture",
        "raw",
        "visibility",
        "tags",
    ]
    assert (
        meta["visibility"] == "private" and meta["tags"] == ["chat"] and meta["message_count"] == 2
    )
    assert meta["raw"] == "raw/chatgpt/AbCdEfGh1234567.json"
    assert (settings.state / meta["raw"]).exists()
    assert not (settings.vault / "raw").exists()


def test_raw_and_note_are_scrubbed(settings):
    """Raw and note are scrubbed."""
    fake = "sk-" + "x" * 30
    chat = make_chat(
        turns=[Turn(prompt=f"my key is {fake}", answer="don't share it", date="2026-11-10")]
    )
    path, _ = write_chat(settings, chat, {"prompt": f"my key is {fake}"}, today="2026-11-12")
    assert fake not in path.read_text(encoding="utf-8")
    raw = (settings.state / chatnote.raw_rel_path("chatgpt", chat.chat_id)).read_text(
        encoding="utf-8"
    )
    assert fake not in raw and "REDACTED" in raw
    json.loads(raw)


def test_unchanged_chat_is_left_alone(settings):
    """Unchanged chat is left alone."""
    path, _ = write_chat(settings, make_chat(), {}, today="2026-11-12")
    before = path.read_text(encoding="utf-8")
    _, wrote = write_chat(settings, make_chat(), {}, today="2026-11-13")
    assert not wrote and path.read_text(encoding="utf-8") == before


def test_force_rewrites_an_unchanged_note(settings):
    """Force rewrites an unchanged note."""
    write_chat(settings, make_chat(), {}, today="2026-11-12")
    _, wrote = write_chat(settings, make_chat(), {}, today="2026-11-13", force=True)
    assert wrote


def test_rewrite_keeps_file_name_and_hand_edits(settings):
    """Rewrite keeps file name and hand edits."""
    path, _ = write_chat(settings, make_chat(), {}, today="2026-11-12")
    meta, body = notes.read_note(path)
    meta["visibility"], meta["project"] = "career", "[[Food]]"
    notes.write_note(path, meta, body)
    more = make_chat(
        title="renamed chat",
        updated="2026-11-14",
        turns=make_chat().turns + [Turn(prompt="thanks", answer="Any time.", date="2026-11-14")],
    )
    path2, wrote = write_chat(settings, more, {}, today="2026-11-14")
    assert wrote and path2 == path
    meta2, _ = notes.read_note(path2)
    assert meta2["visibility"] == "career" and meta2["project"] == "[[Food]]"
    assert (
        meta2["message_count"] == 3
        and meta2["updated"] == "2026-11-14"
        and meta2["title"] == "renamed chat"
    )


def test_vault_text_follows_writing_rules():
    """Vault text follows writing rules."""
    banned = [chr(0x2014), chr(0x2013), "half", "weight", "gravity", "structural", "load-bearing",
              "scaffolding", "framework", "architecture"]
    for text in chatnote.INTROS.values():
        for word in banned:
            assert word not in text.lower()


SECRET_BODY = "a-distinctive-payload-text-0451"


def test_an_unparseable_existing_note_is_never_overwritten(settings):
    """A note whose front matter won't parse is left as it is, and so is its raw JSON."""
    path, _ = write_chat(settings, make_chat(), {}, today="2026-11-12")
    broken = (f"---\ntitle: [unclosed {SECRET_BODY}\nchat_id: AbCdEfGh1234567\n---\n"
              "hand-written body\n").encode("utf-8")
    path.write_bytes(broken)
    raw = settings.state / chatnote.raw_rel_path("chatgpt", "AbCdEfGh1234567")
    raw_before = raw.read_bytes()
    with pytest.raises(chatnote.NoteConflict):
        write_chat(settings, make_chat(updated="2026-11-14"), {"new": 1}, today="2026-11-14")
    assert path.read_bytes() == broken and raw.read_bytes() == raw_before


def test_another_chats_note_at_the_path_is_never_overwritten(settings):
    """Two chats whose ids share the first 8 characters never write over each other's note."""
    chat = Chat(source="chatgpt", chat_id="sameid8-AAAA", title="t", url="u", created="2026-11-18",
                updated="2026-11-18", turns=[Turn(prompt="p", answer="a")],
                capture="chatgpt-export")
    path, _ = write_chat(settings, chat, {}, today="2026-11-18")
    before = path.read_bytes()
    other = Chat(**{**chat.__dict__, "chat_id": "sameid8-BBBB"})   # same first 8, same name
    with pytest.raises(chatnote.NoteConflict):
        write_chat(settings, other, {}, today="2026-11-18")
    assert path.read_bytes() == before
    assert not (settings.state / "raw" / "chatgpt" / "sameid8-BBBB.json").exists()


def test_raw_path_cleans_the_chat_id(settings):
    """The raw JSON path uses a cleaned chat id, so an id can't point outside the raw folder."""
    assert chatnote.raw_rel_path("chatgpt", "../../evil:id/x") == "raw/chatgpt/evilidx.json"
    assert (chatnote.raw_rel_path("chatgpt", "AbCd-ef_1234567890abcdef")
            == "raw/chatgpt/AbCd-ef_1234567890abcdef.json")
    assert chatnote.raw_rel_path("chatgpt", "::") == "raw/chatgpt/noid.json"
    chat = Chat(source="chatgpt", chat_id="../x:y", title="odd id", url="u", created="2026-11-18",
                updated="2026-11-18", turns=[Turn(prompt="p", answer="a")],
                capture="chatgpt-export")
    path, _ = write_chat(settings, chat, {"k": 1}, today="2026-11-18")
    raw = settings.state / "raw" / "chatgpt" / "xy.json"
    assert raw.exists() and json.loads(raw.read_text(encoding="utf-8")) == {"k": 1}
    assert notes.read_note(path)[0]["raw"] == "raw/chatgpt/xy.json"
    assert not list(settings.state.parent.glob("*.json")) and not (settings.state / "x").exists()
