"""Check what the daily update may read and name: skip rules, held-back proposals and authorship.

The update is night/daily_update.py and its reader is night/update_reader.py. These tests use a
made-up vault in a temp folder, a fake `claude -p` runner and a fake poster, so nothing real is
read, posted or called.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import dream.filter
import pytest

from common import notes, pidlock
from dream import guards
from night import daily_update, update_reader
from tests.night.test_daily_update import (  # noqa: F401  (settings and weekly are fixtures)
    DAY, EARLIER, SOURCE_NOTE, YESTERDAY, FakeClaude, FakePoster, assert_in, build_update_text,
    make_outside, make_proposal, post, prompt_sent, settings, weekly, write_chat, write_digest)

REAL_RUN_CLAUDE = daily_update.run_claude    # Taken before the test guards swap it out.
TOKEN = "hf_" + "a1B2c3D4e5" * 3
HELD = "(details held back)"


def write_raw_chat(settings, name: str, extra_frontmatter: str, words: str) -> None:
    """Write a chat note whose frontmatter is the raw text given, so it can hold odd keys."""
    head = (f"title: {name}\nsource: chatgpt\nchat_id: id-{name}\ncreated: {YESTERDAY}\n"
            f"updated: {YESTERDAY}\ncaptured: {YESTERDAY}\nmessage_count: 1\n")
    body = f"# {name}\n\n## 1. You ({YESTERDAY})\n\n{words}\n\n### Assistant\n\nAN ANSWER\n"
    path = Path(settings.vault) / "3 Resources" / "chats" / "chatgpt" / "2026" / f"{name}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"---\n{head}{extra_frontmatter}---\n{body}", encoding="utf-8")


def make_junction(link: Path, target: Path) -> bool:
    """Make a junction (or a symlink off Windows) from `link` to `target`, and say if it worked."""
    if os.name == "nt":
        done = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)],
                              capture_output=True, text=True)
        return done.returncode == 0
    try:
        os.symlink(target, link, target_is_directory=True)
    except OSError:
        return False
    return True


def text_and_prompt(settings) -> tuple[str, str]:
    """Build the update against a fake model and return its text and the one prompt it got."""
    claude = FakeClaude()
    text = build_update_text(settings, claude=claude)
    [(_, prompt)] = claude.calls
    return text, prompt


def proposal_text(settings, proposals: list[dict]) -> str:
    """Write a digest of these proposals and return the update's text with no model call."""
    write_digest(settings, proposals)
    return build_update_text(settings, use_model=False)


# --- part 2 holds back what part 3 would never read ------------------------------------------

def test_a_reason_quoting_a_creative_chat_is_held_back(weekly):
    """Check a proposal sourced from a creative chat shows only its box and kind."""
    creative_chat = write_chat(weekly, "claude-code", "chapter three", [(EARLIER, "draft")],
                     visibility="creative")
    text = proposal_text(weekly, [
        make_proposal(1, "profile", "2 Areas/Profile/writes-creative.md",
                      'They said "CREATIVE QUOTE".', sources=[creative_chat]),
        make_proposal(2, "add", "1 Projects/Garden/memory/ferns.md", "A plain fact.")])
    assert f"- p01 profile {HELD}" in text
    assert "CREATIVE QUOTE" not in text and "writes creative" not in text
    assert "- p02 add: ferns - A plain fact." in text
    assert "2 proposals waiting" in text


def test_mixed_sources_read_as_private_so_one_creative_source_holds_the_proposal(weekly):
    """Check one creative source holds a proposal back, whatever visibility the proposal claims."""
    creative_chat = write_chat(weekly, "claude-code", "chapter", [(EARLIER, "draft")],
                               visibility="creative")
    plain = write_chat(weekly, "chatgpt", "plain", [(EARLIER, "plain")])
    claims_private = make_proposal(1, "add", "1 Projects/Garden/memory/ferns.md", "SECRET REASON",
                                   sources=[plain, creative_chat])
    claims_private["visibility"] = "private"
    text = proposal_text(weekly, [claims_private])
    assert f"- p01 add {HELD}" in text and "SECRET REASON" not in text


def test_a_move_out_of_the_inbox_doesnt_name_the_inbox_note(weekly):
    """Check a proposal that moves an inbox note shows no title, and nor does an inbox source."""
    text = proposal_text(weekly, [
        make_proposal(1, "move", "0 Inbox/win/private inbox note title.md", "belongs in health"),
        make_proposal(2, "add", "1 Projects/Garden/memory/ferns.md", "SECRET REASON",
                      sources=["0 Inbox/win/an agent note.md"])])
    assert f"- p01 move {HELD}" in text and f"- p02 add {HELD}" in text
    assert "inbox note title" not in text and "SECRET REASON" not in text


def test_a_proposal_naming_an_excluded_topic_is_held_back(weekly):
    """Check an excluded topic in a proposal's target words or reason holds it back."""
    (Path(weekly.state) / "profile-exclude.txt").write_text("sourdough\n", encoding="utf-8")
    text = proposal_text(weekly, [
        make_proposal(1, "add", "1 Projects/Bread/memory/sourdough-schedule.md", "A schedule."),
        make_proposal(2, "add", "1 Projects/Garden/memory/ferns.md", "They feed the sourdough."),
        make_proposal(3, "add", "1 Projects/Garden/memory/soil.md", "Likes loam.")])
    assert f"- p01 add {HELD}" in text and f"- p02 add {HELD}" in text
    assert "- p03 add: soil - Likes loam." in text
    assert "sourdough" not in text


def test_proposals_with_a_source_that_cant_be_read_are_held_back(weekly):
    """Check missing sources, someone else's chat and no sources at all each hold a proposal."""
    other = write_chat(weekly, "chatgpt", "riley", [(EARLIER, "homework")], written_by="other")
    with_no_sources = make_proposal(3, "add", "1 Projects/Garden/memory/c.md", "SECRET THREE",
                                    sources=[])
    text = proposal_text(weekly, [
        make_proposal(1, "add", "1 Projects/Garden/memory/a.md", "SECRET ONE",
                      sources=["3 Resources/chats/chatgpt/2026/gone.md"]),
        make_proposal(2, "add", "1 Projects/Garden/memory/b.md", "SECRET TWO", sources=[other]),
        with_no_sources])
    assert text.count(HELD) == 3
    assert "SECRET" not in text


def test_what_the_night_applied_leaves_out_an_excluded_topic(weekly):
    """Check an apply line whose note names an excluded topic is held back too."""
    (Path(weekly.state) / "profile-exclude.txt").write_text("sourdough\n", encoding="utf-8")
    (Path(weekly.state) / "dream").mkdir(parents=True, exist_ok=True)
    (Path(weekly.state) / "dream" / "night.log").write_text(
        f"{DAY}T03:30:43 night: the night run of {DAY} starts on {weekly.vault}\n"
        f"{DAY}T03:30:45 apply: 2026-11-18 p02 wrote 1 Projects/Bread/memory/sourdough.md\n",
        encoding="utf-8")
    text = build_update_text(weekly, use_model=False)
    assert f"- p02 (digest 2026-11-18): wrote {HELD}" in text and "sourdough" not in text


# --- someone else's chat ---------------------------------------------------------------------

def test_a_chat_the_model_says_someone_else_typed_is_dropped_and_the_summary_asked_again(weekly):
    """Check a flagged chat is left out, a second call has no trace of it, and both are charged."""
    write_chat(weekly, "chatgpt", "riley", [(YESTERDAY, "RILEY HOMEWORK")])
    write_chat(weekly, "chatgpt", "mine", [(YESTERDAY, "MY OWN WORDS")])
    claude = FakeClaude(others=("riley",))
    text = build_update_text(weekly, claude=claude)
    first, second = (prompt for _, prompt in claude.calls)
    assert "RILEY HOMEWORK" in first and "MY OWN WORDS" in first
    assert "RILEY" not in second and "riley" not in second and "MY OWN WORDS" in second
    assert "You spent most of the day on the garden." in text
    ledger = guards.load_json(Path(weekly.state) / "dream" / "spend.json", {})
    assert ledger[f"{DAY} daily update"] == pytest.approx(0.024)


def test_the_users_own_written_by_line_beats_the_models_flag(weekly):
    """Check a chat the user marked `written_by: user` stays even when the model flags it."""
    write_chat(weekly, "chatgpt", "mine", [(YESTERDAY, "MY OWN WORDS")], written_by="user")
    claude = FakeClaude(others=("mine",))
    build_update_text(weekly, claude=claude)
    assert len(claude.calls) == 1


def test_an_answer_that_doesnt_say_who_typed_each_chat_gives_no_summary(weekly):
    """Check missing flags leave only the counts line, and the summary text is never posted."""
    write_chat(weekly, "chatgpt", "ferns", [(YESTERDAY, "Water the ferns?")])
    text = build_update_text(weekly, claude=FakeClaude(skip_flags=True))
    assert "You wrote 1 message on 2026-11-19. There's no summary, because the model" in text
    assert "the garden" not in text


def test_when_every_chat_is_flagged_there_is_no_summary(weekly):
    """Check a day where the model says someone else typed everything posts no summary."""
    write_chat(weekly, "chatgpt", "riley", [(YESTERDAY, "RILEY HOMEWORK")])
    text = build_update_text(weekly, claude=FakeClaude(others=("riley",)))
    assert "Couldn't build the summary of your day." in text and "the garden" not in text


# --- the skip rules the index uses -----------------------------------------------------------

@pytest.mark.parametrize("extra", [
    "visibility: creative\nvisibility: private\n",       # a duplicate key reads two ways
    "type: diary\ntype: chat\n",
    "visibility: [creative]\n",                          # not a plain word
    "visibility: secret\n",                         # not a known word
])
def test_notes_the_index_cant_read_the_same_way_twice_are_never_read(weekly, extra):
    """Check duplicate keys and a visibility that isn't one known word keep a note unread."""
    write_raw_chat(weekly, "odd", extra, "ODD NOTE TEXT")
    write_chat(weekly, "chatgpt", "kept", [(YESTERDAY, "SEND THIS ONE")])
    prompt = prompt_sent(weekly)
    assert "SEND THIS ONE" in prompt and "ODD NOTE TEXT" not in prompt


def test_a_junction_into_the_archive_is_never_read_or_counted(weekly):
    """Check a folder under chats that leads into the archive is refused like the index does."""
    vault = Path(weekly.vault)
    archive = vault / "4 Archive" / "others"
    archive.mkdir(parents=True)
    (archive / "theirs.md").write_text(notes.render(
        {"title": "theirs", "source": "chatgpt", "chat_id": "t", "created": YESTERDAY,
         "updated": YESTERDAY, "captured": YESTERDAY, "message_count": 1},
        f"## 1. You ({YESTERDAY})\n\nARCHIVED OTHER PERSON\n\n### Assistant\n\nA\n"),
        encoding="utf-8")
    link = vault / "3 Resources" / "chats" / "linked"
    link.parent.mkdir(parents=True, exist_ok=True)
    if not make_junction(link, archive):
        pytest.skip("this computer can't make a junction or a symlink")
    try:
        write_chat(weekly, "chatgpt", "kept", [(YESTERDAY, "SEND THIS ONE")])
        text, prompt = text_and_prompt(weekly)
        assert "SEND THIS ONE" in prompt and "ARCHIVED OTHER PERSON" not in prompt
        assert "linked" not in text and "(1 in all)" in text
    finally:
        # A junction or a Windows directory link goes with rmdir; a POSIX symlink only with unlink.
        if os.name != "nt" and link.is_symlink():
            link.unlink()
        else:
            os.rmdir(link)


def test_a_chat_with_an_unsure_turn_split_is_counted_and_never_read(weekly):
    """Check a chat whose turn count disagrees with its message_count is held back."""
    write_chat(weekly, "chatgpt", "unsure", [(YESTERDAY, "UNSURE TEXT"), (YESTERDAY, "MORE")],
               message_count=9)
    write_chat(weekly, "chatgpt", "sure", [(YESTERDAY, "SURE TEXT")])
    text, prompt = text_and_prompt(weekly)
    assert "SURE TEXT" in prompt and "UNSURE TEXT" not in prompt
    no_model = build_update_text(weekly, use_model=False)
    assert "You wrote 1 message on 2026-11-19 (2 more held back)." in no_model
    assert "Steps:" in text


def test_a_day_of_only_unsure_chats_says_none_could_be_read(weekly):
    """Check a day where every turn is held back says so and makes no call."""
    write_chat(weekly, "chatgpt", "unsure", [(YESTERDAY, "UNSURE TEXT")], message_count=9)
    claude = FakeClaude()
    text = build_update_text(weekly, claude=claude)
    assert claude.calls == []
    assert "none could be read for a summary" in text


# --- scrub first, then cut -------------------------------------------------------------------

def test_a_key_across_a_cut_is_scrubbed_before_the_cut(weekly):
    """Check turns, titles, reasons and the summary never show a piece of a key at their cut."""
    pad = "a" * (update_reader.TURN_LIMIT - 5) + " "
    write_chat(weekly, "chatgpt", "x" * 110 + " " + TOKEN, [(YESTERDAY, pad + TOKEN)])
    write_digest(weekly, [make_proposal(1, "add", "1 Projects/Garden/memory/ferns.md",
                                        "r" * 190 + " " + TOKEN)])
    claude = FakeClaude(summary="s" * (daily_update.SUMMARY_LIMIT - 5) + " " + TOKEN)
    text = build_update_text(weekly, claude=claude)
    [(_, prompt)] = claude.calls
    for fragment in ("a1B2c3", "D4e5a1"):
        assert fragment not in prompt and fragment not in text


# --- the ledger, the cap and the warnings ----------------------------------------------------

def test_a_broken_ledger_doesnt_sink_the_update(weekly):
    """Check a spend.json that isn't JSON gives $0.00 and one log line, and the update builds."""
    (Path(weekly.state) / "dream").mkdir(parents=True, exist_ok=True)
    (Path(weekly.state) / "dream" / "spend.json").write_text("{broken", encoding="utf-8")
    write_chat(weekly, "chatgpt", "ferns", [(YESTERDAY, "Water the ferns?")])
    update = daily_update.DailyUpdate(weekly, DAY, make_outside())
    text = update.build_text({"index": "ok"}, use_model=True)
    assert "Steps: index ok." in text and "The night spent $0.00 on the model." in text
    assert "Couldn't build the summary of your day." in text
    assert any("spend.json couldn't be read" in line for line in update.lines)


def test_a_bad_cap_warning_has_no_update_prefix_and_survives_a_failed_post(weekly, monkeypatch):
    """Check the cap warning is logged once and reaches the caller even when the post fails."""
    monkeypatch.setenv("BONSAI_UPDATE_CAP_USD", "lots")
    write_chat(weekly, "chatgpt", "ferns", [(YESTERDAY, "Water the ferns?")])
    with pytest.raises(daily_update.UpdateError) as caught:
        post(weekly, FakePoster([False]))
    lines = caught.value.lines
    assert any(line.startswith("warning, BONSAI_UPDATE_CAP_USD") for line in lines)
    assert not any(line.startswith("update:") for line in lines)


def test_the_night_log_has_the_warning_when_the_post_fails(weekly, monkeypatch):
    """Check the night's log keeps a warning from a run whose post failed, with one prefix."""
    from tests.night.test_night import log_text, make_night
    monkeypatch.setenv("BONSAI_NIGHT_UPDATE", "1")
    monkeypatch.setenv("BONSAI_UPDATE_CAP_USD", "lots")
    write_chat(weekly, "chatgpt", "ferns", [(YESTERDAY, "Water the ferns?")])
    tonight = make_night(weekly, [], update_outside=make_outside(FakePoster([False])))
    assert tonight.run() == 1
    text = log_text(weekly)
    assert "update: warning, BONSAI_UPDATE_CAP_USD" in text and "update: update:" not in text


def test_the_model_call_waits_five_minutes_at_most(monkeypatch, tmp_path):
    """Check the update's own runner uses a five minute timeout and keeps CLI text out."""
    seen = {}

    def fake_run(command, **options):
        """Record the timeout and fail the way a hung CLI does."""
        seen.update(options)
        raise subprocess.TimeoutExpired(command, options["timeout"])
    monkeypatch.setattr(daily_update.propose, "claude_exe", lambda: "claude")
    monkeypatch.setattr(daily_update.subprocess, "run", fake_run)
    with pytest.raises(daily_update.propose.ProposeError, match="took longer than 300 s"):
        REAL_RUN_CLAUDE(["-p"], "prompt", tmp_path / "work")
    assert seen["timeout"] == 300


# --- ordering and --no-post ------------------------------------------------------------------

def test_the_latest_turns_are_picked_by_time_and_not_by_folder_order(weekly, monkeypatch):
    """Check when turns are cut, the most recently changed chat is kept, not the later folder."""
    monkeypatch.setattr(daily_update, "PROMPT_LIMIT", 20)
    newer = write_chat(weekly, "chatgpt", "newer", [(YESTERDAY, "NEWER CHAT TEXT")])
    older = write_chat(weekly, "codex", "older", [(YESTERDAY, "OLDER CHAT TEXT")])
    os.utime(Path(weekly.vault) / older, (1_000_000, 1_000_000))
    os.utime(Path(weekly.vault) / newer, (2_000_000, 2_000_000))
    prompt = prompt_sent(weekly)
    assert "NEWER CHAT TEXT" in prompt and "OLDER CHAT TEXT" not in prompt


def test_no_post_makes_the_model_call_and_posts_and_saves_nothing(weekly, monkeypatch, capsys):
    """Check --no-post prints the summary, charges the ledger and leaves no marker or post."""
    write_chat(weekly, "chatgpt", "ferns", [(YESTERDAY, "Water the ferns?")])
    claude = FakeClaude()
    monkeypatch.setattr(daily_update, "run_claude", claude)
    monkeypatch.setattr(daily_update.config, "load", lambda: weekly)
    assert daily_update.main(["--no-post", "--day", DAY]) == 0
    printed = capsys.readouterr().out
    assert "You spent most of the day on the garden." in printed
    assert "the model call was spent" in printed and len(claude.calls) == 1
    assert not (Path(weekly.state) / daily_update.MARKER_NAME).exists()
    ledger = guards.load_json(Path(weekly.state) / "dream" / "spend.json", {})
    assert ledger == {f"{DAY} daily update": 0.012}


def test_no_post_with_no_model_makes_no_call(weekly, monkeypatch, capsys):
    """Check --no-post --no-model never reaches the model."""
    write_chat(weekly, "chatgpt", "ferns", [(YESTERDAY, "Water the ferns?")])
    claude = FakeClaude()
    monkeypatch.setattr(daily_update, "run_claude", claude)
    monkeypatch.setattr(daily_update.config, "load", lambda: weekly)
    assert daily_update.main(["--no-post", "--no-model", "--day", DAY]) == 0
    assert claude.calls == [] and "No model call was made." in capsys.readouterr().out


def test_the_default_source_note_is_a_readable_chat(weekly):
    """Check the shared source chat the other tests lean on passes every skip rule."""
    write_digest(weekly, [])
    reader = update_reader.ChatReader(weekly, YESTERDAY, lambda line: None)
    assert reader.open_note(Path(weekly.vault) / SOURCE_NOTE) is not None


# --- the exclude file, applied lines and vouching ---------------------------------------------

def build_with_one_proposal(settings) -> tuple[str, FakeClaude, daily_update.DailyUpdate]:
    """Build the update with a chat from yesterday and one proposal, and return what to check."""
    write_chat(settings, "chatgpt", "ferns", [(YESTERDAY, "Water the ferns?")])
    write_digest(settings, [make_proposal(1, "add", "1 Projects/Garden/memory/ferns.md", "Ferns.")])
    claude = FakeClaude()
    update = daily_update.DailyUpdate(settings, DAY, make_outside(claude=claude))
    return update.build_text({"index": "ok"}, use_model=True), claude, update


def test_an_exclude_file_that_cant_be_read_fails_closed(weekly):
    """Check a UTF-16 profile-exclude.txt holds every proposal back and stops the model call."""
    (Path(weekly.state) / "profile-exclude.txt").write_bytes("sourdough\n".encode("utf-16"))
    text, claude, update = build_with_one_proposal(weekly)
    assert f"- p01 add {HELD}" in text and claude.calls == []
    assert "Couldn't build the summary of your day." in text and "Steps: index ok." in text
    assert sum("profile-exclude.txt couldn't be read" in line for line in update.lines) == 1


def write_applied_log(settings, *lines: str) -> None:
    """Write the dream's night log with the real run's start line and these apply lines."""
    (Path(settings.state) / "dream").mkdir(parents=True, exist_ok=True)
    start = f"{DAY}T03:30:43 night: the night run of {DAY} starts on {settings.vault}\n"
    (Path(settings.state) / "dream" / "night.log").write_text(
        start + "".join(f"{DAY}T03:30:45 {line}\n" for line in lines), encoding="utf-8")


def test_a_held_back_proposal_stays_held_back_once_it_is_applied(weekly):
    """Check ticked proposals from a creative chat, another's chat or no digest stay hidden."""
    creative_chat = write_chat(weekly, "claude-code", "chapter", [(EARLIER, "draft")],
                               visibility="creative")
    other = write_chat(weekly, "chatgpt", "riley", [(EARLIER, "homework")], written_by="other")
    write_digest(weekly, [
        make_proposal(1, "profile", "2 Areas/Profile/character-name-detail.md", "CREATIVE",
                      [creative_chat]),
        make_proposal(2, "add", "1 Projects/School/memory/riley-exam-grades.md", "OTHER", [other]),
        make_proposal(3, "add", "1 Projects/Garden/memory/ferns.md", "Fine.")], day="2026-11-18")
    write_applied_log(
        weekly,
        "apply: 2026-11-18 p01 wrote 2 Areas/Profile/character-name-detail.md",
        "apply: 2026-11-18 p02 added to 1 Projects/School/memory/riley-exam-grades.md",
        "apply: 2026-11-18 p03 wrote 1 Projects/Garden/memory/ferns.md",
        "apply: 2026-11-18 p09 wrote 1 Projects/Garden/memory/nobox.md",
        "apply: failed 2026-11-17 p01 add 1 Projects/Garden/memory/nodigest.md: OSError: no")
    text = build_update_text(weekly, use_model=False)
    assert_in(text, f"- p01 (digest 2026-11-18): wrote {HELD}",
              f"- p02 (digest 2026-11-18): added to {HELD}",
              '- p03 (digest 2026-11-18): wrote "ferns"',
              f"- p09 (digest 2026-11-18): wrote {HELD}",
              f"- p01 (digest 2026-11-17) failed: add {HELD}")
    for hidden in ("character name", "riley exam", "nobox", "nodigest"):
        assert hidden not in text


def test_a_target_name_with_a_key_in_it_is_scrubbed(weekly):
    """Check a key-shaped note name is redacted before it is turned into words."""
    write_digest(weekly, [make_proposal(1, "profile", f"2 Areas/Profile/{TOKEN}.md", "Fine.")],
                 day="2026-11-18")
    write_applied_log(weekly, f"apply: 2026-11-18 p01 wrote 2 Areas/Profile/{TOKEN}.md")
    text = build_update_text(weekly, use_model=False)
    assert "a1B2c3" not in text and "REDACTED" in text


def make_score_entry(settings, note_path: str, **changes) -> dict:
    """Return the filter's score entry for a chat as it stands now, with the mark off."""
    meta, body = notes.parse((Path(settings.vault) / note_path).read_text(encoding="utf-8"))
    entry = {"hash": dream.filter.chat_hash(meta, body),
             "filter_version": dream.filter.FILTER_VERSION, "written_by_other": False}
    return {**entry, **changes}


def save_scores(settings, scores: dict) -> None:
    """Write the filter's scores sidecar for the made-up vault."""
    profile_folder = dream.filter.profile_state(Path(settings.state), Path(settings.vault),
                                                Path(settings.vault))
    guards.save_json(dream.filter.scores_path(profile_folder), scores)


def test_a_proposal_from_a_chat_nobody_vouched_for_is_held_back(weekly):
    """Check a chat source needs a clean, current score or `written_by: user` to be named."""
    unscored = write_chat(weekly, "chatgpt", "unscored", [(EARLIER, "x")])
    scored = write_chat(weekly, "chatgpt", "scored", [(EARLIER, "x")])
    marked = write_chat(weekly, "chatgpt", "marked", [(EARLIER, "x")])
    stale = write_chat(weekly, "chatgpt", "stale", [(EARLIER, "x")])
    old_filter = write_chat(weekly, "chatgpt", "oldfilter", [(EARLIER, "x")])
    save_scores(weekly, {
        scored: make_score_entry(weekly, scored), marked: make_score_entry(weekly, marked,
                                                                 written_by_other=True),
        stale: make_score_entry(weekly, stale, hash="0123456789abcdef"),
        old_filter: make_score_entry(weekly, old_filter, filter_version=0)})
    profile_note = Path(weekly.vault) / "2 Areas" / "Profile" / "likes.md"
    profile_note.parent.mkdir(parents=True)
    profile_note.write_text(notes.render({"title": "likes"}, "Likes ferns.\n"), encoding="utf-8")
    text = proposal_text(weekly, [
        make_proposal(1, "add", "1 Projects/G/memory/a.md", "A.", [unscored]),
        make_proposal(2, "add", "1 Projects/G/memory/b.md", "B.", [scored]),
        make_proposal(3, "add", "1 Projects/G/memory/c.md", "C.", [marked]),
        make_proposal(4, "add", "1 Projects/G/memory/d.md", "D.", ["2 Areas/Profile/likes.md"]),
        make_proposal(5, "add", "1 Projects/G/memory/e.md", "E.", [stale]),
        make_proposal(6, "add", "1 Projects/G/memory/f.md", "F.", [old_filter])])
    assert_in(text, f"- p01 add {HELD}", "- p02 add: b - B.", f"- p03 add {HELD}",
              "- p04 add: d - D.", f"- p05 add {HELD}", f"- p06 add {HELD}")


def test_a_note_only_the_lenient_reading_understands_is_refused(weekly):
    """Check frontmatter after a blank line, which only the lenient reading sees, is refused."""
    folder = Path(weekly.vault) / "3 Resources" / "chats" / "chatgpt" / "2026"
    folder.mkdir(parents=True)
    body = f"## 1. You ({YESTERDAY})\n\nSECRET\n\n### Assistant\n\nA\n"
    for name, extra in (("creative", "visibility: creative\n"), ("other", "written_by: other\n")):
        (folder / f"{name}.md").write_text(
            f"\n---\ntitle: {name}\nsource: chatgpt\nchat_id: {name}\ncreated: {YESTERDAY}\n"
            f"updated: {YESTERDAY}\ncaptured: {YESTERDAY}\nmessage_count: 1\n{extra}---\n{body}",
            encoding="utf-8")
        reader = update_reader.ChatReader(weekly, YESTERDAY, lambda line: None)
        assert reader.open_note(folder / f"{name}.md") is None


@pytest.mark.parametrize("content", ["[]", "null", '"text"', "7"])
def test_a_ledger_that_isnt_a_mapping_doesnt_sink_the_update(weekly, content):
    """Check a spend.json that is valid JSON but not a mapping counts as $0.00."""
    (Path(weekly.state) / "dream").mkdir(parents=True, exist_ok=True)
    (Path(weekly.state) / "dream" / "spend.json").write_text(content, encoding="utf-8")
    text = build_update_text(weekly, use_model=False)
    assert "Steps: index ok" in text and "The night spent $0.00 on the model." in text


# --- the model calls ---------------------------------------------------------------------------

def test_the_second_call_is_cut_to_what_the_cap_has_left(weekly):
    """Check a day that already spent most of the cap sends a shorter prompt."""
    write_chat(weekly, "chatgpt", "long", [(YESTERDAY, f"turn {number} " + "w" * 2900)
                                           for number in range(12)])
    guards.save_json(Path(weekly.state) / "dream" / "spend.json", {f"{DAY} daily update": 0.09})
    prompt = prompt_sent(weekly)
    assert len(prompt) < 22_000 and "turn 11" in prompt


def test_a_chat_still_flagged_on_the_second_call_gives_no_summary(weekly):
    """Check a chat flagged again after the renumbering fails the day, with exactly two calls."""
    write_chat(weekly, "chatgpt", "riley", [(YESTERDAY, "RILEY HOMEWORK")])
    write_chat(weekly, "chatgpt", "mine", [(YESTERDAY, "MY OWN WORDS")])
    write_chat(weekly, "chatgpt", "third", [(YESTERDAY, "THIRD CHAT")])
    claude = FakeClaude(others=("riley",), later_others=("third",))
    text = build_update_text(weekly, claude=claude)
    first, second = (prompt for _, prompt in claude.calls)
    assert len(claude.calls) == 2 and "riley" not in second
    assert "## Chat 1: mine" in second and "## Chat 2: third" in second
    assert "Couldn't build the summary of your day." in text and "garden" not in text


def test_a_spent_cap_on_the_second_call_gives_no_summary(weekly):
    """Check the retry stops at the cap, and the first call's summary is never posted."""
    write_chat(weekly, "chatgpt", "riley", [(YESTERDAY, "RILEY HOMEWORK")])
    write_chat(weekly, "chatgpt", "mine", [(YESTERDAY, "MY OWN WORDS")])
    claude = FakeClaude(cost=0.14, others=("riley",))
    text = build_update_text(weekly, claude=claude)
    assert len(claude.calls) == 1
    assert "Couldn't build the summary of your day." in text and "garden" not in text


def test_a_summary_that_quotes_a_turn_word_for_word_is_dropped(weekly):
    """Check eight words in a row from a turn drop the summary and leave the count."""
    said = "please remind me which fern needs the north window in winter again"
    write_chat(weekly, "chatgpt", "ferns", [(YESTERDAY, said)])
    quoting = FakeClaude(summary="You asked: please remind me which fern needs the north window.")
    text = build_update_text(weekly, claude=quoting)
    assert "There's no summary, because the summary quoted your messages word for word." in text
    assert "north window" not in text
    short = FakeClaude(summary="You asked which fern needs the north window.")
    assert "You asked which fern" in build_update_text(weekly, claude=short, day=DAY)


# --- --no-post takes the lock ------------------------------------------------------------------

def test_no_post_refuses_the_mac_and_a_held_night_lock(weekly, monkeypatch):
    """Check --no-post does the machine check, and refuses while the night lock is held."""
    import contextlib
    import dataclasses
    with pytest.raises(daily_update.UpdateError, match="PC only"):
        daily_update.run_no_post(dataclasses.replace(weekly, machine="mac"), DAY, False)
    monkeypatch.setattr(pidlock, "pid_lock",
                        lambda *args, **options: contextlib.nullcontext(False))
    with pytest.raises(daily_update.UpdateError, match="holds night.lock"):
        daily_update.run_no_post(weekly, DAY, False)


# --- hyphenated topics, untitled chats, the summary and the scores file -------------------------

def test_a_hyphenated_excluded_topic_matches_a_target_name_and_an_apply_line(weekly):
    """Check the topic `garden-plans` holds back `garden-plans-2026.md` in proposals and applies."""
    (Path(weekly.state) / "profile-exclude.txt").write_text("garden-plans\n", encoding="utf-8")
    write_digest(weekly, [
        make_proposal(1, "add", "1 Projects/Novel/memory/garden-plans-2026.md", "Plans."),
        make_proposal(2, "add", "1 Projects/Novel/memory/notes_on_garden_plans.md", "Plans."),
        make_proposal(3, "add", "1 Projects/Novel/memory/ferns.md", "Ferns.")])
    write_digest(weekly, [
        make_proposal(1, "add", "1 Projects/Novel/memory/garden-plans-2026.md", "Plans.")],
        day="2026-11-18")
    write_applied_log(weekly,
                      "apply: 2026-11-18 p01 wrote 1 Projects/Novel/memory/garden-plans-2026.md")
    text = build_update_text(weekly, use_model=False)
    assert f"- p01 add {HELD}" in text and f"- p02 add {HELD}" in text
    assert "- p03 add: ferns - Ferns." in text
    assert f"- p01 (digest 2026-11-18): wrote {HELD}" in text
    assert "garden plans" not in text.lower()


def test_an_untitled_chat_whose_file_name_is_an_excluded_topic_is_refused(weekly):
    """Check a chat with no title is checked under the file name the model would be shown."""
    (Path(weekly.state) / "profile-exclude.txt").write_text("garden plans\n", encoding="utf-8")
    write_chat(weekly, "chatgpt", "garden-plans-notes", [(YESTERDAY, "UNTITLED CHAT TEXT")],
               title="")
    write_chat(weekly, "chatgpt", "ferns", [(YESTERDAY, "Water the ferns?")])
    prompt = prompt_sent(weekly)
    assert "Water the ferns?" in prompt
    assert "UNTITLED CHAT TEXT" not in prompt and "garden-plans" not in prompt


def test_a_summary_that_names_an_excluded_topic_is_dropped(weekly):
    """Check the model's own words are checked against the excluded topics before posting."""
    (Path(weekly.state) / "profile-exclude.txt").write_text("sourdough\n", encoding="utf-8")
    write_chat(weekly, "chatgpt", "ferns", [(YESTERDAY, "Water the ferns?")])
    text = build_update_text(weekly, claude=FakeClaude(summary="You fed your sourdough starter."))
    assert "There's no summary, because the summary named a topic you excluded." in text
    assert "starter" not in text


def test_a_scores_file_that_cant_be_read_fails_closed(weekly):
    """Check a broken scores.json holds proposals back and stops the model call, with one line."""
    save_scores(weekly, {})
    profile_folder = dream.filter.profile_state(Path(weekly.state), Path(weekly.vault),
                                                Path(weekly.vault))
    dream.filter.scores_path(profile_folder).write_text("{broken", encoding="utf-8")
    text, claude, update = build_with_one_proposal(weekly)
    assert f"- p01 add {HELD}" in text and claude.calls == []
    assert "Couldn't build the summary of your day." in text
    assert sum("couldn't be read" in line for line in update.lines) == 1


def test_many_chats_with_short_turns_still_fit_the_cap(weekly):
    """Check headings and joins count against the prompt limit, so the call isn't refused."""
    for number in range(600):
        write_chat(weekly, "chatgpt", f"chat number {number:03d}", [(YESTERDAY, "hi")])
    guards.save_json(Path(weekly.state) / "dream" / "spend.json", {f"{DAY} daily update": 0.09})
    prompt = prompt_sent(weekly)
    assert daily_update.propose.estimate_usd(prompt) <= 0.06
    assert "chat number 599" in prompt


def test_a_ledger_that_isnt_a_mapping_makes_no_model_call(weekly):
    """Check a spend.json holding a list stops the model call and still posts the other parts."""
    (Path(weekly.state) / "dream").mkdir(parents=True, exist_ok=True)
    (Path(weekly.state) / "dream" / "spend.json").write_text("[]", encoding="utf-8")
    write_chat(weekly, "chatgpt", "ferns", [(YESTERDAY, "Water the ferns?")])
    claude = FakeClaude()
    text = build_update_text(weekly, claude=claude)
    assert claude.calls == [] and "Couldn't build the summary of your day." in text
    assert "Steps: index ok" in text


def test_main_sends_no_post_to_run_no_post(weekly, monkeypatch, capsys):
    """Check --no-post reaches run_no_post with the model on, and --no-model turns it off."""
    seen = []

    def fake_run_no_post(settings, day, use_model):
        """Record how main called it and return one line to print."""
        seen.append((day, use_model))
        return ["a line"]
    monkeypatch.setattr(daily_update, "run_no_post", fake_run_no_post)
    monkeypatch.setattr(daily_update.config, "load", lambda: weekly)
    assert daily_update.main(["--no-post", "--day", DAY]) == 0
    assert daily_update.main(["--no-post", "--no-model", "--day", DAY]) == 0
    assert seen == [(DAY, True), (DAY, False)]
    assert "a line" in capsys.readouterr().out
