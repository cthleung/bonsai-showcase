"""Check the night's daily update: its three parts, its messages, its marker and its night step.

The update is night/daily_update.py. A made-up vault and state folder in a temp folder stand in
for the real ones, a fake `claude -p` runner for the model, and a fake poster for Discord, so no
real Discord, model or vault is touched.
"""
from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import pytest

import dream.filter
from common import notes
from dream import guards, propose
from dream.filter import FILTER_MODEL
from night import daily_update
from night.daily_update import Outside
from tests.night.test_night import log_text, make_night, settings  # noqa: F401  (a fixture)

# The made-up night is the 20th, 03:30 on the clock the night tests use, so yesterday is the 19th.
DAY = "2026-11-20"
YESTERDAY = "2026-11-19"
EARLIER = "2026-11-18"
ALL_OK = {"index": "ok", "dream": "ok"}


class FakePoster:
    """Stand in for the webhook: keep each message and answer from `answers`, then True."""

    def __init__(self, answers: list[bool] | None = None):
        """Take the answers to give to the first posts, in order."""
        self.answers = list(answers or [])
        self.messages: list[str] = []

    def __call__(self, text: str) -> bool:
        """Keep the message and say whether Discord took it."""
        self.messages.append(text)
        return self.answers.pop(0) if self.answers else True


class MarkerPeeker(FakePoster):
    """Stand in for the webhook and note what the marker said at the moment of each post."""

    def __init__(self, state: Path):
        """Take the state folder the marker lives in."""
        super().__init__()
        self.state = state
        self.markers: list[dict] = []

    def __call__(self, text: str) -> bool:
        """Read the marker as it is while the message goes out, then post it."""
        self.markers.append(daily_update.read_marker(self.state))
        return super().__call__(text)


class FakeClaude:
    """Stand in for `claude -p`: keep each call and answer with a summary, a cost and who typed.

    Every chat in the prompt is said to be typed by the user, except a chat whose heading holds
    one of the `others` words (from the second call on, one of the `later_others` words).
    `skip_flags` leaves the flags out the way a broken answer does.
    """

    def __init__(self, summary: str = "You spent most of the day on the garden.",
                 cost: float = 0.012, others: tuple[str, ...] = (), skip_flags: bool = False,
                 later_others: tuple[str, ...] = ()):
        """Take the summary the model gives, what a call costs and which chats it flags."""
        self.summary, self.cost = summary, cost
        self.others, self.skip_flags, self.later_others = others, skip_flags, later_others
        self.calls: list[tuple[list[str], str]] = []

    def __call__(self, command_args: list[str], prompt: str, folder: Path) -> dict:
        """Keep the call and answer the way the claude CLI's JSON output does."""
        self.calls.append((command_args, prompt))
        model = command_args[command_args.index("--model") + 1]
        headings = re.findall(r"^## Chat (\d+): (.*)$", prompt, re.M)
        flagged = self.others if len(self.calls) == 1 else self.later_others
        flags = [{"number": int(number),
                  "typed_by_user": not any(word in heading for word in flagged)}
                 for number, heading in headings]
        answer = {"summary": self.summary, "chats": [] if self.skip_flags else flags}
        return {"subtype": "success", "is_error": False, "total_cost_usd": self.cost,
                "modelUsage": {model: {}}, "structured_output": answer}


def refuse_claude(*call: object) -> dict:
    """Stand in for a claude CLI that fails the way a crashed one does."""
    raise propose.ProposeError("claude exited 1 without a JSON result")


def write_chat(settings, source: str, name: str, turns: list[tuple[str, str]],
               **frontmatter) -> str:
    """Write one chat note into the made-up vault and return its path inside the vault.

    `turns` holds each turn's date and the user's words. Every turn gets an answer that no test
    may find in a prompt.
    """
    first, last = turns[0][0], turns[-1][0]
    meta = {"title": name, "source": source, "chat_id": f"id-{name}", "created": first,
            "updated": last, "captured": last, "message_count": len(turns),
            "visibility": "private", "tags": ["chat"], **frontmatter}
    body = f"# {name}\n\n"
    for number, (date, words) in enumerate(turns, start=1):
        body += f"## {number}. You ({date})\n\n{words}\n\n### Assistant\n\nAN ANSWER {number}\n\n"
    path = Path(settings.vault) / "3 Resources" / "chats" / source / "2026" / f"{name}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(notes.render(meta, body), encoding="utf-8")
    return path.relative_to(settings.vault).as_posix()


SOURCE_NOTE = "3 Resources/chats/chatgpt/2026/source-note.md"


def write_digest(settings, proposals: list[dict], day: str = DAY, sidecar: bool = True) -> None:
    """Write a made-up digest note for the day, and its sidecar of proposals unless told not to.

    The proposals' default source, an older chat the user marked as their own, is written too, since
    a proposal is only shown when its sources can be read and are known to be the user's.
    """
    vault, state = Path(settings.vault), Path(settings.state)
    if not (vault / SOURCE_NOTE).exists():
        write_chat(settings, "chatgpt", "source-note", [(EARLIER, "A source chat.")],
                   written_by="user")
    (vault / "0 Inbox").mkdir(parents=True, exist_ok=True)
    (vault / "0 Inbox" / f"digest {day}.md").write_text(f"# Digest {day}\n", encoding="utf-8")
    if sidecar:
        guards.save_json(state / "dream" / "proposals" / f"{day}.json",
                         {"day": day, "proposals": proposals, "held": []})


def make_proposal(number: int, action: str, target: str, reason: str,
                  sources: list[str] | None = None) -> dict:
    """Return a made-up sidecar proposal with its box line, sourced from the default chat."""
    box = f"p{number:02d}"
    return {"id": box, "action": action, "target": target, "reason": reason,
            "sources": [SOURCE_NOTE] if sources is None else sources,
            "line": f"- [ ] {action} | {target} | {reason} ^{box}"}


def make_outside(poster: FakePoster | None = None, claude: FakeClaude | None = None) -> Outside:
    """Return the update's outside things, all fakes."""
    return Outside(post=poster or FakePoster(), runner=claude or FakeClaude())


def build_update_text(settings, step_results=None, use_model: bool = True,
                      claude: FakeClaude | None = None, day: str = DAY) -> str:
    """Return the update's whole text for a made-up night, built against the fakes."""
    update = daily_update.DailyUpdate(settings, day, make_outside(claude=claude))
    return update.build_text(ALL_OK if step_results is None else step_results, use_model)


def post(settings, poster: FakePoster, claude: FakeClaude | None = None, **options):
    """Run the update once against the fakes and return what it did."""
    return daily_update.post_update(
        settings, DAY, ALL_OK, make_outside(poster, claude), **options)


def prompt_sent(settings) -> str:
    """Build the update against a fake model and return the one prompt the model got."""
    claude = FakeClaude()
    build_update_text(settings, claude=claude)
    [(_, prompt)] = claude.calls
    return prompt


def assert_in(text: str, *pieces: str) -> None:
    """Check every piece is somewhere in the text."""
    for piece in pieces:
        assert piece in text, piece


@pytest.fixture
def weekly(settings):
    """Return settings with the dream proposing on Sundays, as the real one does."""
    return dataclasses.replace(settings, dream_propose_days="sun")


# --- part 1: what ran ------------------------------------------------------------------------

def test_part_one_names_the_steps_the_captured_notes_and_the_spend(weekly):
    """Check part 1 lists each step, counts notes by their captured date and reads the ledger."""
    write_chat(weekly, "chatgpt", "garden", [(YESTERDAY, "Water the ferns?")])
    write_chat(weekly, "chatgpt", "soil", [(YESTERDAY, "Which soil?")])
    write_chat(weekly, "claude-code", "pots", [(YESTERDAY, "Repot the fern.")])
    write_chat(weekly, "claude-code", "old", [(EARLIER, "An older chat.")])
    write_chat(weekly, "chatgpt", "backfill", [(EARLIER, "A backfilled chat.")],
               captured=YESTERDAY)
    guards.save_json(Path(weekly.state) / "dream" / "spend.json",
                     {DAY: 0.78, f"{DAY} profile": 9.0})
    text = build_update_text(weekly, use_model=False)
    assert_in(text, "Steps: index ok, dream ok.",
              f"New or continued chat notes captured on {YESTERDAY}: chatgpt 2, claude-code 1 "
              "(3 in all).",
              "The night spent $0.78 (dream $0.78).")
    assert "$9" not in text      # the profile work isn't the night's spend


def test_the_captured_count_ignores_file_times(weekly):
    """Check a note counts by its frontmatter date, whatever time a sync client gave its file."""
    path = write_chat(weekly, "codex", "mine", [(EARLIER, "Started earlier."),
                                                (YESTERDAY, "Continued yesterday.")])
    (Path(weekly.vault) / path).touch()      # The file's time is now, and means nothing.
    text = build_update_text(weekly, use_model=False)
    assert f"New or continued chat notes captured on {YESTERDAY}: codex 1 (1 in all)." in text


def test_a_backfill_of_old_chats_isnt_counted_as_new(weekly):
    """Check chats captured yesterday whose last turn is older don't count."""
    for number in range(3):
        write_chat(weekly, "chatgpt", f"old-{number}", [(EARLIER, "An old chat.")],
                   captured=YESTERDAY)
    text = build_update_text(weekly, use_model=False)
    assert f"No new chat notes were captured on {YESTERDAY}." in text


def test_a_run_by_hand_reads_the_steps_and_the_failure_from_the_log(weekly):
    """Check with no step results the steps come from the newest run's done line in the log."""
    log = Path(weekly.state) / "night-run.log"
    log.write_text(
        "2026-11-19 03:30:01 night: the night run of 2026-11-19 starts\n"
        "2026-11-19 03:31:00 night: done, index ok, dream ok; exit code 0\n"
        f"{DAY} 03:30:01 night: the night run of {DAY} starts\n"
        f"{DAY} 03:30:09 dream: failed, capture's lock stayed held (an hourly capture still "
        "going?)\n"
        f"{DAY} 03:31:00 night: done, index ok, dream failed, update skipped; exit code 1\n",
        encoding="utf-8")
    update = daily_update.DailyUpdate(weekly, DAY, make_outside())
    first, second = update.step_lines(None)
    assert first == "Steps: index ok, dream failed, update skipped."
    assert second == "- dream: failed, capture's lock stayed held (an hourly capture still going?)"


def test_a_night_with_no_finished_run_in_the_log_says_so(weekly):
    """Check a day with no night-run.log line says it has no finished run."""
    update = daily_update.DailyUpdate(weekly, DAY, make_outside())
    assert update.step_lines(None) == [f"No finished night run of {DAY} is in night-run.log."]


# --- part 2: new about you -------------------------------------------------------------------

def test_part_two_lists_each_proposal_in_words_with_how_to_tick(weekly):
    """Check part 2 gives box id, kind, the target's name in words and the reason, no paths."""
    write_digest(weekly, [
        make_proposal(1, "add", "1 Projects/Garden/memory/repot-in-spring.md", "A rule they set."),
        make_proposal(2, "profile", "2 Areas/Profile/learns-by-building-small-things.md",
                 "How they learn."),
        make_proposal(3, "merge", "1 Projects/Garden/memory/watering.md", "A new watering fact.")])
    text = build_update_text(weekly, use_model=False)
    assert_in(text, "3 proposals waiting in the digest of 2026-11-20.",
              "only proposed, so nothing has changed yet",
              "tick their boxes in Obsidian",
              "- p01 add: repot in spring - A rule they set.",
              "- p02 profile: learns by building small things - How they learn.",
              "- p03 merge: watering - A new watering fact.")
    assert "1 Projects" not in text and "2 Areas" not in text and ".md" not in text


def test_with_no_digest_the_update_says_when_the_dream_proposes_next(weekly):
    """Check a night with no digest names the dream's own propose days and the next date."""
    text = build_update_text(weekly, use_model=False)
    assert "No digest tonight: the dream proposes on Sundays, next on Sunday 2026-11-22." in text
    twice = dataclasses.replace(weekly, dream_propose_days="mon,thu")
    text = build_update_text(twice, use_model=False)
    assert ("the dream proposes on Mondays and Thursdays, next on Monday 2026-11-23."
            in text)


def test_every_night_proposing_has_no_weekday_to_name(weekly):
    """Check a dream set to propose every night says so, and names no weekday."""
    every_night = dataclasses.replace(weekly, dream_propose_days="")
    assert "set to propose every night" in build_update_text(every_night, use_model=False)


def test_the_update_lists_what_the_night_applied_and_leaves_a_rehearsals_out(weekly):
    """Check the night's apply lines are listed, and a rehearsal on a copy isn't counted."""
    state, vault = Path(weekly.state), Path(weekly.vault)
    copy = state / "dream" / "vault-copy"
    (state / "dream").mkdir(parents=True, exist_ok=True)
    (state / "dream" / "night.log").write_text(
        f"{DAY}T00:15:15 night: the night run of {DAY} starts on {copy}\n"
        f"{DAY}T00:15:20 apply: 2026-11-10 p09 wrote 2 Areas/Profile/rehearsal-only.md\n"
        f"{DAY}T03:30:43 night: the night run of {DAY} starts on {vault}\n"
        f"{DAY}T03:30:44 apply: ticked but the line doesn't match: p01 (digest 2026-11-10), "
        "so it's not applied\n"
        f"{DAY}T03:30:45 apply: 2026-11-18 p02 wrote 2 Areas/Profile/learning-style.md\n"
        f"{DAY}T03:30:45 apply: 2026-11-18 p03 seen: 0 Inbox/mac/code style.md\n"
        f"{DAY}T03:30:45 apply: 2026-11-18 p05 moved 1 Projects/Garden/memory/old.md to "
        "2 Areas/Health\n"
        f"{DAY}T03:30:46 apply: failed 2026-11-18 p04 add 1 Projects/Garden/memory/bad.md: "
        "OSError: no\n"
        f"{DAY}T03:30:47 apply: done, 2 applied, 1 failed\n", encoding="utf-8")
    write_digest(weekly, [
        make_proposal(2, "profile", "2 Areas/Profile/learning-style.md", "Style."),
        make_proposal(3, "add", "0 Inbox/mac/code style.md", "Inbox."),
        make_proposal(4, "add", "1 Projects/Garden/memory/bad.md", "Bad."),
        make_proposal(5, "move", "1 Projects/Garden/memory/old.md", "Move.")], day="2026-11-18")
    text = build_update_text(weekly, use_model=False)
    assert_in(text, "Applied tonight from earlier ticks:",
              '- p02 (digest 2026-11-18): wrote "learning style"',
              "- p03 (digest 2026-11-18): marked seen (details held back)",
              '- p05 (digest 2026-11-18): moved "old"',
              '- p04 (digest 2026-11-18) failed: add "bad"',
              "- p01 (digest 2026-11-10) is ticked but its line changed")
    assert "rehearsal only" not in text and "2 Areas" not in text
    assert "code style" not in text and "Health" not in text


def test_nothing_applied_is_said_plainly(weekly):
    """Check a night with no apply lines says nothing from earlier ticks was applied."""
    text = build_update_text(weekly, use_model=False)
    assert "Nothing from earlier ticks was applied tonight." in text


# --- part 3: your day ------------------------------------------------------------------------

def test_part_three_sends_only_the_users_turns_of_that_day_and_posts_the_scrubbed_summary(weekly):
    """Check one call gets the user's turns of yesterday, no answers, and the key is scrubbed."""
    write_chat(weekly, "claude-code", "long session", [
        (EARLIER, "A TURN FROM THE EIGHTEENTH"), (YESTERDAY, "A TURN FROM YESTERDAY ONE"),
        (YESTERDAY, "A TURN FROM YESTERDAY TWO"), (DAY, "A TURN FROM TODAY")])
    token = "hf_" + "a1B2c3D4e5" * 3
    claude = FakeClaude(summary=f"You repotted ferns — and kept {token} in a note.")
    text = build_update_text(weekly, claude=claude)
    [(args, prompt)] = claude.calls
    assert "A TURN FROM YESTERDAY ONE" in prompt and "A TURN FROM YESTERDAY TWO" in prompt
    assert "EIGHTEENTH" not in prompt and "FROM TODAY" not in prompt
    assert "AN ANSWER" not in prompt
    assert args[args.index("--model") + 1] == FILTER_MODEL
    assert "You repotted ferns - and kept [REDACTED:HF_TOKEN] in a note." in text
    assert token not in text and "—" not in text
    assert f"**Your day, {YESTERDAY}**\nYou repotted ferns" in text


def test_the_summary_spends_from_its_own_ledger_line_under_the_cap(weekly, monkeypatch):
    """Check the call is charged to "<day> daily update" and gets the cap as its budget."""
    write_chat(weekly, "chatgpt", "garden", [(YESTERDAY, "Water the ferns?")])
    monkeypatch.setenv("BONSAI_UPDATE_CAP_USD", "0.07")
    claude = FakeClaude(cost=0.012)
    text = build_update_text(weekly, claude=claude)
    [(args, _)] = claude.calls
    assert args[args.index("--max-budget-usd") + 1] == "0.03"     # Half the cap, per call.
    ledger = guards.load_json(Path(weekly.state) / "dream" / "spend.json", {})
    assert ledger == {f"{DAY} daily update": 0.012}
    assert "This update cost $0.01." in text


def test_without_a_cap_setting_the_cap_is_fifteen_cents(weekly, monkeypatch):
    """Check the cap is $0.15, with half of it for each call, when nothing else sets one."""
    write_chat(weekly, "chatgpt", "garden", [(YESTERDAY, "Water the ferns?")])
    monkeypatch.delenv("BONSAI_UPDATE_CAP_USD", raising=False)
    monkeypatch.setattr(daily_update, "setting_value", lambda name: "")
    claude = FakeClaude()
    build_update_text(weekly, claude=claude)
    [(args, _)] = claude.calls
    assert args[args.index("--max-budget-usd") + 1] == "0.07"


@pytest.mark.parametrize("frontmatter", [
    {"written_by": "other"}, {"type": "diary"}, {"type": "notice"}, {"excluded": True},
    {"status": "draft"}])
def test_notes_that_are_skipped_elsewhere_never_reach_the_model(weekly, frontmatter):
    """Check a chat the index or the dream leaves out, or someone else wrote, isn't read."""
    write_chat(weekly, "chatgpt", "skipped", [(YESTERDAY, "NEVER SEND THIS ONE")], **frontmatter)
    write_chat(weekly, "chatgpt", "kept", [(YESTERDAY, "SEND THIS ONE")])
    prompt = prompt_sent(weekly)
    assert "SEND THIS ONE" in prompt and "NEVER SEND THIS ONE" not in prompt


def test_a_chat_the_filter_marked_is_left_out_unless_the_user_rules_otherwise(weekly):
    """Check the dream filter's written_by_other mark counts, and the user's own line beats it."""
    marked = write_chat(weekly, "chatgpt", "someone-else", [(YESTERDAY, "SOMEONE ELSES HOMEWORK")])
    ruled = write_chat(weekly, "chatgpt", "mine", [(YESTERDAY, "MY OWN WORDS")],
                       written_by="user")
    profile_folder = dream.filter.profile_state(Path(weekly.state), Path(weekly.vault),
                                        Path(weekly.vault))
    guards.save_json(dream.filter.scores_path(profile_folder),
                     {marked: {"written_by_other": True}, ruled: {"written_by_other": True}})
    prompt = prompt_sent(weekly)
    assert "MY OWN WORDS" in prompt and "SOMEONE ELSES HOMEWORK" not in prompt


def test_a_topic_the_user_excluded_never_reaches_the_model(weekly):
    """Check a chat that names a topic in profile-exclude.txt is left out."""
    (Path(weekly.state) / "profile-exclude.txt").write_text("sourdough\n", encoding="utf-8")
    write_chat(weekly, "chatgpt", "bread", [(YESTERDAY, "Tell me about sourdough starters")])
    write_chat(weekly, "chatgpt", "ferns", [(YESTERDAY, "Water the ferns?")])
    prompt = prompt_sent(weekly)
    assert "Water the ferns?" in prompt and "sourdough" not in prompt


def test_creative_chats_are_read_and_the_prompt_asks_for_tasks_only(weekly):
    """Check a creative chat reaches the model without its title, under the tasks-only rule."""
    write_chat(weekly, "claude-code", "A STORY TITLE", [(YESTERDAY, "revise chapter three")],
               visibility="creative")
    write_chat(weekly, "chatgpt", "ferns", [(YESTERDAY, "Water the ferns?")])
    prompt = prompt_sent(weekly)
    assert "revise chapter three" in prompt and "STORY TITLE" not in prompt
    assert "a creative chat (claude-code)" in prompt and "ferns (chatgpt)" in prompt
    assert_in(" ".join(prompt.split()), "coding, tooling or setup work",
              "Describe each one by what was actually done",
              "only when it is about writing the story itself", "describe it only as a",
              "no scene details", "no character actions")


def test_a_creative_day_reads_like_any_other_day(weekly):
    """Check a creative day is counted and summarized like any other, with no line set apart."""
    write_chat(weekly, "claude-code", "chapter", [(YESTERDAY, "One"), (YESTERDAY, "Two")],
               visibility="creative")
    for use_model in (True, False):
        text = build_update_text(weekly, use_model=use_model)
        assert "creative project" not in text and "creative work" not in text
    assert "You wrote 2 messages on 2026-11-19. No model call was made." in text


def test_with_no_turns_the_update_says_no_chats_were_captured(weekly):
    """Check a day with no turns says so and makes no call."""
    write_chat(weekly, "chatgpt", "old", [(EARLIER, "An older chat.")])
    claude = FakeClaude()
    text = build_update_text(weekly, claude=claude)
    assert claude.calls == []
    assert f"No chats from {YESTERDAY} were captured, so there's nothing to say." in text


def test_no_model_counts_the_turns_and_makes_no_call(weekly):
    """Check --no-model says how many turns there were and never calls the model."""
    write_chat(weekly, "chatgpt", "ferns", [(YESTERDAY, "One"), (YESTERDAY, "Two")])
    claude = FakeClaude()
    text = build_update_text(weekly, use_model=False, claude=claude)
    assert claude.calls == []
    assert "You wrote 2 messages on 2026-11-19. No model call was made." in text
    assert not (Path(weekly.state) / "dream" / "spend.json").exists()


def test_a_long_day_keeps_the_latest_turns(weekly, monkeypatch):
    """Check turns past the prompt limit are cut from the earliest, and the latest are kept."""
    monkeypatch.setattr(daily_update, "PROMPT_LIMIT", 60)
    write_chat(weekly, "chatgpt", "long", [(YESTERDAY, "FIRST " + "a" * 40),
                                           (YESTERDAY, "SECOND " + "b" * 40),
                                           (YESTERDAY, "LAST " + "c" * 40)])
    prompt = prompt_sent(weekly)
    assert "LAST" in prompt and "FIRST" not in prompt


# --- fail-soft -------------------------------------------------------------------------------

def test_a_part_two_failure_is_one_plain_line_and_the_other_parts_stay(weekly):
    """Check a digest with no sidecar becomes one line, and parts 1 and 3 still come out."""
    write_digest(weekly, [], sidecar=False)
    write_chat(weekly, "chatgpt", "ferns", [(YESTERDAY, "Water the ferns?")])
    text = build_update_text(weekly)
    assert "Couldn't build the list of what's new about you." in text
    assert "Steps: index ok" in text and "You spent most of the day" in text


def test_a_part_three_failure_is_one_plain_line_and_part_one_still_posts(weekly):
    """Check a failed model call becomes one line, and the post still goes out."""
    write_chat(weekly, "chatgpt", "ferns", [(YESTERDAY, "Water the ferns?")])
    poster = FakePoster()
    daily_update.post_update(
        weekly, DAY, ALL_OK, Outside(post=poster, runner=refuse_claude))
    [message] = poster.messages
    assert "Couldn't build the summary of your day." in message
    assert "Steps: index ok" in message
    assert "claude exited" not in message       # the error text stays out of Discord


def test_a_cap_that_is_reached_is_a_plain_line_too(weekly, monkeypatch):
    """Check a spent cap becomes the same plain line and the claude CLI is never run."""
    write_chat(weekly, "chatgpt", "ferns", [(YESTERDAY, "Water the ferns?")])
    guards.save_json(Path(weekly.state) / "dream" / "spend.json", {f"{DAY} daily update": 0.15})
    claude = FakeClaude()
    text = build_update_text(weekly, claude=claude)
    assert claude.calls == [] and "Couldn't build the summary of your day." in text


# --- the messages ----------------------------------------------------------------------------

def test_every_message_is_under_the_limit_and_nothing_is_lost(weekly):
    """Check a long digest splits on line breaks into messages that all fit Discord."""
    write_digest(weekly, [
        make_proposal(number, "add", f"1 Projects/Garden/memory/fact-{number}.md",
                 f"A reason that runs on a while to make the line long, number {number}. " * 2)
        for number in range(1, 41)])
    text = build_update_text(weekly, use_model=False)
    messages = daily_update.split_messages(text)
    assert len(messages) > 1
    assert all(len(message) <= 1900 for message in messages)
    assert "\n".join(message.replace("\n\n", "\n") for message in messages).count("- p") == 40


def test_a_short_update_is_one_message_that_keeps_each_part_together(weekly):
    """Check a short update is a single message."""
    messages = daily_update.split_messages(build_update_text(weekly, use_model=False))
    assert len(messages) == 1 and messages[0].startswith("**Bonsai daily update, 2026-11-20**")


def test_a_line_over_the_limit_is_cut_at_a_space():
    """Check a single very long line is cut into pieces under the limit."""
    text = "intro\n\n" + " ".join(["word"] * 1000)
    messages = daily_update.split_messages(text, limit=500)
    assert all(len(message) <= 500 for message in messages)
    assert "".join(messages).count("word") == 1000


def test_the_text_is_scrubbed_once_before_it_is_split(weekly):
    """Check a key in a proposal's reason is gone before the messages are measured."""
    token = "hf_" + "a1B2c3D4e5" * 3
    write_digest(weekly, [make_proposal(1, "add", "1 Projects/Garden/memory/fact.md",
                                   f"They pasted {token} in a chat.")])
    text = build_update_text(weekly, use_model=False)
    assert token not in text and "[REDACTED:HF_TOKEN]" in text


# --- the marker and the post -----------------------------------------------------------------

def test_the_update_posts_once_a_day(weekly):
    """Check a second run on the same day posts nothing and builds nothing."""
    poster, claude = FakePoster(), FakeClaude()
    write_chat(weekly, "chatgpt", "ferns", [(YESTERDAY, "Water the ferns?")])
    first = post(weekly, poster, claude)
    again = post(weekly, poster, claude)
    assert len(poster.messages) == 1 and len(claude.calls) == 1
    assert first.lines[-1] == "posted 1 message on Discord for 2026-11-20"
    assert again.lines == ["already posted for 2026-11-20, nothing to do"]
    assert daily_update.read_marker(Path(weekly.state)) == {DAY: True}


def test_the_marker_is_written_before_the_message_goes_out(weekly):
    """Check the day is already marked sent while the post is in flight."""
    poster = MarkerPeeker(Path(weekly.state))
    post(weekly, poster)
    assert poster.markers == [{DAY: True}]


def test_a_failed_send_marks_the_day_unsent_and_the_next_run_tries_again(weekly):
    """Check Discord taking no message raises, marks the day unsent and lets a rerun post."""
    failing = FakePoster([False])
    with pytest.raises(daily_update.UpdateError, match="marked unsent"):
        post(weekly, failing)
    assert daily_update.read_marker(Path(weekly.state)) == {DAY: False}
    working = FakePoster()
    post(weekly, working)
    assert len(working.messages) == 1
    assert daily_update.read_marker(Path(weekly.state)) == {DAY: True}


def test_a_partial_send_stays_marked_so_no_message_is_posted_twice(weekly):
    """Check when the second message fails the day stays marked and a rerun sends nothing."""
    reason = "A long reason. " * 8
    write_digest(weekly, [
        make_proposal(number, "add", f"1 Projects/Garden/memory/fact-{number}.md", reason)
        for number in range(1, 31)])
    poster = FakePoster([True, False])
    with pytest.raises(daily_update.UpdateError, match="took 1 of"):
        post(weekly, poster)
    assert daily_update.read_marker(Path(weekly.state)) == {DAY: True}
    again = FakePoster()
    assert post(weekly, again).lines == ["already posted for 2026-11-20, nothing to do"]
    assert again.messages == []


def test_a_marker_that_cant_be_saved_sends_nothing(weekly, monkeypatch):
    """Check a marker that can't be written stops the post before anything goes out."""
    monkeypatch.setattr(daily_update, "save_marker", lambda state, sent: False)
    poster = FakePoster()
    with pytest.raises(daily_update.UpdateError, match="couldn't be saved"):
        post(weekly, poster)
    assert poster.messages == []


def test_with_no_webhook_the_update_skips_and_spends_nothing(weekly, monkeypatch):
    """Check no webhook being set skips the update before any model call or marker."""
    monkeypatch.setattr(daily_update, "webhook_poster", lambda: None)
    write_chat(weekly, "chatgpt", "ferns", [(YESTERDAY, "Water the ferns?")])
    claude = FakeClaude()
    result = daily_update.post_update(weekly, DAY, ALL_OK,
                                                     Outside(runner=claude))
    assert result.skipped and claude.calls == []
    assert daily_update.read_marker(Path(weekly.state)) == {}


def test_with_a_webhook_set_the_update_posts_each_message_to_it(weekly, monkeypatch):
    """Check the update posts to the Discord webhook from common/notify.py when it's set."""
    from common import notify
    url = "https://discord.example/api/webhooks/1/made-up-secret"
    sent = []

    def fake_post(webhook, text, opener=None):
        """Keep the webhook and the text, and say Discord took the message."""
        sent.append((webhook, text))
        return True
    monkeypatch.setattr(notify, "webhook_url", lambda: url)
    monkeypatch.setattr(notify, "post_discord", fake_post)
    result = daily_update.post_update(weekly, DAY, ALL_OK, Outside(runner=FakeClaude()),
                                      no_model=True)
    assert [webhook for webhook, _ in sent] == [url]
    assert sent[0][1].startswith("**Bonsai daily update, 2026-11-20**")
    assert not result.skipped and result.lines[-1] == "posted 1 message on Discord for 2026-11-20"


def test_a_webhook_that_cant_be_read_counts_as_not_set(monkeypatch):
    """Check an error reading .env for the webhook leaves the update with no poster."""
    from common import notify

    def unreadable():
        """Fail the way a locked .env file does."""
        raise PermissionError("locked")
    monkeypatch.setattr(notify, "webhook_url", unreadable)
    assert daily_update.webhook_poster() is None


def test_old_days_stay_in_the_marker_up_to_a_month(weekly):
    """Check the marker keeps one entry per day and drops the oldest past a month."""
    state = Path(weekly.state)
    days = {f"2026-10-{number:02d}": True for number in range(1, 32)}
    assert daily_update.save_marker(state, days)
    kept = daily_update.read_marker(state)
    assert len(kept) == daily_update.MARKER_DAYS and "2026-10-01" not in kept


# --- a run by hand ---------------------------------------------------------------------------

def test_a_dry_run_prints_the_messages_and_changes_nothing(weekly, monkeypatch, capsys):
    """Check --dry-run prints every message and makes no marker, ledger line or model call."""
    write_chat(weekly, "chatgpt", "ferns", [(YESTERDAY, "Water the ferns?")])
    monkeypatch.setattr(daily_update, "run_claude", refuse_claude)
    monkeypatch.setattr(daily_update.config, "load", lambda: weekly)
    assert daily_update.main(["--dry-run", "--day", DAY]) == 0
    printed = capsys.readouterr().out
    assert "--- message 1 of 1" in printed and "You wrote 1 message on 2026-11-19." in printed
    assert "(nothing posted or saved, nothing spent; a real run would post 1 message)" in printed
    assert not (Path(weekly.state) / daily_update.MARKER_NAME).exists()
    assert not (Path(weekly.state) / "dream" / "spend.json").exists()


def test_a_dry_run_says_when_the_day_already_went_out(weekly, monkeypatch, capsys):
    """Check the dry run's last line says a real run would post nothing for a day that went out."""
    daily_update.save_marker(Path(weekly.state), {DAY: True})
    monkeypatch.setattr(daily_update.config, "load", lambda: weekly)
    assert daily_update.main(["--dry-run", "--day", DAY]) == 0
    assert "would post nothing, since this day went out" in capsys.readouterr().out


def test_a_run_by_hand_posts_through_the_night_lock(weekly, monkeypatch, capsys):
    """Check a run by hand takes the night's lock, posts and prints what it did."""
    poster = FakePoster()
    monkeypatch.setenv("BONSAI_NIGHT_UPDATE", "1")
    monkeypatch.setattr(daily_update, "webhook_poster", lambda: poster)
    monkeypatch.setattr(daily_update.config, "load", lambda: weekly)
    assert daily_update.main(["--no-model", "--day", DAY]) == 0
    assert len(poster.messages) == 1
    assert "update: posted 1 message on Discord for 2026-11-20" in capsys.readouterr().out


def test_a_run_by_hand_is_off_when_the_flag_says_so(weekly, monkeypatch, capsys):
    """Check a run by hand stops before anything is built while BONSAI_NIGHT_UPDATE is off."""
    monkeypatch.setattr(daily_update.config, "load", lambda: weekly)
    assert daily_update.main(["--day", DAY]) == 0
    assert "it's off (BONSAI_NIGHT_UPDATE=1 in .env turns it on)" in capsys.readouterr().out


def test_the_update_refuses_the_mac(weekly):
    """Check the update runs on the PC only."""
    with pytest.raises(daily_update.UpdateError, match="PC only"):
        daily_update.check_machine(dataclasses.replace(weekly, machine="mac"))


def test_a_bad_day_is_refused_by_the_command_line():
    """Check --day only takes a real date."""
    with pytest.raises(SystemExit):
        daily_update.main(["--day", "2026-13-40"])


# --- the night step --------------------------------------------------------------------------

def test_the_night_posts_the_update_last_with_what_the_steps_did(weekly, monkeypatch):
    """Check the night's last step posts, and its first part holds the night's own results."""
    monkeypatch.setenv("BONSAI_NIGHT_UPDATE", "1")
    poster = FakePoster()
    calls = []
    tonight = make_night(dataclasses.replace(weekly, night_dream=True), calls,
                         update_outside=make_outside(poster))
    assert tonight.run() == 0
    assert calls == ["index", "dream"]
    [message] = poster.messages
    assert "Steps: index ok, dream ok." in message
    text = log_text(weekly)
    assert "update: posted 1 message on Discord for 2026-11-20" in text
    assert "night: done, index ok, dream ok, update ok" in text


def test_a_failed_update_is_a_failed_step_and_the_night_finishes(weekly, monkeypatch):
    """Check a Discord failure fails the update step, logs it, and still ends the night."""
    monkeypatch.setenv("BONSAI_NIGHT_UPDATE", "1")
    calls = []
    tonight = make_night(weekly, calls, update_outside=make_outside(FakePoster([False])))
    assert tonight.run() == 1
    text = log_text(weekly)
    assert "update: failed (UpdateError: Discord took no message, so the day is marked" in text
    assert "update failed; exit code 1" in text and calls == ["index"]


def test_a_night_with_no_webhook_skips_the_update_and_succeeds(weekly, monkeypatch):
    """Check a computer with no Discord webhook logs a skip and the night still exits 0."""
    monkeypatch.setenv("BONSAI_NIGHT_UPDATE", "1")
    monkeypatch.setattr(daily_update, "webhook_poster", lambda: None)
    assert make_night(weekly, [], update_outside=Outside()).run() == 0
    text = log_text(weekly)
    assert "update: skipped, DISCORD_WEBHOOK_URL isn't set" in text and "update skipped" in text


def test_the_update_is_off_with_its_flag_and_posts_nothing(weekly):
    """Check the night logs the skip and never reaches the poster while the update is off."""
    assert make_night(weekly, []).run() == 0
    skipped = "update: skipped, it's off (BONSAI_NIGHT_UPDATE=1 in .env turns it on)"
    assert skipped in log_text(weekly)


def test_the_night_skips_the_update_on_the_mac_without_failing(weekly, monkeypatch):
    """Check the night step skips on the Mac without posting, and the night still exits 0."""
    monkeypatch.setenv("BONSAI_NIGHT_UPDATE", "1")
    poster = FakePoster()
    tonight = make_night(dataclasses.replace(weekly, machine="mac"), [],
                         update_outside=make_outside(poster))
    assert tonight.run() == 0
    assert "update: skipped, it runs on the PC only" in log_text(weekly)
    assert poster.messages == []


def test_the_flag_is_off_unless_set_to_1(monkeypatch, tmp_path):
    """Check the update flag is off unless the environment or .env says 1."""
    from night.run import update_on
    env = tmp_path / ".env"
    env.write_text("BONSAI_VAULT=x\n", encoding="utf-8")
    monkeypatch.delenv("BONSAI_NIGHT_UPDATE", raising=False)
    assert update_on(env) is False
    env.write_text("BONSAI_NIGHT_UPDATE=1\n", encoding="utf-8")
    assert update_on(env) is True
    monkeypatch.setenv("BONSAI_NIGHT_UPDATE", "0")
    assert update_on(env) is False


def test_env_example_documents_the_flag_and_the_cap():
    """Check .env.example lists the update's switch and its cap."""
    text = (Path(daily_update.__file__).parents[1] / ".env.example").read_text(encoding="utf-8")
    text = text.replace("\r\n", "\n")
    assert "\n# BONSAI_NIGHT_UPDATE=1\n" in text and "BONSAI_UPDATE_CAP_USD=0.15" in text
