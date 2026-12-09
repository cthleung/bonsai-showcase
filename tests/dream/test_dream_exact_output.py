"""Pin what the night, apply and proposal code writes, so a refactor can't change it unnoticed.

The older dream tests check pieces of a line or the shape of a result. These check whole log lines
and their order, the exact prompts, and the JSON the code leaves in the state folder, so a split
that reorders a line, drops a step or edits a prompt fails here. Fakes and temp folders only.
"""
from __future__ import annotations

import datetime
import json
import re
from pathlib import Path

import pytest

from dream import apply, collect, digest, guards, night, propose
from tests.dream.conftest import CHAT_REL, INBOX_REL, MEMORY_REL, chat_note, chat_rel, write
from tests.dream.test_night import answer

NOW = datetime.datetime(2026, 11, 18, 3, 0, 0)
DAY = "2026-11-18"
TOMATOES = "1 Projects/Garden/memory/tomatoes-by-the-fence.md"
HASH = re.compile(r"\b[0-9a-f]{8,40}\b")
GOLDEN = Path(__file__).parent / "golden"
STAMP = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d ")


@pytest.fixture(autouse=True)
def no_real_claude(monkeypatch):
    """Make any test that reaches the real claude CLI fail."""
    def refuse(*args, **kwargs):
        """Stop the test that tried to run the real claude CLI."""
        pytest.fail("a test tried to run the real claude CLI")
    monkeypatch.setattr(propose, "subprocess_runner", refuse)


def clean(text: str, **folders) -> str:
    """Return the text with each folder shown by its token, slashes forward and hashes hidden."""
    for token, folder in folders.items():
        text = text.replace(str(folder), f"<{token}>").replace(folder.as_posix(), f"<{token}>")
    text = HASH.sub("<hash>", text.replace("\\", "/"))
    return text.replace(datetime.date.today().isoformat(), "<today>")


def night_log(settings, **folders) -> list[str]:
    """Return the night log's lines with the time stamp cut off."""
    text = (guards.dream_root(settings.state) / "night.log").read_text(encoding="utf-8")
    folders.setdefault("vault", settings.vault)
    folders.setdefault("state", settings.state)
    return [clean(STAMP.sub("", line), **folders) for line in text.splitlines()]


def hide_clock(data):
    """Return the data with commit hashes, today's date and clock times shown as tokens."""
    today = datetime.date.today().isoformat()
    if isinstance(data, dict):
        return {key: hide_clock(value) for key, value in data.items()}
    if isinstance(data, list):
        return [hide_clock(value) for value in data]
    if isinstance(data, str):
        if re.fullmatch(r"[0-9a-f]{40}", data):
            return "<hash>"
        if re.fullmatch(re.escape(today) + r"T\d\d:\d\d:\d\d", data):
            return "<clock>"
        if data == today:
            return "<today>"
    return data


def read_json(path):
    """Return a state file's data, with the real clock and commit hashes hidden."""
    return hide_clock(guards.load_json(path, None))


def tick_boxes(path, *ids):
    """Tick the boxes with these ids in a digest or review note."""
    text = path.read_text(encoding="utf-8")
    for item_id in ids:
        text = "\n".join(line.replace("- [ ]", "- [x]", 1) if line.endswith(f"^{item_id}") else line
                         for line in text.splitlines()) + "\n"
    path.write_text(text, encoding="utf-8")


def check(name, actual):
    """Fail unless the result equals tests/dream/golden/pin_<name>.json, key order included.

    A missing file is written and the test fails, so a lost file never passes silently.
    """
    path = GOLDEN / f"pin_{name}.json"
    text = json.dumps(actual, indent=1, ensure_ascii=False, default=str) + "\n"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
        raise AssertionError(f"{path.name} didn't exist, so it was written; run the test again")
    saved = path.read_text(encoding="utf-8")
    assert json.loads(text) == json.loads(saved)
    assert text == saved, "same values, but a stored key moved"


# --- the night ------------------------------------------------------------------------------

def test_a_copy_run_writes_these_lines_and_files(settings, fake, capsys):
    """Check a copy run writes exactly these log lines and files."""
    claude = fake(answer())
    assert night.run(settings, on_copy=True, runner=claude, now=NOW) == 0
    copy = guards.dream_root(settings.state) / "vault-copy"
    vault_state_dir = guards.vault_state_dir(settings.state, copy, settings.vault)
    lines = night_log(settings, copy=copy)
    echoed = [clean(STAMP.sub("", line), copy=copy, vault=settings.vault, state=settings.state)
              for line in capsys.readouterr().out.splitlines()]
    rehearsed = read_json(guards.dream_root(settings.state) / "rehearsed.json")
    check("copy_run", {
        "lines": lines,
        "echoed": echoed == lines,
        "digest": (copy / "0 Inbox" / f"digest {DAY}.md").read_text(encoding="utf-8"),
        "state": read_json(vault_state_dir / "state.json"),
        "sidecar": read_json(vault_state_dir / "proposals" / f"{DAY}.json"),
        "spend": read_json(guards.dream_root(settings.state) / "spend.json"),
        "rehearsed": {key: value for key, value in rehearsed.items()
                      if key in ("ok", "when", "dirty")},
        "prompt": clean(claude.calls[0][1], copy=copy, vault=settings.vault, state=settings.state),
    })


def test_a_real_night_applies_a_tick_then_has_nothing_new(settings, fake):
    """Check a real night applies a tick, then has nothing new on the next run."""
    guards.mark_rehearsed(settings.state, settings.vault, "x")
    assert night.run(settings, runner=fake(answer()), now=NOW) == 0
    path = settings.vault / "0 Inbox" / f"digest {DAY}.md"
    tick_boxes(path, "p01")
    later = NOW + datetime.timedelta(days=1)
    assert night.run(settings, runner=fake(), now=later) == 0
    assert night.run(settings, runner=fake(), now=later + datetime.timedelta(hours=1)) == 0
    sidecar = read_json(guards.dream_root(settings.state) / "proposals" / f"{DAY}.json")
    check("real_nights", {
        "lines": night_log(settings),
        "sidecar": sidecar,
        "tomatoes": (settings.vault / TOMATOES).read_text(encoding="utf-8"),
        "applies": read_json(guards.dream_root(settings.state) / "applies.json"),
        "state": read_json(guards.dream_root(settings.state) / "state.json"),
    })


def test_a_dry_run_prints_the_digest_and_writes_nothing(settings, fake, capsys):
    """Check a dry run prints the digest and writes nothing."""
    assert night.run(settings, dry_run=True, runner=fake(answer()), now=NOW) == 0
    shown = [clean(STAMP.sub("", line), vault=settings.vault, state=settings.state)
             for line in capsys.readouterr().out.splitlines()]
    check(
        "dry_run",
        {
            "lines": night_log(settings),
            "stdout": shown,
            "files": sorted(
                path.relative_to(settings.vault).as_posix()
                for path in settings.vault.rglob("*")
                if path.is_file()
            ),
            "state": read_json(guards.dream_root(settings.state) / "state.json"),
        },
    )


def test_a_call_that_fails_after_one_worked_ends_the_night_with_1(settings, fake, monkeypatch):
    """Check a call that fails after one worked ends the night with exit code 1."""
    guards.mark_rehearsed(settings.state, settings.vault, "x")
    real_pack = collect.pack
    monkeypatch.setattr(night.collect, "pack", lambda pieces: real_pack(pieces, max_call=1))
    write(settings.vault, "0 Inbox/win/second.md", "Water the tomatoes at dawn.\n")
    claude = fake(answer(),
                  {"type": "result", "subtype": "error_during_execution", "is_error": True,
                              "total_cost_usd": 0.02})
    assert night.run(settings, runner=claude, now=NOW) == 1
    check("failed_second_call", {
        "lines": night_log(settings),
        "state": read_json(guards.dream_root(settings.state) / "state.json"),
        "spend": read_json(guards.dream_root(settings.state) / "spend.json"),
        "digest_exists": (settings.vault / "0 Inbox" / f"digest {DAY}.md").exists(),
    })


def test_a_night_where_no_call_worked_writes_no_digest(settings, fake):
    """Check a night where no call worked writes no digest."""
    guards.mark_rehearsed(settings.state, settings.vault, "x")
    broken = {"type": "result", "subtype": "error_during_execution", "is_error": True,
              "total_cost_usd": 0.02}
    assert night.run(settings, runner=fake(broken), now=NOW) == 1
    check("no_call_worked", {
        "lines": night_log(settings),
        "state": read_json(guards.dream_root(settings.state) / "state.json"),
        "digest_exists": (settings.vault / "0 Inbox" / f"digest {DAY}.md").exists(),
    })


def test_a_night_with_a_small_cap_waits_for_the_rest(settings, fake, monkeypatch):
    """Check a night with a small cap waits for the rest, and matches its golden file."""
    guards.mark_rehearsed(settings.state, settings.vault, "x")
    real_pack = collect.pack
    monkeypatch.setattr(night.collect, "pack", lambda pieces: real_pack(pieces, max_call=1))
    assert night.run(settings, runner=fake(answer(), cost=0.2), cap_usd=0.30, now=NOW) == 0
    check("small_cap", {
        "lines": night_log(settings),
        "state": read_json(guards.dream_root(settings.state) / "state.json"),
        "digest": (settings.vault / "0 Inbox" / f"digest {DAY}.md").read_text(encoding="utf-8"),
    })


def test_a_night_with_nothing_to_read_moves_the_watermark(settings, fake):
    """Check a night with nothing to read still moves the watermark."""
    guards.mark_rehearsed(settings.state, settings.vault, "x")
    (settings.vault / CHAT_REL).unlink()
    (settings.vault / INBOX_REL).unlink()
    assert night.run(settings, runner=fake(), now=NOW) == 0
    check("nothing_to_read", {
        "lines": night_log(settings),
        "state": read_json(guards.dream_root(settings.state) / "state.json"),
    })


def test_a_stop_file_made_during_the_calls_refuses_the_night(settings, fake):
    """Check a STOP file made during the calls refuses the night."""
    guards.mark_rehearsed(settings.state, settings.vault, "x")
    stop = guards.dream_root(settings.state) / "STOP"

    def make_stop(args, stdin_text, cwd):
        """Make the STOP file, then answer like the fake."""
        stop.parent.mkdir(parents=True, exist_ok=True)
        stop.write_text("stop", encoding="utf-8")
        return fake(answer())(args, stdin_text, cwd)

    assert night.run(settings, runner=make_stop, now=NOW) == 2
    check("stop_during_calls", {
        "lines": night_log(settings),
        "digest_exists": (settings.vault / "0 Inbox" / f"digest {DAY}.md").exists(),
        "state": read_json(guards.dream_root(settings.state) / "state.json"),
    })


def test_a_night_on_a_day_that_doesnt_propose_only_applies(settings, fake):
    """Check a night on a day that doesn't propose only applies the ticks."""
    import dataclasses
    guards.mark_rehearsed(settings.state, settings.vault, "x")
    other_day = dataclasses.replace(settings, dream_propose_days="sun")
    assert night.run(other_day, runner=fake(), now=NOW) == 0
    assert night.run(other_day, runner=fake(), do_apply=False, now=NOW) == 0
    check("not_a_propose_day", night_log(settings))


def test_a_bad_cap_and_first_days_value_warn_and_fall_back(settings, fake):
    """Check a night with a bad cap, first-days and propose-days setting logs these lines."""
    import dataclasses
    guards.mark_rehearsed(settings.state, settings.vault, "x")
    odd = dataclasses.replace(settings, dream_cap_usd="lots", dream_first_days="soon",
                              dream_propose_days="someday")
    assert night.run(odd, runner=fake(answer()), now=NOW) == 0
    check("bad_settings", night_log(settings))


def test_the_rehearsal_gate_and_the_machine_guard_refuse_with_these_lines(settings, fake):
    """Check the rehearsal gate and the machine guard refuse with exactly these lines."""
    assert night.run(settings, runner=fake(), now=NOW) == 2
    mac = dataclasses_replace(settings, machine="mac")
    assert night.run(mac, runner=fake(), now=NOW) == 2
    assert night.run(settings, vault=settings.vault / "nowhere", runner=fake(), now=NOW) == 2
    check("refusals", night_log(settings, nowhere=settings.vault / "nowhere"))


def dataclasses_replace(settings, **changes):
    """Return the settings with some fields changed."""
    import dataclasses
    return dataclasses.replace(settings, **changes)


def test_a_failed_apply_stops_the_night_with_1(settings, fake, monkeypatch):
    """Check a failed apply stops the night with exit code 1."""
    guards.mark_rehearsed(settings.state, settings.vault, "x")

    def broken(*args, **kwargs):
        """Raise the error a broken apply would."""
        raise RuntimeError("boom")

    monkeypatch.setattr(night.apply, "apply_ticked", broken)
    assert night.run(settings, runner=fake(answer()), now=NOW) == 1
    check("apply_failed", night_log(settings))


# --- apply ----------------------------------------------------------------------------------

@pytest.fixture
def home(settings, monkeypatch):
    """Point dream.apply's command line at the made-up vault and state."""
    monkeypatch.setenv("BONSAI_VAULT", str(settings.vault))
    monkeypatch.setenv("BONSAI_STATE", str(settings.state))
    monkeypatch.setenv("BONSAI_MACHINE", "win")
    return settings


def write_digest(vault_root, state):
    """Write a digest with one proposal of every kind, and a second flag that will fail."""
    items = [
        {"action": "add", "target": "1 Projects/Garden/memory/tomatoes.md",
         "reason": "picked a spot",
         "sources": [INBOX_REL], "links": ["garden idea"], "visibility": "private",
         "name": "tomatoes",
         "description": "where the tomatoes go", "type": "project", "date": "2026-11-12",
         "text": "Tomatoes go along the south fence."},
        {"action": "profile", "target": "2 Areas/Profile/likes-ramen.md", "reason": "said it twice",
         "sources": ["c.md"], "links": ["ramen chat", "garden idea"], "visibility": "private",
         "name": "likes-ramen", "description": "food", "type": "user", "date": "2026-11-10",
         "text": "The user likes ramen."},
        {"action": "merge", "target": MEMORY_REL, "reason": "adds a time", "sources": ["c.md"],
         "links": ["x"], "visibility": "private", "text": "Water before 07:00 in summer."},
        {"action": "move", "target": INBOX_REL, "reason": "belongs with the garden",
         "sources": ["c.md"],
         "links": ["garden idea"], "visibility": "private", "move_to": "1 Projects/Garden/"},
        {"action": "flag", "target": MEMORY_REL, "reason": "times disagree", "sources": ["c.md"],
         "links": ["x"], "visibility": "private",
         "text": "The note says 08:00, the chat says 06:00."},
        {"action": "merge", "target": "1 Projects/Garden/memory/gone.md", "reason": "stale",
         "sources": ["c.md"], "links": ["x"], "visibility": "private", "text": "Nothing."},
        {"action": "add", "target": MEMORY_REL, "reason": "again", "sources": ["c.md"],
         "links": ["x"],
         "visibility": "private", "name": "water-in-the-morning", "description": "d",
         "type": "project",
         "date": "2026-11-12", "text": "Twice."},
    ]
    path, _ = digest.write(vault_root, guards.dream_root(state),
                           digest.DigestRun(DAY, "03:00", items, [], [], "Stats."))
    return path


def test_the_apply_command_writes_these_lines_and_records(home, capsys):
    """Check the apply command writes exactly these lines and records."""
    path = write_digest(home.vault, home.state)
    tick_boxes(path, "p01", "p02", "p03", "p04", "p05", "p06", "p07")
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("- [x] flag", "  - [x] flag", 1), encoding="utf-8")
    capsys.readouterr()
    assert apply.main(["--vault", str(home.vault)]) == 0
    state_dir = guards.dream_root(home.state)
    check("apply_command", {
        "lines": night_log(home),
        "sidecar": read_json(state_dir / "proposals" / f"{DAY}.json"),
        "applies": read_json(state_dir / "applies.json"),
        "index": (home.vault / "Index.md").exists(),
        "memory": clean((home.vault / MEMORY_REL).read_text(encoding="utf-8")),
        "moved": (home.vault / "1 Projects/Garden/garden idea.md").exists(),
    })


def test_the_apply_command_with_dry_run_and_with_nothing_ticked(home):
    """Check the apply command with --dry-run and with nothing ticked."""
    path = write_digest(home.vault, home.state)
    assert apply.main(["--vault", str(home.vault)]) == 0
    tick_boxes(path, "p01", "p04")
    assert apply.main(["--vault", str(home.vault), "--dry-run"]) == 0
    check("apply_dry_and_idle", night_log(home))


def test_the_undo_command_puts_back_what_apply_changed(home):
    """Check the undo command puts back what apply changed."""
    path = write_digest(home.vault, home.state)
    tick_boxes(path, "p01", "p02", "p03", "p04")
    assert apply.main(["--vault", str(home.vault)]) == 0
    (home.vault / MEMORY_REL).write_text("Edited by hand since.\n", encoding="utf-8")
    assert apply.main(["--vault", str(home.vault), "--undo"]) == 0
    assert apply.main(["--vault", str(home.vault), "--undo"]) == 0
    state_dir = guards.dream_root(home.state)
    check("undo_command", {
        "lines": night_log(home),
        "applies": read_json(state_dir / "applies.json"),
        "sidecar": read_json(state_dir / "proposals" / f"{DAY}.json"),
        "tomatoes_gone": not (home.vault / "1 Projects/Garden/memory/tomatoes.md").exists(),
        "inbox_back": (home.vault / INBOX_REL).exists(),
        "memory": (home.vault / MEMORY_REL).read_text(encoding="utf-8"),
    })


def test_the_apply_command_refuses_while_a_stop_file_is_there(home):
    """Check the apply command refuses while a STOP file is there."""
    write_digest(home.vault, home.state)
    stop = guards.dream_root(home.state) / "STOP"
    stop.parent.mkdir(parents=True, exist_ok=True)
    stop.write_text("stop", encoding="utf-8")
    assert apply.main(["--vault", str(home.vault)]) == 2
    check("apply_refused", night_log(home))


# --- reading and proposing ------------------------------------------------------------------

def pieces_of(vault_root, seen=None, **kwargs):
    """Return the collect pieces as plain tuples, so a test can compare them."""
    history = []
    pieces = collect.collect(
        vault_root, seen if seen is not None else {}, history=history, **kwargs
    )
    return {
        "pieces": [(piece.note_path, piece.kind, piece.title, piece.link, piece.visibility,
                    piece.date.replace(datetime.date.today().isoformat(), "<today>"),
                    piece.hash, piece.text, piece.turns, piece.turns_total, piece.key)
                   for piece in pieces],
        "history": history,
    }


def test_collect_makes_these_pieces(vault_root):
    """Check collect makes exactly these pieces, batches and seen marks."""
    write(vault_root, CHAT_REL,
          chat_note("ramen in sapporo",
                    [(f"question {number}", "a" * 300) for number in range(1, 7)],
                                          updated="2026-11-17"))
    write(vault_root, chat_rel("2026-11-01 old (Old00001)"),
          chat_note("old chat", [("hello", "hi")], updated="2026-10-01", captured="2026-11-17"))
    write(vault_root, chat_rel("2026-11-02 plain (Plain001)"), "just text, no turns\n")
    write(vault_root, "0 Inbox/mac/from the mac.md", "A note from the Mac.\n")
    write(vault_root, "0 Inbox/win/draft.md", "---\nstatus: draft\n---\nnot yet\n")
    seen = {CHAT_REL: {"hash": "stale", "turns_done": 2, "turns_total": 6}}
    check("collect", {
        "all": pieces_of(vault_root, dict(seen), max_piece=900),
        "windowed": pieces_of(vault_root, {}, since="2026-11-15"),
        "packed": [[(piece.key, piece.note_path, piece.turns) for piece in batch.pieces]
                   for batch in collect.pack(collect.collect(vault_root, {}, max_piece=900), 1_500,
                                             2_500)[0]],
        "left": [(piece.note_path, piece.turns) for piece in
                 collect.pack(collect.collect(vault_root, {}, max_piece=900), 1_500, 2_500)[1]],
        "marked": collect.mark_seen({}, collect.collect(vault_root, {}, max_piece=900)),
    })


def test_collect_lists_the_existing_notes_and_the_homes(vault_root):
    """Check collect lists exactly these existing notes and homes."""
    write(vault_root, "2 Areas/Food/ramen.md",
          "---\nname: ramen\ntype: user\ndescription: noodles\n---\n"
          "The user likes   ramen\nwith eggs.\n")
    write(vault_root, "1 Projects/Garden/notes.md", "not memory\n")
    (vault_root / "1 Projects" / ".hidden").mkdir()
    check("existing_and_homes", {
        "notes": collect.existing_notes(vault_root),
        "limited": [note["rel"] for note in collect.existing_notes(vault_root, limit=1)],
        "homes": collect.homes(vault_root),
    })


def batch_and_existing(vault_root):
    """Return the vault's one batch of pieces and its existing notes."""
    batches, _ = collect.pack(collect.collect(vault_root, {}))
    return batches[0], collect.existing_notes(vault_root)


def test_the_proposal_prompt_is_exactly_this(vault_root):
    """Check the proposal prompt is exactly this text."""
    batch, existing = batch_and_existing(vault_root)
    prompt = propose.build_prompt(batch,
                                  propose.ProposalContext(vault_root, existing,
                                                          collect.homes(vault_root), DAY, "mac"))
    empty = propose.build_prompt(batch,
                                 propose.ProposalContext(vault_root, [], ["2 Areas/Profile/"], DAY))
    check("propose_prompt", {
        "prompt": clean(prompt, vault=vault_root),
        "empty_existing": clean(empty, vault=vault_root),
        "instructions": propose.INSTRUCTIONS,
        "rules": propose.WRITING_RULES,
        "reword_intro": propose.REWORD_INTRO,
        "system": propose.SYSTEM_PROMPT,
        "schema": propose.SCHEMA,
        "reword_schema": propose.REWORD_SCHEMA,
    })


def make_proposal(action, target, sources=("S1",), **fields):
    """Return one proposal the way the model gives it."""
    return {"action": action, "target": target, "reason": "a reason", "sources": list(sources),
            **fields}


def test_validate_gives_these_proposals_and_these_rejection_lines(vault_root):
    """Check validate gives exactly these proposals and rejection lines."""
    write(vault_root, "0 Inbox/mac/theirs.md", "A note in the other inbox.\n")
    write(vault_root, "1 Projects/Garden/memory/public-note.md",
          "---\nname: public-note\nvisibility: public\n---\nOpen.\n")
    batch, existing = batch_and_existing(vault_root)
    keys = {piece.note_path: piece.key for piece in batch.pieces}
    inbox_key, chat_key = keys[INBOX_REL], keys[CHAT_REL]
    add_fields = {"description": "where it goes", "type": "project", "date": "2026-11-12",
                  "text": "Tomatoes go along the south fence."}
    items = [
        make_proposal("add", TOMATOES, [inbox_key, chat_key, inbox_key, "S99"], **add_fields),
        make_proposal("profile", "2 Areas/Food/likes-ramen.md", [chat_key],
                      **{**add_fields, "date": "bad"}),
        make_proposal("add", "1 Projects/Garden/memory/Bad Name.md", **add_fields),
        make_proposal("add", "3 Resources/x/not-a-home.md", **add_fields),
        make_proposal("add", MEMORY_REL, **add_fields),
        make_proposal("add", TOMATOES, **{**add_fields, "type": "odd"}),
        make_proposal("add", TOMATOES, **{**add_fields, "description": ""}),
        make_proposal("add", "1 Projects/Garden/memory/con.md", **add_fields),
        make_proposal("delete", MEMORY_REL),
        make_proposal("add", TOMATOES, ["S99"], **add_fields),
        make_proposal("add", "no-extension", **add_fields),
        {**make_proposal("add", TOMATOES, **add_fields), "reason": " "},
        make_proposal("merge", MEMORY_REL, [inbox_key], text="Water early."),
        make_proposal("merge", MEMORY_REL, [inbox_key], text=""),
        make_proposal("merge", "1 Projects/Garden/memory/public-note.md", [inbox_key],
                      text="More."),
        make_proposal("merge", "1 Projects/Garden/memory/nope.md", text="More."),
        make_proposal("flag", MEMORY_REL, [inbox_key], text="They disagree " + chr(0x2014)
                      + " check | it."),
        make_proposal("flag", MEMORY_REL, [inbox_key], text=""),
        make_proposal("move", INBOX_REL, [inbox_key], move_to="1 Projects/Garden"),
        make_proposal("move", "0 Inbox/mac/theirs.md", [inbox_key], move_to="2 Areas/Food/"),
        make_proposal("move", INBOX_REL, [inbox_key], move_to="0 Inbox/mac/"),
        make_proposal("move", INBOX_REL, [inbox_key], move_to="1 Projects/Garden/memory/",
                      reason="r"),
        make_proposal("move", "3 Resources/chats/x.md", [inbox_key], move_to="2 Areas/"),
        make_proposal("move", MEMORY_REL, [inbox_key], move_to="1 Projects/Garden/memory"),
        make_proposal("move", INBOX_REL, [inbox_key], move_to="0 Inbox/win/"),
        make_proposal("move", "1 Projects/Garden/memory/public-note.md", [inbox_key],
                      move_to="9 Nowhere/"),
    ]
    accepted, rejected = propose.validate({"proposals": items}, batch,
                                          propose.ProposalContext(vault_root, existing, [], DAY))
    check("validate", {"accepted": accepted, "rejected": rejected,
                       "empty": propose.validate({}, batch,
                                                 propose.ProposalContext(vault_root, existing, [],
                                                                         DAY))})


def test_validate_traces_a_quote_to_its_chat_with_the_words_given(vault_root):
    """Check validate traces a quote to its chat with the words given."""
    batch, existing = batch_and_existing(vault_root)
    from dream import quotes
    words = quotes.OwnWords(vault_root)
    keys = {piece.note_path: piece.key for piece in batch.pieces}
    quoted = make_proposal("add", TOMATOES, [keys[CHAT_REL]], description="d", type="project",
                           date="2026-11-12",
                           text='The user asked "question 1 '
                                'qqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqq".')
    accepted, rejected = propose.validate(
        {"proposals": [quoted]},
        batch,
        propose.ProposalContext(vault_root, existing, [], DAY, "win"),
        words,
    )
    check("validate_with_words", {"accepted": accepted, "rejected": rejected})


def test_propose_logs_these_lines_and_returns_this(vault_root, state, fake):
    """Check propose logs exactly these lines and returns exactly this."""
    claude = fake(
        {"proposals": [make_proposal("add", TOMATOES, ["S1"], description="d", type="project",
                                     date="2026-11-12",
                            text="Tomatoes go along the south fence and might stay.")]},
        {"proposals": []},
        {"items": [{"id": "0", "reason": "picked a spot", "description": "where it goes",
                    "text": "Tomatoes go along the south fence."}]})
    batches, _ = collect.pack(collect.collect(vault_root, {}), max_call=1)
    lines = []
    budget = guards.Budget(state, DAY, 1.0)
    result = propose.propose(batches,
                             propose.ProposalContext(vault_root, collect.existing_notes(vault_root),
                                                     collect.homes(vault_root), DAY),
                             propose.ModelCalls(budget, state / "work", claude),
                             taken={("add", "nothing")}, log=lines.append)
    check("propose", {
        "lines": [clean(line, vault=vault_root) for line in lines],
        "result": {key: (value if key != "read" else [piece.note_path for piece in value])
                   for key, value in result.items()},
        "stdin_lengths": [len(call[1]) for call in claude.calls],
        "reword_prompt": claude.calls[-1][1],
        "spent": budget.spent(),
    })


def test_propose_stops_at_a_failed_call_and_at_the_cap(vault_root, state, fake):
    """Check propose stops at a failed call and at the cap."""
    batches, _ = collect.pack(collect.collect(vault_root, {}), max_call=1)
    broken = {"type": "result", "subtype": "error_during_execution", "is_error": True,
              "total_cost_usd": 0.02}
    lines = []
    result = propose.propose(
        batches,
        propose.ProposalContext(vault_root, [], ["2 Areas/Profile/"], DAY),
        propose.ModelCalls(guards.Budget(state, DAY, 1.0), state / "work", fake(broken)),
        log=lines.append,
    )
    capped = []
    result_capped = propose.propose(
        batches,
        propose.ProposalContext(vault_root, [], ["2 Areas/Profile/"], DAY),
        propose.ModelCalls(guards.Budget(state, "other", 0.02), state / "work", fake()),
        log=capped.append,
    )
    check("propose_stops", {"lines": lines, "error": result["error"], "capped_lines": capped,
                            "capped": result_capped["capped"], "cost": result["cost"]})


def test_reword_sends_this_prompt_and_holds_what_still_breaks(vault_root, state, fake):
    """Check the reword pass sends exactly this prompt and holds what still breaks a rule."""
    proposals = [
        {"action": "add", "target": TOMATOES, "reason": "it seems right",
         "description": "maybe here",
         "text": "The user has half the beds.", "sources": ["a"], "links": ["a"],
         "visibility": "private"},
        {"action": "flag", "target": MEMORY_REL, "reason": "fine", "text": "A clean text.",
         "sources": ["a"], "links": ["a"], "visibility": "private"},
        {"action": "merge", "target": MEMORY_REL, "reason": "likely stale", "text": "Water early.",
         "sources": ["a"], "links": ["a"], "visibility": "private"},
    ]
    answers = {"items": [{"id": "0", "reason": "picked a spot", "description": "where it goes",
                          "text": "The user has most of the beds."},
                         {"id": "1", "reason": "still probably stale", "description": "",
                          "text": ""}]}
    claude = fake(answers)
    good, still, cost = propose.reword(proposals,
                                       propose.ModelCalls(guards.Budget(state, DAY, 1.0),
                                                          state / "work", claude))
    check("reword", {"good": good, "still": still, "cost": cost, "prompt": claude.calls[0][1]})
    clean_ones = [{"action": "flag", "target": MEMORY_REL, "reason": "fine", "text": "Clean."}]
    check("reword_nothing_to_do", propose.reword(clean_ones,
                                                 propose.ModelCalls(guards.Budget(state, DAY, 1.0),
                                                                    state / "work", fake())))


def test_reword_survives_a_failed_call(vault_root, state, fake):
    """Check the reword pass survives a failed call."""
    broken = {"type": "result", "subtype": "error_during_execution", "is_error": True,
              "total_cost_usd": 0.02}
    proposals = [{"action": "flag", "target": MEMORY_REL, "reason": "probably", "text": "A text."}]
    good, still, cost = propose.reword(proposals,
                                       propose.ModelCalls(guards.Budget(state, DAY, 1.0),
                                                          state / "work", fake(broken)))
    check("reword_failed", {"good": good, "still": still, "cost": cost})


# --- the digest -----------------------------------------------------------------------------

def test_the_digest_text_and_sidecar_are_exactly_this(vault_root, state):
    """Check the digest text and sidecar are exactly this."""
    items = json.loads(json.dumps(write_items()))
    held = [{"action": "add", "target": "2 Areas/Food/a|b.md", "reason": "r",
             "held": ["hedging: \"maybe\""],
             "links": ["x"], "sources": ["c"], "visibility": "private"}]
    mismatched = [("2026-11-17", "p01")]
    read = [{"link": "garden idea", "turns": None}, {"link": "ramen chat", "turns": [2, 4]}]
    path, body = digest.write(vault_root, state,
                              digest.DigestRun(DAY, "03:00", items[:5], held, read, "Stats line.",
                                               mismatched=mismatched))
    _, second = digest.write(vault_root, state,
                             digest.DigestRun(DAY, "05:00", items[5:], [], [], "Second stats."))
    nothing = digest.write(vault_root, state,
                           digest.DigestRun("2026-11-19", "03:00", items[:1], [], [], "Stats."),
                           dry_run=True)
    side = digest.sidecar_path(state, DAY)
    check("digest", {
        "path": clean(str(path), vault=vault_root),
        "body": body, "second": second,
        "note": (vault_root / digest.digest_rel(DAY)).read_text(encoding="utf-8"),
        "sidecar": read_json(side), "dry_run": (nothing[0], nothing[1]),
        "pending": sorted(digest.pending_keys(state)),
    })


def write_items():
    """Return a proposal of each kind, with a line break in one target and a banned word in one."""
    base = {"sources": ["c.md"], "links": ["x"], "visibility": "private"}
    return [
        {**base, "action": "add", "target": "1 Projects/Garden/memory/tomatoes.md",
         "reason": "picked",
         "name": "tomatoes", "description": "where", "type": "project", "date": "2026-11-12",
         "text": "Line one.\nLine two."},
        {**base, "action": "profile", "target": "2 Areas/Profile/likes-ramen.md",
         "reason": "said twice",
         "name": "likes-ramen", "description": "food", "type": "user", "date": "2026-11-10",
         "text": "Ramen."},
        {**base, "action": "merge", "target": MEMORY_REL, "reason": "adds", "text": "Water early."},
        {**base, "action": "move", "target": INBOX_REL, "reason": "moves",
         "move_to": "1 Projects/Garden/"},
        {**base, "action": "flag", "target": MEMORY_REL, "reason": "clash",
         "text": "They disagree."},
        {**base, "action": "add", "target": "2 Areas/Food/new\nline.md", "reason": "r", "name": "n",
         "description": "d", "type": "user", "date": "2026-11-10", "text": "t"},
        {**base, "action": "flag", "target": MEMORY_REL, "reason": "maybe later",
         "text": "Banned word."},
    ]



# --- the failure branches the first pins don't reach ----------------------------------------

def boom(*args, **kwargs):
    """Fail the way a broken disk or git would."""
    raise RuntimeError("boom")


def test_a_copy_run_says_so_when_git_cannot_tell_which_code_it_ran(settings, fake, monkeypatch):
    """Check a copy run says so when git can't tell which code it ran."""
    def no_git(*args):
        """Fail the way a missing git would."""
        raise guards.GitError("git didn't run: OSError")

    monkeypatch.setattr(guards, "code_state", no_git)
    assert night.run(settings, on_copy=True, runner=fake(answer()), now=NOW) == 0
    copy = guards.dream_root(settings.state) / "vault-copy"
    rehearsed = read_json(guards.dream_root(settings.state) / "rehearsed.json")
    rehearsed.pop("copy")
    check("copy_run_git_error", {"lines": night_log(settings, copy=copy), "rehearsed": rehearsed})


def test_a_copy_run_with_uncommitted_dream_changes_opens_no_gate(settings, fake, monkeypatch):
    """Check a copy run with uncommitted dream changes opens no gate."""
    monkeypatch.setattr(guards, "code_state",
                        lambda: {"commit": "abcdef0123456789", "dirty": ["dream/night.py"]})
    assert night.run(settings, on_copy=True, runner=fake(answer()), now=NOW) == 0
    copy = guards.dream_root(settings.state) / "vault-copy"
    rehearsed = read_json(guards.dream_root(settings.state) / "rehearsed.json")
    rehearsed.pop("copy")
    check("copy_run_dirty", {"lines": night_log(settings, copy=copy), "rehearsed": rehearsed,
                             "gate": guards.rehearsal_problem(settings.state)})


def apply_two(home):
    """Write a digest, tick a new note and a move, and return the state folder."""
    path = write_digest(home.vault, home.state)
    tick_boxes(path, "p01", "p04")
    return guards.dream_root(home.state)


def test_apply_logs_each_thing_that_fails_around_the_changes(home, monkeypatch):
    """Check apply logs each step that fails around its changes."""
    state_dir = apply_two(home)
    monkeypatch.setattr("vault.index.write", boom)
    monkeypatch.setattr(apply, "_mark", boom)
    real_commit = apply.Snapshot.commit

    def commit(self, message):
        """Fail the commit that comes after the apply."""
        if message.startswith("after apply"):
            raise RuntimeError("no after snapshot")
        return real_commit(self, message)

    monkeypatch.setattr(apply.Snapshot, "commit", commit)
    assert apply.main(["--vault", str(home.vault)]) == 0
    check("apply_failures",
          {"lines": night_log(home), "applies": read_json(state_dir / "applies.json"),
                             "sidecar": read_json(state_dir / "proposals" / f"{DAY}.json")})


def test_apply_logs_a_spelling_failure_and_keeps_the_paths(home, monkeypatch):
    """Check apply logs a spelling failure and keeps the changed paths."""
    state_dir = apply_two(home)
    monkeypatch.setattr(apply.Snapshot, "spelled", boom)
    assert apply.main(["--vault", str(home.vault)]) == 0
    check("apply_spelling_failure", {"lines": night_log(home),
                                     "applies": read_json(state_dir / "applies.json")})


def test_undo_logs_a_mark_that_cannot_be_written(home, monkeypatch):
    """Check undo logs a mark that can't be written."""
    state_dir = apply_two(home)
    assert apply.main(["--vault", str(home.vault)]) == 0
    monkeypatch.setattr(apply, "_mark", boom)
    assert apply.main(["--vault", str(home.vault), "--undo"]) == 0
    check("undo_mark_failure", {"lines": night_log(home),
                                "applies": read_json(state_dir / "applies.json")})


# --- more of the night's branches -------------------------------------------------------------

def test_a_failed_call_on_a_copy_run_opens_no_gate(settings, fake, monkeypatch):
    """Check a failed call on a copy run opens no gate."""
    real_pack = collect.pack
    monkeypatch.setattr(night.collect, "pack", lambda pieces: real_pack(pieces, max_call=1))
    broken = {"type": "result", "subtype": "error_during_execution", "is_error": True,
              "total_cost_usd": 0.02}
    assert night.run(settings, on_copy=True, runner=fake(answer(), broken), now=NOW) == 1
    copy = guards.dream_root(settings.state) / "vault-copy"
    check(
        "copy_run_failed_call",
        {
            "lines": night_log(settings, copy=copy),
            "rehearsed": (guards.dream_root(settings.state) / "rehearsed.json").exists(),
            "state": read_json(
                guards.vault_state_dir(settings.state, copy, settings.vault) / "state.json"
            ),
        },
    )


def test_a_night_counts_what_the_nightly_limit_and_a_failed_call_leave_unread(settings, fake,
                                                                              monkeypatch):
    """Check a night counts what the nightly limit and a failed call leave unread."""
    guards.mark_rehearsed(settings.state, settings.vault, "x")
    real_pack = collect.pack
    monkeypatch.setattr(night.collect, "pack",
                        lambda pieces: real_pack(pieces, max_call=1, max_night=700))
    for number in range(1, 4):
        write(settings.vault, f"0 Inbox/win/note {number}.md", f"Water bed {number} at dawn. "
              + "x" * 200)
    broken = {"type": "result", "subtype": "error_during_execution", "is_error": True,
              "total_cost_usd": 0.02}
    assert night.run(settings, runner=fake(answer(), broken), now=NOW) == 1
    check("limit_and_failed_call", {
        "lines": night_log(settings),
        "digest": (settings.vault / "0 Inbox" / f"digest {DAY}.md").read_text(encoding="utf-8"),
        "state": read_json(guards.dream_root(settings.state) / "state.json"),
    })


def test_a_night_names_each_older_chat_it_leaves_for_the_profile_spike(settings, fake):
    """Check a night names each older chat it leaves for the profile spike."""
    guards.mark_rehearsed(settings.state, settings.vault, "x")
    for number in (1, 2):
        write(settings.vault, chat_rel(f"2026-10-0{number} old chat {number} (Old0000{number})"),
              chat_note(f"old chat {number}", [("hello", "hi")], updated="2026-10-01",
                        captured="2026-11-17"))
    assert night.run(settings, runner=fake(answer()), now=NOW) == 0
    digest_path = settings.vault / "0 Inbox" / f"digest {DAY}.md"
    check("older_chats", {"lines": night_log(settings),
                          "digest": digest_path.read_text(encoding="utf-8")})


def test_collect_reads_only_the_turns_a_chat_gained_since_it_was_seen(vault_root):
    """Check collect reads only the turns a chat gained since it was seen."""
    hashed = collect.collect(vault_root, {})[0].hash
    seen_at = {
        "read to the end": {"hash": hashed, "turns_done": 3, "turns_total": 3},
        "changed after its last turn": {"hash": "stale", "turns_done": 3, "turns_total": 3},
        "grew by one turn": {"hash": "stale", "turns_done": 2, "turns_total": 2},
        "rewritten shorter": {"hash": "stale", "turns_done": 5, "turns_total": 5},
    }
    check(
        "collect_seen",
        {
            name: pieces_of(vault_root, {CHAT_REL: entry})["pieces"]
            for name, entry in seen_at.items()
        },
    )
