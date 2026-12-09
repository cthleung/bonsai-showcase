"""Check dream/propose.py and dream/digest.py on reworded quotes, the digest check and credentials.

Quotes the rewording pass adds get traced, the digest check covers only what a run writes, and the
credential rule sits after the quote exception. Every vault here is made up.
"""
from __future__ import annotations

import datetime

import pytest

from common.notes import render
from dream import collect, digest, guards, night, propose

from tests.dream.conftest import CHAT_REL, INBOX_REL, chat_note, chat_rel, write

DAY = "2026-11-18"
QUOTE = "i want the garden watered before eight, maybe earlier in july"
AGENT_NOTE = "0 Inbox/win/2026-11-17 how the user gardens.md"
GARDEN_CHAT = chat_rel("2026-11-16 watering plan (Ww000001)")


def _agent_batch(vault_root, you=QUOTE, answer="Sounds good.", visibility=None):
    """Write an agent's note and a chat that holds QUOTE, and return the note's batch.

    The note has no quote in it, and QUOTE is in the chat's You turn by default.
    """
    meta = {"title": "how the user gardens", "date": "2026-11-17", "source": "codex"}
    if visibility:
        meta["visibility"] = visibility
    write(vault_root, AGENT_NOTE, render(meta, "The user wants the garden watered early.\n"))
    write(vault_root, GARDEN_CHAT, chat_note("watering plan", [(you, answer)], updated="2026-11-16",
                                             message_count=1))
    batches, _ = collect.pack(
        [piece for piece in collect.collect(vault_root, {}) if piece.note_path == AGENT_NOTE]
    )
    return batches[0]


def _run(vault_root, state, fake, batch, *answers, existing=()):
    """Run propose on one batch with a fake claude, and return its result and the fake."""
    claude = fake(*answers)
    budget = guards.Budget(state, DAY, 1.0)
    result = propose.propose(
        [batch],
        propose.ProposalContext(vault_root, list(existing), collect.homes(vault_root), DAY),
        propose.ModelCalls(budget, state / "work", claude),
        log=lambda message: None,
    )
    return result, claude


def _water(text):
    """Return a made-up add proposal with this text."""
    return {"action": "add", "target": "1 Projects/Garden/memory/water-before-eight.md",
            "reason": "The user set a watering time", "sources": ["S1"],
            "description": "watering time",
            "type": "project", "date": "2026-11-17", "text": text}


def _reworded(prop, text):
    """Return the reword pass's answer for a proposal, with this text."""
    return {"items": [{"id": "0", "reason": prop["reason"],
                       "description": prop.get("description", "d"),
                       "text": text}]}


# "maybe" breaks a rule
FIRST = "The user wants the garden watered before eight, maybe earlier in july."
FIXED = f'The user said "{QUOTE}".'


# --- quotes added by the rewording pass get traced ------------------------------------

def test_a_quote_added_by_reword_is_traced_to_the_you_turn_it_came_from(vault_root, state, fake):
    """Check a quote the reword pass adds is traced to the You turn it came from."""
    batch = _agent_batch(vault_root)
    first = _water(FIRST)
    result, claude = _run(
        vault_root, state, fake, batch, {"proposals": [first]}, _reworded(first, FIXED)
    )
    assert len(claude.calls) == 2   # the batch call, then the wording pass
    assert not result["held"]
    [proposal] = result["proposals"]
    assert proposal["text"] == FIXED
    assert proposal["sources"] == [AGENT_NOTE, GARDEN_CHAT]
    assert proposal["traced"] == [GARDEN_CHAT]
    assert proposal["quoted"] == [QUOTE]


def test_a_merge_into_a_career_note_becomes_a_flag_once_reword_traces_a_private_chat(vault_root,
                                                                                     state, fake):
    """Check a merge into a career note becomes a flag once reword traces a private chat."""
    target = "2 Areas/Career/garden-hours.md"
    write(
        vault_root,
        target,
        render(
            {
                "name": "garden-hours",
                "description": "when the user gardens",
                "type": "user",
                "source": "author",
                "date": "2026-10-01",
                "visibility": "career",
            },
            "The user gardens in the morning.\n",
        ),
    )
    batch = _agent_batch(
        vault_root, visibility="career"
    )  # the chat stays private (conftest's default)
    assert batch.pieces[0].visibility == "career"
    first = {"action": "merge", "target": target, "reason": "The user set a watering time",
             "sources": ["S1"],
             "text": FIRST}
    result, _ = _run(
        vault_root,
        state,
        fake,
        batch,
        {"proposals": [first]},
        _reworded(first, FIXED),
        existing=collect.existing_notes(vault_root),
    )
    assert not result["held"]
    [proposal] = result["proposals"]
    assert proposal["action"] == "flag"
    assert proposal["visibility"] == "private"
    assert GARDEN_CHAT in proposal["sources"] and proposal["traced"] == [GARDEN_CHAT]
    assert proposal["reason"].endswith("(merge held: the note is career, the source is private)")


def test_the_same_merge_stays_a_merge_when_reword_adds_no_quote(vault_root, state, fake):
    """Check the same merge stays a merge when the reword pass adds no quote."""
    target = "2 Areas/Career/garden-hours.md"
    write(
        vault_root,
        target,
        render(
            {
                "name": "garden-hours",
                "description": "when the user gardens",
                "type": "user",
                "source": "author",
                "date": "2026-10-01",
                "visibility": "career",
            },
            "The user gardens in the morning.\n",
        ),
    )
    batch = _agent_batch(vault_root, visibility="career")
    first = {"action": "merge", "target": target, "reason": "The user set a watering time",
             "sources": ["S1"],
             "text": FIRST}
    result, _ = _run(vault_root, state, fake, batch, {"proposals": [first]},
                     _reworded(first, "The user wants the garden watered before eight."),
                     existing=collect.existing_notes(vault_root))
    [proposal] = result["proposals"]
    assert (
        proposal["action"] == "merge"
        and proposal["visibility"] == "career"
        and "traced" not in proposal
    )


def test_a_reworded_quote_found_only_in_an_ai_answer_stays_held(vault_root, state, fake):
    """Check a reworded quote found only in an AI answer stays held."""
    batch = _agent_batch(vault_root, you="when should I water", answer=QUOTE)
    first = _water(FIRST)
    result, _ = _run(
        vault_root, state, fake, batch, {"proposals": [first]}, _reworded(first, FIXED)
    )
    assert not result["proposals"]
    [proposal] = result["held"]
    assert proposal["sources"] == [AGENT_NOTE] and "traced" not in proposal


# --- the digest check covers only what this run writes --------------------------------

NOW = datetime.datetime(2026, 11, 18, 3, 0, 0)
TEAM_TURN = "my summer job is on the Data Pipeline Architecture team at a shop, starting in July"
TEAM_CHAT = chat_rel("2026-11-17 summer job offer (Kk000001)")


def _job(text):
    """Return a made-up profile proposal with this text."""
    return {"action": "profile", "target": "2 Areas/Profile/summer-job.md",
            "reason": "The user stated their summer job",
            "sources": ["S1"], "description": "The user has a summer job on a data team",
            "date": "2026-11-17",
            "text": text}


def test_a_same_day_copy_run_after_a_real_run_with_an_exempt_quote_writes_its_digest(
    settings, fake
):
    """Check a same-day copy run after a real run still writes its digest."""
    (settings.vault / CHAT_REL).unlink()
    (settings.vault / INBOX_REL).unlink()
    job_chat = chat_note("summer job offer", [(TEAM_TURN, "Nice.")], message_count=1)
    write(settings.vault, TEAM_CHAT, job_chat)
    guards.mark_rehearsed(settings.state, settings.vault, "x")
    ok = _job('The user is on the "Data Pipeline Architecture" team at a shop.')
    assert night.run(settings, runner=fake({"proposals": [ok]}), now=NOW) == 0
    real = (settings.vault / digest.digest_rel(DAY)).read_text(encoding="utf-8")
    assert '"Data Pipeline Architecture"' in real

    later = NOW.replace(hour=4)
    assert night.run(settings, on_copy=True, runner=fake({"proposals": []}), now=later) == 0
    copy = (guards.dream_root(settings.state) / "vault-copy" / digest.digest_rel(DAY)).read_text(
        encoding="utf-8"
    )
    assert '"Data Pipeline Architecture"' in copy   # the real run's section, copied over
    assert "# Run at 04:00" in copy                  # and the copy run's own section after it
    assert (settings.vault / digest.digest_rel(DAY)).read_text(encoding="utf-8") == real


def test_a_banned_word_typed_into_an_existing_digest_doesnt_stop_the_next_run(vault_root, state):
    """Check a banned word the user typed into a digest doesn't stop the next run."""
    stats = "Read 1 chat on 2026-11-18: 0 proposals. Cost $0.00."
    digest.write(vault_root, state, digest.DigestRun(DAY, "03:00", [], [], [], stats))
    path = vault_root / digest.digest_rel(DAY)
    path.write_text(path.read_text(encoding="utf-8") + "\nmaybe look at the garden one again\n",
                    encoding="utf-8")
    written, body = digest.write(
        vault_root, state, digest.DigestRun(DAY, "04:00", [], [], [], stats)
    )
    assert written == path
    assert "maybe look at the garden" in body and "# Run at 04:00" in body


def test_this_runs_own_section_is_still_checked(vault_root, state):
    """Check a run's own section of the digest still goes through the ban check."""
    digest.write(vault_root, state,
                 digest.DigestRun(DAY, "03:00", [], [], [], "Read 1 chat: 0 proposals."))
    with pytest.raises(ValueError, match="hedging"):
        digest.write(vault_root, state,
                     digest.DigestRun(DAY, "04:00", [], [], [], "Read 1 chat: maybe 0 proposals."))


# --- the credential line sits after the quote exception -------------------------------

def test_the_credential_rule_comes_after_the_quote_exception_and_still_covers_quotes():
    """Check the credential rule comes after the quote exception and still covers quotes."""
    lines = propose.WRITING_RULES.splitlines()
    exception = next(position for position, line in enumerate(lines) if "exception" in line)
    [cred] = [position for position, line in enumerate(lines) if "password" in line]
    assert cred > exception
    assert "not even" in lines[cred]
    assert "the wording rules above" in lines[exception]


def test_the_prompts_that_use_the_writing_rules_still_render(vault_root, state, fake):
    """Check the prompts that carry the writing rules still render with no stray braces."""
    # safe in str.format
    assert "{" not in propose.WRITING_RULES and "}" not in propose.WRITING_RULES
    batch = _agent_batch(vault_root)
    first = _water(FIRST)
    _, claude = _run(
        vault_root, state, fake, batch, {"proposals": [first]}, _reworded(first, FIXED)
    )
    batch_prompt, reword_prompt = (stdin for _, stdin, _ in claude.calls)
    assert propose.WRITING_RULES in batch_prompt and "{rules}" not in batch_prompt
    assert propose.WRITING_RULES in reword_prompt
