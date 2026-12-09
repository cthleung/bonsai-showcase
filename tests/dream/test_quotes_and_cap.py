"""Check the user's quotes are exempt from the writing rules, the cap holds and agent notes cite.

A fact from an agent's note also cites the chat its quote came from. Every note here is made up.
"""
import datetime
import json
import subprocess

import pytest

from common.notes import render
from dream import collect, digest, guards, night, propose, quotes
from tests.dream.conftest import chat_note, chat_rel, write

NOW = datetime.datetime(2026, 11, 18, 3, 0, 0)
OPEN_QUOTE, CLOSE_QUOTE = quotes.OPEN_QUOTE, quotes.CLOSE_QUOTE   # curly double quotes
DAY = "2026-11-18"


# --- 2. The user's quotes are exempt ---------------------------------------------------------

TEAM_TURN = ("i joined the Seed Library Architecture group at the community garden, "
             "starting in July")
TEAM_CHAT = chat_rel("2026-11-17 garden group (Kk000001)")


def group_vault(vault_root):
    """Write the garden group chat and return the one batch the collect step packs from it."""
    write(vault_root, TEAM_CHAT, chat_note("garden group", [
        (TEAM_TURN, "Great! In an architecture group you might plan the beds."),
    ]))
    batches, _ = collect.pack(
        [piece for piece in collect.collect(vault_root, {}) if piece.note_path == TEAM_CHAT]
    )
    return batches[0]


def group(text, description="The user joined a garden group"):
    """Return a made-up profile proposal about the garden group, with this text."""
    return {"action": "profile", "target": "2 Areas/Profile/garden-group.md",
            "reason": "The user stated their group",
            "sources": ["S1"], "description": description, "date": "2026-11-17", "text": text}


def run_propose(vault_root, state, fake, batch, *answers):
    """Run propose on one batch with a fake claude, and return its result and the fake."""
    claude = fake(*answers)
    budget = guards.Budget(state, DAY, 1.0)
    result = propose.propose(
        [batch],
        propose.ProposalContext(vault_root, [], collect.homes(vault_root), DAY),
        propose.ModelCalls(budget, state / "work", claude),
        log=lambda message: None,
    )
    return result, claude


def test_an_unquoted_group_name_from_user_is_still_held(vault_root, state, fake):
    """Check an unquoted group name with a banned word is held, even though the user wrote it."""
    # A group name with a banned word, copied from the user's turn without quote marks.
    batch = group_vault(vault_root)
    text = "The user is on the Seed Library Architecture group at the community garden."
    result, claude = run_propose(vault_root, state, fake, batch, {"proposals": [group(text)]},
                                 {"items": [{"id": "0", "reason": "The user stated their group",
                                          "description": "The user joined a garden group",
                                          "text": text}]})
    [held] = result["held"]
    assert held["held"] == ['banned word: "Architectur"'] and not result["proposals"]
    assert "exactly as written" in claude.calls[1][1], "the reword prompt says how to quote"


def test_the_same_name_in_quotes_from_user_passes_and_the_digest_is_written(
    vault_root, state, fake
):
    """Check the same name in quotes passes, and the digest that holds it gets written."""
    batch = group_vault(vault_root)
    text = 'The user is on the "Seed Library Architecture" group at the community garden.'
    result, claude = run_propose(vault_root, state, fake, batch, {"proposals": [group(text)]})
    [proposal] = result["proposals"]
    assert proposal["quoted"] == ["Seed Library Architecture"] and not result["held"]
    assert len(claude.calls) == 1, "nothing to reword"
    path, body = digest.write(vault_root, state,
                              digest.DigestRun(DAY, "03:00", result["proposals"], result["held"],
                                               [], "Read 1 chat."))
    assert '"Seed Library Architecture"' in body


def test_reword_can_fix_it_by_quoting_user(vault_root, state, fake):
    """Check the reword pass can fix a held proposal by quoting the user."""
    batch = group_vault(vault_root)
    result, _ = run_propose(vault_root, state, fake, batch,
                            {"proposals": [group("The user is on the Seed Library "
                                                 "Architecture group.")]},
                            {"items": [{"id": "0", "reason": "The user stated their group",
                                     "description": "The user joined a garden group",
                                     "text": "The user is on the " + OPEN_QUOTE
                                     + "seed library architecture" + CLOSE_QUOTE + " group."}]})
    [proposal] = result["proposals"]
    reworded = ("The user is on the " + OPEN_QUOTE + "seed library architecture" + CLOSE_QUOTE
                + " group.")
    assert proposal["text"] == reworded and not result["held"]


@pytest.mark.parametrize("text", [
    'The AI said "you might plan the beds".',            # only in the answer, not the user's turn
    # in no source at all: the model quoting itself
    'The user said "my hobby is architecture for gardens".',
])
def test_quotes_not_from_user_get_no_exemption(vault_root, state, fake, text):
    """Check a quote that isn't the user's own words gets no exemption."""
    batch = group_vault(vault_root)
    result, _ = run_propose(vault_root, state, fake, batch, {"proposals": [group(text)]},
                            {"items": [{"id": "0", "reason": "r", "description": "d",
                                        "text": text}]})
    assert not result["proposals"] and result["held"]


def test_user_quoting_an_answer_back_is_not_their_own_words():
    """Check a quote of an AI answer inside the user's turn doesn't count as their words."""
    body = ("## 1. You (2026-11-17)\n\n> In an architecture group you might plan the beds.\n\n"
            "what does that mean\n\n### AI Mode\n\nIt means plans.\n")
    words = quotes.you_turns(body)
    assert "what does that mean" in words and "architecture" not in words and "plans" not in words


def test_an_exempt_quote_from_an_earlier_run_does_not_stop_the_next_digest(vault_root, state, fake):
    """Check an exempt quote from an earlier run doesn't stop the next digest."""
    batch = group_vault(vault_root)
    result, _ = run_propose(vault_root, state, fake, batch,
                            {"proposals": [group('The user is on the "Seed Library '
                                                 'Architecture" group.')]})
    digest.write(vault_root, state,
                 digest.DigestRun(DAY, "03:00", result["proposals"], [], [], "Read 1 chat."))
    path, body = digest.write(vault_root, state,
                              digest.DigestRun(DAY, "04:00", [], [], [], "Read 0 chats."))
    assert body.count('"Seed Library Architecture"') == 1 and "# Run at 04:00" in body


def test_a_banned_word_outside_the_quote_is_still_caught(vault_root, state, fake):
    """Check a banned word outside the quote is still caught."""
    batch = group_vault(vault_root)
    text = 'The user is on the "Seed Library Architecture" group and might stay.'
    result, _ = run_propose(vault_root, state, fake, batch, {"proposals": [group(text)]},
                            {"items": [{"id": "0", "reason": "r", "description": "d",
                                        "text": text}]})
    [held] = result["held"]
    assert held["held"] == ['hedging: "might"']


@pytest.mark.parametrize("text", [
    # one word the user used somewhere: a scare quote
    'The user "might" move to the coast.',
    # The user wrote "structurally": not a whole word
    'The house "floor is structural" in their words.',
])
def test_one_word_quotes_and_word_pieces_get_no_exemption(vault_root, state, fake, text):
    """Check a one-word quote or a piece of a word gets no exemption."""
    note_path = chat_rel("2026-11-17 moving (Mm000001)")
    write(vault_root, note_path,
          chat_note("moving", [("i might move, the new floor is structurally sound", "Nice.")]))
    batches, _ = collect.pack(
        [
            piece
            for piece in collect.collect(vault_root, {})
            if piece.note_path == note_path
        ]
    )
    result, _ = run_propose(vault_root, state, fake, batches[0], {"proposals": [group(text)]},
                            {"items": [{"id": "0", "reason": "r", "description": "d",
                                        "text": text}]})
    assert not result["proposals"] and result["held"] and result["held"][0]["quoted"] == []


# --- 3. the cap holds -----------------------------------------------------------------------

def test_a_call_that_wont_fit_whats_left_is_never_started(state, fake):
    """Check a call that won't fit what's left of the cap is never started."""
    budget = guards.Budget(state, DAY, 0.50)
    budget.add(0.42)
    claude = fake({"proposals": []})
    prompt = "x" * 100_000   # about $0.26 by the estimate, with $0.08 left
    with pytest.raises(propose.CapReached, match="is left"):
        propose.call(prompt, propose.SCHEMA, budget, state, claude)
    assert claude.calls == [] and budget.spent() == pytest.approx(0.42)


def test_the_cli_gets_whats_left_rounded_down(state, fake):
    """Check the CLI gets what's left of the cap, rounded down."""
    budget = guards.Budget(state, DAY, 0.50)
    budget.add(0.4226)
    claude = fake({"proposals": []})
    propose.call("x", propose.SCHEMA, budget, state, claude)
    args = claude.calls[0][0]
    assert args[args.index("--max-budget-usd") + 1] == "0.07"


def test_below_the_floor_no_call_starts(state, fake):
    """Check no call starts when what's left is below the floor."""
    budget = guards.Budget(state, DAY, 0.50)
    budget.add(0.46)
    claude = fake({"proposals": []})
    with pytest.raises(propose.CapReached, match="cap is reached"):
        propose.call("x", propose.SCHEMA, budget, state, claude)
    assert claude.calls == []


def test_a_timeout_charges_what_the_call_was_allowed(state, monkeypatch):
    """Check a timeout charges the budget what the call was allowed."""
    monkeypatch.setenv("CLAUDE_CLI", "claude-for-tests")

    def too_slow(cmd, **options):
        """Raise a timeout the way subprocess.run does when the call runs too long."""
        raise subprocess.TimeoutExpired(cmd, options.get("timeout"))

    monkeypatch.setattr(propose.subprocess, "run", too_slow)
    budget = guards.Budget(state, DAY, 0.50)
    budget.add(0.10)
    with pytest.raises(propose.ProposeError, match="charged \\$0.40"):
        propose.call("x", propose.SCHEMA, budget, state / "work")
    assert budget.spent() == pytest.approx(0.50)


def test_no_claude_cli_charges_nothing(state, monkeypatch):
    """Check a missing claude CLI charges nothing."""
    monkeypatch.delenv("CLAUDE_CLI", raising=False)
    monkeypatch.setattr(propose.shutil, "which", lambda name: None)
    budget = guards.Budget(state, DAY, 0.50)
    with pytest.raises(propose.NotStarted, match="isn't on PATH"):
        propose.call("x", propose.SCHEMA, budget, state / "work")
    assert budget.spent() == 0.0


@pytest.mark.parametrize("bad", [
    {"type": "result", "subtype": "success", "is_error": False,
     "structured_output": {"proposals": []}},
    ["not", "a", "result"],
])
def test_bad_output_with_no_cost_charges_what_the_call_was_allowed(state, bad):
    """Check output with no cost charges the budget what the call was allowed."""
    budget = guards.Budget(state, DAY, 0.30)
    with pytest.raises(propose.ProposeError, match="no cost"):
        propose.call("x", propose.SCHEMA, budget, state, lambda args, stdin, cwd: bad)
    assert budget.spent() == pytest.approx(0.30)


def test_a_per_call_cap_limits_the_cli_and_the_charge_on_failure(state):
    """Check a per-call cap limits the CLI and the charge when the call fails."""
    # the profile filter passes max_call_usd; a failed call is charged that, not what's left
    seen = []

    def no_cost(args, stdin, cwd):
        """Answer with a result that has no cost, and record the budget the CLI was given."""
        seen.append(args[args.index("--max-budget-usd") + 1])
        return {"type": "result", "subtype": "success", "is_error": False, "structured_output": {}}

    budget = guards.Budget(state, DAY, 6.00)
    with pytest.raises(propose.ProposeError, match="charged \\$0.25"):
        propose.call("x", propose.SCHEMA, budget, state, no_cost, max_call_usd=0.25)
    assert seen == ["0.25"]
    assert budget.spent() == pytest.approx(0.25)


def test_the_night_stops_at_the_cap_without_an_error_and_never_passes_it(vault_root, state, fake):
    """Check the night stops at the cap with no error and never passes it."""
    pieces = collect.collect(vault_root, {})
    batches, _ = collect.pack(pieces, max_call=1)   # one piece per call
    claude = fake({"proposals": []}, {"proposals": []}, cost=0.04)
    budget = guards.Budget(state, DAY, 0.10)
    result = propose.propose(batches, propose.ProposalContext(vault_root, [], [], DAY),
                             propose.ModelCalls(budget, state, claude), log=lambda message: None)
    assert (len(claude.calls) == 1 and result["error"] is None
            and "call 2 of 2 not started" in result["capped"])
    assert result["read"] == batches[0].pieces
    assert budget.spent() <= budget.cap and result["cost"] == pytest.approx(0.04)


def test_a_capped_night_writes_its_digest_and_keeps_the_rest(settings, fake, monkeypatch):
    """Check a capped night writes its digest and keeps the rest for later."""
    real_pack = collect.pack
    monkeypatch.setattr(night.collect, "pack", lambda pieces: real_pack(pieces, max_call=1))
    guards.mark_rehearsed(settings.state, settings.vault, "x")
    claude = fake({"proposals": []}, {"proposals": []}, cost=0.04)
    assert night.run(settings, runner=claude, now=NOW, cap_usd=0.10) == 0
    text = (settings.vault / "0 Inbox" / f"digest {DAY}.md").read_text(encoding="utf-8")
    assert "1 note wait for the next digest" in text
    night_state = guards.load_json(guards.dream_root(settings.state) / "state.json", {})
    assert night_state["watermark"] == "2026-11-15"


# --- 4. provenance --------------------------------------------------------------------------

QUOTE = "i want the garden watered before eight, maybe earlier in july"
AGENT_NOTE = "0 Inbox/win/2026-11-17 how the user gardens.md"
GARDEN_CHAT = chat_rel("2026-11-16 watering plan (Ww000001)")


def agent_vault(vault_root, source="codex", chat_vis="private", turn=QUOTE, answer="Sounds good."):
    """Write an agent's note and the chat it quotes, and return the batch made from the note."""
    write(
        vault_root,
        AGENT_NOTE,
        render(
            {"title": "how the user gardens", "date": "2026-11-17", "source": source},
            "The user said " + OPEN_QUOTE + QUOTE + CLOSE_QUOTE + ".\n",
        ),
    )
    meta_note = chat_note("watering plan", [(turn, answer)], updated="2026-11-16")
    write(
        vault_root, GARDEN_CHAT, meta_note.replace("visibility: private", f"visibility: {chat_vis}")
    )
    batches, _ = collect.pack(
        [piece for piece in collect.collect(vault_root, {}) if piece.note_path == AGENT_NOTE]
    )
    return batches[0]


def water(text=f'The user said "{QUOTE}".'):
    """Return a made-up add proposal with this text."""
    return {"action": "add", "target": "1 Projects/Garden/memory/water-before-eight.md",
            "reason": "The user set a watering time", "sources": ["S1"],
            "description": "watering time",
            "type": "project", "date": "2026-11-17", "text": text}


def test_a_fact_from_an_agent_note_also_cites_the_chat_its_quote_came_from(vault_root, state, fake):
    """Check a fact from an agent's note also cites the chat its quote came from."""
    batch = agent_vault(vault_root, chat_vis="career")
    result, claude = run_propose(vault_root, state, fake, batch, {"proposals": [water()]})
    [proposal] = result["proposals"]
    assert proposal["sources"] == [AGENT_NOTE, GARDEN_CHAT]
    assert proposal["links"] == [
        "2026-11-17 how the user gardens",
        "2026-11-16 watering plan (Ww000001)",
    ]
    assert proposal["visibility"] == "private", "a mixed set of sources is private"
    assert proposal["quoted"] == [QUOTE] and len(claude.calls) == 1, (
        "the hedge inside the user's quote is exempt"
    )
    digest.write(vault_root, state,
                 digest.DigestRun(DAY, "03:00", result["proposals"], [], [], "Read 1 inbox note."))
    side = json.loads(digest.sidecar_path(state, DAY).read_text(encoding="utf-8"))
    assert "[[2026-11-16 watering plan (Ww000001)]] ^p01" in side["proposals"][0]["line"]


def test_the_agent_note_alone_does_not_make_its_quote_exempt(vault_root, state, fake):
    """Check the agent's note alone doesn't make its quote exempt."""
    batch = agent_vault(vault_root, turn="when should I water",
                        answer=QUOTE)   # the words are only in an answer
    result, _ = run_propose(vault_root, state, fake, batch, {"proposals": [water()]},
                            {"items": [{"id": "0", "reason": "r", "description": "d",
                                     "text": water()["text"]}]})
    assert not result["proposals"] and result["held"][0]["sources"] == [AGENT_NOTE]


def test_a_note_user_wrote_gets_no_extra_source_but_its_words_count(vault_root, state, fake):
    """Check a note the user wrote gets no extra source, and its words still count."""
    batch = agent_vault(vault_root, source="author")
    result, _ = run_propose(vault_root, state, fake, batch, {"proposals": [water()]})
    [proposal] = result["proposals"]
    assert proposal["sources"] == [AGENT_NOTE] and proposal["quoted"] == [QUOTE]


def test_short_quotes_and_excluded_chats_never_name_a_chat(vault_root):
    """Check short quotes and excluded chats never name a chat."""
    agent_vault(vault_root)
    words = quotes.OwnWords(vault_root)
    assert words.chats_with("before eight") == []
    assert words.chats_with(QUOTE) == [GARDEN_CHAT]
    text = (
        (vault_root / GARDEN_CHAT)
        .read_text(encoding="utf-8")
        .replace("tags: [chat]", "tags: [chat]\nexcluded: junk")
    )
    write(vault_root, GARDEN_CHAT, text)
    assert quotes.OwnWords(vault_root).chats_with(QUOTE) == []


def test_matching_ignores_case_quote_marks_and_dash_spacing():
    """Check quote matching ignores case, quote marks and dash spacing."""
    assert quotes.norm("I" + chr(0x2019) + "d rather " + chr(0x2014)
                       + " go") == quotes.norm("i'd  rather - go")
    assert quotes.quotes_in('a "b c" and ' + OPEN_QUOTE + 'd e' + CLOSE_QUOTE) == ["b c", "d e"]
    assert quotes.strip_quoted('x "Big Architecture" y "other"',
                               ["big architecture"]) == 'x "" y "other"'
