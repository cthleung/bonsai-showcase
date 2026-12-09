"""Check dream.propose against made-up notes and a fake model, from the call to the whole step."""
import json

import pytest

from common.notes import render
from dream import collect, guards, propose
from tests.dream.conftest import CHAT_REL, INBOX_REL, MEMORY_REL, write

DAY = "2026-11-18"


def batch_for(vault_root):
    """Return the one batch the collect step packs from the vault."""
    batches, _ = collect.pack(collect.collect(vault_root, {}))
    return batches[0]


def keys(batch):
    """Return the source key of each note in a batch, by note path."""
    return {piece.note_path: piece.key for piece in batch.pieces}


def add(target="1 Projects/Garden/memory/tomatoes-by-the-fence.md", sources=("S2",), **options):
    """Return a made-up add proposal, with any field changed by the options."""
    item = {"action": "add", "target": target, "reason": "The user picked a spot",
            "sources": list(sources),
            "description": "where the tomatoes go", "type": "project", "date": "2026-11-12",
            "text": "Tomatoes go along the south fence."}
    item.update(options)
    return item


# --- the call -------------------------------------------------------------------------------

def test_args_pin_the_model_turn_tools_off_and_keep_content_off_the_command_line(vault_root, state,
                                                                                 fake):
    """Check the call pins the model, turns tools off and keeps note text off the command line."""
    claude = fake({"proposals": []})
    batch = batch_for(vault_root)
    budget = guards.Budget(state, DAY, 1.0)
    prompt = propose.build_prompt(batch,
                                  propose.ProposalContext(vault_root,
                                                          collect.existing_notes(vault_root),
                                                          collect.homes(vault_root), DAY))
    propose.call(prompt, propose.SCHEMA, budget, state / "work", claude)
    args, stdin_text, _ = claude.calls[0]
    assert args[args.index("--model") + 1] == "claude-sonnet-5-5"
    assert args[args.index("--tools") + 1] == ""
    for flag in ("-p", "--strict-mcp-config", "--no-session-persistence",
                 "--disable-slash-commands"):
        assert flag in args
    assert args[args.index("--output-format") + 1] == "json"
    assert json.loads(args[args.index("--json-schema") + 1]) == propose.SCHEMA
    assert "--fallback-model" not in args
    assert "question 1" in stdin_text and "Plant tomatoes" in stdin_text
    assert not any("tomatoes" in argument or "question" in argument for argument in args)
    assert "visibility" not in json.dumps(propose.SCHEMA)


def test_cost_goes_on_the_ledger_and_the_cap_stops_calls(state, fake):
    """Check a call's cost goes on the ledger and the cap stops the next call."""
    budget = guards.Budget(state, DAY, 0.10)
    claude = fake({"proposals": []}, cost=0.07)
    propose.call("x", propose.SCHEMA, budget, state, claude)
    assert budget.spent() == pytest.approx(0.07)
    with pytest.raises(propose.ProposeError, match="cap"):
        propose.call("x", propose.SCHEMA, budget, state, claude)
    assert len(claude.calls) == 1


def test_budget_stop_and_missing_output_are_errors_but_still_cost(state, fake):
    """Check a budget stop and a missing output are errors that still cost."""
    budget = guards.Budget(state, DAY, 5.0)
    stopped = {"type": "result", "subtype": "error_max_budget_usd", "is_error": True,
               "total_cost_usd": 0.3}
    with pytest.raises(propose.ProposeError, match="error_max_budget_usd"):
        propose.call("x", propose.SCHEMA, budget, state, fake(stopped))
    bare = {"type": "result", "subtype": "success", "is_error": False, "total_cost_usd": 0.2}
    with pytest.raises(propose.ProposeError, match="no structured output"):
        propose.call("x", propose.SCHEMA, budget, state, fake(bare))
    assert budget.spent() == pytest.approx(0.5)


# --- validation -----------------------------------------------------------------------------

def test_valid_add_gets_visibility_from_its_source_not_the_model(vault_root):
    """Check a valid add takes its visibility from its source and never from the model."""
    batch = batch_for(vault_root)
    source_keys = keys(batch)
    raw = {"proposals": [add(sources=[source_keys[INBOX_REL]], visibility="public")]}
    [proposal], rejected = propose.validate(
        raw, batch, propose.ProposalContext(vault_root, collect.existing_notes(vault_root), [], DAY)
    )
    assert not rejected
    assert proposal["visibility"] == "private" and proposal["name"] == "tomatoes-by-the-fence"
    assert proposal["links"] == ["garden idea"] and proposal["sources"] == [INBOX_REL]


def test_mixed_source_visibility_is_private(vault_root):
    """Check an add from sources of different visibility gets the stricter one."""
    meta_note = render({"visibility": "career"}, "career note\n")
    write(vault_root, "0 Inbox/win/career.md", meta_note)
    write(vault_root, INBOX_REL, render({"visibility": "career"}, "other\n"))
    batch = batch_for(vault_root)
    source_keys = keys(batch)
    raw = {
        "proposals": [add(sources=[source_keys[INBOX_REL], source_keys["0 Inbox/win/career.md"]])]
    }
    [proposal], _ = propose.validate(raw, batch, propose.ProposalContext(vault_root, [], [], DAY))
    assert proposal["visibility"] == "career"
    raw = {"proposals": [add(sources=[source_keys[INBOX_REL], source_keys[CHAT_REL]])]}
    [proposal], _ = propose.validate(raw, batch, propose.ProposalContext(vault_root, [], [], DAY))
    assert proposal["visibility"] == "private"


@pytest.mark.parametrize("item, why", [
    (add(sources=["S9"]), "no known source"),
    (add(target="../outside.md"), "bad target"),
    (add(target="C:/Windows/x.md"), "bad target"),
    (add(target="3 Resources/chats/x.md"), "not a memory home"),
    (add(target=MEMORY_REL), "already exists"),
    (add(target="2 Areas/Profile/Not Kebab.md"), "kebab"),
    ({"action": "merge", "target": "1 Projects/Garden/memory/nope.md", "reason": "r",
      "sources": ["S1"], "text": "t"}, "no such note"),
    ({"action": "move", "target": "3 Resources/chats/google-ai-mode/2026/x.md", "reason": "r",
      "sources": ["S1"], "move_to": "4 Archive"}, "no such note"),
    ({"action": "move", "target": INBOX_REL, "reason": "r", "sources": ["S2"],
      "move_to": "0 Inbox/mac"}, "bad move_to"),
    ({"action": "delete", "target": MEMORY_REL, "reason": "r", "sources": ["S1"]},
     "unknown action"),
])
def test_bad_proposals_are_rejected(vault_root, item, why):
    """Check each kind of bad proposal is rejected with its reason."""
    batch = batch_for(vault_root)
    valid, rejected = propose.validate({"proposals": [item]}, batch,
                                       propose.ProposalContext(vault_root,
                                                               collect.existing_notes(vault_root),
                                                               [], DAY))
    assert valid == [] and why in rejected[0]


def test_profile_goes_to_the_profile_area_as_a_user_fact(vault_root):
    """Check a profile proposal goes to the Profile area as a user fact."""
    batch = batch_for(vault_root)
    raw = {"proposals": [add(action="profile", target="2 Areas/Food/likes-ramen.md", sources=["S1"],
                             type="project")]}
    [proposal], _ = propose.validate(raw, batch, propose.ProposalContext(vault_root, [], [], DAY))
    assert proposal["target"] == "2 Areas/Profile/likes-ramen.md" and proposal["type"] == "user"


def test_merge_into_a_less_private_note_becomes_a_flag(vault_root):
    """Check a merge into a less private note becomes a flag."""
    write(vault_root, MEMORY_REL,
          render({"name": "water-in-the-morning", "visibility": "public"}, "Water early.\n"))
    batch = batch_for(vault_root)
    raw = {"proposals": [{"action": "merge", "target": MEMORY_REL, "reason": "more detail",
                          "sources": ["S2"],
                          "text": "Also water the tomatoes."}]}
    [proposal], _ = propose.validate(raw, batch,
                                     propose.ProposalContext(vault_root,
                                                             collect.existing_notes(vault_root), [],
                                                             DAY))
    assert proposal["action"] == "flag" and "public" in proposal["reason"]


def test_dashes_and_pipes_are_tidied(vault_root):
    """Check dashes and pipes in a proposal's text are tidied."""
    batch = batch_for(vault_root)
    raw = {"proposals": [add(reason="spot " + chr(0x2014) + " chosen | done", text="a "
                             + chr(0x2013) + " b")]}
    [proposal], _ = propose.validate(raw, batch, propose.ProposalContext(vault_root, [], [], DAY))
    assert proposal["reason"] == "spot - chosen / done" and proposal["text"] == "a - b"


def test_dedupe_drops_repeats_and_ones_waiting_in_an_earlier_digest():
    """Check dedupe drops repeats and proposals still waiting in an earlier digest."""
    kept = {"action": "add", "target": "x.md"}
    waiting = {"action": "add", "target": "y.md"}
    assert propose.dedupe([kept, dict(kept), waiting], taken={("add", "y.md")}) == [kept]


# --- the whole step -------------------------------------------------------------------------

def test_propose_runs_batches_rewords_and_holds(vault_root, state, fake):
    """Check propose runs the batches, rewords flagged proposals and holds those that still fail."""
    batch = batch_for(vault_root)
    source_keys = keys(batch)
    first = {
        "proposals": [
            add(sources=[source_keys[INBOX_REL]]),
            add(
                target="1 Projects/Garden/memory/ramen-maybe.md",
                sources=[source_keys[CHAT_REL]],
                text="The user might like ramen.",
            ),
            add(
                target="1 Projects/Garden/memory/second.md",
                sources=[source_keys[CHAT_REL]],
                text="It seems fine.",
            ),
        ]
    }
    reworded = {"items": [{"id": "0", "reason": "The user said so", "description": "ramen",
                           "text": "The user likes ramen."},
                          {"id": "1", "reason": "r", "description": "d",
                           "text": "It probably works."}]}
    claude = fake(first, reworded)
    budget = guards.Budget(state, DAY, 1.0)
    result = propose.propose(
        [batch],
        propose.ProposalContext(vault_root, [], collect.homes(vault_root), DAY),
        propose.ModelCalls(budget, state / "work", claude),
        log=lambda message: None,
    )
    assert [proposal["target"].rsplit("/", 1)[1]
            for proposal in result["proposals"]] == ["tomatoes-by-the-fence.md", "ramen-maybe.md"]
    assert result["proposals"][1]["text"] == "The user likes ramen."
    [held] = result["held"]
    assert held["target"].endswith("second.md") and held["held"]
    assert len(claude.calls) == 2 and result["read"] == batch.pieces and result["error"] is None


def test_a_failed_call_stops_the_night_and_keeps_earlier_work(vault_root, state, fake):
    """Check a failed call stops the run and keeps the work the earlier calls did."""
    pieces = collect.collect(vault_root, {})
    batches, _ = collect.pack(pieces, max_call=1)   # one piece per call
    assert len(batches) == 2
    stopped = {"type": "result", "subtype": "error_during_execution", "is_error": True,
               "total_cost_usd": 0.0}
    claude = fake({"proposals": []}, stopped)
    result = propose.propose(batches, propose.ProposalContext(vault_root, [], [], DAY),
                             propose.ModelCalls(guards.Budget(state, DAY, 1.0), state, claude),
                             log=lambda message: None)
    assert result["read"] == batches[0].pieces and "call 2 of 2" in result["error"]


def test_moves_only_from_this_computers_inbox_or_outside_the_inbox(vault_root):
    """Check a move is only allowed from this computer's inbox or from outside the inbox."""
    write(vault_root, "0 Inbox/mac/from the mac.md", "A note from the Mac.\n")
    batch = batch_for(vault_root)
    source_keys = keys(batch)

    def move(target):
        """Return a made-up move proposal for this target."""
        return {"action": "move", "target": target, "reason": "belongs with the garden",
                "sources": [source_keys[INBOX_REL]], "move_to": "1 Projects/Garden/"}

    raw = {"proposals": [move(INBOX_REL), move("0 Inbox/mac/from the mac.md"), move(MEMORY_REL)]}
    raw["proposals"][2]["move_to"] = "2 Areas/Garden/"
    own, other, outside = propose.validate(
        raw,
        batch,
        propose.ProposalContext(vault_root, collect.existing_notes(vault_root), [], DAY, "win"),
    )[0]
    assert own["action"] == "move" and own["move_to"] == "1 Projects/Garden/"
    assert other["action"] == "flag" and other["target"] == "0 Inbox/mac/from the mac.md"
    assert "move_to" not in other and other["reason"] == "in the mac inbox; move it from the Mac"
    assert "only the Mac writes there" in other["text"]
    assert outside["action"] == "move" and outside["target"] == MEMORY_REL

    [mac_own, mac_other, _] = propose.validate(
        raw,
        batch,
        propose.ProposalContext(vault_root, collect.existing_notes(vault_root), [], DAY, "mac"),
    )[0]
    assert mac_own["action"] == "flag" and mac_other["action"] == "move"
    assert mac_own["reason"] == "in the win inbox; move it from the PC"


def test_prompt_names_this_computers_inbox(vault_root):
    """Check the prompt names this computer's inbox as the one moves may come from."""
    batch = batch_for(vault_root)
    on_pc = propose.build_prompt(batch, propose.ProposalContext(vault_root, [], [], DAY, "win"))
    assert "under 0 Inbox/win/" in on_pc and "(0 Inbox/mac/) can't be moved from here" in on_pc
    on_mac = propose.build_prompt(batch, propose.ProposalContext(vault_root, [], [], DAY, "mac"))
    assert "under 0 Inbox/mac/" in on_mac and "(0 Inbox/win/) can't be moved from here" in on_mac
