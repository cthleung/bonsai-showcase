"""Check dream/reflect.py against made-up chat notes and a fake model.

No test makes a real claude call or reads a real vault. Every chat, quote and claim here is made up.
"""
import datetime
import json
import re

import pytest

from capture.chatnote import Chat, Turn, write_chat
from common.notes import read_note, render
import dream.filter
from dream import guards, propose, reflect
from tests.dream.conftest import write

DAY = "2026-11-19"
NOW = datetime.datetime(2026, 11, 19, 11, 0)


def quiet(message):
    """Drop a log line, so the tests' output stays clean."""


@pytest.fixture(autouse=True)
def no_real_claude(monkeypatch):
    """Make any test that reaches the real claude CLI fail."""
    def refuse(*args, **kwargs):
        """Stop the test that tried to run the real claude CLI."""
        pytest.fail("a test tried to run the real claude CLI")
    monkeypatch.setattr(propose, "subprocess_runner", refuse)


def chat(settings, conversation_id, title, turns, created):
    """Write a made-up chat note from (question, answer, quote) turns and return its path."""
    chat_turns = [Turn(prompt, answer, created, quote=quote) for prompt, answer, quote in turns]
    path, _ = write_chat(settings,
                         Chat("chatgpt", conversation_id, title, "https://x.invalid", created,
                              created, chat_turns, "chatgpt-export"),
                         {}, today=created)
    return path


def score(settings, path, rating=8, whose="user"):
    """Score a chat in the filter's sidecar, as the user's unless whose says otherwise."""
    pstate = dream.filter.profile_state(settings.state, settings.vault, settings.vault)
    scores = dream.filter.load_scores(pstate)
    note_path = path.relative_to(settings.vault).as_posix()
    meta, body = read_note(path)
    scores[note_path] = {"score": rating, "whose": whose, "reason": "made up",
                         "hash": dream.filter.chat_hash(meta, body),
                         "chat_id": meta["chat_id"],
                         "date": meta["created"], "month": meta["created"][:7],
                         "filter_version": dream.filter.FILTER_VERSION}
    dream.filter.save_scores(pstate, scores)


def read_run_record(settings):
    """Return the run record reflect saved for the day."""
    profile_state = dream.filter.profile_state(settings.state, settings.vault, settings.vault)
    return guards.load_json(profile_state / "reflect" / f"run {DAY}.json", {})


@pytest.fixture
def months(settings):
    """Write four made-up chats for July and August 2025, score them and return their paths."""
    garden_chat = chat(settings, "c-a", "garden beds", [
        ("I water the tomatoes every morning before work", "Watering in the morning is good.",
         None),
        ("please always answer me in metric units from now on", "Sure, metric it is.", None),
    ], "2025-07-03")
    seed_chat = chat(settings, "c-b", "seed order", [
        ("I water the beans every morning too, same routine",
         "Great routine. You are very disciplined.", None),
        ("ok I will try the yellow ones this year", "Yellow ones are lovely.",
         "You are clearly a very patient gardener who loves plants"),
    ], "2025-07-20")
    shed_chat = chat(settings, "c-c", "shed paint",
                     [("I painted the shed green last weekend with my dad", "Nice.", None)],
                     "2025-08-02")
    lawn_chat = chat(settings, "c-d", "lawn",
                     [("I never water anything in the morning, only at night", "Ok.", None)],
                     "2025-08-15")
    for path in (garden_chat, seed_chat, shed_chat, lawn_chat):
        score(settings, path)
    return {"a": garden_chat, "b": seed_chat, "c": shed_chat, "d": lawn_chat}


class Model:
    """Stand in for `claude -p`, answering by the schema it was handed.

    The kinds are extract (claims), fact-check (verdicts), gist (questions) and reword (items).
    """

    def __init__(self, claims=None, verdicts=None, questions=None, cost=0.05):
        """Set the claims, verdicts and questions the fake gives, and its cost per call."""
        self.claims = claims or {}
        self.verdicts = verdicts
        self.questions = questions
        self.cost = cost
        self.calls = []

    def __call__(self, args, stdin_text, cwd):
        """Record the call and answer by the kind of schema it was handed."""
        schema = json.loads(args[args.index("--json-schema") + 1])
        kind = next(iter(schema["properties"]))
        self.calls.append((kind, args, stdin_text))
        if kind == "claims":
            month = re.search(r"# Chats from (\d{4}-\d{2})", stdin_text).group(1)
            answer = {"claims": self.claims.get(month, [])}
        elif kind == "verdicts":
            ids = re.findall(r"^- (K\d+) ", stdin_text, re.M)
            answer = {
                "verdicts": [
                    {
                        "id": check_id,
                        "status": (self.verdicts or {}).get(check_id, "supported"),
                        "evidence": "the turn says so",
                        "source": "C1",
                    }
                    for check_id in ids
                ]
            }
        elif kind == "questions":
            answer = {"questions": self.questions if self.questions is not None else []}
        else:
            answer = {"items": []}
        return {"type": "result", "subtype": "success", "is_error": False,
                "total_cost_usd": self.cost,
                "modelUsage": {"claude-sonnet-5-5": {}}, "structured_output": answer}

    def prompts(self, kind):
        """Return the prompts of every call of one kind, in order."""
        return [call[2] for call in self.calls if call[0] == kind]


def fact(text, *quotes, kind="said", theme="taste"):
    """Return one claim as the extractor gives it, with its quotes as (chat key, quote) pairs."""
    return {"kind": kind, "theme": theme, "text": text,
            "quotes": [{"chat": chat_key, "quote": quote} for chat_key, quote in quotes]}


JULY = [
    fact("The user waters the tomatoes every morning before work.",
         ("C1", "I water the tomatoes every morning before work")),
    fact("The user wants answers in metric units.",
         ("C1", "please always answer me in METRIC units"), kind="told"),
    fact("The user is a patient gardener.",
         ("C2", "You are clearly a very patient gardener")),       # quoted the AI
    fact("The user is disciplined.",
         ("C2", "Great routine. You are very disciplined")),               # the AI's answer
    fact("The user grows corn.",
         ("C1", "I grow corn on the north side of the yard")),                 # invented
    fact("The user waters.",
         ("C1", "I water")),                                                       # too short
    fact("The user waters things.",
         ("C9", "I water the tomatoes every morning")),                     # no such chat
    {"kind": "interpretation", "theme": "life",
     "text": "Waters plants in the morning in C1 and C2.",
     "quotes": [{"chat": "C1", "quote": "I water the tomatoes every morning"},
                {"chat": "C2", "quote": "I water the beans every morning too"}]},
    {"kind": "interpretation", "theme": "life", "text": "Waters in the morning, from one chat.",
     "quotes": [{"chat": "C1",
                 "quote": "I water the tomatoes every morning"}]},                    # 1 chat
    {"kind": "interpretation", "theme": "life", "text": "Feels calm when gardening in C1 and C2.",
     "quotes": [{"chat": "C1", "quote": "I water the tomatoes every morning"},
                {"chat": "C2",
                 "quote": "I water the beans every morning too"}]},                   # a feeling
]


def run(settings, model, output_dir, months=("2025-07",), **options):
    """Run reflect for these months on a fake model, writing its notes to output_dir."""
    return reflect.run(
        settings,
        reflect.SpikeRequest(
            months=list(months),
            output_dir=output_dir,
            cap_usd=3.0,
            runner=model,
            now=NOW,
            log=quiet,
            **options,
        ),
    )


def test_the_quote_check_keeps_real_quotes_and_drops_the_rest(settings, months, tmp_path):
    """Check the quote check keeps real quotes and drops every claim whose quote isn't there."""
    model = Model({"2025-07": JULY})
    assert run(settings, model, tmp_path / "out") == 0
    rec = read_run_record(settings)
    kept = {claim["text"] for claim in rec["claims"]}
    assert "The user waters the tomatoes every morning before work." in kept
    assert "The user wants answers in metric units." in kept        # case folding only
    # chat keys mean nothing outside the call, so they become links
    assert ("Waters plants in the morning in [[2025-07-03 garden beds (c-a)]] "
            "and [[2025-07-20 seed order (c-b)]].") in kept
    dropped = {claim["text"]: claim["dropped"] for claim in rec["dropped"]}
    # a > line is the AI's
    assert dropped["The user is a patient gardener."].startswith("quote check")
    assert dropped["The user is disciplined."].startswith("quote check")
    assert dropped["The user grows corn."].startswith("quote check")
    assert dropped["The user waters."] == "quote check: quote too short"
    assert dropped["The user waters things."].startswith("quote check")
    assert dropped["Waters in the morning, from one chat."] == "needs quotes from 2 or more chats"
    assert dropped["Feels calm when gardening in C1 and C2."].startswith("names a motive")
    assert rec["stats"]["dropped by quote check"] == 5
    assert rec["stats"]["dropped by rules"] == 2


def test_find_quote_rules():
    """Check find_quote's rules for ellipses, quote marks, word order and changed words."""
    chat_doc = reflect.ChatDoc("r", "s", "t", "2025-07-01", "chatgpt", "private", 5,
                        [reflect.Turn(1, "2025-07-01",
                                      "I said “no thanks” to the  offer, then I left early", "")])
    assert chat_doc.turns and reflect.find_quote('"I said "no thanks" to the offer"', chat_doc)[0]
    assert reflect.find_quote("I said ... to the offer, then I left",
                              chat_doc)[0] is None       # a 2-word piece
    assert reflect.find_quote("I said “no thanks” ... then I left early.", chat_doc)[0]
    assert reflect.find_quote("then I left early ... I said no thanks",
                              chat_doc)[0] is None     # out of order
    assert reflect.find_quote("I said no to the offer",
                              chat_doc)[0] is None                     # changed words


def test_one_bad_quote_drops_the_whole_claim(settings, months, tmp_path):
    """Check one bad quote drops the whole claim before the fact checker sees it."""
    claim = fact("The user waters every morning.", ("C1", "I water the tomatoes every morning"),
                 ("C2", "I water the cucumbers every morning"))
    model = Model({"2025-07": [claim]})
    run(settings, model, tmp_path / "out")
    assert model.prompts("verdicts") == []


def test_the_fact_checker_is_cold_and_its_verdicts_count(settings, months, tmp_path):
    """Check the fact checker sees no extractor rules or AI answers, and its verdicts count."""
    model = Model({"2025-07": JULY}, verdicts={"K2": "unsupported"})
    run(settings, model, tmp_path / "out")
    check = model.prompts("verdicts")[0]
    assert "Kinds of claim" not in check            # never the extractor's instructions
    assert "Watering in the morning is good." not in check   # never the AI's answers
    assert "I water the tomatoes every morning before work" in check
    rec = read_run_record(settings)
    by_text = {claim["text"]: claim for claim in rec["claims"]}
    assert by_text["The user wants answers in metric units."]["status"] == "unsupported"
    digest_text = (tmp_path / "out" / "spike facts digest.md").read_text(encoding="utf-8")
    assert "metric" not in digest_text.lower()
    assert "- [ ] The user waters the tomatoes every morning before work." in digest_text


def test_a_claim_with_no_verdict_is_unsupported():
    """Check a claim the fact checker gave no verdict is marked unsupported."""
    claim = reflect.Claim("m#01", "2025-07", "said", "taste", "x")
    counts = reflect.apply_verdicts({"verdicts": [{"id": "K9", "status": "supported",
                                                   "evidence": "", "source": ""}]},
                                    {"K1": claim})
    assert claim.status == "unsupported" and claim.dropped and counts["no verdict"] == 1


def test_the_diary_has_the_five_headings_and_links(settings, months, tmp_path):
    """Check the diary has its five headings and links each fact to its chat."""
    run(settings, Model({"2025-07": JULY}), tmp_path / "out")
    meta, body = read_note(tmp_path / "out" / "spike diary 2025-07.md")
    assert meta["visibility"] == "private" and meta["date"] == "2025-07-31"
    for _, head in reflect.HEADINGS:
        assert f"## {head}" in body
    assert "[fact] The user waters the tomatoes" in body
    assert "[interpretation, low confidence: 2 chats]" in body
    assert "[[2025-07-03 garden beds (c-a)]]" in body
    assert "patient gardener" not in body and "disciplined" not in body
    assert reflect.check_written(body) == []


def test_replay_passes_earlier_facts_but_not_interpretations(settings, months, tmp_path):
    """Check a later month is shown the earlier facts and none of the interpretations."""
    aug = [fact("The user painted the shed green.", ("C1", "I painted the shed green last weekend"),
                kind="did")]
    model = Model({"2025-07": JULY, "2025-08": aug})
    run(settings, model, tmp_path / "out", months=("2025-07", "2025-08"))
    july, aug_prompt = model.prompts("claims")
    assert "Today is 2025-07-31." in july and "Today is 2025-08-31." in aug_prompt
    noted = aug_prompt.split("# Already noted")[1].split("# Chats from")[0]
    assert "The user waters the tomatoes every morning before work. (2025-07-03)" in noted
    assert "Waters plants in the morning" not in noted
    # July's chats stay in July
    assert "I water the tomatoes" not in aug_prompt.split("# Chats from")[1]
    aug_diary = (tmp_path / "out" / "spike diary 2025-08.md").read_text(encoding="utf-8")
    observed = aug_diary.split("## What Bonsai observed")[1].split(
        "## What you explicitly told it"
    )[0]
    assert "[observed] The user painted the shed green." in observed
    assert "shed" not in (tmp_path / "out" / "spike facts digest.md").read_text(encoding="utf-8")


def test_contradictions_need_two_chats_and_go_first_in_the_gist(settings, months, tmp_path):
    """Check contradictions need two chats and go first in the gist's questions."""
    aug = [{"kind": "contradiction", "theme": "life",
            "text": "The user described two different watering times.",
            "quotes": [{"chat": "C1", "quote": "I painted the shed green last weekend"},
                       {"chat": "C2", "quote": "I never water anything in the morning"}]}]
    questions = [
        {"kind": "interesting", "based_on": ["G3"],
         "text": 'You said "I water the tomatoes every morning". Is that every day?'},
        {"kind": "contradiction", "based_on": ["G1"],
         "text": 'You said "I never water anything in the morning" in one chat. Did your routine '
                 'change?'},
        {"kind": "working", "based_on": ["G2"],
         "text": 'You said "please always answer me in metric units". Does that still hold?'},
        {"kind": "interesting", "based_on": ["G3"],
         "text": 'You said "I love my garden so much". Is that right?'},
        {"kind": "interesting", "based_on": ["G3"],
         "text": 'You said "I water the tomatoes every morning". How do you feel about it?'},
        {"kind": "interesting", "based_on": ["G3"],
         "text": 'You said "I water the tomatoes every morning", don\'t you agree it helps?'},
    ]
    model = Model({"2025-07": JULY, "2025-08": aug}, questions=questions)
    run(settings, model, tmp_path / "out", months=("2025-07", "2025-08"))
    gist = (tmp_path / "out" / "spike gist.md").read_text(encoding="utf-8")
    listed_questions = re.findall(r"^\d\. (.*)$", gist, re.M)
    assert len(listed_questions) == 3
    assert "never water anything" in listed_questions[0]          # the contradiction first
    assert "metric" in listed_questions[1]
    assert "love my garden" not in gist             # a quote nobody checked
    assert "feel" not in gist.split("## Questions")[1].lower()
    assert "agree" not in gist
    assert "[[" in listed_questions[0]
    aug_diary = (tmp_path / "out" / "spike diary 2025-08.md").read_text(encoding="utf-8")
    # entries end in questions
    assert aug_diary.rstrip().split("## Questions")[1].count("never water anything") == 1
    # that one is July's
    assert "metric" not in aug_diary.split("## Questions")[1]


def test_outputs_are_new_files_only_and_never_under_profile(settings, months, tmp_path):
    """Check reflect only writes new files and refuses a folder under Profile."""
    output_dir = tmp_path / "out"
    assert run(settings, Model({"2025-07": JULY}), output_dir) == 0
    names = sorted(path.name for path in output_dir.iterdir())
    assert names == ["README.md", "spike claims to label.md", "spike diary 2025-07.md",
                     "spike facts digest.md",
                     "spike gist.md"]
    before = {path.name: path.read_text(encoding="utf-8") for path in output_dir.iterdir()}
    assert run(settings, Model({"2025-07": JULY}), output_dir) == 2           # refuses to overwrite
    assert {path.name: path.read_text(encoding="utf-8") for path in output_dir.iterdir()} == before
    model = Model({"2025-07": JULY})
    assert run(settings, model, settings.vault / "2 Areas/Profile/diary") == 2
    assert model.calls == []
    assert not (settings.vault / "2 Areas/Profile/diary").exists()


def test_every_output_passes_the_writing_bans(settings, months, tmp_path):
    """Check every file reflect writes passes the writing bans."""
    run(settings, Model({"2025-07": JULY}), tmp_path / "out")
    for path in (tmp_path / "out").iterdir():
        _, body = read_note(path)
        assert reflect.check_written(body) == [], path.name


def test_a_rerun_uses_the_cache(settings, months, tmp_path):
    """Check a rerun uses the cache and calls no model."""
    run(settings, Model({"2025-07": JULY}), tmp_path / "one")
    model = Model({"2025-07": JULY})
    assert run(settings, model, tmp_path / "two") == 0
    assert model.calls == []
    assert (tmp_path / "two" / "spike diary 2025-07.md").read_text(encoding="utf-8") == \
        (tmp_path / "one" / "spike diary 2025-07.md").read_text(encoding="utf-8")


def test_spend_goes_on_the_profile_line_and_calls_are_locked_down(settings, months, tmp_path):
    """Check spend goes on the profile ledger line and every call runs with tools off."""
    model = Model({"2025-07": JULY}, cost=0.1)
    run(settings, model, tmp_path / "out")
    spend = guards.load_json(guards.dream_root(settings.state) / "spend.json", {})
    assert list(spend) == [f"{DAY} profile"] and spend[f"{DAY} profile"] == pytest.approx(
        0.1 * len(model.calls)
    )
    for _, args, _ in model.calls:
        assert args[args.index("--tools") + 1] == ""
        assert "--strict-mcp-config" in args and "--no-session-persistence" in args
        assert args[args.index("--model") + 1] == propose.MODEL


def test_the_cap_stops_the_run(settings, months, tmp_path):
    """Check a spent cap stops the run before any model call."""
    guards.Budget(settings.state, dream.filter.spend_key(DAY), 1.0).add(1.0)
    model = Model({"2025-07": JULY})
    assert reflect.run(settings, reflect.SpikeRequest(
        months=["2025-07"], output_dir=tmp_path / "out", cap_usd=1.0, runner=model, now=NOW,
        log=quiet)) == 1
    assert model.calls == []


def test_rejected_claims_are_dropped(settings, months, tmp_path):
    """Check a claim on the rejected list is dropped, and the prompt lists the rejected claims."""
    write(
        settings.vault,
        reflect.REJECTED_REL,
        render(
            {"name": "rejected", "source": "author"}, "- The user wants answers in metric units.\n"
        ),
    )
    model = Model({"2025-07": JULY})
    run(settings, model, tmp_path / "out")
    rec = read_run_record(settings)
    assert any(claim["dropped"].startswith("matches the rejected list") for claim in rec["dropped"])
    # the prompt lists it too
    assert "The user wants answers in metric units." in model.prompts("claims")[0]


def test_other_peoples_and_low_scored_chats_are_never_read(settings, months, tmp_path):
    """Check another person's chat and a low-scored chat are never read."""
    bike_path = chat(settings, "c-x", "riley bike chain",
                     [("riley here, my chain slips on every hill ok", "Sure.", None)], "2025-07-09")
    score(settings, bike_path, rating=9, whose="other")
    trivia_path = chat(settings, "c-y", "trivia",
                       [("what is the tallest tree in the world", "A redwood.", None)],
                       "2025-07-10")
    score(settings, trivia_path, rating=1)
    model = Model({"2025-07": []})
    run(settings, model, tmp_path / "out")
    prompt = model.prompts("claims")[0]
    assert "chain slips on every hill" not in prompt and "tallest tree" not in prompt
    assert "I water the tomatoes" in prompt


def test_the_readme_has_the_counts(settings, months, tmp_path):
    """Check the README holds the claim, quote check and verdict counts and the cost."""
    run(settings, Model({"2025-07": JULY}), tmp_path / "out")
    _, body = read_note(tmp_path / "out" / "README.md")
    assert "Claims extracted: 10" in body
    assert "Dropped by the quote check: 5 claims" in body
    assert "Fact-checker verdicts: supported 3" in body
    assert "$" in body.split("## Cost")[1]


def test_a_chats_later_turns_go_to_their_own_month(settings, months, tmp_path):
    """Check a chat's later turns go to the month they were written in."""
    turns = [Turn("I started the compost bin this week for the garden", "Nice.", "2025-07-25"),
             Turn("the compost bin is finally ready to use in the beds", "Great.", "2025-08-20")]
    path, _ = write_chat(settings,
                         Chat("chatgpt", "c-long", "compost", "https://x.invalid", "2025-07-25",
                              "2025-08-20", turns,
                                        "chatgpt-export"), {}, today="2025-08-20")
    score(settings, path)
    late = [fact("The user's compost was ready.",
                 ("C1", "the compost bin is finally ready to use"))]
    model = Model({"2025-07": late, "2025-08": late})
    run(settings, model, tmp_path / "out", months=("2025-07", "2025-08"))
    july, aug = model.prompts("claims")
    assert "I started the compost bin" in july and "finally ready" not in july
    assert "finally ready" in aug and "I started the compost bin" not in aug
    rec = read_run_record(settings)
    assert [claim["month"] for claim in rec["claims"] if claim["text"]
            == "The user's compost was ready."] == ["2025-08"]


def test_a_checker_note_that_breaks_the_writing_rules_is_left_out():
    """Check a fact checker's note that breaks the writing rules is kept apart from the evidence."""
    claim = reflect.Claim("m#01", "2025-07", "said", "taste", "x")
    reflect.apply_verdicts({"verdicts": [{"id": "K1", "status": "supported", "source": "C1",
                                          "evidence": "they said they had only today to prepare"}]},
                           {"K1": claim})
    assert (
        claim.status == "supported"
        and "today" not in claim.evidence
        and "today" in claim.checker_note
    )


def test_the_readme_counts_cached_costs_and_the_filter(settings, months, tmp_path):
    """Check the README counts cached costs and the filter's runs."""
    pstate = dream.filter.profile_state(settings.state, settings.vault, settings.vault)
    guards.save_json(pstate / dream.filter.FILTER_RUNS, [{"cost": 0.5}, {"cost": 0.25}])
    run(settings, Model({"2025-07": JULY}, cost=0.1), tmp_path / "one")
    run(settings, Model({"2025-07": JULY}), tmp_path / "two")         # all from the cache
    _, body = read_note(tmp_path / "two" / "README.md")
    assert "- extract: $0.1000" in body and "- filter (every run on this copy): $0.7500" in body


def test_the_reword_pass_is_cached_and_holds_what_still_breaks(settings, months, tmp_path):
    """Check the reword pass is cached and holds the claims that still break a rule."""
    hedged = [fact("The user probably waters the tomatoes every morning.",
                   ("C1", "I water the tomatoes every morning before work"))]

    class Rewords(Model):
        """Stand in for claude, answering the reword call with a fixed text."""

        def __call__(self, args, stdin_text, cwd):
            """Answer the reword call with a fixed text, and everything else like Model."""
            result = super().__call__(args, stdin_text, cwd)
            if "Rewrite these" in stdin_text:
                result["structured_output"] = {
                    "items": [
                        {
                            "id": "0",
                            "reason": "",
                            "description": "",
                            "text": "The user waters the tomatoes every morning.",
                        }
                    ]
                }
            return result
    model = Rewords({"2025-07": hedged})
    run(settings, model, tmp_path / "one")
    assert "- [ ] The user waters the tomatoes every morning." in \
        (tmp_path / "one" / "spike facts digest.md").read_text(encoding="utf-8")
    again = Rewords({"2025-07": hedged})
    run(settings, again, tmp_path / "two")
    assert again.calls == []
