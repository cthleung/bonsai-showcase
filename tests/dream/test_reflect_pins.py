"""Pin what dream.reflect sends to the model, saves, prints and logs, so a refactor can't change it.

Every prompt is saved in full (tests/dream/golden/reflect_*.json), because the cache key of each
model call is a hash of its prompt, and one changed character pays for every cached call again.
The run record, the notes, the cache files and the log lines are pinned too. Every chat, claim and
note is made up.
"""
import json

import dream.filter
from dream import guards, reflect
from tests.dream.golden_support import check_golden, normalize_all, read_files
from tests.dream.test_reflect import (  # noqa: F401
    DAY, JULY, NOW, Model, chat, fact, months, no_real_claude, score)

HEDGED = [
    fact("The user probably waters the tomatoes every morning.",
         ("C1", "I water the tomatoes every morning before work")),
    fact("The user maybe waters the beans every morning.",
         ("C2", "I water the beans every morning too")),
    {"kind": "interpretation", "theme": "life",
     "text": "The user seems to water early in C1 and C2.",
     "quotes": [{"chat": "C1", "quote": "I water the tomatoes every morning"},
                {"chat": "C2", "quote": "I water the beans every morning too"}]},
]
REWORDS = {"0": "The user waters the tomatoes every morning.",
           "1": "The user maybe waters the beans every morning.",
           "2": "The user feels calm watering early in [[2025-07-03 garden beds (c-a)]] and "
           "[[2025-07-20 seed order (c-b)]]."}
AUGUST = [
    {"kind": "contradiction", "theme": "life", "text": "The user gave two watering times.",
     "quotes": [{"chat": "C1", "quote": "I painted the shed green last weekend"},
                {"chat": "C2", "quote": "I never water anything in the morning"}]},
    fact("The user painted the shed green.", ("C1", "I painted the shed green last weekend")),
]
QUESTIONS = [
    {"kind": "contradiction", "based_on": ["G1"],
     "text": 'You said "I never water anything in the morning" in one chat. Did your routine '
             'change?'},
    {"kind": "working", "based_on": ["G2"],
     "text": 'You said "please always answer me in metric units". Does that still hold?'},
    {"kind": "interesting", "based_on": ["G3"],
     "text": 'You said "I water the tomatoes every morning". Is that every day?'},
]


class Rewords(Model):
    """A fake claude that rewrites the hedged claims with the REWORDS above."""

    def __call__(self, args, stdin_text, cwd):
        """Answer like Model, except a reword call gets one rewritten item per hedged claim."""
        reply = super().__call__(args, stdin_text, cwd)
        if "Rewrite these" in stdin_text:
            reply["structured_output"] = {"items": [
                {"id": key, "reason": "", "description": "", "text": text}
                for key, text in REWORDS.items()]}
        return reply


class FailsAt(Rewords):
    """A fake claude whose calls of one kind (claims, verdicts, questions or items) fail."""

    def __init__(self, kind, *args, **kwargs):
        """Remember which kind of call fails."""
        super().__init__(*args, **kwargs)
        self.fails = kind

    def __call__(self, args, stdin_text, cwd):
        """Answer like Rewords, but return an error result for the failing kind."""
        reply = super().__call__(args, stdin_text, cwd)
        schema = json.loads(args[args.index("--json-schema") + 1])
        if next(iter(schema["properties"])) == self.fails or (
                self.fails == "items" and "Rewrite these" in stdin_text):
            return {"type": "result", "subtype": "error_during_execution", "is_error": True,
                    "total_cost_usd": 0.03, "modelUsage": {}}
        return reply


def reflect_run(settings, tmp_path, capsys, model, folder_name="out", **options) -> dict:
    """Run reflect once and return its exit code, logs, prompts, notes, cache files and ledger."""
    logged: list[str] = []
    capsys.readouterr()
    options.setdefault("months", ["2025-07"])
    folder = tmp_path / folder_name if folder_name else None
    code = reflect.run(settings, reflect.SpikeRequest(
        output_dir=folder, cap_usd=3.0, runner=model, now=NOW, log=logged.append, **options))
    pstate = dream.filter.profile_state(settings.state, settings.vault, settings.vault)
    cache = {name: (json.loads(text) if name.endswith(".json") else text)
             for name, text in read_files(pstate / "reflect", tmp_path).items()}
    for entry in cache.values():
        if isinstance(entry, dict):
            entry.pop("when", None)
    spend = guards.load_json(guards.dream_root(settings.state) / "spend.json", {})
    notes = read_files(folder, tmp_path) if folder and folder.is_dir() else {}
    return normalize_all({
        "exit": code, "stdout": capsys.readouterr().out, "log": logged,
        "calls": [{"kind": kind, "args": args, "prompt": prompt}
                  for kind, args, prompt in model.calls],
        "notes": notes, "cache": cache, "spend": spend}, tmp_path)


def test_two_months_with_every_kind_of_call_pin_all_prompts_notes_and_records(
        settings, months, tmp_path, capsys):
    """Check a run over two months with every kind of call matches its golden file."""
    claims = {"2025-07": JULY + HEDGED, "2025-08": AUGUST}
    model = Rewords(claims, questions=QUESTIONS, verdicts={"K2": "unsupported"})
    actual = reflect_run(settings, tmp_path, capsys, model, months=["2025-07", "2025-08"])
    assert actual["exit"] == 0
    assert {call["kind"] for call in actual["calls"]} == {"claims", "verdicts", "questions",
                                                          "items"}
    check_golden("reflect_run_two_months", actual)


def test_a_failed_fact_check_stops_the_run_and_pins_the_record_it_leaves(
        settings, months, tmp_path, capsys):
    """Check a failed fact check stops the run, and the record it leaves matches its golden file."""
    model = FailsAt("verdicts", {"2025-07": JULY + HEDGED, "2025-08": AUGUST}, questions=QUESTIONS)
    actual = reflect_run(settings, tmp_path, capsys, model, months=["2025-07", "2025-08"])
    assert actual["exit"] == 1
    check_golden("reflect_run_failed_check", actual)


def test_a_failed_reword_keeps_what_the_month_had_already_counted(
        settings, months, tmp_path, capsys):
    """Check a failed reword call keeps what the month had already counted."""
    model = FailsAt("items", {"2025-07": JULY + HEDGED, "2025-08": AUGUST}, questions=QUESTIONS)
    actual = reflect_run(settings, tmp_path, capsys, model, months=["2025-07", "2025-08"])
    assert actual["exit"] == 1
    check_golden("reflect_run_failed_reword", actual)


def test_a_failed_gist_call_stops_the_run_after_the_months(settings, months, tmp_path, capsys):
    """Check a failed gist call stops the run after the months are done."""
    model = FailsAt("questions", {"2025-07": JULY, "2025-08": AUGUST})
    actual = reflect_run(settings, tmp_path, capsys, model, months=["2025-07", "2025-08"])
    assert actual["exit"] == 1
    check_golden("reflect_run_failed_gist", actual)


def test_a_dry_run_prints_the_notes_and_a_picked_run_chooses_its_months(
        settings, months, tmp_path, capsys):
    """Check a dry run prints its notes, and a picked run chooses its own months."""
    claims = {"2025-07": JULY, "2025-08": AUGUST}
    dry = reflect_run(
        settings,
        tmp_path,
        capsys,
        Model(claims, questions=QUESTIONS),
        folder_name=None,
        months=["2025-07"],
        dry_run=True,
    )
    picked = reflect_run(
        settings,
        tmp_path,
        capsys,
        Model(claims, questions=QUESTIONS),
        folder_name="picked",
        months=None,
        pick=2,
    )
    check_golden("reflect_run_dry_and_picked", {"dry run": dry, "picked": picked})


def test_a_stale_chat_an_excluded_topic_and_a_codex_chat_show_in_the_run(
        settings, months, tmp_path, capsys):
    """Check a stale chat, an excluded topic and a Codex chat show up in the run."""
    path = months["a"]
    path.write_text(path.read_text(encoding="utf-8") + "\nA later edit.\n", encoding="utf-8")
    codex = chat(settings, "c-e", "mulch order",
                 [("I order the mulch every spring in bulk", "Ok.", None)], "2025-07-25")
    codex.write_text(codex.read_text(encoding="utf-8").replace("source: chatgpt", "source: codex"),
                     encoding="utf-8")
    score(settings, codex)
    (settings.state / dream.filter.EXCLUDE_FILE).write_text("pineapple\n", encoding="utf-8")
    actual = reflect_run(settings, tmp_path, capsys, Model({"2025-07": JULY}, questions=QUESTIONS))
    check_golden("reflect_run_stale_chat", actual)


def test_a_month_with_no_chats_and_an_empty_list_are_logged_or_refused(
        settings, months, tmp_path, capsys):
    """Check a month with no chats is logged, and an empty or bad month list is refused."""
    quiet = reflect_run(settings, tmp_path, capsys, Model({}), months=["2024-01"])
    empty = reflect_run(settings, tmp_path, capsys, Model({}), folder_name="empty", months=[])
    bad = reflect_run(
        settings, tmp_path, capsys, Model({}), folder_name="bad", months=["2025-7", "nope"]
    )
    check_golden("reflect_run_no_chats_or_bad_months",
                 {"no chats": quiet, "empty list": empty, "bad month": bad})


def test_a_claim_check_pins_every_count_and_drop_reason():
    """Check the claim check's kept claims, dropped claims and counts match their golden file."""
    first = reflect.ChatDoc(
        "a.md", "a", "first", "2025-07-03", "chatgpt", "private", 8,
        [reflect.Turn(1, "2025-07-03", "I water the tomatoes every morning before work", "")],
        key="C1")
    second = reflect.ChatDoc(
        "b.md", "b", "second", "2025-07-20", "chatgpt", "creative", 8,
        [reflect.Turn(1, "2025-07-20", "I water the beans every morning too, same routine", "")],
        key="C2")
    raw = {"claims": JULY + HEDGED + [
        fact("The user waters.", ("C1", "I water the tomatoes every morning before work")),
        fact("The user mentions C2.", ("C1", "I water the tomatoes every morning before work"),
             ("C2", "I water the beans every morning too")),
        fact("The user waters the tomatoes every morning before work.",
             ("C2", "I water the beans every morning too, same routine")),
        {"kind": "bogus", "theme": "nope", "text": "x", "quotes": []},
        {"kind": "said", "theme": "taste", "text": "", "quotes": []},
        {"kind": "said", "theme": "taste", "text": "No quotes at all.", "quotes": []},
        fact("Rejected thing.", ("C1", "I water the tomatoes every morning before work"))]}
    kept, dropped, counts = reflect.check_claims(
        raw, "2025-07", [first, second],
        reflect.ClaimRules(["rejected thing"], ["pineapple"]), 3)
    actual = {"kept": [claim.to_dict() for claim in kept],
              "dropped": [claim.to_dict() for claim in dropped], "counts": dict(counts)}
    check_golden("reflect_check_claims", actual)
