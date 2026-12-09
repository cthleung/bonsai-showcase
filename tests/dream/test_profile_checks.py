"""Check the profile checks (dream/harness.py, blind_ab.py, stability.py, crosscheck.py) on a vault.

Every chat, claim, question and memory export here is made up, and the model is a fake that
answers by the JSON schema it's handed. No test reaches the real claude CLI or the real vault.
"""
import datetime
import json
import random
import re
from collections import Counter

import pytest

import dream.filter
from capture.chatnote import Chat, Turn, write_chat
from common.notes import read_note, write_note
from dream import blind_ab, crosscheck, guards, harness, propose, reflect, stability
from tests.dream.conftest import write

DAY = "2026-11-19"
NOW = datetime.datetime(2026, 11, 19, 11, 0)
MONTHS = ["2025-07", "2025-08"]
CHAT_HEADER = re.compile(r"^# Chats from (\S+)( to \S+)?$", re.M)
CHECK_LINE = re.compile(r"^- (K\d+) \[\w+\] (.*?) \| quotes:", re.M)
QUESTION_LINE = re.compile(r"^- (Q\d+): (.*)$", re.M)
ARM_WORDS = re.compile(r"replay|one.?shot", re.I)


def quiet(message):
    """Drop a log line, so the tests' output stays clean."""


@pytest.fixture(autouse=True)
def no_real_claude(monkeypatch):
    """Fail any test that reaches the real claude CLI."""
    def refuse(*args, **options):
        """Stop the test that got here."""
        pytest.fail("a test tried to run the real claude CLI")
    monkeypatch.setattr(propose, "subprocess_runner", refuse)


class Rounds(list):
    """Give the first answer on the first call with a key, the second on the second, and so on."""


class Model:
    """Stand in for `claude -p`: answer by the schema handed over and note every call made."""

    def __init__(self, claims=None, unsupported_later=(), pairs=None, events=None):
        """Keep the claims to give per month (or "one-shot"), and how to answer the rest."""
        self.claims = claims or {}
        self.unsupported_later = set(unsupported_later)
        self.pairs = pairs or []
        self.events = events if events is not None else []
        self.calls = []
        self.rounds = Counter()

    def __call__(self, args, stdin_text, cwd):
        """Answer one call the way claude's JSON output does."""
        schema = json.loads(args[args.index("--json-schema") + 1])
        kind = next(iter(schema["properties"]))
        self.calls.append((kind, stdin_text))
        self.events.append(kind)
        self.rounds[kind] += 1
        answer = getattr(self, f"answer_{kind}", lambda prompt: {kind: []})(stdin_text)
        return {"type": "result", "subtype": "success", "is_error": False, "total_cost_usd": 0.05,
                "modelUsage": {"claude-sonnet-5-5": {}}, "structured_output": answer}

    def answer_claims(self, prompt):
        """Return the claims set up for the month or the span the prompt reads."""
        header = CHAT_HEADER.search(prompt)
        key = harness.ONE_SHOT_LABEL if header.group(2) else header.group(1)
        given = self.claims.get(key, [])
        if isinstance(given, Rounds):
            given = given[self.rounds[f"claims {key}"]]
            self.rounds[f"claims {key}"] += 1
        return {"claims": given}

    def answer_verdicts(self, prompt):
        """Say supported to every claim, except the later-round ones set up to fail."""
        later = self.rounds["verdicts"] > 1
        verdicts = []
        for check_id, text in CHECK_LINE.findall(prompt):
            status = "unsupported" if later and text in self.unsupported_later else "supported"
            verdicts.append({"id": check_id, "status": status, "evidence": "the turn says so",
                             "source": "C1"})
        return {"verdicts": verdicts}

    def answer_answers(self, prompt):
        """Answer each question with how many claims the list holds and the first one's words."""
        known = prompt.split("# What is known about the user", 1)[1].split("# Questions", 1)[0]
        lines = [line for line in known.splitlines() if line.startswith("- [")]
        first = lines[0].split("] ", 1)[1] if lines else "nothing"
        return {"answers": [{"id": question, "answer": f"{len(lines)} lines; first: {first}"}
                            for question, _ in QUESTION_LINE.findall(prompt)]}

    def answer_pairs(self, prompt):
        """Return the pairs set up for the claims this batch shows."""
        shown = set(re.findall(r"^- (P\d+) ", prompt, re.M))
        return {"pairs": [pair for pair in self.pairs if pair["claim"] in shown
                          or pair["claim"] == "P99"]}

    def prompts(self, kind):
        """Return the prompts of every call of one kind, in order."""
        return [prompt for called, prompt in self.calls if called == kind]


def refuse_calls(args, stdin_text, cwd):
    """Fail a test whose dry run reached a model runner."""
    pytest.fail("a dry run reached the model runner")


def fact(text, *quotes, kind="said", theme="taste"):
    """Return one claim as the extractor gives it."""
    return {"kind": kind, "theme": theme, "text": text,
            "quotes": [{"chat": chat_key, "quote": quote} for chat_key, quote in quotes]}


TOMATOES = fact("The user waters the tomatoes every morning before work.",
                ("C1", "I water the tomatoes every morning before work"))
METRIC = fact("The user wants answers in metric units.",
              ("C1", "please always answer me in metric units"), kind="told")
SHED = fact("The user painted the shed green.", ("C1", "I painted the shed green last weekend"))
NIGHT = fact("The user waters only at night.", ("C4", "I never water anything in the morning"))
CLAIMS = {"2025-07": [TOMATOES, METRIC], "2025-08": [SHED],
          harness.ONE_SHOT_LABEL: [METRIC, NIGHT]}


def add_chat(settings, chat_id, title, turns, created):
    """Write a made-up chat note and give it a score that counts as about the user."""
    dated = [Turn(turn[0], turn[1], turn[2] if len(turn) > 2 else created) for turn in turns]
    path, _ = write_chat(settings, Chat("chatgpt", chat_id, title, "https://x.invalid", created,
                                        created, dated, "chatgpt-export"), {}, today=created)
    profile_state = dream.filter.profile_state(settings.state, settings.vault, settings.vault)
    scores = dream.filter.load_scores(profile_state)
    meta, body = read_note(path)
    scores[path.relative_to(settings.vault).as_posix()] = {
        "score": 8, "whose": "user", "reason": "made up",
        "hash": dream.filter.chat_hash(meta, body),
        "chat_id": meta["chat_id"], "date": created, "month": created[:7],
        "filter_version": dream.filter.FILTER_VERSION}
    dream.filter.save_scores(profile_state, scores)
    return path


@pytest.fixture
def chats(settings):
    """Write four made-up chats, two in July 2025 and two in August 2025."""
    add_chat(settings, "c-a", "garden beds", [
        ("I water the tomatoes every morning before work", "Watering early is good."),
        ("please always answer me in metric units from now on", "Sure.")], "2025-07-03")
    add_chat(settings, "c-b", "seed order", [
        ("I water the beans every morning too, same routine", "Great routine."),
        ("ok I will try the yellow ones", "Lovely.")], "2025-07-20")
    add_chat(settings, "c-c", "shed paint", [("I painted the shed green last weekend", "Nice.")],
             "2025-08-02")
    add_chat(
        settings,
        "c-d",
        "lawn",
        [("I never water anything in the morning, only at night", "Ok.")],
        "2025-08-15",
    )
    return settings


def request_for(settings, model, out_folder, dry_run=False, cap_usd=5.0):
    """Return a Request for one check, on the scratch vault with the fake model."""
    return harness.Request(settings, None, cap_usd, out_folder, dry_run, model, NOW, quiet)


def spent(settings):
    """Return what the ledger holds for the profile work of the tests' day."""
    return guards.Budget(settings.state, dream.filter.spend_key(DAY), 1.0).spent()


def run_record(settings):
    """Return dream.reflect's run record for the tests' day."""
    profile_state = dream.filter.profile_state(settings.state, settings.vault, settings.vault)
    return guards.load_json(profile_state / "reflect" / f"run {DAY}.json", {})


# --- the two arms -------------------------------------------------------------------------------

def one_shot(session, inputs, folder):
    """Plan the one-shot for both months and build its claims, the way the blind A/B does."""
    return harness.build_claims(session, inputs,
                                harness.plan_one_shot(session, inputs, MONTHS, folder))


def test_replay_builds_what_dream_reflect_builds_from_the_same_answers(chats, tmp_path):
    """Pin the replay arm to reflect: the same prompts word for word, and the same claims kept."""
    spike_model = Model(CLAIMS)
    assert reflect.run(chats, reflect.SpikeRequest(
        months=MONTHS, output_dir=tmp_path / "spike", cap_usd=5.0, runner=spike_model, now=NOW,
        log=quiet)) == 0
    spike_kept = sorted(claim["text"] for claim in run_record(chats)["claims"]
                        if claim["status"] in reflect.KEEP)
    model = Model(CLAIMS)
    with harness.open_harness(request_for(chats, model, tmp_path / "out")) as session:
        inputs = harness.load_inputs(session)
        made = harness.replay(session, inputs, MONTHS, session.cache_folder("replay test"))
    assert sorted(claim.text for claim in made.kept) == spike_kept
    assert model.prompts("claims") == spike_model.prompts("claims")
    assert model.prompts("verdicts") == spike_model.prompts("verdicts")
    assert "The user waters the tomatoes every morning before work. (2025-07-03)" in \
        model.prompts("claims")[1]


def test_one_shot_reads_every_month_in_one_call_with_nothing_carried_over(chats, tmp_path):
    """Check the one-shot is one extract call over both months' chats, worded for the span."""
    model = Model(CLAIMS)
    with harness.open_harness(request_for(chats, model, tmp_path / "out")) as session:
        inputs = harness.load_inputs(session)
        made = one_shot(session, inputs, session.cache_folder("one-shot test"))
    (prompt,) = model.prompts("claims")
    assert "You read the user's AI chats from 2025-07 to 2025-08" in prompt
    assert "# Chats from 2025-07 to 2025-08" in prompt
    assert "I water the tomatoes every morning" in prompt and "only at night" in prompt
    assert "# Already noted (facts kept from earlier months)\n\n(none)" in prompt
    assert sorted(claim.text for claim in made.kept) == [METRIC["text"], NIGHT["text"]]
    assert all(claim.claim_id.startswith("one-shot#") for claim in made.kept)


def test_the_one_shot_prompt_fails_loudly_when_reflect_rewords_its_prompt(monkeypatch):
    """Stop with HarnessError instead of sending a prompt that still says one month."""
    monkeypatch.setattr(harness, "ONE_MONTH_PHRASE", "a phrase reflect never had")
    inputs = harness.Inputs({}, set(), [], "", [], [], "")
    with pytest.raises(harness.HarnessError):
        harness.one_shot_prompt(MONTHS, [], inputs)


def test_the_one_shot_shows_every_turn_replay_shows_of_a_long_chat(chats, tmp_path):
    """Show a long chat picked up again a month later once per month, so no turn gets cut.

    Each month's part fits under reflect's MAX_CHAT_CHARS, and the two together don't, so one
    merged block would lose the later turns that replay showed.
    """
    filler = "garden notes " * 150
    turns = [(f"july marker {number} {filler}", "Ok.", "2025-07-10") for number in range(1, 5)]
    turns += [(f"august marker {number} {filler}", "Ok.", "2025-08-10") for number in range(1, 5)]
    add_chat(chats, "c-long", "long garden log", turns, "2025-07-10")
    model = Model(CLAIMS)
    with harness.open_harness(request_for(chats, model, tmp_path / "out")) as session:
        inputs = harness.load_inputs(session)
        harness.replay(session, inputs, MONTHS, session.cache_folder("replay test"))
        one_shot(session, inputs, session.cache_folder("one-shot test"))
    *replay_prompts, one_shot_prompt = model.prompts("claims")
    for month, prompt in (("july", replay_prompts[0]), ("august", replay_prompts[1])):
        for number in range(1, 5):
            assert f"{month} marker {number} " in prompt
            assert f"{month} marker {number} " in one_shot_prompt
    assert 4 * len(filler) < reflect.MAX_CHAT_CHARS < 8 * len(filler)


BIKE = "The user keeps their bike in the hallway."
HELMET = "The user hangs their helmet on a hook."


def test_the_one_shot_checker_is_pointed_at_the_block_that_holds_each_quote(chats, tmp_path):
    """Cite a quote from the July part of a chat that spans two months by its July block.

    The fact-checker used to be told the chat's last block for every quote from it, so a
    July quote pointed at the August block, which doesn't hold the July turn.
    """
    add_chat(chats, "c-long", "bike log", [
        ("I keep my bike in the hallway by the door", "Ok.", "2025-07-10"),
        ("I keep my helmet hanging on the hallway hook", "Ok.", "2025-08-10")], "2025-07-10")
    model = Model()
    with harness.open_harness(request_for(chats, model, tmp_path / "out")) as session:
        inputs = harness.load_inputs(session)
        joined = harness.join_months([harness.select_month(session, inputs, month)
                                      for month in MONTHS])
        blocks = {chat.key: chat for chat in joined if "bike log" in chat.note_path}
        by_month = {chat.turns[0].date[:7]: key for key, chat in blocks.items()}
        model.claims = {harness.ONE_SHOT_LABEL: [
            fact(BIKE, (by_month["2025-07"], "I keep my bike in the hallway by the door")),
            fact(HELMET, (by_month["2025-08"], "I keep my helmet hanging on the hallway hook"))]}
        one_shot(session, inputs, session.cache_folder("one-shot test"))
    (prompt,) = model.prompts("verdicts")
    cited = re.findall(r"^- K\d+ \[\w+\] (.*?) \| quotes: (C\d+) turn (\d+):", prompt, re.M)
    assert len(blocks) == 2
    assert {text: key for text, key, _ in cited} == {BIKE: by_month["2025-07"],
                                                     HELMET: by_month["2025-08"]}
    for _, key, turn_number in cited:
        assert int(turn_number) in [turn.number for turn in blocks[key].turns]


def test_a_check_never_writes_under_the_profile_folder(chats, tmp_path):
    """Refuse an --out under 2 Areas/Profile/ before any model call."""
    model = Model(CLAIMS)
    out_folder = chats.vault / reflect.PROFILE_REL / "checks"
    assert stability.run(request_for(chats, model, out_folder), "2025-07") == 2
    assert model.calls == []


def test_a_check_never_writes_into_the_memory_exports(chats, tmp_path):
    """Refuse an --out under 3 Resources/imports/, which reflect and the cross-check read back."""
    model = Model(CLAIMS)
    out_folder = chats.vault / reflect.IMPORTS_DIR
    assert crosscheck.run(request_for(chats, model, out_folder)) == 2
    assert stability.run(request_for(chats, model, out_folder / "checks"), "2025-07") == 2
    assert model.calls == []


def test_a_paid_check_needs_a_cap(chats, tmp_path):
    """Refuse a check with no cap, and make --cap-usd a required flag on every paid command."""
    model = Model(CLAIMS)
    request = request_for(chats, model, tmp_path / "out", cap_usd=None)
    assert stability.run(request, "2025-07") == 2
    assert crosscheck.run(request) == 2
    assert model.calls == []
    with pytest.raises(SystemExit):
        blind_ab.main(["run", "--from", "2025-07", "--to", "2025-08", "--questions", "q.md"])
    with pytest.raises(SystemExit):
        stability.main(["--month", "2025-07"])
    with pytest.raises(SystemExit):
        crosscheck.main([])


# --- the blind A/B ------------------------------------------------------------------------------

@pytest.fixture
def questions(tmp_path, chats):
    """Write a made-up held-back questions file outside the vault and the repo."""
    (chats.state / dream.filter.EXCLUDE_FILE).write_text("secret plan\n", encoding="utf-8")
    path = tmp_path / "held back" / "questions.md"
    path.parent.mkdir()
    path.write_text("# My held-back questions\n\n- How does the user water their garden?\n"
                    "1. What units does the user want?\nDid the user paint anything?\n\n"
                    "What is the secret plan?\nWhat color is the shed?\n", encoding="utf-8")
    return path


def run_ab(settings, model, questions_path, out_folder, dry_run=False):
    """Run the blind A/B for both months with a fixed draw."""
    comparison = blind_ab.Comparison(MONTHS, questions_path, seed=1)
    return blind_ab.run(request_for(settings, model, out_folder, dry_run), comparison)


def read_key(settings, sheet_path):
    """Return the key saved for a sheet."""
    meta, _ = read_note(sheet_path)
    return guards.load_json(blind_ab.key_path(settings.state, meta[blind_ab.SHEET_ID_FIELD]), {})


def test_the_ab_reads_the_questions_only_after_both_arms_are_built(chats, questions, tmp_path,
                                                                   monkeypatch):
    """Open the questions file after every extract and check call, and before any answer."""
    events = []
    real_read = blind_ab.read_questions

    def spy(*args):
        """Note when the questions file is read, then read it."""
        events.append("read questions")
        return real_read(*args)
    monkeypatch.setattr(blind_ab, "read_questions", spy)
    model = Model(CLAIMS, events=events)
    assert run_ab(chats, model, questions, tmp_path / "out") == 0
    read_at = events.index("read questions")
    assert {"claims", "verdicts"} <= set(events[:read_at])
    assert set(events[read_at + 1:]) == {"answers"} and events.count("answers") == 2
    for prompt in model.prompts("claims") + model.prompts("verdicts"):
        assert "held-back" not in prompt and "color is the shed" not in prompt


def test_the_sheet_never_says_which_arm_wrote_which_answer(chats, questions, tmp_path):
    """Write A and B in a drawn order, keep the key in BONSAI_STATE, name no arm on the sheet."""
    model = Model(CLAIMS)
    assert run_ab(chats, model, questions, tmp_path / "out") == 0
    sheet_path = tmp_path / "out" / blind_ab.SHEET_NAME
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == [blind_ab.SHEET_NAME]
    text = sheet_path.read_text(encoding="utf-8")
    assert not ARM_WORDS.search(text)
    assert "secret plan" not in text and "Q5" not in text
    key = read_key(chats, sheet_path)
    draw = random.Random(1)
    expected_first = [draw.random() < 0.5 for _ in range(4)]
    assert [key["slots"][f"Q{number}"]["A"] == "replay" for number in range(1, 5)] == expected_first
    assert set(expected_first) == {True, False}
    for number in range(1, 5):
        slots = key["slots"][f"Q{number}"]
        for slot in "AB":
            assert f"**{slot}:** {key['answers'][slots[slot]][f'Q{number}']}" in text
    assert key["answers"]["replay"]["Q1"].startswith("3 lines; first: The user waters the tomatoes")
    assert key["answers"]["one-shot"]["Q1"].startswith("2 lines; first: The user waters only")


def tick(text, question, label, note=""):
    """Tick one box in a question's section of the sheet, and add a note when given one."""
    start = text.index(f"## {question}. ")
    end = text.find("\n## Q", start + 1)
    end = len(text) if end < 0 else end
    section = text[start:end].replace(f"- [ ] {label}", f"- [x] {label}", 1)
    if note:
        section = section.replace("Note:", f"Note: {note}", 1)
    return text[:start] + section + text[end:]


def test_score_unblinds_the_ticks_and_counts_each_arm(chats, questions, tmp_path):
    """Turn each ticked A or B back into its arm, and count ties, unmarked and doubled ticks."""
    assert run_ab(chats, Model(CLAIMS), questions, tmp_path / "out") == 0
    sheet_path = tmp_path / "out" / blind_ab.SHEET_NAME
    key = read_key(chats, sheet_path)
    text = sheet_path.read_text(encoding="utf-8")
    text = tick(text, "Q1", "A is better", note="close call")
    text = tick(text, "Q2", "B is better")
    text = tick(tick(text, "Q3", "A is better"), "Q3", "B is better")
    sheet_path.write_text(text, encoding="utf-8")
    assert blind_ab.score(chats, sheet_path, log=quiet, now=NOW) == 0
    scored = read_key(chats, sheet_path)
    assert scored["picks"] == {"Q1": "A", "Q2": "B", "Q3": blind_ab.MORE_THAN_ONE, "Q4": ""}
    wins = Counter([key["slots"]["Q1"]["A"], key["slots"]["Q2"]["B"]])
    result = (tmp_path / "out" / blind_ab.RESULT_NAME).read_text(encoding="utf-8")
    assert f"- Replay won: {wins['replay']}\n" in result
    assert f"- One-shot won: {wins['one-shot']}\n" in result
    assert "- Not marked: 2\n" in result and "Your note: close call" in result
    assert blind_ab.score(chats, sheet_path, log=quiet, now=NOW) == 2   # never overwrites


def test_the_ab_dry_run_spends_nothing_and_never_opens_the_questions(chats, questions, tmp_path,
                                                                     monkeypatch):
    """Make no model call, put nothing on the ledger, write no note and leave the questions shut."""
    def refuse_read(*args):
        """Fail the test that got here."""
        pytest.fail("a dry run opened the questions file")
    monkeypatch.setattr(blind_ab, "read_questions", refuse_read)
    lines = []
    request = request_for(chats, refuse_calls, tmp_path / "out", dry_run=True)
    request.log = lines.append
    assert blind_ab.run(request, blind_ab.Comparison(MONTHS, questions)) == 0
    assert spent(chats) == 0.0
    assert not (tmp_path / "out").exists()
    assert any("replay: dry run: its first call that isn't in the cache" in line for line in lines)
    assert any("the questions file" in line and "stays unopened" in line for line in lines)


def test_the_ab_dry_run_uses_answers_already_in_the_cache(chats, questions, tmp_path,
                                                          monkeypatch):
    """Report both arms as cached after a real run, still without a single model call."""
    assert run_ab(chats, Model(CLAIMS), questions, tmp_path / "out") == 0
    monkeypatch.setattr(blind_ab, "read_questions", refuse_calls)
    lines = []
    request = request_for(chats, refuse_calls, None, dry_run=True)
    request.log = lines.append
    assert blind_ab.run(request, blind_ab.Comparison(MONTHS, questions)) == 0
    assert any("replay is in the cache, with 3 claims kept" in line for line in lines)
    assert any("one-shot is in the cache, with 2 claims kept" in line for line in lines)


def test_a_one_shot_too_big_for_one_call_is_refused_before_replay_spends(chats, questions,
                                                                         tmp_path, monkeypatch):
    """Refuse the one-shot's size before any call, in a real run and in a dry run."""
    monkeypatch.setattr(harness, "ONE_SHOT_MAX_CHARS", 1000)
    model = Model(CLAIMS)
    assert run_ab(chats, model, questions, tmp_path / "out") == 2
    assert run_ab(chats, refuse_calls, questions, tmp_path / "out", dry_run=True) == 2
    assert model.calls == [] and spent(chats) == 0.0
    assert not (tmp_path / "out").exists()


def test_the_ab_stops_before_the_questions_when_the_months_have_no_chats(chats, questions,
                                                                         tmp_path, monkeypatch):
    """Stop with 1 before any call on a vault dream.filter hasn't scored, questions unopened."""
    monkeypatch.setattr(blind_ab, "read_questions", refuse_calls)
    profile_state = dream.filter.profile_state(chats.state, chats.vault, chats.vault)
    dream.filter.save_scores(profile_state, {})
    model = Model(CLAIMS)
    assert run_ab(chats, model, questions, tmp_path / "out") == 1
    assert model.calls == [] and spent(chats) == 0.0
    assert not (tmp_path / "out").exists()


def test_the_ab_stops_before_the_questions_when_neither_arm_kept_a_claim(chats, questions,
                                                                         tmp_path, monkeypatch):
    """Stop with 1 and leave the questions unopened when both lists came back empty."""
    monkeypatch.setattr(blind_ab, "read_questions", refuse_calls)
    model = Model()
    assert run_ab(chats, model, questions, tmp_path / "out") == 1
    assert "answers" not in model.events and model.prompts("claims")
    assert not (tmp_path / "out").exists()


def test_a_shorter_ab_from_the_same_start_reads_replay_from_the_cache(chats, questions, tmp_path):
    """Pay for replay's months once, since a month's prompt never depends on the months after it."""
    model = Model(CLAIMS)
    assert run_ab(chats, model, questions, tmp_path / "one") == 0
    assert sum(harness.ONE_MONTH_PHRASE in prompt for prompt in model.prompts("claims")) == 2
    comparison = blind_ab.Comparison(["2025-07"], questions, seed=1)
    assert blind_ab.run(request_for(chats, model, tmp_path / "two"), comparison) == 0
    assert sum(harness.ONE_MONTH_PHRASE in prompt for prompt in model.prompts("claims")) == 2


def test_a_fact_kept_in_two_months_shows_once_in_the_answer_list():
    """Fold replay's repeats of one fact into one line with both quotes, as the one-shot does."""
    def kept(month, date, quote):
        """Return a kept fact from one month, quoting one turn."""
        made = reflect.Claim(f"{month}#01", month, "said", "taste", TOMATOES["text"])
        made.quotes = [{"rel": "a", "stem": "a", "turn": 1, "date": date, "quote": quote}]
        made.status = "supported"
        return made
    july = kept("2025-07", "2025-07-03", "I water the tomatoes every morning")
    august = kept("2025-08", "2025-08-02", "still watering the tomatoes every morning")
    listed = blind_ab.render_profile([july, august])
    assert listed.count(TOMATOES["text"]) == 1
    assert "(2025-07-03)" in listed and "(2025-08-02)" in listed
    assert len(july.quotes) == 1   # the arm's own claims stay as they were


def test_the_questions_file_stays_out_of_the_vault_and_the_repo(chats, tmp_path):
    """Refuse a questions file in the vault or the repo before any model call."""
    model = Model(CLAIMS)
    in_vault = write(chats.vault, "0 Inbox/win/questions.md", "Where does the user live?\n")
    in_repo = harness.REPO_ROOT / "tests" / "dream" / "conftest.py"
    for path in (in_vault, in_repo, tmp_path / "missing.md"):
        comparison = blind_ab.Comparison(MONTHS, path)
        assert blind_ab.run(request_for(chats, model, tmp_path / "out"), comparison) == 2
    assert model.calls == []


def test_question_lines_lose_their_markers_and_headings_are_skipped():
    """Take off list markers, and skip blank and # lines."""
    assert blind_ab.question_text("- How old is the shed?") == "How old is the shed?"
    assert blind_ab.question_text("12. What  units?") == "What units?"
    assert blind_ab.question_text("# a heading") == ""
    assert blind_ab.question_text("   ") == ""


def test_the_sign_test_gives_the_exact_two_sided_value():
    """Check the sign test on a few counts worked out by hand."""
    assert blind_ab.sign_test(0, 0) == 1.0
    assert blind_ab.sign_test(3, 3) == 1.0
    assert blind_ab.sign_test(5, 0) == pytest.approx(2 / 32)
    assert blind_ab.sign_test(1, 9) == pytest.approx(2 * 11 / 1024)


# --- the stability check ------------------------------------------------------------------------

BEANS = fact("The user waters the beans every morning.",
             ("C2", "I water the beans every morning too"))
YELLOW = fact("The user will try the yellow beans.", ("C2", "ok I will try the yellow ones"))
CORN = fact("The user grows corn.", ("C1", "I grow corn on the north side of the yard"))
REWORDED_METRIC = fact("The user asked for metric units in every answer.",
                       ("C1", "please always answer me in metric units"), kind="told")
WATERING_CAN = fact("The user bought a red watering can.",
                    ("C3", "I bought a new watering can in red"))


@pytest.fixture
def july(chats):
    """Add a third July chat, so the second run can find a claim the first didn't."""
    add_chat(chats, "c-e", "watering can", [("I bought a new watering can in red", "Nice.")],
             "2025-07-25")
    return chats


def test_stability_runs_the_month_twice_and_reports_what_changed(july, tmp_path):
    """Call the model afresh for each run, and sort the claims into kept, reworded and dropped."""
    first = [TOMATOES, METRIC, YELLOW, BEANS, CORN]
    second = [TOMATOES, REWORDED_METRIC, WATERING_CAN, BEANS, CORN]
    model = Model({"2025-07": Rounds([first, second])}, unsupported_later=[BEANS["text"]])
    assert stability.run(request_for(july, model, tmp_path / "out"), "2025-07") == 0
    extracts = model.prompts("claims")
    assert len(extracts) == 2 and extracts[0] == extracts[1]
    meta, body = read_note(tmp_path / "out" / "stability 2025-07.md")
    assert meta["visibility"] == "private"
    sections = dict(re.findall(r"^## (.+?)\n\n(.*?)(?=^## |\Z)", body, re.M | re.S))
    assert TOMATOES["text"] in sections[stability.SAME]
    assert METRIC["text"] in sections[stability.REWORDED]
    assert REWORDED_METRIC["text"] in sections[stability.REWORDED]
    assert f"{YELLOW['text']} Run 2 had nothing like it." in sections[stability.FIRST_ONLY]
    assert f"{BEANS['text']} Run 2 dropped it (fact-checker: unsupported)." in \
        sections[stability.FIRST_ONLY]
    assert f"{WATERING_CAN['text']} Run 1 had nothing like it." in sections[stability.SECOND_ONLY]
    assert "- Dropped in both: 1.\n" in body
    assert "- Kept in both runs: 2 of the 5 claims kept in either (40%).\n" in body
    assert reflect.check_written(body) == []


def test_a_stability_rerun_on_the_same_day_reads_both_runs_from_the_cache(july, tmp_path):
    """Pay for each run once a day, so a second report costs nothing."""
    model = Model({"2025-07": Rounds([[TOMATOES], [METRIC]])})
    assert stability.run(request_for(july, model, tmp_path / "one"), "2025-07") == 0
    calls = len(model.calls)
    assert stability.run(request_for(july, refuse_calls, tmp_path / "two"), "2025-07") == 0
    assert len(model.calls) == calls
    assert (tmp_path / "two" / "stability 2025-07.md").is_file()


def test_the_stability_dry_run_spends_nothing(july, tmp_path):
    """Make no model call and write nothing in a dry run."""
    lines = []
    request = request_for(july, refuse_calls, tmp_path / "out", dry_run=True)
    request.log = lines.append
    assert stability.run(request, "2025-07") == 0
    assert spent(july) == 0.0 and not (tmp_path / "out").exists()
    assert sum("stability run" in line and "dry run" in line for line in lines) == 2


def checked_claim(text, quote, note_path="a", kind="said"):
    """Return a claim the fact-checker kept, with one quote from the chat at `note_path`."""
    made = reflect.Claim(f"m#{len(text)}", "2025-07", kind, "taste", text)
    made.quotes = [{"rel": note_path, "stem": note_path, "turn": 1, "date": "2025-07-01",
                    "quote": quote}]
    made.status = "supported"
    return made


def test_pairing_prefers_the_same_words_then_a_shared_quote():
    """Pair the exact match first, so a reworded claim pairs with what it rewords."""
    same = checked_claim("The user likes tea.", "I drink tea every day at work")
    reworded = checked_claim("The user drinks tea daily.", "I drink tea every day")
    other = checked_claim("The user owns a bike.", "my bike is green and old")
    pairs = stability.pair_claims([same, other],
                                  [reworded, checked_claim("The user likes tea.", "x y")])
    groups = Counter(pair.group() for pair in pairs)
    assert groups == {stability.SAME: 1, stability.FIRST_ONLY: 1, stability.SECOND_ONLY: 1}


def test_claims_that_share_only_words_never_count_as_kept_in_both():
    """List opposite claims that share most of their words apart, outside the kept-in-both share."""
    dark = checked_claim("The user prefers dark mode in their editor.",
                         "I switched my editor to dark mode", note_path="a")
    light = checked_claim("The user prefers light mode in their editor.",
                          "light mode is easier on my eyes", note_path="b")
    pairs = stability.pair_claims([dark], [light])
    assert [pair.group() for pair in pairs] == [stability.MAYBE]
    runs = [harness.Claims(kept=[dark], checked=[dark]),
            harness.Claims(kept=[light], checked=[light])]
    _, body = stability.render_report(stability.Check("2025-07", 2, runs, pairs), DAY)
    assert "- Kept in both runs: 0 of the 1 claims kept in either (0%).\n" in body
    assert f"## {stability.MAYBE}\n\n- Run 1: [fact] {dark.text}\n  Run 2: [fact] {light.text}" \
        in body
    assert reflect.check_written(body) == []
    light.status, light.dropped = "unsupported", "fact-checker: unsupported"
    (pair,) = stability.pair_claims([dark], [light])
    assert pair.group() == stability.FIRST_ONLY
    assert "Run 2 dropped a claim with most of the same words (fact-checker: unsupported)." in \
        "".join(stability.group_lines(stability.FIRST_ONLY, [pair]))


# --- the cross-check ----------------------------------------------------------------------------

LEGACY = ("The user wants every answer in metric units. They water their garden in the morning.\n\n"
          "The user is planning a secret plan for spring.\n\n"
          "Prefers tea over coffee.\n")
NEW = ("### Work\n\nThe user works on a garden app. They paint things on weekends.\n\n"
       "### Home\n\nThe user lives near the coast.\n")


@pytest.fixture
def exports(chats):
    """Write two made-up memory exports, one in plain paragraphs and one under headings."""
    write(chats.vault, f"{reflect.IMPORTS_DIR}/ChatGPT legacy memory.md", LEGACY)
    write(chats.vault, f"{reflect.IMPORTS_DIR}/ChatGPT new memory.md", NEW)
    (chats.state / dream.filter.EXCLUDE_FILE).write_text("secret plan\n", encoding="utf-8")
    return chats


def test_export_notes_split_into_sentences_under_their_headings():
    """Split plain paragraphs and headed paragraphs the same way, one sentence per item."""
    plain = crosscheck.note_items("legacy", LEGACY)
    assert [text for _, _, text in plain][:2] == [
        "The user wants every answer in metric units.", "They water their garden in the morning."]
    headed = crosscheck.note_items("new", NEW)
    assert ("new", "Work", "They paint things on weekends.") in headed
    assert ("new", "Home", "The user lives near the coast.") in headed
    listed = crosscheck.note_items("list", "### Likes\n\n- Likes tea\n- Owns a green bike\n")
    assert listed == [("list", "Likes", "Likes tea"), ("list", "Likes", "Owns a green bike")]


def test_the_cross_check_lists_what_each_side_has_alone(exports, tmp_path):
    """Check every id the model names, and work out both sides' leftovers from the real pairs."""
    assert reflect.run(exports, reflect.SpikeRequest(
        months=MONTHS, output_dir=tmp_path / "spike", cap_usd=5.0, runner=Model(CLAIMS), now=NOW,
        log=quiet)) == 0
    claims = crosscheck.read_claims(sorted(
        (dream.filter.profile_state(exports.state, exports.vault, exports.vault) / "reflect")
        .glob("run *.json"))[-1], [])
    keys = {claim["text"]: key for key, claim in claims.items()}
    pairs = [{"claim": keys[METRIC["text"]], "memory": "M1", "how": "same"},
             {"claim": keys[TOMATOES["text"]], "memory": "M2", "how": "close"},
             {"claim": keys[SHED["text"]], "memory": "M1", "how": "disagrees"},
             {"claim": "P99", "memory": "M1", "how": "same"},
             {"claim": keys[METRIC["text"]], "memory": "M99", "how": "same"}]
    model = Model(pairs=pairs)
    assert crosscheck.run(request_for(exports, model, tmp_path / "out")) == 0
    (prompt,) = model.prompts("pairs")
    assert "secret plan" not in prompt and "The user lives near the coast." in prompt
    _, body = read_note(tmp_path / "out" / crosscheck.REPORT_NAME)
    sections = dict(re.findall(r"^## (.+?)\n\n?(.*?)(?=^## |\Z)", body, re.M | re.S))
    assert METRIC["text"] in sections["In both"] and TOMATOES["text"] in sections["In both"]
    assert SHED["text"] in sections["Where they disagree"]
    assert sections["Only in the profile"].strip() == "None."
    alone = sections["Only in the memory exports"]
    assert '"Prefers tea over coffee."' in alone and '"The user lives near the coast."' in alone
    assert "metric units" not in alone
    assert "### ChatGPT new memory (3)" in alone


def test_the_cross_check_leaves_out_claims_from_a_chat_excluded_after_the_run(exports, tmp_path):
    """Keep a claim from a chat marked excluded since the run record away from the model."""
    assert reflect.run(exports, reflect.SpikeRequest(
        months=MONTHS, output_dir=tmp_path / "spike", cap_usd=5.0, runner=Model(CLAIMS), now=NOW,
        log=quiet)) == 0
    (garden,) = exports.vault.rglob("*garden beds*.md")
    meta, body = read_note(garden)
    write_note(garden, {**meta, "excluded": "someone else's chat"}, body)
    lines = []
    model = Model()
    request = request_for(exports, model, tmp_path / "out")
    request.log = lines.append
    assert crosscheck.run(request) == 0
    (prompt,) = model.prompts("pairs")
    assert SHED["text"] in prompt
    assert TOMATOES["text"] not in prompt and METRIC["text"] not in prompt
    report = (tmp_path / "out" / crosscheck.REPORT_NAME).read_text(encoding="utf-8")
    assert "tomatoes" not in report and "metric units" not in report.split("## Only in the")[1]
    assert any("left out 2 claims quoting a chat" in line for line in lines)


def test_the_cross_check_dry_run_spends_nothing(exports, tmp_path):
    """Make no model call, put nothing on the ledger and write nothing in a dry run."""
    record = tmp_path / "run 2026-11-19.json"
    record.write_text(json.dumps({"claims": [
        {"kind": "said", "text": "The user paints.", "status": "supported", "quotes": []}]}),
        encoding="utf-8")
    lines = []
    request = request_for(exports, refuse_calls, tmp_path / "out", dry_run=True)
    request.log = lines.append
    assert crosscheck.run(request, record) == 0
    assert spent(exports) == 0.0 and not (tmp_path / "out").exists()
    assert any("crosscheck: dry run: its first call" in line for line in lines)


def test_the_cross_check_needs_a_run_record(exports, tmp_path):
    """Refuse when dream.reflect hasn't left a run record for this vault."""
    assert crosscheck.run(request_for(exports, Model(), tmp_path / "out")) == 2


def test_the_cross_check_leaves_out_claims_on_a_topic_added_after_the_run(exports, tmp_path):
    """Keep a claim that names an excluded topic, in its words or a quote, away from the model."""
    quote = {"rel": "a", "stem": "a", "turn": 1, "date": "2025-07-01"}
    record = tmp_path / "run 2026-11-19.json"
    record.write_text(json.dumps({"claims": [
        {"kind": "said", "text": "The user paints.", "status": "supported", "quotes": []},
        {"kind": "said", "text": "The user has a secret plan.", "status": "supported",
         "quotes": []},
        {"kind": "told", "text": "The user wants it kept quiet.", "status": "supported",
         "quotes": [{**quote, "quote": "keep the secret  plan between us"}]}]}),
        encoding="utf-8")
    assert [claim["text"] for claim in crosscheck.read_claims(record, ["secret plan"]).values()] \
        == ["The user paints."]
    model = Model()
    assert crosscheck.run(request_for(exports, model, tmp_path / "out"), record) == 0
    (prompt,) = model.prompts("pairs")
    assert "The user paints." in prompt and "secret" not in prompt and "quiet" not in prompt


# --- the command lines --------------------------------------------------------------------------

def test_each_command_line_reaches_its_check(chats, questions, tmp_path, monkeypatch):
    """Run every command from its flags as a dry run, which never reaches a model."""
    monkeypatch.setattr(harness, "load_settings", lambda: chats)
    vault_root = ["--vault", str(chats.vault), "--cap-usd", "1", "--dry-run"]
    assert blind_ab.main(["run", *vault_root, "--from", "2025-07", "--to", "2025-08",
                          "--questions", str(questions)]) == 0
    assert blind_ab.main(["score", "--sheet", str(tmp_path / "no sheet.md")]) == 2
    assert stability.main([*vault_root, "--month", "2025-07"]) == 0
    record = tmp_path / "run 2026-11-19.json"
    record.write_text(json.dumps({"claims": [
        {"kind": "said", "text": "The user paints.", "status": "supported", "quotes": []}]}),
        encoding="utf-8")
    write(chats.vault, f"{reflect.IMPORTS_DIR}/ChatGPT new memory.md", NEW)
    assert crosscheck.main([*vault_root, "--record", str(record)]) == 0
    ledger = guards.load_json(guards.dream_root(chats.state) / "spend.json", {})
    assert not any(ledger.values())   # the commands run on today's date, so check every day
    with pytest.raises(SystemExit):
        stability.main([*vault_root, "--month", "2025-13"])
