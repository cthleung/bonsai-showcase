"""Check dream/reflect.py: the quote matcher, question and claim rules, visibility and failed runs.

It also covers month ranges and stale scores. Every chat, quote and claim here is made up.
"""
import pytest

from common.notes import read_note, render
import dream.filter
from dream import guards, reflect
from dream.reflect import ChatDoc, Claim, Turn
from tests.dream.conftest import write  # noqa: F401
from tests.dream.test_reflect import (  # noqa: F401
    DAY, JULY, NOW, Model, chat, fact, months, no_real_claude, quiet, run, score)


def doc(text, note_path="a.md", visibility="private", key="C1", date="2025-07-02"):
    """Return a made-up chat with one turn of this text."""
    return ChatDoc(
        note_path,
        note_path[:-3],
        note_path[:-3],
        date,
        "chatgpt",
        visibility,
        5,
        [Turn(1, date, text, "")],
        key,
    )


def record(settings):
    """Return the run record reflect saved for the day."""
    profile_state = dream.filter.profile_state(settings.state, settings.vault, settings.vault)
    return guards.load_json(profile_state / "reflect" / f"run {DAY}.json", {})


def told(quote, note_path="a.md", visibility="private", month="2025-07", kind="told",
         text="The user wants short answers."):
    """Return a made-up supported claim that quotes this text."""
    return Claim(
        f"{month}#01",
        month,
        kind,
        "work",
        text,
        [
            {
                "rel": note_path,
                "stem": note_path[:-3],
                "turn": 1,
                "date": f"{month}-02",
                "quote": quote,
            }
        ],
        status="supported",
        visibility=visibility,
    )


# --- one quote matcher with word edges ----------------------------------------------------

@pytest.mark.parametrize("hay, quote, found", [
    ("I really dislike tomatoes in my salad", "like tomatoes in my salad", False),
    ("I want to use JavaScript for the front", "I want to use Java", False),
    ("I really like tomatoes in my salad", "like tomatoes in my salad", True),
    ("我真的很喜欢番茄沙拉", "很喜欢番茄沙拉", True),
    ("我用Rust写代码很久了，真的", "Rust写代码很久了", True),           # a CJK neighbour is an edge
    ("我真的很喜欢用Rust写代码", "我真的很喜欢用Rust", True),
    ("我用Rustlings写代码好多年", "我用Rust写代码好多年", False),
    ("나는Rust를 정말 오래 썼어요 진짜로", "Rust를 정말 오래 썼어요", True),
])
def test_find_quote_needs_word_edges(hay, quote, found):
    """Check find_quote only matches a quote that starts and ends on word edges."""
    assert (reflect.find_quote(quote, doc(hay))[0] is not None) is found


def test_find_quote_edges_hold_around_an_ellipsis():
    """Check the word edges still count on both sides of an ellipsis."""
    chat_doc = doc("I really dislike tomatoes in my salad, and then I left the table early")
    assert reflect.find_quote("like tomatoes in ... I left the table", chat_doc)[0] is None
    assert reflect.find_quote("dislike tomatoes in ... I left the table", chat_doc)[0] is not None


def test_check_question_uses_the_same_matcher():
    """Check a question's quotes go through the same matcher as a claim's."""
    cands = {"G1": told("I really dislike tomatoes in my salad")}

    def ask(text):
        """Check one question text against the candidate claims."""
        return reflect.check_question({"kind": "working", "based_on": ["G1"], "text": text}, cands)

    assert ask('You said "I really dislike tomatoes in my salad". Is that still true?')[0]
    # inside a word: "like" is the end of "dislike"
    assert ask('You said "like tomatoes in my salad". Is that still true?') == \
        (None, "a quote isn't one of the checked quotes")


def test_check_question_needs_the_minimum_length():
    """Check a question quote under the minimum length is dropped."""
    cands = {"G1": told("I really dislike tomatoes in my salad")}
    item = {"kind": "working", "based_on": ["G1"],
            "text": 'You said "tomatoes in my". Is that still true?'}
    assert reflect.check_question(item, cands) == (None, "a quote isn't one of the checked quotes")


# --- single-quoted spans in questions are checked too ------------------------------------

def _ask(text, quote="I don't like long answers at all"):
    """Run check_question on a made-up question text against one claim."""
    return reflect.check_question({"kind": "working", "based_on": ["G1"], "text": text},
                                  {"G1": told(quote)})


def test_a_single_quoted_span_must_be_a_checked_quote():
    """Check a single-quoted span in a question must be a checked quote."""
    question, why = _ask("You said \"I don't like long answers at all\" and 'I never read the "
                         "docs'. Is that still true?")
    assert question is None and why == "a quote isn't one of the checked quotes"


def test_a_checked_single_quoted_span_passes_and_apostrophes_are_not_spans():
    """Check a checked single-quoted span passes, and apostrophes don't count as spans."""
    question, why = _ask("You said 'I don't like long answers at all'. Is that still true?")
    assert question and why == ""
    # the apostrophes in don't, it's and the user's are not quote marks
    question, why = _ask("You said \"I don't like long answers at all\". Is it still the user's "
                         "rule, or isn't that so?")
    assert question and why == ""


def test_words_inside_a_checked_single_quote_skip_the_word_checks():
    """Check words inside a checked single quote skip the word checks."""
    question, why = _ask("You said 'I really love long answers here'. Is that still true?",
                         quote="I really love long answers here")
    assert question and why == ""


# --- the leading-question ban ------------------------------------------------------------

@pytest.mark.parametrize("text", [
    'You said "I don\'t like long answers at all", right?',
    'You said "I don\'t like long answers at all", right ? Yes',
    'Don’t you still think "I don\'t like long answers at all"?',
    'Don\'t you still think "I don\'t like long answers at all"?',
])
def test_leading_questions_are_dropped(text):
    """Check a leading question is dropped, whatever its punctuation."""
    if not text.endswith("?"):
        text += "?"
    question, why = _ask(text)
    assert question is None and why.startswith("leading:")


def test_alright_and_a_plain_question_pass():
    """Check "alright" and a plain question aren't read as leading."""
    assert _ask('You said "I don\'t like long answers at all". Is that still alright?')[0]
    assert _ask('You said "I don\'t like long answers at all". Does that still hold?')[0]


# --- a merged claim's visibility comes from all its chats ---------------------------------

NEOVIM = "I use Neovim for all my editing work"


@pytest.mark.parametrize("first, second",
                         [("public", "private"), ("private", "public"), ("public", "creative")])
def test_a_merged_claim_takes_the_visibility_of_all_its_chats(first, second):
    """Check a merged claim takes the strictest visibility of the chats it merges."""
    first_doc = doc(NEOVIM, "A.md", first, "C1")
    second_doc = doc(NEOVIM + ", at the clinic", "B.md", second, "C2", "2025-07-05")
    raw = {"claims": [fact("The user uses Neovim.", ("C1", NEOVIM)),
                      fact("The user uses Neovim.", ("C2", NEOVIM + ", at the clinic"))]}
    kept, _, counts = reflect.check_claims(
        raw, "2025-07", [first_doc, second_doc], reflect.ClaimRules()
    )
    assert counts["merged repeats"] == 1 and len(kept) == 1
    assert kept[0].chats == ["A.md", "B.md"] and kept[0].visibility == "private"


def test_a_merge_of_two_public_chats_stays_public():
    """Check a merge of two public chats stays public."""
    first_doc, second_doc = doc(NEOVIM, "A.md", "public", "C1"), doc(NEOVIM, "B.md", "public", "C2")
    raw = {"claims": [fact("The user uses Neovim.", ("C1", NEOVIM)),
                      fact("The user uses Neovim.", ("C2", NEOVIM))]}
    kept, _, _ = reflect.check_claims(raw, "2025-07", [first_doc, second_doc], reflect.ClaimRules())
    assert kept[0].visibility == "public"


# --- questions carry their claims' visibility into the diary ------------------------------

def test_check_question_stores_the_visibility_of_its_claims():
    """Check a question stores the visibility and months of the claims it is based on."""
    cands = {"G1": told("keep answers short please every time", "a.md", "creative"),
             "G2": told("private august words here for sure", "b.md", "private", "2025-08")}
    question, _ = reflect.check_question({"kind": "contradiction", "based_on": ["G1", "G2"],
                                          "text": 'You said "keep answers short please" and '
                                                  '"private august words here"?'},
                                         cands)
    assert question["visibility"] == "private" and question["months"] == ["2025-07", "2025-08"]
    question, _ = reflect.check_question({"kind": "working", "based_on": ["G1"],
                                          "text": 'You said "keep answers short please". Does that '
                                                  'hold?'}, cands)
    assert question["visibility"] == "creative"


def test_a_question_quoting_another_month_makes_the_diary_private():
    """Check a question that quotes another month makes the diary private."""
    claim = told("keep answers short please every time", visibility="creative")
    question = {"kind": "contradiction", "based_on": ["G1", "G2"],
                "text": 'You said "keep answers short please"?',
                "stems": ["a", "b"], "months": ["2025-07", "2025-08"], "visibility": "private"}
    meta, body = reflect.render_diary("2025-07", [claim], 1, DAY, [question])
    assert meta["visibility"] == "private" and "keep answers short" in body.split("## Questions")[1]
    diary = reflect.render_diary("2025-07", [claim], 1, DAY, [dict(question, visibility="creative")])
    assert diary[0]["visibility"] == "creative"
    assert reflect.render_diary("2025-07", [claim], 1, DAY, [])[0]["visibility"] == "creative"
    no_vis = {key: value for key, value in question.items() if key != "visibility"}
    assert reflect.render_diary("2025-07", [claim], 1, DAY, [no_vis])[0]["visibility"] == "private"


# --- the feeling ban covers interpretations, unknowns and contradictions only ------------

@pytest.mark.parametrize("text, said", [
    ("The user asked for a stress test of the API.",
     "please write a stress test for the API we built"),
    ("The user asked how Rust traits work.", "how do Rust traits work with generic functions"),
    ("The user asked to sum the values in a column.", "how do I sum the values in a column here"),
    ("The user built an identity provider.", "I built an identity provider for the app last week"),
    ("The user asked to fix a deeply nested loop.",
     "can you fix this deeply nested loop in my code"),
])
def test_a_did_claim_keeps_ordinary_words(text, said):
    """Check a did claim keeps ordinary words that look like a feeling."""
    kept, dropped, _ = reflect.check_claims({"claims": [fact(text, ("C1", said), kind="did")]},
                                            "2025-07",
                                            [doc(said)], reflect.ClaimRules())
    assert [claim.text for claim in kept] == [text] and dropped == []


@pytest.mark.parametrize("kind", ["interpretation", "contradiction", "unknown"])
def test_an_interpretation_naming_a_feeling_is_still_dropped(kind):
    """Check an interpretation, contradiction or unknown that names a feeling is still dropped."""
    first_doc, second_doc = (
        doc("I water the tomatoes every morning before work"),
        doc("I water the beans every morning too", "b.md", key="C2"),
    )
    claim = {"kind": kind, "theme": "life",
             "text": "The user is stressed about watering in two chats.",
             "quotes": [{"chat": "C1", "quote": "I water the tomatoes every morning"},
                        {"chat": "C2", "quote": "I water the beans every morning"}]}
    kept, dropped, _ = reflect.check_claims({"claims": [claim]}, "2025-07", [first_doc, second_doc],
                                            reflect.ClaimRules())
    assert kept == [] and dropped[0].dropped == "names a motive, feeling or trait: 'stressed'"


# --- a reworded claim goes through the claim rules again ---------------------------------

class Rewords(Model):
    """Rewrites each claim sent to the reword call with the text in `new`, by its position."""

    def __init__(self, claims, new, **options):
        """Keep the new texts to hand back for the reword call."""
        super().__init__(claims, **options)
        self.new = new

    def __call__(self, args, stdin_text, cwd):
        """Answer like Model, except a reword call gets the new texts by position."""
        result = super().__call__(args, stdin_text, cwd)
        if "Rewrite these" in stdin_text:
            result["structured_output"] = {"items": [{"id": str(position), "reason": "",
                                                      "description": "", "text": text}
                                                     for position, text in enumerate(self.new)]}
        return result


TWO_CHATS = [{"chat": "C1", "quote": "I water the tomatoes every morning"},
             {"chat": "C2", "quote": "I water the beans every morning too"}]


def test_a_reword_that_adds_a_feeling_is_dropped(settings, months, tmp_path):
    """Check a reword that adds a feeling is dropped before the fact checker."""
    claims = [{"kind": "interpretation", "theme": "life", "quotes": TWO_CHATS,
               "text": "The user probably waters plants in the morning in two chats."}]
    model = Rewords({"2025-07": claims},
                    ["The user loves watering plants in the morning, in two chats."])
    assert run(settings, model, tmp_path / "out") == 0
    assert model.prompts("verdicts") == []                   # never reached the fact-checker
    rec = record(settings)
    assert [claim["dropped"] for claim in rec["dropped"]] == [
        "names a motive, feeling or trait: 'loves'"
    ]
    assert rec["stats"]["dropped by rules"] == 1 and rec["stats"].get("held by writing rules",
                                                                      0) == 0
    assert "loves" not in (tmp_path / "out" / "spike diary 2025-07.md").read_text(encoding="utf-8")


def test_a_reword_that_matches_the_rejected_list_is_dropped(settings, months, tmp_path):
    """Check a reword that matches the rejected list is dropped."""
    write(
        settings.vault,
        reflect.REJECTED_REL,
        render(
            {"name": "rejected", "source": "author"}, "- The user wants answers in metric units.\n"
        ),
    )
    claims = [fact("The user maybe likes the metric system for replies.",
                   ("C1", "please always answer me in metric units"), kind="told")]
    model = Rewords({"2025-07": claims}, ["The user wants answers in metric units."])
    run(settings, model, tmp_path / "out")
    assert model.prompts("verdicts") == []
    assert record(settings)["dropped"][0]["dropped"].startswith("matches the rejected list")


def test_rule_drop_is_the_one_rule_check():
    """Check rule_drop is the one place the claim rules are applied."""
    claim = Claim("m#01", "2025-07", "did", "code", "The user asked for a stress test.")
    assert reflect.rule_drop(claim, reflect.ClaimRules()) is None
    claim.kind = "interpretation"
    assert reflect.rule_drop(claim, reflect.ClaimRules()).startswith("names a motive")
    claim.kind, claim.text = "said", "The user likes the metric system."
    assert reflect.rule_drop(
        claim, reflect.ClaimRules(["The user likes the metric system."])
    ).startswith("matches the rejected list")


# --- links and the user's own checked quotes skip the writing bans ------------------------

QUOTES = [{"quote": "I will look at the bug maybe later tonight"}]


def test_links_and_checked_quotes_are_left_out_of_the_ban_check():
    """Check links and checked quotes are left out of the ban check."""
    assert reflect.claim_hits("The user asked for a recipe in [[2025-07-20 What to cook today "
                              "(ab12cd34)]].", []) == []
    assert reflect.claim_hits('The user called it "maybe later" in a chat.', QUOTES) == []
    assert reflect.claim_hits("The user called it 'maybe later' in a chat.", QUOTES) == []
    # a quoted span nobody checked still counts, and so do the claim's own words
    assert reflect.claim_hits('The user called it "maybe tomorrow" in a chat.', QUOTES)
    assert reflect.claim_hits('The user maybe called it "maybe later" in a chat.', QUOTES)
    assert reflect.claim_hits('The user called it "like the bug maybe" in a chat.',
                              QUOTES)   # not on word edges


@pytest.fixture
def cook(settings, months):
    """Write and score a made-up chat about dinner and return its link."""
    path = chat(settings, "c-r", "what to cook today",
                [("please give me a dinner recipe with the beans", "Sure.", None)],
                "2025-07-25")
    score(settings, path)
    return "[[" + path.stem + "]]"


def test_a_claim_with_a_link_is_not_reworded(settings, cook, tmp_path):
    """Check a claim that already has a link isn't sent to the reword call."""
    model = Model({"2025-07": [fact("The user asked for a dinner recipe in C3.",
                                    ("C3", "please give me a dinner recipe with the beans"),
                                    kind="did")]})
    assert run(settings, model, tmp_path / "out") == 0
    assert model.prompts("items") == []
    assert [claim["text"] for claim in record(settings)["claims"]] == [
        f"The user asked for a dinner recipe in {cook}."
    ]


def test_a_reword_must_leave_links_alone(settings, cook, tmp_path):
    """Check a reword that changes a link is dropped."""
    claims = [fact("The user probably asked for a dinner recipe in C3.",
                   ("C3", "please give me a dinner recipe with the beans"), kind="did"),
              fact("The user probably asked for a recipe with beans in C3.",
                   ("C3", "please give me a dinner recipe with the beans"), kind="did")]
    model = Rewords({"2025-07": claims}, ["The user asked for a dinner recipe.",
                                          f"The user asked for a recipe with beans in {cook}."])
    run(settings, model, tmp_path / "out")
    assert cook in model.prompts("items")[0]
    rec = record(settings)
    assert [claim["text"]
            for claim in rec["claims"]] == [f"The user asked for a recipe with beans in {cook}."]
    assert [claim["dropped"] for claim in rec["dropped"]] == [
        "writing rules: the reword changed a link"
    ]


# --- a failed run writes no notes --------------------------------------------------------

FAILED = {"type": "result", "subtype": "error_max_budget_usd", "is_error": True,
          "total_cost_usd": 0.01}


class FailsOn(Model):
    """Fails every call whose prompt holds `marker`."""

    def __init__(self, claims, marker, **options):
        """Keep the marker that makes a call fail."""
        super().__init__(claims, **options)
        self.marker = marker

    def __call__(self, args, stdin_text, cwd):
        """Answer like Model, but return an error result for a prompt that holds the marker."""
        result = super().__call__(args, stdin_text, cwd)
        return dict(FAILED) if self.marker in stdin_text else result


def test_a_failed_extract_writes_no_notes_and_a_rerun_uses_the_cache(
    settings, months, tmp_path
):
    """Check a failed extract writes no notes, and a rerun reads the finished month's cache."""
    output_dir = tmp_path / "out"
    model = FailsOn({"2025-07": JULY[:2]}, "# Chats from 2025-08")
    assert run(settings, model, output_dir, months=("2025-07", "2025-08")) == 1
    assert not output_dir.exists() or list(output_dir.iterdir()) == []
    rec = record(settings)
    # the record is saved
    assert rec["error"].startswith("2025-08: ") and len(rec["claims"]) == 2
    again = Model({"2025-07": JULY[:2]})
    assert run(settings, again, output_dir, months=("2025-07", "2025-08")) == 0
    assert [kind for kind, _, _ in again.calls] == [
        "claims",
        "questions",
    ]  # July comes from the cache
    assert "# Chats from 2025-08" in again.calls[0][2]
    assert "Nothing in 2025-08." in (output_dir / "spike diary 2025-08.md").read_text(
        encoding="utf-8"
    )


def test_a_failed_reword_call_fails_the_run(settings, months, tmp_path):
    """Check a failed reword call fails the run and writes no notes."""
    hedged = [fact("The user probably waters the tomatoes every morning.",
                   ("C1", "I water the tomatoes every morning before work")),
              fact("The user wants answers in metric units.",
                   ("C1", "please always answer me in metric units"),
                   kind="told")]
    model = FailsOn({"2025-07": hedged}, "Rewrite these")
    assert run(settings, model, tmp_path / "out") == 1
    assert not (tmp_path / "out").exists()
    assert model.prompts("verdicts") == []
    rec = record(settings)
    assert "the reword call failed" in rec["error"]
    assert rec["stats"].get("held by writing rules", 0) == 0
    assert all(not claim["dropped"].startswith("writing rules") for claim in rec["dropped"])


# --- bad month ranges are refused before any call ----------------------------------------

@pytest.mark.parametrize("first, last",
                         [("2025-09", "2025-07"), ("2025-13", "2025-13"), ("2025-00", "2025-01"),
                                         ("2025-11", "2025-13"), ("2025-7", "2025-08"),
                                         ("2025-07", None)])
def test_main_refuses_bad_months_before_anything_runs(monkeypatch, capsys, first, last):
    """Check main refuses a bad month range before it loads the config or runs."""
    monkeypatch.setattr(
        reflect, "run", lambda *args, **kwargs: pytest.fail("reflect.run was reached")
    )
    monkeypatch.setattr(reflect.config, "load", lambda *args,
                        **kwargs: pytest.fail("the config was loaded"))
    argv = ["--from", first, "--cap-usd", "1"] + (["--to", last] if last else [])
    with pytest.raises(SystemExit) as error:
        reflect.main(argv)
    assert error.value.code == 2 and "--from" in capsys.readouterr().err


def test_main_takes_a_good_range(monkeypatch):
    """Check main turns a good month range into the months to run."""
    seen = {}
    monkeypatch.setattr(reflect.config, "load", lambda *args, **kwargs: object())
    monkeypatch.setattr(reflect, "run", lambda settings,
                        request: seen.setdefault("months", request.months) and 0)
    assert reflect.main(["--from", "2025-11", "--to", "2026-01", "--cap-usd", "1"]) == 0
    assert seen["months"] == ["2025-11", "2025-12", "2026-01"]


@pytest.mark.parametrize("bad", [[], ["2025-13"], ["2025-00"], ["2025-7"]])
def test_run_refuses_an_empty_or_bad_month_list_with_no_calls(
    settings, months, tmp_path, bad
):
    """Check run refuses an empty or bad month list without a model call."""
    model = Model({"2025-07": JULY})
    assert reflect.run(settings, reflect.SpikeRequest(
        months=bad, output_dir=tmp_path / "out", cap_usd=3.0, runner=model, now=NOW,
        log=quiet)) == 2
    assert model.calls == [] and not (tmp_path / "out").exists()


def test_no_months_still_means_pick(settings, months, tmp_path):
    """Check a run with no months still picks them."""
    model = Model({"2025-07": JULY})
    assert reflect.run(settings, reflect.SpikeRequest(
        months=None, pick=1, output_dir=tmp_path / "out", cap_usd=3.0, runner=model, now=NOW,
        log=quiet)) == 0
    assert [kind for kind, _, _ in model.calls][:1] == ["claims"]


# --- chats that changed after scoring are skipped -----------------------------------------

def _stale_run(settings, tmp_path, name):
    """Run reflect over a vault with no claims, and return the claims prompt and the README."""
    model = Model({"2025-07": []})
    assert run(settings, model, tmp_path / name) == 0
    _, readme = read_note(tmp_path / name / "README.md")
    return model.prompts("claims")[0], readme


def test_the_score_helper_stores_the_filters_own_hash(settings, months):
    """Check the score helper stores the same hash the filter computes."""
    kept, _ = dream.filter.kept_chats(settings.vault, [], quiet)
    scores = dream.filter.load_scores(
        dream.filter.profile_state(settings.state, settings.vault, settings.vault)
    )
    note_paths = {path.relative_to(settings.vault).as_posix() for path in months.values()}
    assert note_paths <= {kept_chat.note_path for kept_chat in kept}
    scored_paths = {kept_chat.note_path for kept_chat in dream.filter.to_score(kept, scores)}
    assert not note_paths & scored_paths


def test_a_chat_edited_after_scoring_is_skipped_and_counted(settings, months, tmp_path):
    """Check a chat edited after scoring is skipped and counted, until it's scored again."""
    path = months["a"]
    path.write_text(
        path.read_text(encoding="utf-8").replace("before work", "before work, rain or shine"),
        encoding="utf-8",
    )
    prompt, readme = _stale_run(settings, tmp_path, "one")
    assert "I water the tomatoes" not in prompt and "I water the beans" in prompt
    assert "Skipped because they changed or were scored by an older filter: 1 " in readme
    assert record(settings)["stale_chats"] == 1
    score(settings, path)                                   # rescored: read again
    prompt, readme = _stale_run(settings, tmp_path, "two")
    assert "rain or shine" in prompt
    assert "Skipped because they changed or were scored by an older filter: 0 " in readme


def test_a_chat_never_scored_is_not_counted_as_stale(settings, months, tmp_path):
    """Check a chat that was never scored isn't counted as stale."""
    chat(settings, "c-n", "new one",
         [("I planted some garlic in the back bed today", "Nice.", None)], "2025-07-28")
    prompt, readme = _stale_run(settings, tmp_path, "out")
    assert "garlic" not in prompt
    assert "Skipped because they changed or were scored by an older filter: 0 " in readme


def test_a_reword_keeps_a_link_whose_chat_name_holds_a_dash(settings, months, tmp_path):
    """Check a reword keeps a link whose chat name holds a dash."""
    path = chat(settings, "c-d2", "Rust \u2014 the hard parts",
                [("how do lifetimes work when a struct holds a reference",
                                                         "Like this.", None)], "2025-07-25")
    score(settings, path)
    link = "[[" + path.stem + "]]"
    assert "\u2014" in link
    quote = ("C3", "how do lifetimes work when a struct holds a reference")
    model = Rewords({"2025-07": [fact("The user probably asked about lifetimes in C3.", quote,
                                      kind="did")]},
                    [f"The user asked about Rust lifetimes in {link}."])
    assert run(settings, model, tmp_path / "out") == 0
    assert [claim["text"] for claim in record(settings)["claims"]] == [
        f"The user asked about Rust lifetimes in {link}."
    ]


def test_links_are_left_out_of_the_rules_only_after_name_chats():
    """Check links are left out of the rules only on the pass after the chats were named."""
    claim = Claim("m#01", "2025-07", "interpretation", "code",
                  "The user asked about it in [[2025-07-02 I hate mondays (ab)]].")
    assert reflect.rule_drop(claim, reflect.ClaimRules(),
                             links=True) is None             # the script's link to a chat
    # first pass: the extractor's words
    assert reflect.rule_drop(claim, reflect.ClaimRules()).startswith("names a motive")
