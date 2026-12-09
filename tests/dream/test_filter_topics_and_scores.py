"""Check the filter and the profile runs: excluded topics, the sorted marker, scores loaded under
the lock, the spend ledger lock and keys scrubbed before reflect's calls.

Every chat, note and key here is made up.
"""
import pytest

from common.notes import render
import dream.filter
from dream import propose, reflect
from tests.dream.conftest import FakeClaude, chat_note, chat_rel, write
from tests.dream.test_reflect import Model, NOW, quiet, chat, score


@pytest.fixture(autouse=True)
def no_real_claude(monkeypatch):
    """Make any test that reaches the real claude CLI fail."""
    monkeypatch.setattr(propose, "subprocess_runner", lambda *args,
                        **kwargs: pytest.fail("a test ran the real claude"))


def exclude(settings, *topics):
    """Write these topics into the filter's excluded-topics file."""
    (settings.state / dream.filter.EXCLUDE_FILE).write_text(
        "\n".join(topics) + "\n", encoding="utf-8"
    )


def reflect_run(settings, model, output_dir, months=("2025-07",)):
    """Run reflect on a fake model for these months, writing its notes to output_dir."""
    return reflect.run(
        settings,
        reflect.SpikeRequest(
            months=list(months),
            output_dir=output_dir,
            cap_usd=3.0,
            runner=model,
            now=NOW,
            log=quiet,
        ),
    )


GARDEN = "I water the tomatoes every morning before work"
FACT = {"kind": "said", "theme": "taste",
        "text": "The user waters the tomatoes every morning before work.",
        "quotes": [{"chat": "C1", "quote": GARDEN}]}


# --- excluded topics -------------------------------------------------------------------

def test_topic_past_the_trim_or_in_an_answer_keeps_the_chat_out(settings, tmp_path):
    """Check an excluded topic past the trim or in an answer keeps its chat out of every prompt."""
    exclude(settings, "divorce")
    long_turn = GARDEN + ". " + ("blah " * 120) + "also my divorce is final"
    late = chat(settings, "c-z", "garden", [(long_turn, "Ok.", None)], "2025-07-03")
    answer = chat(
        settings,
        "c-ans",
        "garden two",
        [
            (
                "I water the beans every morning too, same routine",
                "Sorry to hear about the divorce, gardening helps.",
                None,
            )
        ],
        "2025-07-04",
    )
    wrapped = chat(settings, "c-w", "garden three",
                   [("I water the peas every morning, my\nDivorce lawyer says hi",
                                                      "Ok.", None)], "2025-07-05")
    clean = chat(settings, "c-ok", "garden four",
                 [("I water the carrots every morning before the bus", "Ok.", None)],
                 "2025-07-06")
    for path in (late, answer, wrapped, clean):
        score(settings, path)
    kept, skipped = dream.filter.kept_chats(settings.vault, ["divorce"], quiet)
    note_paths = {kept_chat.note_path for kept_chat in kept}
    assert skipped["excluded topic"] == 3
    assert all(
        path.relative_to(settings.vault).as_posix() not in note_paths
        for path in (late, answer, wrapped)
    )
    assert clean.relative_to(settings.vault).as_posix() in note_paths
    model = Model({"2025-07": []})
    reflect_run(settings, model, tmp_path / "out")
    prompt = model.prompts("claims")[0]
    assert "I water the carrots every morning" in prompt
    assert "divorce" not in prompt.lower()


def test_a_two_word_topic_wrapped_over_lines_still_counts(settings):
    """Check a two-word excluded topic still counts when the chat wraps it over two lines."""
    write(settings.vault, chat_rel("wrapped"),
          chat_note("move", [("we talked about the\n  new   job offer today", "ok")]))
    _, skipped = dream.filter.kept_chats(settings.vault, ["new job"], quiet)
    assert skipped["excluded topic"] == 1


def test_redact_topics_drops_the_bullet_paragraph_or_section():
    """Check redact_topics drops the bullet, paragraph or section that names the topic."""
    text = (
        "# Basics\n\n"
        "- Lives in Sapporo\n"
        "- Going through a divorce\n"
        "  - the lawyer is downtown\n"
        "  - court date in March\n"
        "- Likes ramen\n\n"
        "A paragraph that is fine.\n\n"
        "Another paragraph that names the\nDivorce over two lines.\n\n"
        "## Divorce\n\n"
        "Nothing here names it.\n\n"
        "### Lawyer\n\n"
        "- calls on Mondays\n\n"
        "```\n# a comment in code, not a heading\n```\n\n"
        "## Work\n\n"
        "- Writes Python\n"
    )
    redacted = dream.filter.redact_topics(text, ["divorce"])
    assert "divorce" not in redacted.lower()
    for gone in ("lawyer is downtown", "court date", "Nothing here names it", "calls on Mondays",
                 "a comment in code"):
        assert gone not in redacted
    for kept in ("# Basics", "Lives in Sapporo", "Likes ramen", "A paragraph that is fine.",
                 "## Work", "Writes Python"):
        assert kept in redacted
    assert dream.filter.redact_topics(text, []) == text
    assert dream.filter.redact_topics("- nothing to see\n", ["divorce"]) == "- nothing to see\n"


def test_profile_notes_imports_and_rejected_are_redacted(settings, tmp_path, monkeypatch):
    """Check the profile notes, imports and rejected claims are redacted in every prompt."""
    exclude(settings, "divorce")
    score(settings,
          chat(settings, "c-a", "garden beds", [(GARDEN, "Watering in the morning is good.", None)],
               "2025-07-03"))
    write(settings.vault, "2 Areas/Profile/basics.md",
          render({"source": "author"}, "- Lives in Sapporo\n- Going through a divorce\n"))
    write(settings.vault, "2 Areas/Profile/divorce notes.md",
          render({"source": "author"}, "- the lawyer is downtown\n"))
    write(settings.vault, "3 Resources/imports/chatgpt memory.md",
          "- User likes ramen\n- User is going through a divorce\n")
    write(settings.vault, reflect.REJECTED_REL,
          render({"source": "author"},
                 "- The user hates mornings\n- The user is sad about the divorce\n"))
    seen = {}
    real_check = reflect.check_claims

    def spy(raw, month, chats, rules, *args, **kwargs):
        """Record the rejected claims reflect's check was given, then call the real check."""
        seen["rejected"] = list(rules.rejected)
        return real_check(raw, month, chats, rules, *args, **kwargs)
    monkeypatch.setattr(reflect, "check_claims", spy)
    model = Model({"2025-07": [FACT]})
    assert reflect_run(settings, model, tmp_path / "out") == 0
    claims_prompt, verdicts_prompt = model.prompts("claims")[0], model.prompts("verdicts")[0]
    for prompt in (claims_prompt, verdicts_prompt):
        assert "divorce" not in prompt.lower() and "lawyer" not in prompt
        assert "Lives in Sapporo" in prompt and "The user hates mornings" in prompt
    assert "User likes ramen" in verdicts_prompt
    # matches_rejected still gets the whole list
    assert "The user is sad about the divorce" in seen["rejected"]
    # and the filter's prompt
    run = FakeClaude({"chats": []})
    assert (
        dream.filter.run(settings, dream.filter.ScoreRequest(cap_usd=1.0, runner=run, now=NOW)) == 0
    )
    assert run.calls and all("divorce" not in stdin.lower() for _, stdin, _ in run.calls)
    assert "Lives in Sapporo" in run.calls[0][1]


def test_redaction_comes_before_the_length_cut(settings, monkeypatch):
    """Check the profile context redacts a topic before it cuts the context to length."""
    body = (
        "".join(f"- filler line number {number}\n" for number in range(30))
        + "- Going through a divorce\n"
    )
    write(settings.vault, "2 Areas/Profile/basics.md", render({"source": "author"}, body))
    full = reflect.profile_context(settings.vault)
    # cut in the middle of the topic word, so cutting first would leave "Going through a divo"
    monkeypatch.setattr(reflect, "MAX_CONTEXT_CHARS", full.index("divorce") + 4)
    assert "Going through a divo" in reflect.profile_context(settings.vault)
    context = reflect.profile_context(settings.vault, ["divorce"])
    assert "Going through a" not in context and "filler line number 29" in context


def test_vault_context_without_topics_is_unchanged(settings):
    """Check the vault context is unchanged unless it's given topics."""
    write(settings.vault, "2 Areas/Profile/basics.md",
          render({"source": "author"}, "- Lives in Sapporo\n- Going through a divorce\n"))
    plain = dream.filter.vault_context(settings.vault)
    assert plain == ("## 2 Areas/Profile/basics\n\n- Lives in Sapporo\n- Going through a divorce\n")
    assert dream.filter.vault_context(settings.vault, None) == plain
    assert "divorce" not in dream.filter.vault_context(settings.vault, ["divorce"])


def test_vault_context_leaves_out_what_search_never_shows(settings):
    """Check the long view and the rejected claims never reach the filter's prompt."""
    write(settings.vault, "2 Areas/Profile/basics.md", render({}, "- Lives in Sapporo\n"))
    write(settings.vault, "2 Areas/Profile/Long view.md", render({}, "- The long view\n"))
    write(settings.vault, "2 Areas/Profile/rejected.md", render({}, "- A claim said no to\n"))
    assert dream.filter.vault_context(settings.vault) == (
        "## 2 Areas/Profile/basics\n\n- Lives in Sapporo\n")


# --- the sorted marker -----------------------------------------------------------------

def test_a_sorted_chat_is_never_called_checked_by_user(settings):
    """Check a chat marked sorted is never described to the model as checked by the user."""
    write(
        settings.vault,
        chat_rel("unsure one"),
        chat_note(
            "friend essay",
            [("my teacher wants it friday", "ok")],
            sorted="2026-11-19",
            chat_id="cid-unsure",
        ),
    )
    model = FakeClaude({"chats": []})
    assert (
        dream.filter.run(settings, dream.filter.ScoreRequest(cap_usd=1.0, runner=model, now=NOW))
        == 0
    )
    assert model.calls
    for _, stdin, _ in model.calls:
        assert "my teacher wants it friday" in stdin
        assert "checked by user" not in stdin.lower() and "as theirs" not in stdin


# --- scores load under the lock -------------------------------------------------------

def test_scores_saved_by_another_run_during_the_scan_are_kept(settings, monkeypatch):
    """Check scores another run saved during the scan are kept, and the filter pays for nothing."""
    for number in range(3):
        write(settings.vault, chat_rel(f"c{number}"),
              chat_note(f"chat {number}", [(f"I like thing number {number} a lot", "ok")],
                                                       chat_id=f"cid{number}"))
    pstate = dream.filter.profile_state(settings.state, settings.vault, settings.vault)
    real_kept = dream.filter.kept_chats

    def kept_then_other_run_finishes(*args, **kwargs):
        """Run the real scan, then let another run score every chat before this one saves."""
        result = real_kept(*args, **kwargs)
        scores = dream.filter.load_scores(pstate)   # run B scores everything while this run scans
        for kept_chat in result[0]:
            scores[kept_chat.note_path] = {"score": 9, "whose": "user", "reason": "B",
                                           "hash": kept_chat.hash, "month": kept_chat.date[:7],
                                           "filter_version": dream.filter.FILTER_VERSION}
        dream.filter.save_scores(pstate, scores)
        return result
    monkeypatch.setattr(dream.filter, "kept_chats", kept_then_other_run_finishes)
    model = FakeClaude({"chats": [{"key": "C1", "score": 1, "whose": "user",
                                 "written_by_other": False, "reason": "A"}]})
    assert (
        dream.filter.run(
            settings, dream.filter.ScoreRequest(cap_usd=1.0, limit=1, runner=model, now=NOW)
        )
        == 0
    )
    assert model.calls == []                          # nothing left to pay for
    scores = dream.filter.load_scores(pstate)
    kept, _ = real_kept(settings.vault, [], quiet)
    assert len(kept) == 4 and set(scores) == {kept_chat.note_path for kept_chat in kept}
    assert {entry["reason"] for entry in scores.values()} == {"B"}


# --- the spend ledger lock ------------------------------------------------------------

def test_another_keys_add_between_load_and_save_survives(tmp_path, monkeypatch):
    """Check a key added by another process between load and save survives the ledger lock."""
    import threading
    from dream import guards
    state_dir = tmp_path / "s"
    night = guards.Budget(state_dir, "2026-11-19", 5.0)
    prof = guards.Budget(state_dir, dream.filter.spend_key("2026-11-19"), 5.0)
    real_save = guards.save_json
    other = []

    def save_with_a_night_add_racing(path, data):
        """Start the night's add in a thread just before the profile's save."""
        if not other:   # the profile add has read the ledger; the night job adds now
            thread = threading.Thread(target=night.add, args=(0.30,))
            other.append(thread)
            thread.start()
            # without a lock it finishes here, and this save then writes over it
            thread.join(timeout=0.3)
        real_save(path, data)
    monkeypatch.setattr(guards, "save_json", save_with_a_night_add_racing)
    prof.add(0.20)
    other[0].join(timeout=10)
    assert not other[0].is_alive()
    led = guards.load_json(state_dir / "dream" / "spend.json", {})
    assert led == {"2026-11-19": 0.30, dream.filter.spend_key("2026-11-19"): 0.20}
    assert not (state_dir / "dream" / "spend.lock").exists()


def test_a_stale_lock_is_taken_over_and_a_fresh_one_waited_for(tmp_path, monkeypatch):
    """Check a stale spend lock is taken over at once and a fresh one is waited for."""
    import os
    import time
    from dream import guards
    state_dir = tmp_path / "s"
    budget = guards.Budget(state_dir, "2026-11-19", 5.0)
    lock = state_dir / "dream" / "spend.lock"
    lock.parent.mkdir(parents=True)
    lock.write_text("", encoding="utf-8")
    old = time.time() - guards.SPEND_LOCK_STALE - 5
    os.utime(lock, (old, old))
    budget.add(0.10)  # the dead run's lock is taken over at once
    assert budget.spent() == pytest.approx(0.10) and not lock.exists()
    assert not list(lock.parent.glob("spend.lock*"))
    lock.write_text("", encoding="utf-8")             # a live holder that never lets go
    monkeypatch.setattr(guards, "SPEND_LOCK_WAIT", 0.1)
    start = time.monotonic()
    budget.add(0.10)  # waits, then records the paid call anyway
    assert time.monotonic() - start >= 0.1
    assert budget.spent() == pytest.approx(0.20) and lock.exists()


# --- keys scrubbed before reflect's calls ---------------------------------------------

def test_a_planted_key_never_reaches_a_model_call(settings, tmp_path):
    """Check a planted key never reaches a model call, in any prompt or note."""
    key = "sk-ant-" + "Zq7" * 10                      # made up, in the Anthropic key shape
    turn = f"{GARDEN}, and my key is {key} for the garden app"
    path = chat(settings, "c-k", f"garden {key}", [(turn, f"Never share {key} with anyone.", None)],
                "2025-07-03")
    # write_chat scrubs, so put the key back by hand: an older note or an edited one may hold one
    path.write_text(path.read_text(encoding="utf-8").replace("[REDACTED:ANTHROPIC_KEY]", key),
                    encoding="utf-8")
    assert path.read_text(encoding="utf-8").count(key) == 4   # title, heading, turn and answer
    score(settings, path)
    write(settings.vault, "2 Areas/Profile/basics.md",
          render({"source": "author"}, f"- Lives in Sapporo\n- key {key}\n"))
    write(
        settings.vault, "3 Resources/imports/chatgpt memory.md", f"- User keeps {key} in a note\n"
    )
    write(settings.vault, reflect.REJECTED_REL,
          render({"source": "author"}, f"- The user shares {key}\n"))
    model = Model({"2025-07": [FACT]})
    assert reflect_run(settings, model, tmp_path / "out") == 0
    assert {call[0] for call in model.calls} >= {"claims", "verdicts"}
    for _, _, stdin in model.calls:
        assert key not in stdin and "Zq7Zq7Zq7" not in stdin
    claims_prompt, verdicts_prompt = model.prompts("claims")[0], model.prompts("verdicts")[0]
    assert (
        "[REDACTED:ANTHROPIC_KEY]" in claims_prompt
        and "Lives in Sapporo" in claims_prompt
        and GARDEN in claims_prompt
    )
    assert "User keeps [REDACTED:ANTHROPIC_KEY] in a note" in verdicts_prompt
    # the quote check searches the same scrubbed text, so the claim built on that turn is kept
    digest_text = (tmp_path / "out" / "spike facts digest.md").read_text(encoding="utf-8")
    assert (
        "The user waters the tomatoes every morning before work." in digest_text
        and key not in digest_text
    )


def test_the_filter_prompt_scrubs_the_profile_notes_too(settings):
    """Check the filter's prompt scrubs keys out of the profile notes too."""
    key = "sk-ant-" + "Zq7" * 10
    write(settings.vault, "2 Areas/Profile/basics.md",
          render({"source": "author"}, f"- Lives in Sapporo\n- key {key}\n"))
    model = FakeClaude({"chats": []})
    assert (
        dream.filter.run(settings, dream.filter.ScoreRequest(cap_usd=1.0, runner=model, now=NOW))
        == 0
    )
    assert model.calls and all(key not in stdin for _, stdin, _ in model.calls)
    assert "Lives in Sapporo" in model.calls[0][1]
