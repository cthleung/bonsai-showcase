"""Check chats written by someone else are marked, then left out of the profile replay and the A/B.

Every chat here is made up, and the model is a fake that answers from a table of titles, marking
the chat a high-school student wrote. No test reaches the real claude CLI or the real vault.
"""
import dream.filter
from common.notes import read_note, write_note
from dream import collect, harness, reflect
from tests.dream.conftest import CHAT_REL
from tests.dream.test_filter import NOW, Model, chat, no_real_claude  # noqa: F401
from tests.dream import test_profile_checks, test_reflect
from tests.dream.test_profile_checks import chats  # noqa: F401
from tests.dream.test_reflect import months  # noqa: F401

STUDENT_TURN = "I'm in Grade 12 and I want to apply to State University, which courses do I take"
OWN_TURN = "I always start my sweeps at rank 8 because it trains fast"


# What the fake model answers for each title: score, whose and the reason it gives. It marks a chat
# (written_by_other) when whose is other, which is how the filter's real answer reads.
ANSWERS = {
    "grade 12 courses for state university": (0, "other", "says they are in Grade 12"),
    "lora rank sweep": (8, "user", "their own project"),
    "ramen in sapporo": (3, "user", "a food lookup"),   # The vault fixture's own chat.
}


def scores_of(settings) -> dict:
    """Return the filter's sidecar for the made-up vault."""
    return dream.filter.load_scores(
        dream.filter.profile_state(settings.state, settings.vault, settings.vault))


def note_path_of(settings, path) -> str:
    """Return a note's path inside the made-up vault."""
    return path.relative_to(settings.vault).as_posix()


def set_written_by(path, value) -> None:
    """Write the user's `written_by` line into a note's frontmatter, the way they would by hand."""
    meta, body = read_note(path)
    meta["written_by"] = value
    write_note(path, meta, body)


# --- the filter marks ---------------------------------------------------------------------------

def test_a_student_chat_is_marked_and_users_own_chat_is_not(settings):
    """Check the filter marks the student's chat with a reason, and leaves the user's own alone."""
    student = chat(settings, "c-student", "grade 12 courses for state university", [STUDENT_TURN])
    own = chat(settings, "c-lora", "lora rank sweep", [OWN_TURN])
    assert dream.filter.run(settings, dream.filter.ScoreRequest(
        cap_usd=1.0, runner=Model(ANSWERS), now=NOW)) == 0
    scores = scores_of(settings)
    marked = scores[note_path_of(settings, student)]
    assert marked["written_by_other"] is True and "Grade 12" in marked["reason"]
    assert scores[note_path_of(settings, own)]["written_by_other"] is False
    assert dream.filter.other_author_paths(scores) == {note_path_of(settings, student)}


def test_the_prompt_and_schema_ask_for_the_mark():
    """Check the instructions explain the mark and the answer has to carry it."""
    assert "written_by_other" in dream.filter.INSTRUCTIONS
    item = dream.filter.SCHEMA["properties"]["chats"]["items"]
    assert "written_by_other" in item["required"]
    assert item["properties"]["written_by_other"] == {"type": "boolean"}


def test_an_answer_with_no_mark_is_dropped_and_waits_for_the_next_run(settings):
    """Check an answer that leaves out the mark scores nothing, so the chat is asked again."""
    chat(settings, "c-lora", "lora rank sweep", [OWN_TURN])
    [one] = [kept for kept in dream.filter.kept_chats(settings.vault, [])[0]
             if kept.title == "lora rank sweep"]
    one.key = "C1"
    answer = {"chats": [{"key": "C1", "score": 8, "whose": "user", "reason": "x"}]}
    logged = []
    assert dream.filter.validate(answer, [one], logged.append) == {}
    assert logged[0] == "filter: dropped C1: bad written_by_other"


def test_the_filter_never_writes_users_line_or_any_note(settings):
    """Check a hand-set `written_by` line stays exactly as the user wrote it after a filter run."""
    student = chat(settings, "c-student", "grade 12 courses for state university", [STUDENT_TURN])
    set_written_by(student, "user")
    before = student.read_text(encoding="utf-8")
    dream.filter.run(settings, dream.filter.ScoreRequest(
        cap_usd=1.0, runner=Model(ANSWERS), now=NOW))
    assert student.read_text(encoding="utf-8") == before
    assert scores_of(settings)[note_path_of(settings, student)]["written_by_other"] is True


def test_setting_the_line_by_hand_doesnt_make_the_filter_score_the_chat_again(settings):
    """Check the user's `written_by` line leaves the chat's hash alone, so it costs no new call."""
    student = chat(settings, "c-student", "grade 12 courses for state university", [STUDENT_TURN])
    dream.filter.run(settings, dream.filter.ScoreRequest(
        cap_usd=1.0, runner=Model(ANSWERS), now=NOW))
    set_written_by(student, "user")
    model = Model(ANSWERS)
    dream.filter.run(settings, dream.filter.ScoreRequest(cap_usd=1.0, runner=model, now=NOW))
    assert model.calls == []


def test_a_score_from_an_older_filter_is_scored_again(settings):
    """Check a score with no filter version, or an older one, counts as stale."""
    own = chat(settings, "c-lora", "lora rank sweep", [OWN_TURN])
    dream.filter.run(settings, dream.filter.ScoreRequest(
        cap_usd=1.0, runner=Model(ANSWERS), now=NOW))
    kept, _ = dream.filter.kept_chats(settings.vault, [])
    scores = scores_of(settings)
    assert dream.filter.to_score(kept, scores) == []
    path = note_path_of(settings, own)
    scores[path]["filter_version"] = dream.filter.FILTER_VERSION - 1
    assert [one.note_path for one in dream.filter.to_score(kept, scores)] == [path]
    del scores[path]["filter_version"]
    assert [one.note_path for one in dream.filter.to_score(kept, scores)] == [path]


# --- the profile replay and the blind A/B -------------------------------------------------------

def add_friend(settings, rating=9):
    """Write a chat the filter marked as written by someone else, and return its path."""
    path = test_reflect.chat(settings, "c-friend", "friend's courses",
                       [(STUDENT_TURN, "Sure.", None)], "2025-07-09")
    test_reflect.score(settings, path, rating=rating)
    scores = scores_of(settings)
    scores[note_path_of(settings, path)]["written_by_other"] = True
    dream.filter.save_scores(
        dream.filter.profile_state(settings.state, settings.vault, settings.vault), scores)
    return path


def replay_run(settings, tmp_path, lines):
    """Replay July 2025 on a fake model, collecting the log lines, and return the model."""
    model = test_reflect.Model({"2025-07": []})
    assert reflect.run(settings, reflect.SpikeRequest(
        months=["2025-07"], output_dir=tmp_path / "out", cap_usd=3.0, runner=model,
        now=test_reflect.NOW, log=lines.append)) == 0
    return model


def test_replay_skips_a_marked_chat_even_when_it_scored_high_and_logs_the_count(
        settings, months, tmp_path):
    """Check replay leaves a marked chat out, and the log says how many chats it skipped."""
    add_friend(settings)
    lines = []
    prompt = replay_run(settings, tmp_path, lines).prompts("claims")[0]
    assert "apply to State University" not in prompt and "I water the tomatoes" in prompt
    assert "reflect: skipped 1 chats written by someone else" in lines


def test_an_ordinary_chat_of_users_is_never_skipped(settings, months, tmp_path):
    """Check a run with no marked chat reads every chat and logs no skip."""
    lines = []
    prompt = replay_run(settings, tmp_path, lines).prompts("claims")[0]
    assert "I water the tomatoes" in prompt
    assert not [line for line in lines if "written by someone else" in line]


def test_his_line_user_judges_a_marked_chat_by_its_own_score(settings, months, tmp_path):
    """Check `written_by: user` makes replay read a marked chat only when its score is high."""
    path = add_friend(settings, rating=9)
    set_written_by(path, "user")
    lines = []
    prompt = replay_run(settings, tmp_path, lines).prompts("claims")[0]
    assert "apply to State University" in prompt
    assert not [line for line in lines if "written by someone else" in line]


def test_his_line_user_doesnt_bring_back_a_marked_chat_that_scored_low(
        settings, months, tmp_path):
    """Check `written_by: user` reads a marked chat as if unmarked, so a score of 0 stays out."""
    path = add_friend(settings, rating=0)
    set_written_by(path, "user")
    prompt = replay_run(settings, tmp_path, []).prompts("claims")[0]
    assert "apply to State University" not in prompt


def test_his_line_other_keeps_out_a_chat_the_filter_didnt_mark(settings, months, tmp_path):
    """Check `written_by: other` leaves out a chat that scored high and wasn't marked."""
    path = months["a"]
    set_written_by(path, "other")
    lines = []
    prompt = replay_run(settings, tmp_path, lines).prompts("claims")[0]
    assert "I water the tomatoes" not in prompt
    assert "reflect: skipped 1 chats written by someone else" in lines


def test_both_arms_of_the_blind_ab_skip_a_marked_chat_and_log_the_count(chats, tmp_path):
    """Check the replay arm and the one-shot arm read the same chats, minus the marked one."""
    lines = []
    settings = chats
    friend = test_profile_checks.add_chat(settings, "c-friend", "friend's courses",
                             [(STUDENT_TURN, "Sure.")], "2025-07-09")
    scores = scores_of(settings)
    scores[note_path_of(settings, friend)]["written_by_other"] = True
    dream.filter.save_scores(
        dream.filter.profile_state(settings.state, settings.vault, settings.vault), scores)
    model = test_profile_checks.Model(test_profile_checks.CLAIMS)
    request = harness.Request(settings, None, 5.0, tmp_path / "out", False, model,
                              test_profile_checks.NOW, lines.append)
    with harness.open_harness(request) as session:
        inputs = harness.load_inputs(session)
        harness.replay(session, inputs, test_profile_checks.MONTHS,
                       session.cache_folder("replay test"))
        test_profile_checks.one_shot(session, inputs, session.cache_folder("one-shot test"))
    assert "skipped 1 chats written by someone else" in lines
    prompts = model.prompts("claims")
    assert len(prompts) == 3 and not [one for one in prompts if "apply to State University" in one]
    assert all("I water the tomatoes" in prompts[position] for position in (0, 2))


# --- the override line --------------------------------------------------------------------------

def test_collect_obeys_users_line_both_ways(vault_root):
    """Check `written_by` beats the mark both ways, and an unknown value is ignored."""
    assert collect.is_written_by_someone_else("user", CHAT_REL, {CHAT_REL}) is False
    assert collect.is_written_by_someone_else("other", CHAT_REL, set()) is True
    assert collect.is_written_by_someone_else(collect.author_override({"written_by": "maybe"}),
                                              CHAT_REL, {CHAT_REL}) is True
    assert collect.is_written_by_someone_else("", CHAT_REL, set()) is False


def test_the_written_by_line_doesnt_change_the_note_hash():
    """Check the user's line is left out of the hash, so setting it never re-reads the chat."""
    meta = {"title": "x", "chat_id": "a"}
    assert collect.note_hash(meta, "body") == collect.note_hash({**meta, "written_by": "other"},
                                                                "body")


# --- the prompt, the marks that keep their score, and the run's list -----------------------------

def test_the_prompt_says_whose_writing_counts_and_keeps_the_real_score():
    """Check the prompt names what isn't a mark and no longer tells the model to score 0 too."""
    text = " ".join(dream.filter.INSTRUCTIONS.split())
    assert "someone other than the user" in text
    for example in ("an email", "a job post", "a friend's essay to edit", "a story sample",
                    '"my uncle..."'):
        assert example in text
    assert "score 0 too" not in text and "give whose other" not in text


def test_a_marked_answer_keeps_its_own_score_and_whose(settings):
    """Check a marked chat is stored with the model's score and whose, not zero and other."""
    chat(settings, "c-lora", "lora rank sweep", [OWN_TURN])
    [one] = [kept for kept in dream.filter.kept_chats(settings.vault, [])[0]
             if kept.title == "lora rank sweep"]
    one.key = "C1"
    answer = {"chats": [{"key": "C1", "score": 8, "whose": "user", "written_by_other": True,
                         "reason": "a friend typing"}]}
    stored = dream.filter.validate(answer, [one])["C1"]
    assert stored["score"] == 8 and stored["whose"] == "user" and stored["written_by_other"]


def test_reads_chat_follows_the_ruling_and_the_score():
    """Check "user" reads a marked chat by its score alone, and "other" never reads one."""
    high = {"whose": "user", "score": 9, "written_by_other": True}
    low = {"whose": "user", "score": 2, "written_by_other": True}
    unmarked = {"whose": "user", "score": 9, "written_by_other": False}
    assert not dream.filter.reads_chat(high)
    assert dream.filter.reads_chat({**high, "written_by": "user"})
    assert not dream.filter.reads_chat({**low, "written_by": "user"})
    assert not dream.filter.reads_chat({**unmarked, "written_by": "other"})
    assert dream.filter.reads_chat(unmarked)


def test_the_month_counts_follow_the_ruling_like_the_picker_does(settings, months):
    """Check month_counts counts the chats reads_chat reads, rulings included."""
    path = months["a"]
    set_written_by(path, "other")
    kept, _ = dream.filter.kept_chats(settings.vault, [])
    scores = dream.filter.add_overrides(scores_of(settings), kept)
    plain = dream.filter.month_counts(scores_of(settings))
    ruled = dream.filter.month_counts(scores)
    month = scores[note_path_of(settings, path)]["month"]
    assert ruled[month]["about"] == plain[month]["about"] - 1
    assert ruled[month]["scored"] == plain[month]["scored"]


def test_the_readme_counts_follow_the_ruling(settings, months):
    """Check the README's count of chats labelled yours skips a chat the user ruled `other`."""
    set_written_by(months["a"], "other")
    kept, _ = dream.filter.kept_chats(settings.vault, [])
    scores = dream.filter.add_overrides(scores_of(settings), kept)
    paths = {chat_.note_path for chat_ in kept}
    record = {"stats": {}, "months": ["2025-07"], "per_month": {}, "claims": []}
    plain = "".join(reflect.readme_counts(record, scores_of(settings), paths, 0))
    ruled = "".join(reflect.readme_counts(record, scores, paths, 0))
    about = sum(1 for entry in scores_of(settings).values() if dream.filter.reads_chat(entry))
    assert f"{about} of them scored" in plain and f"{about - 1} of them scored" in ruled


def test_a_filter_run_ends_by_listing_every_marked_chat(settings, capsys):
    """Check the run prints the marked chat's month, title and reason, and not an unmarked one."""
    chat(settings, "c-student", "grade 12 courses for state university", [STUDENT_TURN], "2025-07-09")
    chat(settings, "c-lora", "lora rank sweep", [OWN_TURN])
    dream.filter.run(settings, dream.filter.ScoreRequest(
        cap_usd=1.0, runner=Model(ANSWERS), now=NOW))
    printed = capsys.readouterr().out
    assert "marked as written by someone else (1):" in printed
    assert "2025-07  grade 12 courses for state university: says they are in Grade 12" in printed
    assert "lora rank sweep:" not in printed
    dream.filter.run(settings, dream.filter.ScoreRequest(   # a run with nothing left to score
        cap_usd=1.0, runner=Model(ANSWERS), now=NOW))
    assert "2025-07  grade 12 courses for state university" in capsys.readouterr().out


def test_a_typo_in_the_line_gets_one_log_line_and_is_ignored(settings):
    """Check a value other than user or other is logged with the note's name, then ignored."""
    typo = chat(settings, "c-typo", "lora rank sweep", [OWN_TURN])
    set_written_by(typo, " User ")
    odd = chat(settings, "c-odd", "my editor setup", [OWN_TURN], "2025-08-02")
    set_written_by(odd, "Usre")
    logged = []
    kept, _ = dream.filter.kept_chats(settings.vault, [], logged.append)
    by_title = {one.title: one for one in kept}
    assert by_title["lora rank sweep"].author_override == "user"   # case and spaces are fine
    assert by_title["my editor setup"].author_override == ""
    assert len(logged) == 1
    assert "'Usre'" in logged[0] and note_path_of(settings, odd) in logged[0]
    assert collect.author_override({}, "x", logged.append) == ""
    assert collect.author_override({"written_by": ""}, "x", logged.append) == ""
    assert len(logged) == 1


def test_the_skip_count_only_counts_marked_chats_in_the_months_and_not_stale_ones(settings):
    """Check the count leaves out other months, stale scores and chats with no score."""
    july = chat(settings, "c-j", "july student", [STUDENT_TURN], "2025-07-09")
    august = chat(settings, "c-a", "august student", [STUDENT_TURN], "2025-08-09")
    ruled = chat(settings, "c-r", "ruled other", [OWN_TURN], "2025-07-10")
    unscored = chat(settings, "c-u", "unscored", [OWN_TURN], "2025-07-11")
    scores = {note_path_of(settings, path): {"written_by_other": True}
              for path in (july, august)}
    scores[note_path_of(settings, ruled)] = {"written_by_other": False}
    set_written_by(ruled, "other")
    set_written_by(unscored, "other")
    kept, _ = dream.filter.kept_chats(settings.vault, [])
    paths = {note_path_of(settings, path): path for path in (july, august, ruled, unscored)}

    def count(months=None, fresh=None):
        """Return how many chats the filter would call skipped for these months and fresh paths."""
        return len(dream.filter.skipped_other_authors(kept, scores, months, fresh))

    assert count() == 3                                     # every month: july, august and ruled
    assert count(["2025-07"]) == 2                          # july student and ruled other
    assert count(["2025-08"]) == 1
    assert count(["2025-07"], set(paths) - {note_path_of(settings, july)}) == 1   # july is stale
    assert count(["2025-09"]) == 0


def test_the_replay_counts_only_the_run_months_and_leaves_stale_chats_out(
        settings, months, tmp_path):
    """Check the replay's skip line counts a marked chat in its months, not one from August."""
    add_friend(settings)
    august = test_reflect.chat(settings, "c-aug", "august friend",
                               [(STUDENT_TURN, "Sure.", None)], "2025-08-09")
    test_reflect.score(settings, august, rating=9)
    scores = scores_of(settings)
    scores[note_path_of(settings, august)]["written_by_other"] = True
    dream.filter.save_scores(
        dream.filter.profile_state(settings.state, settings.vault, settings.vault), scores)
    lines = []
    replay_run(settings, tmp_path, lines)
    assert "reflect: skipped 1 chats written by someone else" in lines


def test_a_chat_scored_by_an_older_filter_is_logged_as_skipped_for_that_reason(
        settings, months, tmp_path):
    """Check reflect's stale line says a chat changed or was scored by an older filter."""
    scores = scores_of(settings)
    scores[note_path_of(settings, months["a"])]["filter_version"] = 1
    dream.filter.save_scores(
        dream.filter.profile_state(settings.state, settings.vault, settings.vault), scores)
    lines = []
    replay_run(settings, tmp_path, lines)
    assert "reflect: skipped 1 chats that changed or were scored by an older filter" in lines
