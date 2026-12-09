"""capture/claude_code_transcripts.py and the Mac's drop job on made-up transcripts only."""
import json
from dataclasses import replace
from pathlib import Path

import pytest

from capture import __main__ as cli
from capture import claude_code
from capture import claude_code_drop
from capture import claude_code_transcripts
from common import capture_skip, config, notes
from tests.capture.test_claude_code import agent, specstory, user

SID = "5e551011-aaaa-4bbb-8ccc-0123456789ab"
OTHER = "0ther000-aaaa-4bbb-8ccc-0123456789ab"
NOVEL = "c:\\Novel"
CHATS = Path("3 Resources/chats/claude-code")


# --- made-up records, shaped like Claude Code 2.1.3xx writes them -------------------------------

def stamp(minute: int) -> str:
    """Return a UTC time on 2026-11-10, a minute past 15:00 per step."""
    return f"2026-11-10T15:{minute:02d}:00.000Z"


def base(kind: str, number: int, cwd: str = NOVEL, **extra) -> dict:
    """Return the fields every conversation record carries."""
    record = {"parentUuid": None, "isSidechain": False, "type": kind, "uuid": f"u-{number}",
              "timestamp": stamp(number), "cwd": cwd, "sessionId": SID, "gitBranch": "main",
              "version": "2.1.329", "entrypoint": "claude-vscode", "userType": "external"}
    record.update(extra)
    return record


def human(text, number: int, cwd: str = NOVEL, origin: bool = True) -> dict:
    """Return a message the user typed, as a string or as a list of blocks."""
    content = text if isinstance(text, str) else [{"type": "text", "text": piece} for piece in text]
    extra = {"origin": {"kind": "human"}} if origin else {}
    return base("user", number, cwd, promptId=f"p-{number}",
                message={"role": "user", "content": content}, **extra)


def injected(text: str, number: int, **extra) -> dict:
    """Return a user record the user didn't write."""
    return base("user", number, promptId=f"p-{number}", message={"role": "user", "content": text},
                **extra)


def reply(block: dict, number: int, message_id: str = "msg_1", model="claude-test-1") -> dict:
    """Return one block of a reply; one reply spans several records with the same message id."""
    message = {"model": model, "id": message_id, "type": "message", "role": "assistant",
               "content": [block], "stop_reason": None}
    return base("assistant", number, message=message, requestId="req_1")


def text(words: str, number: int, **extra) -> dict:
    """Return a reply's text block."""
    return reply({"type": "text", "text": words}, number, **extra)


def thinking(words: str, number: int) -> dict:
    """Return a reply's reasoning block."""
    return reply({"type": "thinking", "thinking": words, "signature": "sig"}, number)


def tool_call(name: str, number: int, tool_input=None) -> dict:
    """Return a tool call."""
    block = {"type": "tool_use", "id": f"toolu_{number}", "name": name,
             "input": tool_input or {"command": "ls"}, "caller": {"type": "direct"}}
    return reply(block, number)


def tool_output(number: int, output: str = "secret build log line") -> dict:
    """Return the user record that carries a tool's output."""
    block = {"tool_use_id": f"toolu_{number - 1}", "type": "tool_result", "content": output}
    return base("user", number, promptId="p-x", message={"role": "user", "content": [block]},
                toolUseResult={"stdout": output}, sourceToolAssistantUUID=f"u-{number - 1}")


def queued(kind: str, words, number: int, mode: str = "prompt") -> dict:
    """Return a queued command attachment: a message typed while Claude was working, or a notice."""
    attachment = {"type": "queued_command", "prompt": words, "commandMode": mode,
                  "origin": {"kind": kind}, "timestamp": stamp(number), "source_uuid": "nowhere"}
    return base("attachment", number, attachment=attachment)


def title(words: str, kind: str = "ai-title") -> dict:
    """Return a title record, which has no timestamp."""
    return {"type": kind, claude_code_transcripts.TITLE_TYPES[kind]: words, "sessionId": SID}


def bookkeeping() -> list[dict]:
    """Return the records the reader never reads, each holding text that must not reach a note."""
    return [
        {"type": "session-owner", "accountUuid": "acct-never-copy", "sessionId": SID},
        {"type": "api-request-blob", "hash": "h", "message": {"content": "blob text never read"}},
        {"type": "file-history-snapshot", "messageId": "m", "snapshot": {"x": "backup body"}},
        {"type": "queue-operation", "operation": "enqueue", "content": "queued twice"},
        {"type": "last-prompt", "lastPrompt": "last prompt text", "sessionId": SID},
        base("attachment", 90, attachment={"type": "environment", "text": "env dump"}),
        base("system", 91, subtype="stop_hook_summary", content="hook text"),
    ]


BASIC = [
    title("Fixing the build"),
    human("how do I fix the build?", 1),
    tool_call("Bash", 2), tool_output(3),
    tool_call("Bash", 4), tool_output(5),
    tool_call("Read", 6, {"file_path": "C:/x.py"}), tool_output(7, "a whole file dump"),
    thinking("The build needs a clean.", 8),
    reply({"type": "thinking", "thinking": "", "signature": "sig"}, 9),
    text("Run `make clean` first.", 10),
    human("thanks", 11),
    text("Any time.", 12, message_id="msg_2"),
] + bookkeeping()


def write_transcript(folder: Path, records: list[dict], session_id: str = SID,
                     project: str = "c--Novel", tail: str = "") -> Path:
    """Write a transcript at <folder>/<project>/<session id>.jsonl."""
    path = folder / project / f"{session_id}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = "".join(json.dumps(record) + "\n" for record in records)
    path.write_text(lines + tail, encoding="utf-8", newline="\n")
    return path


@pytest.fixture
def projects(tmp_path, monkeypatch):
    """Point Claude Code's projects folder at a temp folder and switch the source on.

    The Novel repo is marked creative in BONSAI_REPO_VISIBILITY.
    """
    folder = tmp_path / "claude-projects"
    folder.mkdir()
    monkeypatch.setenv("BONSAI_CLAUDE_PROJECTS", str(folder))
    monkeypatch.setenv("BONSAI_REPO_VISIBILITY", "novel=creative")
    monkeypatch.setenv("BONSAI_CAPTURE_CLAUDE_CODE_TRANSCRIPTS", "1")
    return folder


def load():
    """Return the settings as the environment has them now."""
    return config.load().require()


def run(**options):
    """Run the source once on this test's settings."""
    return claude_code_transcripts.run(load(), today="2026-11-24", pc_host="testpc", **options)


def notes_in(settings, repo="Novel"):
    """Return the notes in one repo folder."""
    return sorted((settings.vault / CHATS / repo).glob("*.md"))


def only_note(settings, repo="Novel"):
    """Return the one note in a repo folder as (meta, body, path)."""
    [path] = notes_in(settings, repo)
    meta, body = notes.read_note(path)
    return meta, body, path


# --- one session -> one note --------------------------------------------------------------------

def test_one_note_per_session_trimmed(settings, projects):
    """Write one trimmed note for each session."""
    write_transcript(projects, BASIC)
    report = run()
    assert report.counts["new"] == 1 and report.malformed == 0
    meta, body, path = only_note(settings)
    assert path.name == "2026-11-10 Fixing the build (5e551011).md"
    assert meta["source"] == "claude-code" and meta["capture"] == "claude-code-transcript"
    assert meta["agent"] == "claude-code" and meta["host"] == "testpc"
    assert meta["repo"] == "Novel" and meta["cwd"] == NOVEL and meta["visibility"] == "creative"
    assert meta["message_count"] == 2 and meta["model"] == "claude-test-1"
    assert "project" not in meta
    assert "*[3 tool calls: Bash x2, Read]*" in body
    assert "> *thinking:* The build needs a clean." in body
    assert "Run `make clean` first." in body and "Any time." in body
    for never in ("secret build log line", "a whole file dump", "acct-never-copy", "blob text",
                  "backup body", "queued twice", "last prompt text", "env dump", "hook text"):
        assert never not in body and never not in json.dumps(meta)


def test_project_comes_from_the_project_note_whose_repo_url_matches(settings, projects):
    """The project comes from the project note whose repo URL matches."""
    project_note = settings.vault / "1 Projects" / "Garden Plans" / "Garden Plans.md"
    project_note.parent.mkdir(parents=True)
    repo_url = "https://github.com/x/Novel"
    notes.write_note(project_note, {"title": "Garden Plans", "repo": repo_url}, "")
    tidy_note = settings.vault / "1 Projects" / "Tidy" / "Tidy.md"
    tidy_note.parent.mkdir(parents=True)
    notes.write_note(tidy_note, {"title": "Tidy", "repo": "https://github.com/x/tidy"}, "")
    write_transcript(projects, [human("hi", 1), text("Hello.", 2)])
    worktree = [human("hi", 1, cwd="C:\\tidy-wt\\feature"), text("Hello.", 2)]
    write_transcript(projects, worktree, session_id=OTHER, project="C--tidy-wt-feature")
    run()
    assert only_note(settings)[0]["project"] == "[[Garden Plans]]"
    meta, _, _ = only_note(settings, "tidy")
    assert meta["project"] == "[[Tidy]]" and meta["visibility"] == "private"


def test_rerun_changes_nothing_and_a_grown_session_rewrites_in_place(settings, projects):
    """Rerun changes nothing and a grown session rewrites in place."""
    path = write_transcript(projects, BASIC)
    run()
    assert run().read == 0
    write_transcript(projects, BASIC + [human("one more", 20), text("Done.", 21, message_id="m3")])
    report = run()
    assert report.counts["updated"] == 1
    meta, body, _ = only_note(settings)
    assert meta["message_count"] == 3 and "Done." in body
    assert path.exists()


def test_a_rewrite_keeps_the_written_by_line_and_a_rerun_leaves_the_note_alone(
    settings, projects
):
    """A grown session's rewrite keeps `written_by`, and a rerun with the line doesn't rewrite."""
    write_transcript(projects, BASIC)
    run()
    meta, body, path = only_note(settings)
    notes.write_note(path, {**meta, "sorted": "2026-11-12", "written_by": "user"}, body)
    before = path.read_bytes()
    write_transcript(projects, BASIC)
    assert run().counts["updated"] == 0 and path.read_bytes() == before
    write_transcript(projects, BASIC + [human("one more", 20), text("Done.", 21, message_id="m3")])
    assert run().counts["updated"] == 1
    meta, _, _ = only_note(settings)
    assert meta["written_by"] == "user" and meta["sorted"] == "2026-11-12"
    assert meta["message_count"] == 3


def test_a_reply_split_over_records_joins_and_a_repeated_record_shows_once(settings, projects):
    """A reply split over records joins and a repeated record shows once."""
    records = [human("go", 1), text("First part.", 2), tool_call("Bash", 3), tool_output(4),
               text("Second part.", 5)]
    write_transcript(projects, records + [records[1]])
    body = only_note_body(settings)
    assert body.count("First part.") == 1
    assert body.index("First part.") < body.index("*[tool call: Bash]*") < body.index("Second")


def only_note_body(settings) -> str:
    """Run the source and return the body of the one note it wrote."""
    run()
    return only_note(settings)[1]


def test_injected_text_is_dropped_or_becomes_one_marker(settings, projects):
    """Injected text is dropped or becomes one marker."""
    records = [
        human(
            [
                "<ide_opened_file>The user opened the file C:\\Novel\\outline.md in the IDE."
                "</ide_opened_file>",
                "fix the plan",
            ],
            1,
        ),
        injected("<system-reminder>be nice</system-reminder>", 2, isMeta=True),
        injected("Base directory for this skill: C:/x\n\n# Skill", 3, isMeta=True),
        injected(
            "<task-notification>done</task-notification>", 4, origin={"kind": "task-notification"}
        ),
        injected("Another agent says hi", 5, origin={"kind": "peer"}, isMeta=True),
        base("system", 6, subtype="compact_boundary", content="Conversation compacted"),
        injected(
            "This session is being continued from a previous conversation...",
            7,
            isCompactSummary=True,
            isVisibleInTranscriptOnly=True,
        ),
        injected("[Request interrupted by user]", 8),
        text("Fixed.", 9),
        reply({"type": "text", "text": "No response requested."}, 10, model="<synthetic>"),
    ]
    write_transcript(projects, records)
    run()
    meta, body, _ = only_note(settings)
    assert meta["message_count"] == 1
    assert "*[had outline.md open in the editor]*" in body and "fix the plan" in body
    assert "be nice" not in body and "Another agent says hi" not in body
    assert "*[skill instructions loaded]*" in body
    assert "*[a background task finished]*" in body
    assert "*[a message from another Claude session]*" in body
    assert body.count(claude_code_transcripts.COMPACTED) == 1
    assert claude_code_transcripts.INTERRUPTED in body and "Fixed." in body
    assert "No response requested." not in body


def test_a_message_typed_while_claude_worked_is_its_own_turn(settings, projects):
    """A message typed while Claude worked is its own turn."""
    records = [human("start", 1), tool_call("Bash", 2),
               queued("human", [{"type": "text", "text": "also check the tests"}], 3),
               queued("task-notification", "<task-notification>x</task-notification>", 4,
                      mode="task-notification"),
               queued("peer", "a peer note", 5),
               tool_output(6), text("Checked both.", 7)]
    write_transcript(projects, records)
    run()
    meta, body, _ = only_note(settings)
    assert meta["message_count"] == 2
    assert "also check the tests" in body and "a peer note" not in body
    assert body.count("<task-notification>") == 0


def test_a_terminal_session_with_no_origin_still_counts_the_user(settings, projects):
    """A terminal session with no origin still counts as the user's."""
    write_transcript(projects, [human("from the terminal", 1, origin=False), text("Hi.", 2)])
    run()
    assert "from the terminal" in only_note(settings)[1]


def scripted(words: str, number: int, cwd: str = NOVEL) -> dict:
    """Return a prompt a script sent through `claude -p` or the Agent SDK."""
    record = human(words, number, cwd=cwd, origin=False)
    record["turnOrigin"] = "sdk"
    return record


def test_a_scripted_session_is_skipped_and_counted(settings, projects):
    """A scripted session is skipped and counted."""
    work = "C:\\otherapp\\work"
    write_transcript(projects, [scripted("Reply with exactly: ok", 1, cwd=work), text("ok", 2)],
                     project="C--otherapp-work")
    report = run()
    assert report.counts["scripted sessions"] == 1 and report.counts["new"] == 0
    assert claude_code_transcripts.slim_record(scripted("x", 1))["turnOrigin"] == "sdk"


def test_a_session_a_script_started_and_the_user_went_on_with_is_kept(settings, projects):
    """A session a script started and the user carried on with is kept."""
    write_transcript(projects, [scripted("a scripted start", 1), text("ok", 2),
                                human("typed in the terminal", 3, origin=False),
                                text("Sure.", 4, message_id="m2")])
    report = run()
    assert report.counts["scripted sessions"] == 0 and report.counts["new"] == 1
    meta, body, _ = only_note(settings)
    assert "typed in the terminal" in body and "a scripted start" not in body


def test_an_untagged_interruption_doesnt_make_a_scripted_session_the_users(settings, projects):
    """An untagged interruption doesn't make a scripted session the user's."""
    write_transcript(projects, [scripted("a scripted start", 1), text("ok", 2),
                                injected("[Request interrupted by user]", 3)])
    assert run().counts["scripted sessions"] == 1


def test_a_scripted_prompt_in_the_users_session_is_a_marker(settings, projects):
    """A scripted prompt in the user's session is a marker."""
    write_transcript(projects, [human("start", 1), text("Started.", 2),
                                scripted("a health check", 3), text("ok", 4, message_id="m2")])
    run()
    meta, body, _ = only_note(settings)
    assert claude_code_transcripts.SCRIPTED in body and "a health check" not in body
    assert meta["message_count"] == 1


def test_a_record_with_only_a_turn_origin_isnt_the_users(settings, projects):
    """A record with only a turn origin isn't the user's."""
    peer = injected("a note from a peer session", 2)
    peer["turnOrigin"] = "peer"
    notice = injected("a task notice body", 3)
    notice["turnOrigin"] = "task_notification"
    typed = human("typed by me", 4, origin=False)
    typed["turnOrigin"] = "human"
    write_transcript(projects, [human("start", 1), peer, notice, typed, text("Ok.", 5)])
    run()
    meta, body, _ = only_note(settings)
    assert meta["message_count"] == 2 and "typed by me" in body
    assert "a note from a peer session" not in body and "a task notice body" not in body
    assert "*[a background task finished]*" in body


def test_bash_mode_output_is_a_marker_and_never_reaches_the_drop():
    """Bash mode output is a marker and never reaches the drop folder."""
    bash = human("<bash-input>cat .env</bash-input>", 1)
    output = human(
        "<bash-stdout>EXAMPLE_API_KEY=pg9Zq2</bash-stdout><bash-stderr></bash-stderr>", 2
    )
    assert claude_code.clean_user(bash["message"]["content"]) == "! cat .env"
    assert claude_code.clean_user(output["message"]["content"]) == "*[command output]*"
    slim = claude_code_transcripts.slim_record(output)
    assert "pg9Zq2" not in json.dumps(slim)
    turns = claude_code_transcripts.Conversation().read([bash, slim, text("Read it.", 3)]).turns()
    assert [turn.prompt for turn in turns] == ["! cat .env"]


@pytest.mark.parametrize("output", [
    '<bash-stdout>{"x": "<bash-stdout>A</bash-stdout>"}\nTAIL pg9Zq2</bash-stdout>'
    '<bash-stderr></bash-stderr>',
    "<bash-stdout>A</bash-stdout><bash-stderr>an error quoting </bash-stdout> TAIL pg9Zq2"
    "</bash-stderr>",
    "<local-command-stdout>A</local-command-stdout>\n<local-command-stderr>"
    "</local-command-stdout> TAIL pg9Zq2</local-command-stderr>",
], ids=["stdout quotes its tag", "stderr quotes the stdout tag", "slash command"])
def test_command_output_that_quotes_a_closing_tag_is_cut_whole(output):
    """Command output that quotes a closing tag is cut whole."""
    record = human(output, 2)
    assert claude_code.clean_user(output) == "*[command output]*"
    slim = claude_code_transcripts.slim_record(record)
    assert "TAIL" not in json.dumps(slim) and "pg9Zq2" not in json.dumps(slim)
    records = [human("start", 1), record, text("Ran.", 3)]
    from_copy = claude_code_transcripts.Conversation().read(
        [human("start", 1), slim, text("Ran.", 3)]
    )
    original = claude_code_transcripts.Conversation().read(records)
    assert [turn.answer for turn in from_copy.turns()] == [turn.answer for turn in original.turns()]


def test_a_queued_prompt_keeps_no_image_in_the_drop_copy():
    """A queued prompt keeps no image in the drop copy."""
    prompt = [{"type": "image", "source": {"data": "BASE64DATA"}}, {"type": "text", "text": "this"}]
    record = queued("human", prompt, 3)
    record["attachment"]["source_uuid"] = "never copied"
    slim = claude_code_transcripts.slim_record(record)
    assert "BASE64DATA" not in json.dumps(slim) and "never copied" not in json.dumps(slim)
    assert claude_code_transcripts.keep_record(slim)
    turns = claude_code_transcripts.Conversation().read([slim]).turns()
    assert turns[0].prompt == "[image]\n\nthis"


def test_two_parallel_subagents_with_one_task_are_two_lines(settings, projects):
    """Two parallel subagents with one task are two lines."""
    task = {"description": "Review the diff", "subagent_type": "general-purpose"}
    write_transcript(projects, [human("review it twice", 1), tool_call("Agent", 2, task),
                                tool_call("Agent", 3, task), tool_output(4), text("Both done.", 5)])
    body = only_note_body(settings)
    assert body.count("*[a subagent worked: Review the diff (general-purpose)]*") == 2


def test_an_explicit_visibility_in_the_specstory_setting_wins(settings, projects, tmp_path,
                                                             monkeypatch):
    """An explicit visibility in the SpecStory setting wins."""
    monkeypatch.setenv("BONSAI_SPECSTORY_DIRS", "D:/Career/.specstory/history=career")
    write_transcript(projects, [human("hi", 1, cwd="D:\\Career\\notes"), text("Hi.", 2)])
    run()
    assert only_note(settings, "notes")[0]["visibility"] == "career"


def test_an_agent_call_is_one_marker_and_a_subagent_file_is_never_a_note(settings, projects):
    """An agent call is one marker and a subagent file is never a note."""
    call = tool_call("Agent", 2, {"description": "Review the diff", "subagent_type": "Explore",
                                  "prompt": "a long prompt that stays out of the note"})
    path = write_transcript(projects, [human("review it", 1), call, tool_output(3), text("Ok.", 4)])
    sub_folder = path.parent / SID / "subagents"
    sub_folder.mkdir(parents=True)
    (sub_folder / "agent-a1234567890abcdef.jsonl").write_text(
        json.dumps(human("subagent prompt text", 1)) + "\n", encoding="utf-8")
    (path.parent / SID / "tool-results").mkdir()
    (path.parent / SID / "tool-results" / "x.txt").write_text("tool dump", encoding="utf-8")
    report = run()
    assert report.files == 1 and report.counts["new"] == 1
    body = only_note(settings)[1]
    assert "*[a subagent worked: Review the diff (Explore)]*" in body
    assert "a long prompt" not in body and "subagent prompt text" not in body


def test_mcp_tool_names_are_shortened():
    """MCP tool names are shortened."""
    assert claude_code_transcripts.tool_label("mcp__exa__web_search_exa") == "exa/web_search_exa"
    assert claude_code_transcripts.tool_label("Bash") == "Bash"


# --- repo, visibility and the folder a session started in -----------------------------------------

@pytest.mark.parametrize(("cwd", "repo", "visibility"), [
    ("c:\\Novel", "Novel", "creative"),
    ("C:\\Novel\\posting\\drafts", "drafts", "creative"),
    ("/Users/x/Code/Novel", "Novel", "creative"),
    ("C:\\tidy", "tidy", "private"),
    ("C:\\tidy-wt\\feature", "tidy", "private"),
    ("/Users/x/Code/tidy-wt/fix", "tidy", "private"),
])
def test_repo_and_visibility_come_from_the_start_folder(cwd, repo, visibility):
    """Repo and visibility come from the start folder."""
    from capture import codex
    assert claude_code_transcripts.name_start_folder(cwd) == repo
    assert codex.visibility_for(cwd, {"novel": "creative"}) == visibility


def test_the_first_folder_decides_and_the_existing_folder_casing_is_kept(settings, projects):
    """The first folder decides, and the existing folder's casing is kept."""
    (settings.vault / CHATS / "Novel").mkdir(parents=True)
    records = [human("hi", 1, cwd="C:\\NOVEL"), base("user", 2, cwd="C:\\tidy"), text("Hi.", 3)]
    write_transcript(projects, records)
    run()
    meta, _, _ = only_note(settings)
    assert meta["repo"] == "Novel" and meta["cwd"] == "C:\\NOVEL"


def test_a_session_started_in_a_temp_folder_is_skipped_and_counted(settings, projects):
    """A session started in a temp folder is skipped and counted."""
    temp = "C:\\Users\\x\\AppData\\Local\\Temp\\tidy-import-test"
    write_transcript(projects, [human("Reply with exactly ok", 1, cwd=temp), text("ok", 2)])
    report = run()
    assert report.counts["started in a temp folder"] == 1 and report.counts["new"] == 0
    assert claude_code_transcripts.is_throwaway("/private/var/folders/ab/T/x")
    assert not claude_code_transcripts.is_throwaway("C:\\Novel")


def test_a_main_file_with_no_conversation_is_empty(settings, projects):
    """A main file with no conversation is empty."""
    write_transcript(projects, [title("Only metadata")] + bookkeeping()[:1])
    assert run().counts["empty"] == 1 and not notes_in(settings)


# --- reading safely -----------------------------------------------------------------------------

def test_a_partial_last_line_is_skipped_and_counted(settings, projects):
    """A partial last line is skipped and counted."""
    write_transcript(projects, [human("hi", 1), text("Hello.", 2)], tail='{"type":"assist')
    report = run()
    assert report.malformed == 1 and report.counts["new"] == 1


def test_a_line_separator_inside_a_string_doesnt_break_the_record(settings, projects):
    """A line separator inside a string doesn't break the record."""
    write_transcript(projects, [human("one\u2028two", 1), text("Ok.", 2)])
    report = run()
    assert report.malformed == 0 and "one\u2028two" in only_note(settings)[1]


def test_keys_are_scrubbed_and_a_key_in_the_title_never_names_the_file(settings, projects):
    """Keys are scrubbed and a key in the title never names the file."""
    key = "sk-ant-" + "a1b2c3d4e5" * 3
    write_transcript(projects, [title(f"use {key} here"), human(f"my key is {key}", 1),
                                text("Don't share it.", 2)])
    report = run()
    meta, body, path = only_note(settings)
    assert key not in body and "[REDACTED:ANTHROPIC_KEY]" in body
    assert path.name == "2026-11-10 untitled session (5e551011).md"
    assert report.suspects == 0
    cursor = settings.state / "cursors" / "claude-code-transcripts-testpc.json"
    assert "a1b2c3d4e5" not in cursor.read_text(encoding="utf-8")


def test_skip_list_and_excluded_notes_are_respected(settings, projects):
    """The skip list and excluded notes are respected."""
    write_transcript(projects, [human("hi", 1), text("Hello.", 2)])
    capture_skip.add(settings.state, "claude-code", SID, {"label": "junk"})
    assert run().counts["sorted-out"] == 1 and not notes_in(settings)


def test_dry_run_writes_nothing(settings, projects):
    """A dry run writes nothing."""
    write_transcript(projects, BASIC)
    report = run(dry_run=True)
    assert report.counts["new"] == 1
    assert not notes_in(settings) and not (settings.state / "cursors").exists()
    assert not (settings.state / "capture.log").exists()


def test_one_unreadable_session_doesnt_stop_the_rest(settings, projects, monkeypatch):
    """One unreadable session doesn't stop the rest."""
    write_transcript(projects, [human("a", 1), text("A.", 2)])
    write_transcript(projects, [human("b", 1), text("B.", 2)], session_id=OTHER)
    real = claude_code_transcripts.read_transcript

    def fail_on_one(path):
        """Fail on OTHER's file the way a locked synced file does."""
        if OTHER in path.name:
            raise PermissionError("locked")
        return real(path)
    monkeypatch.setattr(claude_code_transcripts, "read_transcript", fail_on_one)
    report = run()
    assert report.counts["new"] == 1 and report.counts["failed"] == 1
    monkeypatch.setattr(claude_code_transcripts, "read_transcript", real)
    assert run().counts["new"] == 1                    # the failed one is read again


TOO_DEEP = '{"type":"user","message":{"content":' + "[" * 100000 + "]" * 100000 + "}}\n"


def test_a_line_nested_too_deep_to_parse_is_a_bad_line(settings, projects, tmp_path, monkeypatch,
                                                       secret_repo):
    """A line nested too deep to parse is a bad line."""
    real = json.loads

    def refuse_deep(text, *args, **options):
        """Fail on the deep line as json.loads does on Windows; a Mac on 3.15 parses it."""
        if "[[[[[[[[" in text:
            raise RecursionError("maximum recursion depth exceeded while decoding a JSON array")
        return real(text, *args, **options)
    monkeypatch.setattr(json, "loads", refuse_deep)
    write_transcript(projects, BASIC, tail=TOO_DEEP)
    report = run()
    assert report.counts["new"] == 1 and report.malformed == 1
    monkeypatch.setenv("BONSAI_CLAUDE_TRANSCRIPT_DROP", str(tmp_path / "claude-drop"))
    drop_report = claude_code_drop.copy_transcripts(load(), host="macbook")
    assert drop_report.counts["copied"] == 1 and not drop_report.failed


def test_a_session_too_deep_to_walk_fails_alone(settings, projects, monkeypatch):
    """A session too deep to walk fails alone."""
    write_transcript(projects, [human("a", 1), text("A.", 2)])
    write_transcript(projects, [human("b", 1), text("B.", 2)], session_id=OTHER)
    real = claude_code_transcripts.read_transcript

    def fail_on_one(path):
        """Fail on OTHER's file the way a record nested past the stack does in the scrub."""
        if OTHER in path.name:
            raise RecursionError("maximum recursion depth exceeded")
        return real(path)
    monkeypatch.setattr(claude_code_transcripts, "read_transcript", fail_on_one)
    report = run()
    assert report.counts["new"] == 1 and report.counts["failed"] == 1


# --- no session twice: the SpecStory notes --------------------------------------------------------

def specstory_note(settings) -> Path:
    """Write the note SpecStory capture would have made for SID, as the user left it."""
    path = settings.vault / CHATS / "Novel" / "2026-11-10 fixing the build (5e551011).md"
    path.parent.mkdir(parents=True)
    meta = {"title": "fixing the build", "source": "claude-code", "chat_id": SID,
            "created": "2026-11-10", "updated": "2026-11-10", "captured": "2026-11-11",
            "model": "claude-test-1", "agent": "claude-code", "repo": "Novel", "message_count": 1,
            "capture": "specstory", "raw": "C:/Novel/.specstory/history/x.md",
            "visibility": "creative",
            "tags": ["chat", "build"], "sorted": "2026-11-12"}
    notes.write_note(path, meta, "# fixing the build\n\nold body\n")
    return path


def test_a_specstory_note_for_the_same_session_is_taken_over_in_place(settings, projects):
    """A SpecStory note for the same session is taken over in place."""
    path = specstory_note(settings)
    write_transcript(projects, BASIC)
    dry = run(dry_run=True)
    assert dry.counts["SpecStory notes taken over"] == 1
    assert "old body" in path.read_text(encoding="utf-8")
    report = run()
    assert report.counts["updated"] == 1 and report.counts["SpecStory notes taken over"] == 1
    assert notes_in(settings) == [path]
    meta, body = notes.read_note(path)
    assert meta["capture"] == "claude-code-transcript" and meta["host"] == "testpc"
    assert meta["tags"] == ["chat", "build"] and meta["sorted"] == "2026-11-12"
    assert meta["visibility"] == "creative" and "old body" not in body


def specstory_history(tmp_path, monkeypatch) -> Path:
    """Write SID's SpecStory file in a Novel history folder and point the setting at it."""
    history = tmp_path / "Novel" / ".specstory" / "history"
    history.mkdir(parents=True)
    monkeypatch.setenv("BONSAI_SPECSTORY_DIRS", str(history))
    body = user("how do I fix the build?") + agent("Run make clean.")
    (history / "2026-11-10_15-00-00Z-fixing-the-build.md").write_text(specstory(body=body),
                                                                      encoding="utf-8")
    return history


def run_specstory():
    """Run the SpecStory reader once."""
    return claude_code.run(load(), today="2026-11-24", host="testpc")


def test_specstory_leaves_a_session_once_the_transcripts_wrote_its_note(
    settings, projects, tmp_path, monkeypatch
):
    """SpecStory leaves a session once the transcripts wrote its note."""
    specstory_history(tmp_path, monkeypatch)
    write_transcript(projects, BASIC)
    assert run_specstory().counts["new"] == 1          # a transcript alone claims nothing
    assert run().counts["SpecStory notes taken over"] == 1
    grown = (
        tmp_path / "Novel" / ".specstory" / "history" / "2026-11-10_15-00-00Z-fixing-the-build.md"
    )
    grown.write_text(grown.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    report = run_specstory()
    assert report.counts["claude-code left to the transcripts"] == 1
    assert only_note(settings)[0]["capture"] == "claude-code-transcript"


def test_specstory_reads_no_note_for_a_session_the_transcripts_claimed(settings, projects, tmp_path,
                                                                       monkeypatch):
    """SpecStory reads no note for a session the transcripts claimed."""
    specstory_history(tmp_path, monkeypatch)
    write_transcript(projects, BASIC)
    run()
    reads = []
    real = notes.read_note

    def count_reads(path, *args, **options):
        """Note each read of a vault note, then read it."""
        reads.append(path)
        return real(path, *args, **options)
    monkeypatch.setattr(notes, "read_note", count_reads)
    for _ in range(2):                                  # two hourly runs
        assert run_specstory().counts["claude-code left to the transcripts"] == 1
    assert reads == []


def test_a_claimed_session_stays_claimed_when_the_cursor_is_lost(settings, projects, tmp_path,
                                                                 monkeypatch):
    """A claimed session stays claimed when the cursor is lost."""
    specstory_history(tmp_path, monkeypatch)
    write_transcript(projects, BASIC)
    run()
    (settings.state / "cursors" / "claude-code-transcripts-testpc.json").unlink()
    assert run_specstory().counts["claude-code left to the transcripts"] == 1
    assert only_note(settings)[0]["capture"] == "claude-code-transcript"


EMPTY_MAIN_FILE = [title("Only metadata")] + bookkeeping()[:1]
TEMP_SESSION = [human("hi", 1, cwd="C:\\Users\\x\\AppData\\Local\\Temp\\t"), text("Hi.", 2)]
SCRIPTED_SESSION = [scripted("Reply with exactly: ok", 1), text("ok", 2)]


@pytest.mark.parametrize("records", [EMPTY_MAIN_FILE, TEMP_SESSION, SCRIPTED_SESSION],
                         ids=["empty", "temp folder", "scripted"])
def test_a_transcript_that_gives_no_note_stays_with_specstory(
    settings, projects, tmp_path, monkeypatch, records
):
    """A transcript that gives no note stays with SpecStory."""
    specstory_history(tmp_path, monkeypatch)
    write_transcript(projects, records)
    assert run().counts["new"] == 0
    assert run_specstory().counts["new"] == 1
    assert only_note(settings)[0]["capture"] == "specstory"


def test_a_transcript_whose_note_failed_stays_with_specstory(
    settings, projects, tmp_path, monkeypatch
):
    """A transcript whose note failed stays with SpecStory."""
    specstory_history(tmp_path, monkeypatch)
    write_transcript(projects, BASIC)

    real = claude_code_transcripts.sessionnote.write_session

    def fail(*args, **options):
        """Fail the way a note write that keeps conflicting does."""
        raise ValueError("a write that fails")
    monkeypatch.setattr(claude_code_transcripts.sessionnote, "write_session", fail)
    assert run().counts["failed"] == 1
    monkeypatch.setattr(claude_code_transcripts.sessionnote, "write_session", real)
    assert run_specstory().counts["new"] == 1
    assert only_note(settings)[0]["capture"] == "specstory"


def test_with_the_source_off_specstory_writes_every_session(
    settings, projects, tmp_path, monkeypatch
):
    """With the source off SpecStory writes every session."""
    monkeypatch.setenv("BONSAI_CAPTURE_CLAUDE_CODE_TRANSCRIPTS", "0")
    specstory_history(tmp_path, monkeypatch)
    write_transcript(projects, BASIC)
    assert run_specstory().counts["new"] == 1
    assert only_note(settings)[0]["capture"] == "specstory"


def test_a_session_with_no_native_transcript_stays_with_specstory(settings, projects, tmp_path,
                                                                  monkeypatch):
    """A session with no native transcript stays with SpecStory."""
    specstory_history(tmp_path, monkeypatch)
    assert run_specstory().counts["new"] == 1


def test_a_taken_over_note_stays_when_the_transcript_is_gone(settings, projects, tmp_path,
                                                             monkeypatch):
    """A taken over note stays when the transcript is gone."""
    path = write_transcript(projects, BASIC)
    run()
    path.unlink()
    specstory_history(tmp_path, monkeypatch)
    assert run_specstory().counts["claude-code left to the transcripts"] == 1
    assert only_note(settings)[0]["capture"] == "claude-code-transcript"


def test_turning_the_source_off_hands_its_notes_back_to_specstory(settings, projects, tmp_path,
                                                                  monkeypatch):
    """Turning the source off hands its notes back to SpecStory."""
    write_transcript(projects, BASIC)
    run()
    monkeypatch.setenv("BONSAI_CAPTURE_CLAUDE_CODE_TRANSCRIPTS", "0")
    specstory_history(tmp_path, monkeypatch)
    assert run_specstory().counts["updated"] == 1
    meta, _, _ = only_note(settings)
    assert meta["capture"] == "specstory"


# --- the Mac's sessions, through the drop folder --------------------------------------------------

def test_a_drop_folder_host_becomes_the_notes_host_with_its_own_cursor(settings, projects, tmp_path,
                                                                       monkeypatch):
    """A drop-folder host becomes the notes' host and gets its own cursor."""
    drop = tmp_path / "synced" / "claude-drop"
    write_transcript(drop / "macbook", [human("from the mac", 1, cwd="/Users/x/Code/Novel"),
                                        text("Hi.", 2)])
    monkeypatch.setenv("BONSAI_CLAUDE_TRANSCRIPT_DROP", str(drop))
    report = run()
    assert report.counts["new"] == 1
    meta, _, _ = only_note(settings)
    assert meta["host"] == "macbook" and meta["visibility"] == "creative"
    assert (settings.state / "cursors" / "claude-code-transcripts-macbook.json").exists()


def test_a_drop_folder_inside_the_vault_is_refused(settings, projects, monkeypatch):
    """A drop folder inside the vault is refused."""
    drop = settings.vault / "claude-drop"
    write_transcript(drop / "macbook", [human("hi", 1), text("Hi.", 2)])
    monkeypatch.setenv("BONSAI_CLAUDE_TRANSCRIPT_DROP", str(drop))
    report = run()
    assert report.files == 0 and any("inside the vault" in line for line in report.notes_)
    with pytest.raises(config.ConfigError):
        claude_code_drop.copy_transcripts(load())


def test_the_same_session_in_two_folders_keeps_the_bigger_file(settings, projects, tmp_path,
                                                                 monkeypatch):
    """The same session in two folders keeps the bigger file."""
    drop = tmp_path / "claude-drop"
    write_transcript(projects, [human("short", 1), text("A.", 2)])
    write_transcript(drop / "macbook", [human("short", 1), text("A.", 2), human("longer", 3),
                                        text("B.", 4)])
    monkeypatch.setenv("BONSAI_CLAUDE_TRANSCRIPT_DROP", str(drop))
    report = run()
    assert report.counts["new"] == 1 and any("two folders" in line for line in report.notes_)
    assert only_note(settings)[0]["host"] == "macbook"


SHAPELESS_KEY = "pg9Zq2Lm7Xv4Rt8Ws3Yu"


@pytest.fixture
def secret_repo(tmp_path, monkeypatch):
    """Make a repo whose .env holds a key of no known shape, and name it in BONSAI_SECRET_REPOS."""
    repo = tmp_path / "Novel"
    (repo / "tools" / "extra").mkdir(parents=True)
    (repo / "tools" / "extra" / ".env").write_text(f"EXAMPLE_API_KEY={SHAPELESS_KEY}\n",
                                                         encoding="utf-8")
    monkeypatch.setenv("BONSAI_SECRET_REPOS", str(repo))
    return repo


def test_the_specstory_reader_scrubs_the_secret_repos_keys_too(settings, tmp_path, monkeypatch):
    """The SpecStory reader scrubs the secret repo's keys too."""
    other_repo = tmp_path / "other"
    other_repo.mkdir()
    (other_repo / ".env").write_text(f"EXAMPLE_API_KEY={SHAPELESS_KEY}\n", encoding="utf-8")
    monkeypatch.setenv("BONSAI_SECRET_REPOS", str(other_repo))
    history = specstory_history(tmp_path, monkeypatch)
    body = user(f"the key is {SHAPELESS_KEY}") + agent("Ok.")
    (history / "2026-11-10_15-00-00Z-fixing-the-build.md").write_text(specstory(body=body),
                                                                      encoding="utf-8")
    assert run_specstory().counts["new"] == 1
    note_text = only_note(settings)[2].read_text(encoding="utf-8")
    assert SHAPELESS_KEY not in note_text and "[REDACTED:EXAMPLE_API_KEY]" in note_text


def test_the_drop_job_copies_scrubbed_records_the_pc_reads(
    settings, projects, tmp_path, monkeypatch, secret_repo
):
    """The drop job copies scrubbed records the PC reads."""
    drop = tmp_path / "claude-drop"
    monkeypatch.setenv("BONSAI_CLAUDE_TRANSCRIPT_DROP", str(drop))
    key = "sk-ant-" + "q" * 30
    loose = "password = hunter2hunter2"
    peer = injected("a peer note", 32, origin={"kind": "peer", "body": "peer report body"})
    records = BASIC + [human(f"key {key} and {loose}", 30), text("Noted.", 31, message_id="m9"),
                       peer, human(f"and this one {SHAPELESS_KEY}", 33)]
    write_transcript(projects, records, tail='{"partial')
    report = claude_code_drop.copy_transcripts(load(), host="macbook")
    copy = drop / "macbook" / "c--Novel" / f"{SID}.jsonl"
    copied = copy.read_text(encoding="utf-8")
    assert report.counts["copied"] == 1 and report.counts["left out"] >= len(bookkeeping()) + 1
    assert key not in copied and "hunter2hunter2" not in copied and "acct-never-copy" not in copied
    assert SHAPELESS_KEY not in copied and "[REDACTED:EXAMPLE_API_KEY]" in copied
    for never in ("blob text", "backup body", "a whole file dump", "secret build log line",
                  "last prompt text", "env dump", '"command"', "signature", "peer report body"):
        assert never not in copied
    kept = [json.loads(line) for line in copied.splitlines()]
    assert all(claude_code_transcripts.keep_record(record) for record in kept)
    assert claude_code_drop.copy_transcripts(load(), host="macbook").counts["copied"] == 0
    # The PC reads the copy like its own transcripts, and writes the one note.
    monkeypatch.setenv("BONSAI_CLAUDE_PROJECTS", str(tmp_path / "pc-has-none"))
    assert run().counts["new"] == 1
    meta, body, _ = only_note(settings)
    assert meta["host"] == "macbook" and "[REDACTED:ANTHROPIC_KEY]" in body


def test_a_note_from_the_slim_copy_matches_one_from_the_original(settings, projects, tmp_path):
    """A note from the slim copy matches one from the original."""
    call = tool_call("Agent", 13, {"description": "Look around", "subagent_type": "Explore",
                                   "prompt": "the prompt"})
    image = human([], 16)
    image["message"]["content"] = [{"type": "image", "source": {"data": "AAAA"}},
                                   {"type": "text", "text": "this one"}]
    records = BASIC + [call, tool_output(14), image, text("Seen.", 17, message_id="m4")]
    slim = [
        claude_code_transcripts.slim_record(record)
        for record in records
        if claude_code_transcripts.keep_record(record)
    ]
    original = claude_code_transcripts.Conversation().read(records)
    copied = claude_code_transcripts.Conversation().read(slim)
    assert [turn.answer for turn in copied.turns()] == [turn.answer for turn in original.turns()]
    assert [turn.prompt for turn in copied.turns()] == [turn.prompt for turn in original.turns()]
    assert copied.cwd == original.cwd and copied.title(copied.turns()) == "Fixing the build"
    assert "[image]\n\nthis one" in [turn.prompt for turn in copied.turns()]


def test_the_drop_copy_leaves_out_the_text_of_messages_that_become_markers():
    """The drop copy leaves out the text of messages that become markers."""
    summary = injected("This session is being continued: it read .env, the value pg9Zq2", 2,
                       isCompactSummary=True)
    peer = injected("a peer report quoting a tool's output", 3, origin={"kind": "peer"},
                    isMeta=True)
    notice = injected("<task-notification><result>a report quoting a file</result>"
                      "</task-notification>", 4, origin={"kind": "task-notification"})
    by_turn_origin = injected("a peer note with only a turn origin", 6)
    by_turn_origin["turnOrigin"] = "peer"
    opened = injected("<ide_opened_file>The user opened the file C:\\Novel\\outline.md in the IDE."
                      "</ide_opened_file>", 7, isMeta=True)
    records = [human("start", 1), summary, peer, notice, scripted("a script's prompt", 5),
               by_turn_origin, opened, text("Done.", 8), human("typed in the terminal", 9,
                                                              origin=False),
               text("Ok.", 10, message_id="m2")]
    slim = [claude_code_transcripts.slim_record(record) for record in records]
    copied = json.dumps(slim)
    for never in ("pg9Zq2", "quoting a tool", "quoting a file", "a script's prompt",
                  "only a turn origin"):
        assert never not in copied
    assert "outline.md" in copied and "typed in the terminal" in copied
    original = claude_code_transcripts.Conversation().read(records).turns()
    from_copy = claude_code_transcripts.Conversation().read(slim).turns()
    assert [(turn.prompt, turn.answer) for turn in from_copy] == \
        [(turn.prompt, turn.answer) for turn in original]
    assert claude_code_transcripts.COMPACTED in original[0].answer


def test_the_drop_job_dry_run_writes_nothing(
    settings, projects, tmp_path, monkeypatch, secret_repo
):
    """The drop job's dry run writes nothing."""
    drop = tmp_path / "claude-drop"
    monkeypatch.setenv("BONSAI_CLAUDE_TRANSCRIPT_DROP", str(drop))
    write_transcript(projects, BASIC)
    assert (
        claude_code_drop.copy_transcripts(load(), dry_run=True, host="macbook").counts["copied"]
        == 1
    )
    assert not drop.exists() and not (settings.state / "cursors").exists()


def test_the_drop_job_command_refuses_with_no_drop_folder(settings, monkeypatch, capsys):
    """The drop job command refuses when there is no drop folder."""
    monkeypatch.delenv("BONSAI_CLAUDE_TRANSCRIPT_DROP")
    assert claude_code_drop.main([]) == 2
    assert "unset or inside the vault" in capsys.readouterr().out


def test_the_drop_job_refuses_with_no_repo_to_load_secrets_from(settings, projects, tmp_path,
                                                                 monkeypatch):
    """The drop job refuses when there is no repo to load secrets from."""
    monkeypatch.setenv("BONSAI_CLAUDE_TRANSCRIPT_DROP", str(tmp_path / "claude-drop"))
    write_transcript(projects, BASIC)
    with pytest.raises(config.ConfigError, match="none of the repos"):
        claude_code_drop.copy_transcripts(replace(load(), secret_repos=()), host="macbook")
    assert not (tmp_path / "claude-drop").exists()


def test_the_drop_job_refuses_when_a_named_secret_repo_isnt_here(settings, projects, tmp_path,
                                                                  monkeypatch, secret_repo,
                                                                  capsys):
    """The drop job refuses when a named secret repo isn't here."""
    monkeypatch.setenv("BONSAI_CLAUDE_TRANSCRIPT_DROP", str(tmp_path / "claude-drop"))
    monkeypatch.setenv("BONSAI_SECRET_REPOS", f"{secret_repo};{tmp_path / 'other-moved'}")
    write_transcript(projects, BASIC)
    assert claude_code_drop.main([]) == 2
    printed = capsys.readouterr().out
    assert "other-moved" in printed and "can't be scrubbed by value" in printed
    assert not (tmp_path / "claude-drop").exists()


def test_the_drop_job_refuses_when_no_repo_holds_a_env_file(
    settings, projects, tmp_path, monkeypatch, capsys
):
    """The drop job refuses when no repo holds a .env file."""
    fresh_clone = tmp_path / "Novel"
    (fresh_clone / ".claude").mkdir(parents=True)
    (fresh_clone / ".claude" / "settings.local.json").write_text('{"env": {}}', encoding="utf-8")
    monkeypatch.setenv("BONSAI_CLAUDE_TRANSCRIPT_DROP", str(tmp_path / "claude-drop"))
    monkeypatch.setenv("BONSAI_SECRET_REPOS", str(fresh_clone))
    write_transcript(projects, BASIC)
    assert claude_code_drop.main([]) == 2
    assert "no .env file in" in capsys.readouterr().out
    assert not (tmp_path / "claude-drop").exists()


def test_the_drop_job_summary_counts_the_secrets_scrubbed_by_value(settings, projects, tmp_path,
                                                                   monkeypatch, secret_repo,
                                                                   capsys):
    """The drop job summary counts the secrets scrubbed by value."""
    monkeypatch.setenv("BONSAI_CLAUDE_TRANSCRIPT_DROP", str(tmp_path / "claude-drop"))
    write_transcript(projects, BASIC)
    secrets = claude_code_drop.load_drop_secrets(load())
    assert secrets[SHAPELESS_KEY] == "EXAMPLE_API_KEY"
    assert claude_code_drop.main([]) == 0
    assert f"{len(secrets)} secrets scrubbed by value" in capsys.readouterr().out


def test_one_bad_file_doesnt_stop_the_drop_job(
    settings, projects, tmp_path, monkeypatch, secret_repo
):
    """One bad file doesn't stop the drop job."""
    drop = tmp_path / "claude-drop"
    monkeypatch.setenv("BONSAI_CLAUDE_TRANSCRIPT_DROP", str(drop))
    first = "00000000-aaaa-4bbb-8ccc-0123456789ab"
    write_transcript(projects, BASIC, session_id=first)
    write_transcript(projects, BASIC)
    real = claude_code_drop.make_scrubbed_copy

    def fail_on_first(path, secrets, report):
        """Fail on the file sorted first the way a write that can't encode it does."""
        if first in path.name:
            raise UnicodeEncodeError("utf-8", "x", 0, 1, "surrogates not allowed")
        return real(path, secrets, report)
    monkeypatch.setattr(claude_code_drop, "make_scrubbed_copy", fail_on_first)
    report = claude_code_drop.copy_transcripts(load(), host="macbook")
    assert len(report.failed) == 1 and report.counts["copied"] == 1
    assert (drop / "macbook" / "c--Novel" / f"{SID}.jsonl").exists()


def test_a_lone_surrogate_is_copied_and_read_on_both_sides(
    settings, projects, tmp_path, monkeypatch, secret_repo
):
    """A lone surrogate is copied and read on both sides."""
    drop = tmp_path / "claude-drop"
    monkeypatch.setenv("BONSAI_CLAUDE_TRANSCRIPT_DROP", str(drop))
    path = write_transcript(projects, [human("cut emoji", 1), text("Ok.", 2)])
    path.write_text(path.read_text(encoding="utf-8").replace("cut emoji", "cut emoji \\ud83d"),
                    encoding="utf-8")
    report = claude_code_drop.copy_transcripts(load(), host="macbook")
    assert report.counts["copied"] == 1 and not report.failed
    monkeypatch.setenv("BONSAI_CLAUDE_PROJECTS", str(tmp_path / "pc-has-none"))
    assert run().counts["new"] == 1
    assert "cut emoji ?" in only_note(settings)[1]


def test_a_copy_missing_from_the_drop_is_copied_again(settings, projects, tmp_path, monkeypatch,
                                                      secret_repo):
    """A copy missing from the drop is copied again."""
    drop = tmp_path / "claude-drop"
    monkeypatch.setenv("BONSAI_CLAUDE_TRANSCRIPT_DROP", str(drop))
    write_transcript(projects, BASIC)
    claude_code_drop.copy_transcripts(load(), host="macbook")
    copy = drop / "macbook" / "c--Novel" / f"{SID}.jsonl"
    copy.unlink()
    assert claude_code_drop.copy_transcripts(load(), host="macbook").counts["copied"] == 1
    assert copy.exists()


def test_a_name_after_an_underscore_still_counts_as_a_loose_key():
    """A name that follows an underscore still counts as a loose key."""
    from capture import sessionnote
    cleaned, hits = sessionnote.redact_loose("EXAMPLE_API_KEY=abcd1234efgh5678ijkl")
    assert hits == 1 and "abcd1234" not in cleaned


@pytest.mark.parametrize("leak", [
    "EXAMPLE_KEY=abcd1234efgh5678", "CLOUDFLARE_API_TOKEN=abcd1234efgh5678",
    "export DB_PASSWORD=abcd1234efgh5678", '"TAVILY_API_KEY": "abcd1234efgh5678"',
    "--api-key abcd1234efgh5678", "--token=abcd1234efgh5678",
])
def test_an_env_variable_or_a_flag_with_a_key_name_is_a_loose_key(leak):
    """An environment variable or a flag with a key name is a loose key."""
    from capture import sessionnote
    cleaned, hits = sessionnote.redact_loose(leak)
    assert hits == 1 and "abcd1234" not in cleaned and "[REDACTED:SECRET_VALUE]" in cleaned


@pytest.mark.parametrize("code", [
    "self._session_token = token_for(user1)", "old_pwd=/Users/someone/Code2",
    "MAX_TOKENS=819200000", "SORT_KEY_FIELD=created2026",
    "api_key = os.environ['EXAMPLE_API_KEY']",
])
def test_snake_case_code_and_other_names_arent_loose_keys(code):
    """Snake-case code and other names aren't loose keys."""
    from capture import sessionnote
    assert sessionnote.redact_loose(code) == (code, 0)


# --- the commands ---------------------------------------------------------------------------------

def test_the_dry_run_command_works_with_the_source_off(settings, projects, monkeypatch, capsys):
    """The dry-run command works with the source off."""
    monkeypatch.setenv("BONSAI_CAPTURE_CLAUDE_CODE_TRANSCRIPTS", "0")
    write_transcript(projects, BASIC)
    assert cli.main(["claude-code-transcripts", "--dry-run"]) == 0
    printed = capsys.readouterr().out
    assert "Dry run, nothing written." in printed and "1 new" in printed
    assert not notes_in(settings)


def test_a_real_run_with_the_source_off_is_skipped(settings, projects, monkeypatch, capsys):
    """A real run with the source off is skipped."""
    monkeypatch.setenv("BONSAI_CAPTURE_CLAUDE_CODE_TRANSCRIPTS", "0")
    write_transcript(projects, BASIC)
    assert cli.main(["claude-code-transcripts"]) == 2
    assert "off (BONSAI_CAPTURE_CLAUDE_CODE_TRANSCRIPTS=0)" in capsys.readouterr().out
    assert not notes_in(settings)


def test_hourly_runs_the_transcripts_only_when_on(settings, projects, monkeypatch):
    """The hourly run reads the transcripts only when the source is on."""
    write_transcript(projects, BASIC)
    monkeypatch.setenv("BONSAI_CAPTURE_CLAUDE_CODE_TRANSCRIPTS", "0")
    cli.main(["hourly"])
    assert not notes_in(settings)
    monkeypatch.setenv("BONSAI_CAPTURE_CLAUDE_CODE_TRANSCRIPTS", "1")
    cli.main(["hourly"])
    assert len(notes_in(settings)) == 1


def test_the_settings_are_read_and_off_by_default(settings, monkeypatch, tmp_path):
    """The settings are read, and the source is off by default."""
    monkeypatch.delenv("BONSAI_CAPTURE_CLAUDE_CODE_TRANSCRIPTS")
    monkeypatch.delenv("BONSAI_CLAUDE_TRANSCRIPT_DROP")
    loaded = load()
    assert loaded.capture_claude_code_transcripts is False
    assert loaded.claude_transcript_drop is None
    monkeypatch.setenv("BONSAI_CLAUDE_TRANSCRIPT_DROP", str(tmp_path / "drop"))
    assert load().claude_transcript_drop == tmp_path / "drop"
