# Style gold set

The examples the code reviewer has to judge correctly before its flags get trusted, and again whenever the [code style rules](../code-style.md) or the [reviewer's brief](reviewer-brief.md) change. Each one is a docstring, a comment or a short stretch of code.

- **pass:** must come back clean.
- **fail:** must get flagged, for the reason given.
- **unruled:** I haven't called these yet. They aren't scored, and the reviewer's verdict on them gets reported so I can rule. There are none right now.

I picked the voice on 2026-11-20 (the tight one, voice C, after voice B read as too dense). I also ruled F03, F07, F12 and F13 that day. The rest were proposed by Claude from `dream/night.py` the same day and still need my sign-off. P12 and F16, the two keeps above a docstring, were proposed by Claude on 2026-11-27 and need my sign-off too. Add an example whenever I overrule the reviewer, so the same mistake gets caught next time.

Format: an H3 per example, `ID · expect · kind`, the example in a code block, then a **Why** line.

## Pass

### P01 · pass · docstring

```python
def remove_tree(path: Path) -> None:
    """Delete a folder like shutil.rmtree does, read-only files and folders included.

    Google Drive leaves read-only marks all over the vault copy, and without this the second copy
    run fails with "Access is denied" on Windows and "Permission denied" on the Mac.
    """
```

**Why:** a command first, then one sentence of why with the real error messages.

### P02 · pass · docstring

```python
def list_notes_read(pieces: list[collect.Piece]) -> list[dict]:
    """Return one entry per note that got read, with its link and the turns it covered.

    A long chat is read in several pieces, so its pieces merge back into one entry.
    """
```

**Why:** says what comes back in a sentence, and the second sentence explains the only thing that would surprise a reader.

### P03 · pass · docstring

```python
def run(settings: config.Config, ...) -> int:
    """Check the guards, then hand the night over to _night.

    The real vault stays shut until a rehearsal on a copy has finished cleanly on the same code. It
    returns 0 when the night finished, 1 when it failed and 2 when a guard refused.
    """
```

**Why:** three short sentences, and the return codes are a full sentence.

### P04 · pass · docstring

```python
def make_copy(source: Path, state: Path, real_vault: Path) -> Path:
    """Make a fresh copy of the vault at BONSAI_STATE/dream/vault-copy.

    The old copy and its state get thrown out first, so every copy run is a full rehearsal.
    """
```

**Why:** the why ("so every copy run is a full rehearsal") is the thing the code can't say.

### P05 · pass · docstring

```python
def plural(count: int, word: str) -> str:
    """Return "1 chat" or "3 chats", depending on the count."""
```

**Why:** a small function gets one line, and the example says it faster than a description would.

### P06 · pass · step comment

```python
# 1. Apply whatever the user ticked in the last digest, and stop if that fails.
```

**Why:** one sentence, numbered, with the why folded into a clause.

### P07 · pass · comment

```python
# A first run keeps its start date, so the window doesn't slide past notes it never read.
night_state["watermark"] = night_state.get("watermark") or since
```

**Why:** explains why the line exists, which the code alone doesn't show.

### P08 · pass · names

```python
for piece in pieces:
    ...
except ValueError as error:
    say(f"night: {error}")
```

**Why:** every name says what it holds.

### P09 · pass · f-string

```python
dry_run_note = " (dry run)" if dry_run else ""
say(f"night: the night run of {day} starts on {vault}{dry_run_note}")
```

**Why:** the condition gets a name before it goes in the string.

### P10 · pass · docstring

```python
def newest_notes(vault: Path) -> dict[str, float]:
    """Walk each source folder under 3 Resources/chats/ and return each one's newest .md file time.

    It only stats files and never reads or writes a note, and it ignores dot folders and archived
    notes outside the chats folder.
    """
```

**Why:** related facts about what the function does and skips are joined into one natural sentence instead of chopped into "It..." restarts (ruled 2026-11-26).

### P11 · pass · comment

```python
# Because this check runs in its own try block, it never fails the night run, and the reader is
# passed in so tests can fake it.
```

**Why:** joins the cause and effect with `Because` and keeps the small words (`block`, `run`, `can`) a person would say out loud (ruled 2026-11-26).

### P12 · pass · keep

```python
async def read_note(path: str, start: int = 0) -> dict:
    # style: keep missing-blank-line-after-summary - tool schema (ruled 2026-11-25)
    # style: keep new-line-after-last-paragraph - tool schema (ruled 2026-11-25)
    # style: keep non-imperative-mood - tool schema (ruled 2026-11-25)
    """The text of one vault note, by its vault-relative path (as search
    gives it). Off-limits folders and notes are refused."""
```

**Why:** each keep for a docstring finding sits on its own line just above the docstring, and its reason names the outside requirement that forces the text to stay and where I ruled it, as the [keep rules](../code-style.md#keeps-and-who-types-one) ask: MCP clients read the tool's docstring as its schema, which puts it on the [names that never change](../code-style.md#names-that-never-change) list, and I ruled on that on 2026-11-25.

## Fail

### F01 · fail · docstring

```python
"""shutil.rmtree that also removes read-only files and folders. Google Drive marks vault folders
read-only on Windows, and copytree copies that mark, so the second copy run failed on 2026-11-19
with "Access is denied"."""
```

**Why:** opens on a fragment. The first line should be a sentence.

### F02 · fail · docstring

```python
"""Google Drive marks vault folders read-only on Windows, and copytree happily copies that mark, so
the second copy run on 2026-11-19 fell over with "Access is denied" while clearing out the old copy.

This is shutil.rmtree with a fix for that. It covers the Mac as well, where the folder's mark is what
blocks the delete and the error reads "Permission denied" instead.
"""
```

**Why:** too dense (ruled 2026-11-20). The reader has to get through the history before they find out what the function does.

### F03 · fail · docstring

```python
"""Check the guards, then hand over to _night.

Returns 0 done, 1 failed, 2 refused.
"""
```

**Why:** "Returns 0 done, 1 failed, 2 refused" is shorthand (ruled 2026-11-20). Write it as a sentence: "It returns 0 when the night finished, 1 when it failed and 2 when a guard refused."

### F04 · fail · docstring

```python
"""Copy the vault.

Args:
    src: Source path.
    state: State directory.
    real_vault: Real vault path.

Returns:
    Path to the copy.
"""
```

**Why:** the Args block repeats the signature, and nothing says why the copy exists.

### F05 · fail · docstring

```python
"""Loop over the pieces, add each path to a set and return the length of the set."""
```

**Why:** narrates the code line by line. Say what it counts and why.

### F06 · fail · docstring

```python
"""Try to remove the tree, which should also handle read-only files."""
```

**Why:** "try to" and "should" hedge. The function does remove read-only files, so say so.

### F07 · fail · step comment

```python
# 1. Apply whatever the user ticked in the last digest. If that fails, the night stops here,
# because proposing new changes on top of a broken apply would only make the mess bigger.
```

**Why:** too long for a step (ruled 2026-11-20). One sentence, with the why as a clause (P06).

### F08 · fail · comment

```python
# save the state
guards.save_json(vault_state_dir / "state.json", night_state)
```

**Why:** says what the line already says.

### F09 · fail · names

```python
for p in pieces:
    ...
except ValueError as e:
    say(f"night: {e}")
```

**Why:** `p` and `e` say nothing.

### F10 · fail · names

```python
st = guards.load_json(vstate / "state.json", {"watermark": None, "seen": {}})
say = lambda m: guards.log(state, m)
```

**Why:** `st` and `vstate` are project-only abbreviations, and a lambda assigned to a name should be a `def`. The `"watermark"` and `"seen"` keys are stored on disk, so they stay.

### F11 · fail · f-string

```python
say(f"night: rehearsing commit {(code['commit'] or 'unknown')[:8]}"
    f"{' with uncommitted dream/ changes, so it opens no gate' if code['dirty'] else ''}")
```

**Why:** two conditions buried inside the string. Name them first.

### F12 · fail · docstring

```python
"""This is shutil.rmtree, except it can also delete read-only files and folders.

Google Drive marks vault folders read-only on Windows, and copytree copies that mark along with
everything else, which is why the second copy run on 2026-11-19 died with "Access is denied". The
Mac fails too. There the error says "Permission denied", since on a Mac it's the folder's mark that
blocks the delete.
"""
```

**Why:** voice A (ruled 2026-11-20). No command opener, and the history runs long before the reader finds out what the function does.

### F13 · fail · docstring

```python
"""Think of this as the bouncer. It turns the night away on the wrong machine, with no vault, with a
STOP file or when another night run is already inside, and the real vault stays shut until a copy run
has gone cleanly on the same code.

Once you're past the door, _night does the work. You get 0 for done, 1 for failed and 2 for refused.
"""
```

**Why:** voice D (ruled 2026-11-20). A picture does the explaining, and it runs long.

### F14 · fail · docstring

```python
def newest_notes(vault: Path) -> dict[str, float]:
    """Walk each source folder under 3 Resources/chats/ and return the newest .md file time.

    QUIET_HOURS = 24 is new. It only stats files. It never reads or writes a note.
    """
```

**Why:** `docstring-voice` (ruled 2026-11-26). Telegraphic changelog shorthand (`QUIET_HOURS = 24 is new.`) and choppy restarts (the two short sentences that open on `It`) where one joined sentence belongs (P10).

### F15 · fail · docstring

```python
def capture_quiet_warning(vault: Path) -> None:
    """Warn when every capture source has gone quiet for 24 hours.

    SOURCE_NAMES gains "codex", and the check has its own try, so the tests fake it.
    """
```

**Why:** `docstring-voice` (ruled 2026-11-26). Changelog verb (`gains`) and a clipped last clause that drops `block` and `can` (P11).

### F16 · fail · keep

```python
def count_rows(rows: list[str]) -> int:
    # style: keep non-imperative-mood - needed
    """The number of rows that aren't empty."""
```

**Why:** `weak-keep`. Nobody can check "needed", and nothing outside the code reads this docstring, so it could just be fixed in the same change ("Count the rows that aren't empty.").

## Unruled

None right now.
