# Code that reads like plain English

Bonsai's code reads like plain English. I read it, agents read it before they change it, and later Bonsai itself reads it to learn how I think about code, so every name, docstring and comment is written for someone who wasn't there when the code was written. [How the code got readable](process.md) tells the story of how it got this way.

These rules sit on top of PEP 8 and PEP 257, and where they disagree, these rules win. The examples that pass and fail live in the [gold set](style/gold-set.md), and the reviewer that judges what a scanner can't lives in the [reviewer brief](style/reviewer-brief.md). The checks that keep these rules in place come from the [plainspoken](https://github.com/cthleung/plainspoken) package, set up in this repo's `.readability.toml`.

## Names a stranger could read

1. **Say what the thing is.** Avoid one- or two-letter names, including `e`, and use real words like `piece`, `error`, `reply`, `note` and `position` instead. The one exception is `_` for a value you throw away.
2. **No project-only abbreviations.** Spell out any name that only makes sense once you know the codebase, so `rel` becomes `note_path` (the note's path inside the vault), `st` becomes `night_state`, `vstate` becomes `vault_state_dir`, `cfg` becomes `settings` (or `index_settings` when it holds the index's settings), and `ap` becomes `parser`.
3. **Don't reuse a name that's already taken.** A variable called `config` hides the `config` module it came from, and `index` hides the `index` package, so pick another word. The same goes for builtins like `id`, `type`, `hash` and `list`.
4. **No import aliases that hide the module.** Don't alias imports like `apply as apply_mod` or `datetime as _dt` unless two names would clash.
5. **Functions are verbs that say what comes back.** Use names like `count_notes`, `make_copy` and `list_notes_read`.
6. **Names that are saved to disk stay as they are.** A dict key that ends up in `state.json`, a cache, a ledger or a vault note's frontmatter is a stored name, and renaming it breaks every file that already exists. Rename the Python variable around it instead, or add a migration in the same change.

### Rename glossary

This table lists the usual replacement for each short name that turned up in the code before the readability passes. A letter that means different things in different places gets the name that fits each place, and the scanner reads this table as its list of abbreviations (`[names] glossary_file` in `.readability.toml` points at it).

| Short name | Becomes |
|---|---|
| `out` | what it holds: `lines`, `result`, `text` |
| `e` | `error` |
| `p` | `piece`, `path` or `part` |
| `cfg` | `settings`, or `index_settings` for the index's settings |
| `m` | `match` |
| `t` | `text` or `turn` |
| `c` | `chat` or `count` |
| `s` | `text`, `line`, `settings` or `index_settings` |
| `n` | `count` or `limit` |
| `i` | `position`, or `number` when it's shown to a person |
| `rel` | `note_path` |
| `r` | `result`, `reply` or `row` |
| `k`, `v` | `key`, `value` |
| `f` | `file`, or `handle` for an open file |
| `q` | `query` |
| `cid` | `chat_id` |
| `db` | `database` |
| `vstate`, `st` | `vault_state_dir`, `night_state` |
| `dt`, `_dt` | `datetime`, imported without an alias |
| `md`, `l`, `h`, `d`, `b`, `x` | `markdown`, `line`, `hit`, `day` or `data`, `body`, `value` |
| `ap`, `msg`, `res`, `fn`, `src`, `dst`, `vis`, `rx`, `req`, `cur`, `ts`, `kw`, `exp`, `k32` | `parser`, `message`, `result`, `callback`, `source`, `destination`, `visibility`, `pattern`, `request`, `cursor`, `timestamp`, `options`, `expected` or `expiry`, `kernel32` |

These stay, because they're the standard word: `pid`, `cwd`, `url`, `args` and `kwargs` in `*args`/`**kwargs`, and `ok`.

**Two kinds of settings (ruled 2026-11-25).** The repo has two different settings objects, the main config's and the index's (`index.settings`), so a variable that holds the index's is called `index_settings` to show which one it is. The scanner also flags a variable called plain `settings` in any file that imports `index.settings`, because that name would hide the module.

### A product's name means that product

In a new name (a variable, constant, function, class, module or setting), the name of a product Bonsai captures or might one day capture refers only to that product, never to the word's everyday sense (ruled 2026-11-25). `SEARCH_SLACK`, the spare seconds a search gets before it falls back to keywords, became `SEARCH_WAIT` for this reason, because Slack could become a source one day.

- **The products:** the AI chat tools Bonsai captures (ChatGPT, Claude Code, Codex and Copilot), the browser whose history it reads (Chrome), and any kind of source it might add later, such as mail, messages or photos. A new source goes on this list when it's planned.
- **Bonsai talking to the product is fine.** Three names mean the product itself: the Claude CLI that the dream job calls (`claude_exe`, `CLAUDE_CLI`), the Discord webhook the daily update posts through (`DISCORD_WEBHOOK_URL`), and "Google Drive" for the folder the vault syncs through.
- **When one product is both a tool and a source,** the source's new code says so with a suffix (a `<product>_dms` source next to the `<product>` webhook, or `<product>_files` next to the sync folder), so it can't be mistaken for the tool.
- **The rule never forces a rename on its own.** A clashing name already in the code changes only when it's used in the everyday sense, as `SEARCH_SLACK` did, and never when other programs see it. Names that other programs see stay as they are regardless of this rule, including the names under "Names that never change", CLI subcommands (like `claude-code` and `codex`) and environment variables (like `CLAUDE_CLI`).

### Names that never change

These names are read by something outside the Python code, so renaming them breaks things. Rename the Python variable around one instead of the name itself, and mark any one- or two-letter name on this list with `# style: keep short-name - <reason>`.

- **Keys stored on disk:**
  - `state.json` (`watermark`, `seen` and its `hash`, `turns_done`, `turns_total`);
  - the digest sidecar's proposal keys;
  - the claim quotes, which really do store a key called `"rel"`;
  - capture state (`watermark`, `chats`, `failures`, `pending` and the rest), pid markers, `applies.json` and `rehearsed.json`;
  - the filter scores and the reflect cache.
- **Frontmatter keys** in chat notes, digests and memory notes, listed in [the note format](note-format.md).
- **SQLite tables and columns** in `index/store.py`.
- **Keys in the model JSON schemas** in `dream/reflect.py`, because the prompts and the model's replies use them.
- **Log keys** in `calls.jsonl` and the index query log.
- **The MCP tools' parameters and docstrings** in `gateway/server.py`, which callers see as the tool schema. `search(query, k, mode)` keeps its `k`, and the docstring layout findings ruff reports on the three tool docstrings are kept too (ruled 2026-11-25).
- **Dataclass fields that leave as JSON** through `asdict`: `Recent` in `gateway/access.py`, and `Hit` and `Result` in `index/search.py`.
- **CLI flags,** the `--` options of every `argparse` parser.

### When you can rename a parameter

A readability pass can rename a parameter on any function, private or public, once a grep across the whole repo, including tests, shows that no caller reaches it by name (ruled 2026-11-25). Check that no caller passes it by keyword or reaches it through `functools.partial`, `dataclasses.replace`, `getattr`, a monkeypatch that names it in a string, or `**` forwarding, and record the grep and what it found in the pull request.

- **Names other programs see stay frozen,** whatever the grep says: the MCP tools' names and parameters, CLI flags, and every key stored on disk (JSON, frontmatter, SQLite).
- **Public names used across folders** are renamed in their own serial step, one name family per pull request, with no folder branch open at the same time. This rule covers module-level names, dataclass fields and parameters of public functions that are used across folders, so a parameter of a public function that another folder calls waits for that step even when its grep is clean. A function counts as used only in its own folder when every caller sits in that folder or in its tests folder (`gateway/` and `tests/gateway/`), which is an agent's call that I can overturn.
- **Dataclass fields not on the never-change list** are renamed in that serial step too.

## Keep the syntax boring

1. **No `if`/`else` inside an f-string.** Build that part as a named variable first, then put the variable in the string.
2. **A comprehension that does real work gets a small named helper,** especially when the same one turns up twice.
3. **No lambdas assigned to names.** Write a `def` instead of `say = lambda message: ...`.
4. **Group long argument lists into a dataclass.** When a function takes more than about five arguments, use a small dataclass to carry them.
5. **Keep lines under about 100 characters,** so calls don't wrap into a staircase.

## Short docstrings that say why

Every function gets a docstring, including private ones, and every module gets one at the top.

**Keep them short.** The first line says what the function does as a command ("Delete a folder...", "Count how many..."), and when there's a reason worth knowing, one or two more sentences say why it exists or what broke without it. Most docstrings are one to three sentences, while a small function gets just the first line. This limit is for Python docstrings only, never for docs.

```python
def remove_tree(path: Path) -> None:
    """Delete a folder like shutil.rmtree does, read-only files and folders included.

    Google Drive leaves read-only marks all over the vault copy, and without this the second copy
    run fails with "Access is denied" on Windows and "Permission denied" on the Mac.
    """
```

```python
def plural(count: int, word: str) -> str:
    """Return "1 chat" or "3 chats", depending on the count."""
```

The rest of the rules:

- **Full sentences only.** Avoid fragments like "shutil.rmtree that also removes..." and shorthand like "Returns 0 done, 1 failed".
- **No `Args:`, `Returns:` or `Raises:` blocks.** Say what comes back in a sentence ("It returns 0 when the night finished, 1 when it failed and 2 when a guard refused"), and only mention an argument when its name doesn't already say what it is.
- **Never narrate the code line by line.** The code already says what it does, while the docstring says why and what the reader would otherwise get wrong.
- **When something broke, give the date and the real error message,** so the next person can search for it.
- **Commit to what's true.** Don't write "should", "tries to" or "might" unless the code really is unsure.
- **The writing rules below apply.**

## Comments that say why

**Long functions get numbered step comments,** so you can read the function top to bottom by its comments alone. Each step is one sentence, explaining why when the reason isn't obvious.

```python
# 1. Apply whatever the user ticked in the last digest, and stop if that fails.
```

**Every other comment explains why, never what,** in one full sentence.

```python
# A first run keeps its start date, so the window doesn't slide past notes it never read.
night_state["watermark"] = night_state.get("watermark") or since
```

## Writing rules

These rules apply to anything a person reads: docs, docstrings, comments, pull request bodies and notes. The test for every sentence is whether a person would say it out loud to a colleague.

- **Use plain, casual words,** with no stock metaphors for ordinary things and no hedging in stated facts. A short list of the stock words lives in plainspoken's prose rules.
- **No em dashes or en dashes.** Use a spaced hyphen instead.
- **Write absolute dates** (2026-11-17), never "yesterday".
- **No invented specifics.** A weekday, a time or a number made up for texture is fake precision, so use the real one or none.
- **Use they/them** for anyone whose pronouns aren't stated.
- **Join a fact with its reason or result in one flowing sentence,** using the word that says how they relate (`because`, `so`, `which`, `while`, `even though`, or an `-ing` clause). Don't state a fact, stop, and start a short follow-up on `It`, `They`, `That` or `So`.
- **Use ordinary everyday verbs** (`adds`, `has`, `in`, `was renamed to`, `implements`, `checks`) instead of changelog shorthand (`gains`, `carries`, `joins`, `` `X` is new ``).
- **Keep the small grammar words** (`can`, `block`, `run`, `function`) instead of clipping into telegraphic notes.
- **Use normal spoken word order,** putting modifiers before the noun or after `including` and keeping subject-verb-object order.

These pairs show the last four rules, and each "Avoid" line is the kind of thing the prose check catches (ruled 2026-11-26).

```text
Avoid: It only stats files. It never reads or writes a note.
Use:   It only stats files and never reads or writes a note.

Avoid: `QUIET_HOURS = 24` is new.
Use:   Adds `QUIET_HOURS = 24`.

Avoid: It has its own `try`, so the tests fake it.
Use:   The check runs in its own `try` block, and the reader is passed in so tests can fake it.

Avoid: Every pin, the ones added after the reviews included, also passes on the old tree.
Use:   Every pin, including the ones added after review, also passes on the old tree.
```

## Keeps and who types one

A finding that has to stay gets a keep: `# style: keep <rule> - <reason>` on the finding's line, like `# style: keep short-name - the MCP tool's k parameter`. The scanner then counts it as `kept:<rule>` instead, so the ratchet still sees it, while a keep with no reason doesn't count.

**Models fake keeps.** On 2026-11-21 a model added `# style: keep long-function - required by task specification` to get past a warning, so most new keeps are mine to type. An agent types one only when both of these are true (ruled 2026-11-27):

- the file already had the finding, and
- I've ruled it kept in writing.

Every other keep waits for me, including a keep with no written ruling and a keep on a problem the file didn't have before, even when I've ruled that kind of problem kept.

- **A written ruling** is my own words, quoted with the date, or a decision record with its date. The keep's reason ends with where I ruled, short enough to fit the line, like `# style: keep short-name - the MCP tool's k parameter (ruled 2026-11-20)`. When the line gets over 100 characters, a plain comment on the line above names the ruling instead, and the reviewer opens that place and checks that my words are there.
- **A finding inside a docstring** has no room for a comment, because ruff reports its docstring rules on the docstring's first line, inside the string. Its keep goes on a comment line of its own just above the opening quotes, one keep per line (an agent decided that on 2026-11-27, and I can overturn it). Those keep lines cover every line of that docstring, so a blank line between them and the docstring breaks the link, and they cover nothing when code or a comment follows the closing quotes on the same line because they would cover that too.
- **A keep line still has to fit in 100 characters,** so inside a nested function's indent with a long rule name the reason gets about 45 characters. Keep lines just above a docstring for a rule the scanner knows don't count toward the length of the function around them, while every other comment still counts, keep-shaped or not.

## How the rules stay in place

The checks run on the plainspoken package, which the repo's dev requirements pin, and its settings for this repo live in `.readability.toml`: the scanned folders, the folders that hold tests, the locked folders, the folder that holds the ratchet's baseline and the rename glossary above.

- **The scanner.** `plainspoken-scan --all` prints how many findings each rule and each folder has, or you can pass paths (`plainspoken-scan dream/night.py`) to see every finding in those files and add `--json` for machine-readable output. The scanner runs the custom rules plus ruff and always exits 0.
- **The ratchet.** CI runs `plainspoken-scan --check`, which holds every file's count for every rule to a baseline, one JSON file per folder (and one per `tests/` subfolder), and fails when a count goes up and also when a count goes down without the baseline being lowered with it. You can run the same command from a shell before you push.
- **Fixing problems.** A pull request that fixes problems lowers the baseline in the same pull request with `plainspoken-scan --update-baseline`, which only ever lowers counts and refuses to raise one. `--update-baseline --allow-raise` does raise them, so it needs my OK, and the pull request says I gave it.
- **Severities.** Every rule is `block`, `warn` or `ci`. The edit gate uses `block` and `warn` to stop or flag an edit, while the `ci` rules (data clumps and duplicate code) need the whole repo and are checked only by the ratchet.
- **Locked folders.** A folder with no findings and no keeps left goes in `done_folders`, where the edit gate and the commit check stop every new finding from the custom rules, including warnings, so a function that grows past 40 lines gets split before the edit goes in. A new folder, or a folder whose last finding is fixed, gets added to the list in the same pull request. A keep in a locked folder means the folder comes off the list in the same pull request.
- **The edit gate.** `plainspoken-gate` runs before every file edit in Claude Code through the plainspoken plugin's hooks, and Codex or Copilot can run it from a hook of their own (`plainspoken-gate --tool codex` or `--tool copilot`). It rebuilds the whole file as it would be after the edit, scans both the old and new versions with the custom rules (never ruff), and stops the edit when the new version has a problem the old one didn't:
  - a new `block` finding always stops it;
  - a new `warn` finding stops it when the file had none of that rule before, or when its folder is locked, and otherwise it goes through with a warning the model sees right after the edit;
  - a new keep always stops it;
  - moving code around or renaming a function doesn't count, since findings are matched by rule, function and detail, never by line number, but a second copy of an old problem does.

  When the gate can't make sense of an edit (an old string that isn't there, a patch that doesn't fit, code that doesn't parse), it lets the edit through, and the commit check and the ratchet catch whatever's left.
- **The commit check.** A pre-commit hook runs the same check on every staged `.py` file against `HEAD` and stops the commit the same way, except that it lets new keeps through since I commit my own keeps by hand. The ratchet still counts each brand-new keep as a raise.
- **What the hooks can't see.** The hooks never run ruff, so a brand-new keep for a ruff rule passes them and gets caught by the ratchet instead, because the `kept:<rule>` count goes up with no drop in that file's plain count. Hooks also can't catch a keep that keeps nothing, for any rule, because it relabels no finding and changes no count, so only the reviewer sees those.
- **The prose check.** `plainspoken-prose FILE` runs the writing rules on docs, docstrings, comments and pull request bodies when you run it, since neither CI nor the commit check runs it here, and `/plainspoken:plain-edit` rewrites a finished draft in a clean session that sees only the draft and the method.

When a hook blocks you, fix the problem. If it really has to stay, ask me, and I type the keep myself. Don't work around the hook.

## What the reviewer is for

The scanner can't judge everything, so a reviewer follows the [reviewer brief](style/reviewer-brief.md) to read each change for the rest: design smells, dicts used as records, comments and docstrings that miss the voice, keep comments with weak reasons, unclear names and renamed fixed names.

- **Before every push,** run it on the branch diff (`git diff origin/main...HEAD`). In Claude Code that's the plainspoken plugin's `code-smell-reviewer` agent, given this repo's brief by its path ("review the diff using docs/style/reviewer-brief.md") because the agent otherwise reads the brief plainspoken ships. In Codex and Copilot you read the brief and do the review yourself.
- **Paste its verdict line** (`Reviewer verdict: ...`) in the pull request body.
- **The reviewer only reports** and never edits code, so fixing what it finds is up to you.
- **The reviewer has its own test** in `plainspoken-gold-eval`: `build --out DIR` writes a blind copy of this repo's gold set (named under `[review]` in `.readability.toml`) and an answer key, a cold reviewer answers the blind file, and `score --out DIR ANSWERS.md` grades it. The blind file's header names the brief plainspoken ships, so give the cold reviewer this repo's brief (`docs/style/reviewer-brief.md`) by its path too. The test has to come back perfect whenever the brief or the gold set changes.
- **When I overrule it,** the example goes into the gold set, so it gets caught next time.
