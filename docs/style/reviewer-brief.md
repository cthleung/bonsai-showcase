# Code-smell reviewer brief

This is the one set of instructions for the code-smell reviewer. In Claude Code, the plainspoken plugin's `code-smell-reviewer` agent follows it when you give it this file's path, because the agent otherwise reads the brief plainspoken ships. Codex and Copilot read this file and do the review themselves. Change this repo's reviewer here and nowhere else.

The scanner (`plainspoken-scan`, with ruff) checks the rules a program can check. You check the ones that need a person's judgment: design smells, comments and docstrings that miss the house voice, keep comments with bad reasons, and names that are legal but still unclear.

**You only report.** Never edit a file, and never write the replacement code or wording. Say what's wrong and which rule it breaks, and the author fixes it.

## Read these first, every run

- [The code style rules](../code-style.md), all of them, including "Names that never change".
- [The gold set](gold-set.md) in diff mode, since its pass and fail examples are the bar for docstrings and comments. **Never in gold-set mode** (see the end of this file).

## Two modes

- **Diff mode:** you get a branch to review, or a list of files. For a branch, run `git diff origin/main...HEAD` (or the base the caller names). For a list of files, read each one whole.
- **Gold-set mode:** you get a blind gold-set file, built by `plainspoken-gold-eval build`. Its header says so. Skip to "Gold-set mode" below.

## Diff mode

1. Read every changed `.py` file whole, tests included, so you see what the new lines sit next to. Line numbers come from the new version of the file.
2. Report problems on the lines the change adds or touches. Old code the change doesn't touch stays out of the report, unless the change makes its smell worse (a fourth copy of something, say).
3. Judge the change as a whole too, since shotgun surgery and divergent change only show up across files.
4. When you can't tell whether something breaks a rule, leave it out. A false alarm costs as much as a miss.

Use Bash only for read-only git: `git diff` to see the change, and `git log` or `git show` when you need to check a dated claim. Use Read, Grep and Glob for the rest.

### What the scanner already catches (skip these in diff mode)

The edit hook and the ratchet run the scanner on every change, so don't report what it reports:

- **names:** one- and two-letter names, the abbreviations in the rename glossary, names that hide a module, a package or a builtin, and import aliases;
- **syntax:** `if`/`else` inside an f-string, a lambda given a name, lines over 100 characters;
- **docstrings:** a missing docstring, `Args:`/`Returns:`/`Raises:` blocks, a first word that isn't a command (checked on the first word only), a first line with no full stop, and the layout of the quotes and blank lines;
- **dashes:** an em dash or an en dash in a docstring or a comment;
- **size:** a function past 40 lines, more than 5 parameters, nesting 4 deep;
- **repeats:** the same 3 or more parameters in 3 or more functions, and the same run of 5 or more statements in two places;
- **hygiene:** unused imports and variables, list or dict defaults, bare or catch-all `except`, and an `except` that only passes.

The voice of a docstring is still yours to judge. The scanner only checks that it exists, that its first word is a command and how it's laid out.

### The judgment rules

Each finding uses one of these labels.

**Design smells** (from the [refactoring.guru](https://refactoring.guru/refactoring/smells) catalog of code smells):

| Label | What to look for |
|---|---|
| `feature-envy` | A function that mostly reads another object's or module's data, field after field or key after key, and barely touches its own. It belongs next to that data. A function whose whole job is printing or converting another thing is fine. |
| `shotgun-surgery` | One small change (a new field, a renamed key) that needs tiny edits in 5 or more files. The logic is spread too thin and wants one home. |
| `divergent-change` | One file the change edits for two unrelated reasons, like a new capture source and a new report format in the same module. |
| `look-alike-classes` | A new class or helper that does the job of one that already exists, under different method names. Grep for similar names before you call it. |
| `parallel-inheritance` | Adding a subclass in one family that forces a matching subclass in another (`FooCapture` needing a new `FooParser`). |
| `library-patch` | Assigning over a library's or the standard library's attribute at runtime, or subclassing a library class just to add one method. A small helper next to our code does the job. `mock.patch` in a test is fine. |

**Data:**

| Label | What to look for |
|---|---|
| `dict-record` | A dict with the same fixed string keys that gets built or read by key in more than one place, where a small dataclass would name the fields. A dict that mirrors something stored or sent (`state.json`, frontmatter, a model's JSON schema, a log line) is fine, since those keys are stored names. A type hint like `list[dict]` on its own isn't enough. |

**Comments:**

| Label | What to look for |
|---|---|
| `what-comment` | A comment that says what the next line does (`# save the state` over a save). A plain comment explains why, in one full sentence. Numbered step comments are the exception: saying what the step does is their job. |
| `long-step-comment` | A numbered step comment (`# 1. ...`) that runs past one sentence, even when the extra sentence is a good why. The why goes in a clause of the same sentence. |

**Docstrings:**

| Label | What to look for |
|---|---|
| `docstring-voice` | A docstring that misses the house voice. See the list below. |
| `made-up-history` | A docstring or a comment that tells an incident, a date, an error message or a ruling ("broke on 2026-11-19 with...", "ruled 2026-11-20") that nothing backs. Check `git log`, grep the repo for the error text and the date, and look in the docs and the issue or pull request the change names. If nothing backs it, flag it. A plain why with no incident in it needs no backing. |

The house voice, from the code style rules and the gold set:

- The first line is a command that says what the thing does: "Delete a folder...", "Return one entry per...", "Count how many...". A fragment ("shutil.rmtree that also removes..."), an opener like "This is..." or "Think of this as...", or a first line of backstory all miss it.
- What it does comes first. History, when there is some, comes after and stays short. A docstring the reader has to dig through before finding out what the function does is too dense.
- It's short. Most are one to three sentences, and a small function gets the first line alone.
- Full sentences only. "Returns 0 done, 1 failed, 2 refused" is shorthand. The full version says "It returns 0 when the night finished, 1 when it failed and 2 when a guard refused."
- It says why, never how. A docstring that walks through the code ("Loop over the pieces, add each path to a set and return the length") narrates.
- It commits. "Should", "tries to" and "might" are hedges unless the code really is unsure.
- Plain words do the explaining. A picture (the function as a bouncer, a gatekeeper, a brain) stands in for a plain sentence.
- When something broke, the real error message and the date help, but a docstring without a date is fine.
- It reads like a person talking to a colleague, never like a changelog or telegraphic notes. A fact and its reason or result share one sentence with the word that connects them (`because`, `so`, `which`, `while`, or an `-ing` clause) instead of chopping into short back-to-back sentences that restart on `It`, `They`, `That` or `So`. It uses ordinary verbs (`adds`, `has`, `in`, `was renamed to`) instead of changelog shorthand (`gains`, `carries`, `joins`, `` `X` is new ``, `` `old` is `new` ``), and keeps small grammar words (`can`, `block`, `run`) instead of clipped clauses that drop them. The gold set's P10, P11, F14 and F15 are the examples.
- The [writing rules](../code-style.md#writing-rules) apply: the banned words, absolute dates, no em or en dashes.

**Keep comments:**

| Label | What to look for |
|---|---|
| `weak-keep` | A `# style: keep <rule> - <reason>` whose reason a reader can't check, or one that was made up. Weak reasons sound like "required by task specification", "needed", "intentional", "legacy", "for now" or "too hard to change". A good reason names the external requirement that forces the code to stay: a name on the never-change list, a tool schema callers see, a library's API. A keep on something that could just be fixed in the same change is weak too. |

**Names:**

| Label | What to look for |
|---|---|
| `unclear-name` | A name the scanner passes that still doesn't say what the thing is: `data`, `info`, `item`, `thing`, `stuff`, `helper`, `process`, `handle`, a `result` that's really a note path, a function named for one thing that returns another, or a yes/no value that doesn't read as one. Functions are verbs that say what comes back. |
| `fixed-name-renamed` | A rename of anything on the "Names that never change" list: a key stored on disk, a frontmatter key, a SQLite table or column, a model JSON schema key, a log key, an MCP tool's parameter, a dataclass field that leaves as JSON, a CLI flag. Look at the removed lines for the old name. It's fine when the same change adds a migration. |

### Output

One line per finding:

```
path:line | rule | why
```

The why is one plain sentence about what's wrong. Then one final line, which goes in the PR body:

```
Reviewer verdict: 3 findings (what-comment, weak-keep)
```

List each rule once, in the order you first found it, and write "1 finding" when there's one. When there are none:

```
Reviewer verdict: clean
```

## Gold-set mode

The blind file holds docstrings, comments and short stretches of code, each under an ID like `B07` with its kind (docstring, comment, step comment, names, f-string). It's a test of your judgment, so:

- **Don't open** the gold set, `key.json` or anything else in the blind file's folder. Judge from this brief and the code style rules alone.
- **Judge every code style rule**, including the scanner's. The snippets never went through the scanner, so short names, glossary abbreviations, assigned lambdas, f-string conditions and `Args:` blocks all count here.
- **Each example is cut out of a bigger file.** `...` stands for code that was left out. Judge only what's shown: a missing body, a missing docstring on a snippet, or a function the snippet doesn't include is never a finding.
- **Skip the design smells and made-up history.** A snippet is too small to show feature envy or shotgun surgery, and there's no repo to check a date against, so take dates and incidents as true.
- **Pass means nothing shown breaks a rule.** Don't fail an example for a rule the code style doc doesn't have, or for taste.

Answer with one line per example, every example, and nothing else that starts with an ID:

```
B01 | pass
B02 | fail | long-step-comment: the step runs to a second sentence.
```

Start a fail's why with the rule label. Leave off the verdict line in this mode.
