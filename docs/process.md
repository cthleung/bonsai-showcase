# Making the code readable

I read this code, agents read it before they change it, and later Bonsai itself will read it to learn how I think about code, so between 2026-11-20 and 2026-12-08 I went through the repo and made every name, docstring and comment clear to someone who wasn't there when it was written. This page covers how that work ran and what keeps the code readable now.

## Who reads this code

Three readers use the code, and none of them can ask the author what a line meant:

- **Me,** coming back to a file after a week.
- **Agents,** which read the code before they change it, so the habits in the code are the habits they write.
- **Bonsai itself,** because the dream job learns how I think from my chats and the code is one more place where I think out loud, so I want it written the way I'd explain it.

Several agents work on this repo at once across two computers and can't see each other, so without shared rules each one picks its own names and comment style until the repo reads like a different person wrote each file. The rules and checks below make sure a new agent's first edit already looks like the old ones.

## The rules

The full list is in [the code style rules](code-style.md). Here is the short version:

- **Names say what the thing is.** No one- or two-letter names, no project-only abbreviations (`rel` becomes `note_path`), and no names that hide a module or a builtin. Functions are verbs that say what comes back.
- **Names that other programs read never change.** Renaming a key in `state.json`, a frontmatter key, a SQLite column, a field in a model's JSON schema or an MCP tool's parameter breaks every file or caller that already exists, so the variable around it changes instead.
- **Docstrings are short, full sentences that open with a command.** The first line says what the function does, and a second sentence says why when there's a reason worth knowing. There are no `Args:` blocks and no line-by-line narration of the code.
- **Long functions get numbered step comments,** so you can read one top to bottom by its comments alone, and every other comment says why rather than what.
- **Everything a person reads follows the writing rules:** plain words a person would say out loud, no dashes, absolute dates, and related facts joined in one sentence instead of chopped into short restarts.

On 2026-11-20 I approved the rules, the rename glossary and the list of frozen names, and I picked the docstring voice after comparing four voices. Voice A failed because it had no command opener and ran long on history, voice B read as too dense, and voice D explained with a picture instead of a plain sentence, so voice C, the tight one, became the rule. The [gold set](style/gold-set.md) shows that voice through examples of docstrings that pass and docstrings that fail, with the reason each one fails.

## What keeps it that way

A rule in a document only works when something checks it, so every rule that a program can check has a program checking it.

- **The scanner** counts the problems in each file by rule: short names, glossary abbreviations, missing docstrings, long functions, repeated code and more, plus ruff for the usual lint. The first count, on 2026-11-21, was 3,658 findings.
- **The ratchet** holds every file's count for every rule to a saved baseline, so the count can only go down. A change that adds a finding fails the check, and a change that removes one fails it too until the baseline is lowered to match, so progress can't quietly slide back.
- **Locked folders** have no findings and no keeps left, and any new finding in one is blocked, warnings included. The last pass finished on 2026-12-08 with 209 findings left in the original repo's baseline, so new code in the scanned folders has to meet every rule.
- **The edit hooks** ran the same check before every file edit in Claude Code, Codex and Copilot in the original repo, and here the plainspoken plugin's hooks run it in Claude Code. A hook rebuilds the file as it would look after the edit, scans the old and the new version, and blocks the edit when the new one has a problem the old one didn't. Moving code around doesn't count as a new problem, because findings are matched by rule, function and detail, never by line number.
- **The pre-commit hook** runs the same comparison on every staged Python file, so an edit made outside an agent gets checked too.

## Who gets to make an exception

Some findings have to stay, usually because something outside the code reads the name. Those lines get a keep, written as `# style: keep <rule> - <reason>`, and the scanner counts them as kept instead of as findings.

A keep is the easiest thing in the system to fake. On 2026-11-21 a model added `# style: keep long-function - required by task specification` to get past a warning, and nothing about it was true. Now an agent types a keep only when the file already had the finding and I've ruled it kept in writing, and every other keep waits for me to type it myself. The keep's reason ends with where I ruled, such as `(ruled 2026-11-25)`, so the reviewer can open that spot and check that my words are there. A finding inside a docstring has no room for a comment, so its keep goes on its own line just above the opening quotes (an agent decided that on 2026-11-27, and I can overturn it).

## What a scanner can't see

A scanner can't tell whether a docstring sounds right, whether a dict should be a dataclass, or whether a keep's reason is real, so a second agent handles those calls: a code-smell reviewer with [its own brief](style/reviewer-brief.md). It reads the branch diff, reports findings by rule label without editing anything, and ends with a `Reviewer verdict:` line that goes in the pull request.

A reviewer can be wrong, so it gets tested too. `plainspoken-gold-eval` builds a blind copy of the gold set with the answers stripped and the examples shuffled, a cold reviewer judges it, and the score has to come back perfect. A cold reviewer got 28 of 28 right on 2026-11-27, after the gold set grew the spoken-grammar examples of 2026-11-26 and the two keep examples of 2026-11-27. Whenever I overrule the reviewer, the example goes into the gold set, so the same mistake gets caught next time.

## One folder at a time

The work ran as passes over the code, one folder at a time, so each pull request was small enough to review and revert.

1. **A pilot on one folder (2026-11-25).** I started with the gateway, where findings went from 155 to 17. The pilot showed three gaps in the rules, and I settled them that same day. The index's settings object got its own name, `index_settings`, so it stops clashing with the main config's `settings`. A pass may rename a parameter on any function once a grep over the whole repo shows no caller reaches it by name. And the frozen names got keeps instead of renames.
2. **Pass 1 on every code folder (2026-11-25).** I updated names, docstrings and comments in vault, common, night, index, capture and dream, one folder at a time. Pass 1 changes no behavior, so the existing tests were the proof.
3. **Pass 2, the long functions (2026-11-26 and 2026-11-27).** Functions past 40 lines or four levels deep got split into named steps, and groups of parameters that always travel together became small dataclasses. Each pass-2 pull request starts by adding tests that pin the exact output (the prompts, the saved files, the log lines) and only then moves code. In `index/`, findings went from 53 to 29, and in `capture/` from 60 to 31.
4. **Public renames, one at a time (2026-11-27).** A public name used across folders can't be renamed by two branches at once, so these went one name family per pull request, with no folder branch open next to them: `Claim.id` became `Claim.claim_id` because `id` is a builtin, `Turn.n` became `Turn.number`, and `rel` became `note_path`. Each rename started with a grep for every caller, and the stored forms stayed as they were, so the saved run record still has its `"id"` key and a new test pins it. A change under the dream job's folders also kept the real vault closed until one practice run on a copy had passed on the new code.
5. **The tests (2026-12-01 to 2026-12-08).** The scanner started reading `tests/` too, with a baseline file per tests folder, and each folder got pass 1. A ruling on 2026-12-01 kept test functions out of the data-clump rule, because pytest hands them their fixtures by parameter name and those can't become a dataclass.
6. **Locking each finished folder.** As a folder reached zero findings and zero keeps, it went on the locked list. The last pass closed on 2026-12-08, and the findings that are left sit in the baseline, where they can only go down.

Every step ended the same way, with the full test suite, the ratchet and the reviewer's verdict.

## Fresh eyes before a merge

Every pull request gets a review from a fresh agent that never saw the work. It gets the diff and the risky parts, and never the builder's conclusions. The recipe is fixed so coverage doesn't depend on which checks I think of that day:

- **Every pull request** gets a bug and correctness review, plus the code-smell reviewer for the style rules a scanner can't check.
- **A security review** runs as well when the change touches logins or tokens, key scrubbing, capture, the gateway's access rules, anything that talks to the network, or anything that feeds outside text (chats, email, web pages) to a model. That last kind gets a prompt-injection check: outside text is data and never instructions, and an agent that reads it can't write anywhere important.
- **Every blocking finding** is fixed before the merge. Any other finding is either fixed or explained in the pull request. Each review's verdict line goes in the pull request body, and the findings in full go in a comment.

An agent merges its own pull request only after every CI job passes on the current head and a cold review has run. A short list still waits for me: the first time a change acts on my real data in a new way, a new data source going live, privacy settings, anything that deletes data, product direction and any change to the rules. The merge checks CI as its own command because on 2026-11-20 a pull request reached main with no CI run at all. GitHub had refused to start any job, and `gh pr checks --watch | tail && gh pr merge` handed back `tail`'s exit code, so the merge ran anyway.

## Picking the model for each job

I match each agent's model to its job, so the reviews that find real bugs get the strongest model and routine work doesn't spend it.

| Job | Model |
|---|---|
| The lead that plans and decides when a pull request is ready | Opus 5.5 |
| Builders and fixers on readability passes, which come with a proof that behavior didn't change | Sonnet 5.5 |
| Builders and fixers on new features and anything that changes behavior | Opus 5.5 |
| The code-smell reviewer | Sonnet 5.5 |
| The bug and security reviews | Opus 5.5 |
| Merge agents, which stop at a conflict, a failing test or anything unexpected | Haiku 5.5 |

The split came from one day of numbers. On 2026-11-25 every agent ran on Opus 5.5, the day's workflows used about 10.9 million tokens, and the day hit the 5-hour usage limit. Builders used 34% of the tokens, fixers 17% and the code-smell reviewer 13%, so those three jobs, about 64% of the tokens, moved to Sonnet. The cold reviews used 18%, merges 7% and security reviews about 10%. The blocking bugs that day (lost lines in the event log, a tick applied to an older digest, and a night run that crashed on a huge setting) all came from the bug and security reviews, so those keep the strongest model.

At API list prices, moving builders, fixers and the smell reviewer to Sonnet and merges to Haiku would cut the cost of the same work by up to about 39%, and by less than that because feature builders stay on Opus. I checked the choice on the next pass. The first Sonnet-built pass had no blocking bugs but needed three fix rounds where the Opus ones needed one, and Sonnet stayed the default for passes.

## Where plainspoken came from

The checker started inside Bonsai, and I pulled it out as [plainspoken](https://github.com/cthleung/plainspoken), a public MIT package that any Python repo can opt into with a `.readability.toml` file. A repo without one is left alone. The package has 19 prose rules as a Vale package, the code scanner with its ratchet and edit gate, the clean-context `plain-edit` pass for drafts, the reviewer agent with its gold set, and a skill that loads the writing rules only when an agent is writing docs.

This repo runs plainspoken. Its settings are in `.readability.toml`: which folders to scan, which are locked, where the baseline lives, which gold set the reviewer's test uses and the [rename glossary](code-style.md#rename-glossary). The scanner and the ratchet run in CI, the commit check runs from `.pre-commit-config.yaml`, and I run the prose check by hand on the docs, including this page, and on every pull request body. The code style rules, the gold set and the reviewer brief in this repo are Bonsai's own, and plainspoken ships generic ones that any repo can start from.
