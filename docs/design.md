# How Bonsai works

This is the design of Bonsai: what it is for, what a day with it looks like, how its jobs fit together and why I made each choice the way I did. You can read it in about 15 minutes, or jump straight to the code through the [README](../README.md) and the module docstrings, with the exact note formats in [note-format.md](note-format.md).

## One shared memory

Every AI tool remembers a little bit of you in its own silo. ChatGPT knows one slice, Claude Code knows another, and a Codex session knows a third, so every new tool starts from zero and you end up retelling the same decisions, preferences and rejected drafts by hand.

Bonsai puts all of that in one store that every tool can share, made of three parts:

- **A vault**, which is a plain folder of markdown notes that holds your memories, your tasks and every AI chat you've had, captured automatically.
- **A crew of small jobs** that fill the vault, search it, tidy it and slowly learn who you are.
- **A read-only door** (an MCP server called the gateway), so any agent in any project can search the vault and read what it finds.

The tools come and go, while the store stays yours in a format any of them can read. The long-term goal is context that follows you from a desk to a phone to a car, and this repo is the first piece of it.

Two rules shape everything below. First, **the model proposes and you decide**, because nothing may change an existing note until you tick a box. Second, **raw material stays on hardware you own**, so cloud services only ever get answers.

## A day with Bonsai

The design aim is that you do almost nothing, and the few things you do are small.

```mermaid
flowchart LR
    work["You work with<br/>coding agents"] -->|"every hour"| capture["Capture writes<br/>chat notes"]
    capture --> vault[("The vault")]
    vault -->|"nightly"| night["Index, dream,<br/>stray check"]
    night --> digest["Morning digest:<br/>a list of checkboxes"]
    night --> update["Daily update<br/>on Discord"]
    digest -->|"you tick"| vault
    vault --> gateway["Gateway"]
    gateway --> agents["Agents in any repo<br/>search and read"]
```

- **You just work.** You use Claude Code and Codex the way you always do, and every hour your sessions turn into searchable notes on every device without anything asking you to save them. Your ChatGPT history comes in with its official export, one command, whenever you like.
- **A new session already knows things.** An agent in any repo calls `search`, finds a decision you made months ago in a different tool, reads the note and carries on without you pasting anything.
- **A morning digest waits in your inbox.** Each checkbox is one proposed change to your memory, naming the chat it came from, so you tick what's right and leave the rest, and ignoring a box is always fine. The next run applies your ticks, and you can undo them.
- **One daily update on Discord** says what each night step did, lists the digest's proposals, and gives a few plain sentences on what you did the day before, so you can read it in a minute without opening the vault.
- **A problem reaches you once.** If a step fails or the index goes stale, you get one notice in your inbox and on Discord, and nothing more until it clears.
- **The profile asks instead of guessing.** When the profile has an interpretation it can't prove, it comes to you as a question that quotes you back ("You said X and Y. Did your view change, or were these about different things?"). You get three to five questions at most, an unanswered one changes nothing, your answer becomes a fact in your own words, and a "no" is remembered so the same claim never comes back.

## Where the work runs

Bonsai splits the work three ways, the way Apple Intelligence splits on-device, private cloud and third-party work. The diagram is in the [README](../README.md#context-follows-you), and this section explains what crosses each line.

| Tier | What's there | What it does | What crosses its edge |
|---|---|---|---|
| **Edge** | A laptop, and the coding agents on the PC | Reads the vault and writes notes to its own inbox folder. Does no processing. | Out: notes, and on the Mac a scrubbed copy of its Claude Code transcripts. In: search results and file reads. |
| **Private compute** | The PC today, a NAS later | Capture, the store, the index, the night run, the dream and the gateway. Raw material is only ever read here. | Out: answers, and the vault's files through the sync client. In: chats, transcripts and exports. |
| **Cloud** | The sync service the vault lives in, and cloud agents | The sync service stores the vault's files and the Mac's scrubbed transcripts, and computes nothing on them. Cloud agents ask questions. | In: answers for cloud agents, who never get a raw chat, and file syncs for the sync service. Out: questions and file syncs. |

Three details keep those lines clear:

- **The Mac runs one small job** that copies its Claude Code transcripts, with every key scrubbed, into a drop folder outside the vault. The PC reads that folder and writes the notes, so capture's folder has exactly one writer. On 2026-11-23 I picked this over a copy job that sends the transcripts straight to the PC over a private network, because the sync folder needs no network setup on the Mac, and the transcripts only sit there on their way to the PC, where they're processed.
- **The gateway runs on the PC**, so a search runs next to the data and no cloud agent ever sees a raw chat. I moved it ahead of the NAS on 2026-11-19 because the PC was the only private compute there was.
- **The text Bonsai posts to an outside service is short and checked.** The daily update, for example, posts a few plain sentences with keys scrubbed out, and any summary that holds a web link is dropped whole.

## The vault

The vault is a plain Obsidian folder of markdown notes with YAML frontmatter, sorted PARA style (inbox, projects, areas, resources, archive). Grep is always enough to find things, so there's no database in the vault. The index, the store and every log live outside it in `BONSAI_STATE`, because a database inside a synced folder gets corrupted and the index can always be rebuilt from the notes.

[note-format.md](note-format.md) has the folders, the chat note, the memory note, the digest and the task, with the exact frontmatter of each. Three rules hold for all of them:

- **One writer per folder.** Each computer writes its own inbox, and only capture writes `3 Resources/chats/`, so two computers never fight over a file.
- **Every note has a `visibility`** (`private`, `creative`, `career` or `public`), which decides who may read it.
- **A proposal says where it came from.** Every box in the digest names the chat or note behind it.

## The jobs

Bonsai is a handful of small jobs that each do one thing, so a job that fails never stops the next one. Plain code checks most of the model-driven jobs before anything reaches you.

### Capture

`python -m capture hourly` (`capture/`) turns your local coding-agent sessions into chat notes. The sources are Claude Code's own transcripts (`capture/claude_code_transcripts.py`), the other agents' session history (`capture/claude_code.py`), and local Codex rollouts (`capture/codex.py`, which reads `.jsonl` and `.jsonl.zst` files). The official ChatGPT data export comes in with `python -m capture chatgpt-import` (`capture/chatgpt_export.py`).

A few rules apply to every source:

- **One note per chat**, written to `3 Resources/chats/<source>/` with the frontmatter in [note-format.md](note-format.md). A chat that's already captured is only rewritten when it really changed.
- **Keys are scrubbed first** (`common/scrub.py`), by shape and by the values in your own `.env` files, both in text and in the keys of JSON copies.
- **Tool noise is cut.** A run of tool calls becomes one marker line, so file dumps and command output stay out of your memory.
- **Bulky raw data stays outside the vault** in the state folder (`BONSAI_STATE`), together with cursors and logs.

`python -m capture status` shows each source's cursor and the end of the capture log, even when a cursor file is broken.

When capture finishes, `capture/ingest_child.py` starts the ingest runner (`python -m ingest run`) as a child process with its own time limit. A source that crashes or hangs can only end the child, so it never changes capture's own result.

### The second store

Chats are only one kind of material, so `ingest/` is a second store for sources that are too big and too private to become notes: browsing history today, and email, messages, files, photos and places by the same pattern.

- **One SQLite file** sits in `BONSAI_STATE` and is written only through `ingest/catalog.py`, so a source never writes SQL. A source hands over **items** (one page visit, one message) and the store builds **units** from them (`ingest/units.py`), such as one conversation on one day or one device's visits on one day. Search and the dream read those units.
- **A source is one small module** that exports a `SourceSpec` (`ingest/spec.py`). The runner (`ingest/runner.py`) finds it without importing it, runs it inside its share of the time budget, and logs a failure by the kind of error only, because a parser's message can quote a mail.
- **Every source has its own switch**, and every switch is off until you turn it on, so the runner returns before touching the disk when all of them are off.
- **Handles and visibility follow plain rules instead of guesses.** `ingest/handles.py` gives an address, a phone number or a name one stored form, and a plain file of visibility rules (`ingest/visibility.py`) tags what's stored, so a rule you add applies to everything already there.
- **A login scrub runs on every link and every piece of text** (`ingest/scrub.py`). It redacts login-named parameters, one-time codes, `user:password@host` and long random path segments after a word like `reset`, and leaves every other byte alone.
- **Pointers name a unit without copying it.** A `store:` pointer (`ingest/pointers.py`) lets a note or an answer refer to a stored unit, such as one conversation on one day or one device's visits on one day.

One source is in. It copies Chrome's History file once a day without ever opening the original, because Chrome only keeps 90 days (`ingest/sources/chrome_history/`), and a second switch makes it load those copies into the store with one item per page visit. The shared Google Takeout reader (`ingest/takeout.py`) reads export zips where they lie, so every Google source goes through one door.

### The night run

`python -m night` (`night/`) is the daily maintenance job. Each step is a function that can fail on its own, and the run takes a lock so two nights never overlap.

1. **Index.** `python -m index build` brings the search index up to date with the notes that changed. It checks free GPU memory first and waits when someone else is using the card (more under "Sharing the GPU" below).
2. **Warnings.** The run notes an index that's more than two days old, a day with no new chat note, and any file in the vault that isn't a note. The last check is `vault/strays.py`, which leaves one inbox note listing the new strays, because the vault holds memory only. None of these warnings fails the night.
3. **Dream.** When its switch is on, the dream applies the boxes you ticked, then reads what's new and proposes changes (see "The morning digest" below).
4. **The daily update.** When its switch is on, `night/daily_update.py` posts the daily update to Discord through a webhook.
5. **Log retention.** `common/retention.py` cuts the logs down to the time you chose to keep.
6. **Notices.** When the run ends, `common/notices.py` decides which problems reach you, each one once until it clears.

Every job writes its start and end to the **event log**, one JSON line per event in `BONSAI_STATE/logs/` (`common/events.py`). `python -m night.status` reads it back and prints what each job did lately, so you never have to open a log file to answer "did last night run?"

A **notice** flags a problem that needs your hand, like a step that failed, an index that's gone stale, or files that aren't notes. It goes once to your inbox as a note and to Discord, and stays quiet until it clears. Discord only ever gets a problem's fixed text, never a log line or an error message, because a log line can hold your own words.

### The morning digest

The dream (`dream/night.py`) is the memory job. It reads what's new since its last run (the inbox, plus chats captured and updated since) and asks `claude -p` for proposed memory changes with tools off, a JSON schema and a hard dollar cap, then writes `0 Inbox/digest <date>.md`, a note with one checkbox for each proposal.

**Nothing in the vault changes until you tick a box.** The next run applies exactly the boxes you ticked (`dream/apply.py`) after taking a snapshot into a git repo kept off the synced folder, so `python -m dream.apply --undo` puts the last apply back. The dream proposes only on the weekdays you choose (`BONSAI_DREAM_PROPOSE_DAYS`), because ticking a digest every day isn't sustainable, and it applies your ticks every night either way.

The guards are plain code: a STOP file, a per-night cost cap, a lock, a dry-run flag, and a rule that the real vault is refused until a clean run on a copy has finished on the same code.

### Building a profile

`dream/filter.py` and `dream/reflect.py` replay your chats month by month to build a profile of you: facts, a diary and a short gist of questions. The rules for this are strict because models invent a lot about people (covered under "Why it's built this way" below). Three harnesses check the whole approach:

- `dream/blind_ab.py` compares replaying month by month against one big call, judged blind on questions held back.
- `dream/stability.py` builds a month twice and reports what changed.
- `dream/crosscheck.py` compares the kept claims with ChatGPT's memory exports.

### Search and the gateway

`python -m index search "query"` runs hybrid search: SQLite FTS5 keywords, a trigram table for Chinese, Japanese and Korean, and sqlite-vec vectors, fused with reciprocal rank fusion and reranked by a local model served by llama.cpp. `--mode bm25` needs no GPU. An eval harness (`python -m index.evaluation`) runs every search setup on questions you wrote before seeing any results, pools the top hits into one marking sheet with the setups hidden, and scores the marks afterward.

The gateway (`gateway/`) is a read-only MCP server over stdio with three tools: `search`, `read_note` and `recent`. It follows the index's own off-limits rules, so an agent can read exactly what's indexed and nothing else, and a refusal never says whether a note exists. It reads its settings only from its own env file, so the project an agent starts it from can't repoint it, and every call is logged.

## Why it's built this way

Here are the choices a reader learns the most from, each with the reason and the date I made it.

### Plain files first

On 2026-11-17 I decided the vault would be plain files that sync to each computer, with the MCP server coming after. Plain markdown keeps the server an add-on and never a migration, because the data is readable without it. Two days later, on 2026-11-19, I built the gateway over the same files.

### Private compute in the middle

On 2026-11-19 I settled on three tiers with the gateway on private compute, so raw material is only processed on hardware I own and cloud agents get answers and never raw chats. The vault syncs through a cloud drive, but nothing there computes on it. The gateway sits on the PC next to the data as the one door out.

### You decide what changes

I set this in the first plan, on 2026-11-17: a ticked box in a morning digest is the only way an existing note changes, and every change can be undone. A memory that edits itself would slowly turn into the model's idea of me, and I wanted my notes to stay mine. Automation does the legwork, and the decision stays with the person.

### Code sets visibility

One of the first rules I wrote down, on 2026-11-17, was that the script sets `visibility`, never the model. A model asked to label how private a note is will sometimes get it wrong in the worst direction, and a prompt can talk it into anything. So `visibility` comes from the source (a folder, a repo, a rule you wrote) and is set by code the model never touches.

### Every claim needs a real quote

On 2026-11-18 I made quote checking a code rule. Every claim the profile makes includes a verbatim quote from one of your own turns, a script checks that the quote really is in that chat, and the model's answers never count as evidence.

I did this because published tests found that models invent 35 to 49% of their claims about a person, and their own self-checks were misleading (MirageBench, arXiv 2608.04570, 2026). So the checking happens three ways: by a script, by a separate cold fact-checker that never saw the first call's reasoning, and by me. Your own quoted words are also the one thing exempt from the plain-language rules the digest follows. On 2026-11-19 I ruled that the exemption needs a quote of two or more words, because a lone "might" in quote marks shouldn't pass just because I wrote "might" once.

### Questions instead of guesses

Also on 2026-11-18, I decided that interpretations become questions, never facts. A claim like "starts big, parks things" can't be proven by a quote, so it never promotes itself to a fact. It needs two or more separate chats, can't name a motive or a feeling, and comes back to you as a neutral question that quotes you. Questions can't invent a trait, you get to say what's true, and what you answer is the best data the system gets.

### Agent notes stay hints

On 2026-11-19 I drew a line between agent notes and real facts. A coding agent can leave a reflection about you in its own inbox folder, while private compute curates and you approve. A reflection can only be trusted as far as it traces back to a captured chat, so a quote that appears only in an agent's note never counts as your words.

### Frequency isn't importance

On 2026-11-25 I set the profile to rank what it keeps by importance instead of by how often you talk about a topic. A profile built from AI chats inherits their bias, because most of them are about whatever you're busiest with, and how often a topic comes up isn't how much it matters. What you pinned or ticked, what stayed true for years, life events and things said with feeling outrank frequency. Each life area's share grows only with about the square root of its chats, with a floor and a cap, so a topic you talk about a lot can't crowd out the rest.

### Different doors for different clients

On 2026-11-19 I split client access into two doors. My own trusted agents get `search` and `read_note` with no memory layer in between, and outside services will get `ask` (`ask(question, purpose)`), which returns a short answer with citations. Research from 2026 (arXiv 2610.30755 and 2605.15184) found that strong agents with file access do best on raw material plus good search, and worse when a memory system rewrites things for them. Each client's scope is enforced in code, never in a prompt, so a prompt injection from the asking service can't widen it.

### Search built in house

On 2026-11-19 I built search as Bonsai's own package, `index/`: FTS5, a trigram table, sqlite-vec and `llama-server`. I read up on two off-the-shelf options, and neither fit. One cut notes into pieces of about 900 tokens, so it needed a mirror folder with one file per chat turn, and the other was AGPL-licensed with an English-only embedder. A chunk here is one chat turn, so a hit points at a single turn instead of an arbitrary slice.

On 2026-12-03 I switched the reranker to bge-reranker-v2-m3 after an eval on nine of my own questions, judged blind by two models with a third breaking ties. Its top five held a relevant result on 8 of 9 questions, the same as the 4B model it replaced, against 6 for plain grep. A search took 391 ms against 1,232 ms, and the server needs about 0.7 GB of GPU memory against about 5.2 GB, so the embedder and the reranker together need about 6 GB instead of about 10.

### Sharing the GPU

On 2026-11-24 I decided jobs should run when there's work instead of in fixed night slots, and step aside for the GPU. A fixed night slot makes new chats wait up to a day, and local models want far more GPU time than one slot gives, on the same card I use for everything else. So any job on the GPU stops when I need it, with a lock that clears when its owner dies, a heartbeat, and one log line for every decision. The night run waits for free GPU memory before starting the index build, and `index/gpu_watch.py` is the check any GPU job calls between batches to find out whether someone else wants the card.

### Keeping bulky sources out of the vault

On 2026-11-23 I decided that new sources keep their data outside the vault, because email, browsing history and messages are mostly other people's words and years of them can't become notes. They live in the store (`ingest/`) instead, and the dream reads them to write the memory notes.

Before any summary reaches a cloud model, a local model reads the raw data and writes a summary with quotes. A script checks every quote against the local original before the summary leaves the computer, the way the profile's quote check works. On 2026-12-08 the plumbing was settled so many sources can be written at once without editing each other's files: one package, one store file and one small interface. The login scrub strips anything that works as a login from a link or a message before it's stored.

### The vault is memory

On 2026-11-21 I set the rule that images and other working files stay in my own folders and repos, never in the vault. Those folders are already organized, and I didn't want a second layout on top of them. A note that's about a working file names it by its path, and the night run lists any file in the vault that isn't a note (`vault/strays.py`), so a stray photo can't sit there unnoticed.

### Look before building

On 2026-11-25 I wrote down a prior-art rule. Before designing, building or testing a new approach, I look at existing tools, papers, repositories and my own earlier work, and I prefer adopt, then adapt, then build. When the answer is uncertain, a bounded spike runs against the real workload and ends in an evidence-backed adopt, adapt, build or drop. Bonsai already worked this way across capture, search and logging, and writing it down stops anyone, human or agent, from inventing a second solution before they understand what exists. The ChatGPT export parser in this repo, ported from an MIT-licensed project, is one result (see [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)).

## Where to read next

- The [README](../README.md) has the setup, the demo and where Bonsai is going.
- [note-format.md](note-format.md) has the exact shape of every note.
- [process.md](process.md) tells how the code was made readable and how the writing rules are checked.
- The module docstrings are written to be read in order: each one says what a module does and why it exists.
