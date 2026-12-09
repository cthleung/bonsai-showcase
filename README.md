# Bonsai

A personal context store: one plain markdown vault of notes, memories and captured AI chats that you and every agent you use can read and write, on every device, plus the nightly jobs that keep it tidy and slowly learn who you are.

This is a showcase copy of the code I run every day. The parts that only make sense for my own setup (plus a couple of capture scripts that get shy in public) stay in my private repo, so think of this as the core of the thing, not a product you can install and forget about. Not yet, anyway.

## Why I built it

I've been writing a novel-length project with Claude Code for a long time now, and somewhere along the way the question stopped being "can a model write" and turned into "how the fuck do i get a model trained on averages to write like me/do things my way?" The answer, as it turns out, is mostly context - years of decisions, preferences, rejected drafts and thoughts I never finished, which a model never sees unless you hand them over, every session, by hand.

And I have that context, scattered across ChatGPT, Claude Code, Codex, Copilot, Google's AI Mode and a pile of markdown notes, on two computers. Every tool remembers a little bit of me in its own silo, none of them talk to each other, and I do not like fragmented experiences that require multiple frontends. So the first goal was pretty boring and practical - one store for the important stuff (the long goals all my agents need to work towards), filled automatically, because I'm just never going to export my chats by hand.

But the bigger goal is a personal intelligence mesh for every person, and a vision of computing beyond a fixed screen. I want to be able to work by voice on the drive home, pick it up at my desk, then on the laptop later, and have every agent along the way already know what I'm doing and why. This repo is the first step toward that - it's very much a proof of concept, but it's one that I also need to use immediately.

## Context follows you

Compute and agent surfaces come and go. Today it's Claude Code on a PC, tomorrow it's ChatGPT on a phone, a car's voice assistant, or a model that doesn't exist yet. Working context and personal understanding (what you're working on, how you like things done, what you've already decided) should follow the user everywhere, instead of being rebuilt from scratch in every new app.

So it's got to live somewhere you own, in a format any agent can read, and with rules about who gets to see what. Bonsai splits that into three tiers, borrowing the way Apple Intelligence splits on-device, private cloud and third-party work:

| Tier | What's there | What it does |
|---|---|---|
| **Edge** | My laptop, and the agents running on my PC (Claude Code, Codex, Copilot) | Reads context and writes notes to its own inbox folder. Runs no processing, and the Mac only copies its Claude Code transcripts (scrubbed) to a drop folder for the PC. |
| **Private compute** | My PC today, a NAS later | Capture, the search index, the gateway, the nightly dream job and reflection. Raw material only ever gets processed here. |
| **Cloud** | Google Drive (where the vault syncs), cloud agents like ChatGPT | Drive stores the vault. Cloud agents get answers, never raw material. |

The edge is where you work, so it's kept light. Private compute is where your raw history lives and gets read, because years of personal chats shouldn't be shipped off to whoever asks. And the cloud is really useful, but it only gets the smallest slice it needs. The gateway on the private compute tier is what decides who gets what. Your own trusted agents already get raw search and read through it, and for everyone else there's a door still to come, `ask(question, purpose)`, that searches locally and hands back a short answer with citations (like Perplexity, but for personal indexing instead of the web).

![Diagram of the three tiers, stacked. Edge, where you work: you, your phone, car or voice assistant, and Claude Code, Codex and Copilot, which search and read the vault and leave notes in their own inbox. Private compute, hardware you own: capture, the night job and profile, local search, the vault, and the gateway, the only door out. Cloud: Google Drive keeps the vault in sync, and cloud agents like ChatGPT send the gateway a question and get a short answer back, never raw chats.](docs/img/tiers.svg)

## What's in here

Bonsai runs as a crew of small jobs, each with one task, and most of the AI ones get checked by plain code before anything reaches you:

![Diagram of the jobs that work on the vault. All day, capture copies chats in, the index and two local search models keep search current, and a read-only gateway lets Claude Code, Codex and Copilot search the vault. Every night, Claude proposes memory changes, plain code writes them up as a morning checklist, and only the boxes you tick get applied, after a snapshot. For a profile, a smaller Claude scores chats, Claude pulls out claims with your exact words, plain code checks every quote, a separate Claude fact-checks, and you answer the questions it raises. None of the AI can change a note on its own.](docs/img/crew.svg)

- **Capture** (`capture/`) turns local Claude Code, Copilot and Codex sessions into chat notes (reading Claude Code from its own transcripts and Codex from its `.jsonl` and `.jsonl.zst` rollout files), and includes an importer for the official ChatGPT data export. Keys and tokens are scrubbed before anything is written, and a session that's already captured is only rewritten when it actually changed. The Mac's Claude Code transcripts reach the PC through a drop folder (`capture/claude_code_drop.py`), so the capture folder keeps one writer.
- **The dream job** (`dream/night.py`) runs every night: it reads what's new in the inboxes and chats, asks a model (`claude -p`, with tools off, a JSON schema and a hard dollar cap) for proposed memory changes, and writes a morning digest of checkboxes. **Nothing in the vault changes until you tick a box.** Applying takes a snapshot first, so you can undo any change later.
- **Reflection** (`dream/filter.py`, `dream/reflect.py`) replays your chats month by month to build a profile of you. This is probably the part I care about most, so it has rules:
  - Only your own words count as evidence, never the model's answers.
  - Every claim has a verbatim quote, and **a script** checks the quote really is in your turn of that chat. Models invent a lot of claims about people and their self-checks don't catch it, so the checking is done by code, by a separate cold fact-checker, and by you.
  - Interpretations need two or more separate chats, can't name a motive or a feeling, and come back to you as questions instead of promoting themselves to facts.

  Three harnesses test the whole approach: `dream/blind_ab.py` compares month-by-month replay against one big call, judged blind on questions I held back; `dream/stability.py` builds a month twice to see what changes; and `dream/crosscheck.py` compares the kept claims with ChatGPT's memory exports.

  ![Diagram of the checks a claim about you goes through. Claude writes the claim with your exact words. Plain code drops it if any quote isn't word for word in your own message, or if it breaks a rule: a hunch needs two or more chats and can't guess at motives or feelings. A separate Claude call that never saw the first step drops anything it can't support. What survives becomes facts written up by code and questions for you, in a drafts folder, never straight into your profile.](docs/img/trust.svg)

- **Hybrid search** (`index/`) uses SQLite FTS5 (plus a trigram table for Chinese, Japanese and Korean) and sqlite-vec vectors, with a local embedding model and reranker (bge-reranker-v2-m3 by default) served by llama.cpp. The index lives outside the vault, so it's fine to delete it and rebuild it whenever. An eval harness (`python -m index.evaluation`) runs every setup on your own questions and has the results judged blind, so a change to search has to show it helps.
- **The store** (`ingest/`) is one SQLite file outside the vault, a second home for material that's too big and too private to become notes, like browsing history, and later email, messages and photos. Every link and piece of text goes through a login scrub, your visibility rules live in one file, and the package includes a shared Google Takeout reader and a Chrome history source. Every source has its own switch, and all of them start off.
- **The gateway** (`gateway/`) is a read-only MCP server with three tools, `search`, `read_note` and `recent`, so Claude Code (or any MCP client) in any project can search the vault. Access follows the index's own off-limits rules, so an agent can read exactly what's indexed and nothing else and a refusal never says whether a note exists, while settings come only from its own env file so the project it's started from can't repoint it.
- **The night run** (`night/`) is the daily maintenance job: it builds the index, runs the dream, checks the vault for files that aren't notes, cuts old logs, and posts one daily update to Discord through a webhook. Every job writes its start and end to an event log (`common/events.py`), `python -m night.status` shows what each one did lately, and a problem that needs you reaches you once, in your inbox and on Discord, until it clears (`common/notices.py`).
- **Vault helpers** (`vault/`) make the PARA folders and templates, rebuild a one-line-per-note `Index.md` that agents can load at the start of a session, and list any stray file that isn't a note.

The vault itself is just an Obsidian folder of markdown, and grep is always enough to find things. The note format is in [docs/note-format.md](docs/note-format.md).

On that note, a few rules hold everywhere: the script sets each note's `visibility`, never the model; each inbox folder has one writer, so two computers never fight over a file; and the night job proposes while you approve.

For the whole design in one read (the tiers, when each job runs, what a day with Bonsai looks like and why I made each choice), see [docs/design.md](docs/design.md). For how the code was made readable and the writing rules that keep it that way, see [docs/process.md](docs/process.md).

## Try it

```bash
pip install -r requirements.txt
python demo/run_demo.py      # a night run on a made-up vault, with a fake model: no API key, no cost
python -m pytest
```

The demo copies a small sample vault to a temp folder, runs the night job against it with a canned model, and prints the morning digest it wrote.

To point it at a real vault, copy `.env.example` to `.env` and set `BONSAI_VAULT` and `BONSAI_STATE`. The night job and reflection need the `claude` CLI; search needs `llama-server` and a GPU with room for the embedding model.

To hook the gateway up to Claude Code (the paths in that `.env` have to be absolute, no `~`):

```bash
claude mcp add bonsai --scope user -- /path/to/venv/bin/python -I /path/to/bonsai/gateway/__main__.py --env-file /path/to/bonsai/.env
```

## Where it's going

- The `ask(question, purpose)` door on the gateway, then as a connector for ChatGPT and other cloud agents.
- Moving private compute onto an always-on NAS.
- Voice: answering the week's reflection questions on the drive home.
- A personality for the thing that talks to you. Interacting with a stiff corporate machine is exhausting, and I think the world needs more kindness and care, and the first place to start in an AI world are the AI systems. It can be soulful without anyone treating it as sentient (and it should feel fun and a little silly, like how Windows XP felt back in the day).

## Why bonsai

The name comes from the bonsai philosophy I try to live by: with care and attention, even ordinary things can become extraordinary, and wonderful things are the product of many small, intentional decisions over time. Which, now that I think about it, is actually a pretty good description of a memory too.

## License

There isn't one, on purpose: you're welcome to read the code and borrow ideas, but all rights are reserved, so please don't copy it into your own projects. The one exception is the bit of the ChatGPT export parser that's ported from an MIT project, which keeps its own license (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
