"""Run the search eval: every setup on the user's own questions, judged blind.

The eval asks whether hybrid search finds the chats grep misses. Each question goes through grep,
BM25 alone, vectors alone with the 0.6B and the 4B embedding models, and hybrid search with and
without each reranker. The top 10 of every setup are pooled into one marking sheet, shuffled, with
the setup that found each result hidden. The user ticks the relevant ones, and the scores count the
questions each setup answered in its top 5 and the relevant chats it found that grep missed.

    python -m index.evaluation check        # what's on this computer, without starting anything
    python -m index.evaluation run          # answer every question, write the marking sheet
    python -m index.evaluation score        # score the marked sheet

The modules, in the order a run uses them: questions.py reads the questions file, grep.py is the
grep setup, snapshot.py checks every setup searches the same notes, setups.py runs the index
setups through index/search.py, live.py starts the real models, runner.py puts the run together,
sheet.py writes and reads the marking sheet, record.py keeps the hidden run.json and scoring.py
turns the marks into scores.
"""
