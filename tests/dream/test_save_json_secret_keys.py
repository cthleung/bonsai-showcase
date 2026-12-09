"""Check guards.save_json keeps one entry for a state key that holds a secret.

The scrub renames such a key to "[REDACTED:NAME]", so a load, look up, add and save run met the
renamed copy, missed the original text and added a numbered copy on every run. Every key here is
made up from random letters.
"""
import random
import string

from common import scrub
from dream import guards

REDACTED = "[REDACTED:TAVILY_API_KEY]"


def made_up_key() -> str:
    """Return a fake Tavily-shaped key made of random letters."""
    return "tvly-" + "".join(random.choices(string.ascii_letters, k=24))


def run_once(path, key: str, value) -> dict:
    """Load the file, look the key up by its original text, add it when it's missing and save."""
    state = guards.load_json(path, {})
    state[key] = value
    guards.save_json(path, state)
    return guards.load_json(path, {})


def test_three_runs_with_one_secret_key_end_with_one_entry(tmp_path):
    """Check three load, modify and save runs keep one redacted entry with the last value."""
    path = tmp_path / "state.json"
    key = made_up_key()
    for run in range(3):
        saved = run_once(path, key, run)
    assert saved == {REDACTED: 2}
    assert key not in path.read_text(encoding="utf-8")


def test_other_keys_stay_while_the_secret_key_is_replaced(tmp_path):
    """Check the entries around the secret key survive every run."""
    path = tmp_path / "state.json"
    key = made_up_key()
    guards.save_json(path, {"before": 1, key: "first", "after": 2})
    saved = run_once(path, key, "second")
    assert saved == {"before": 1, REDACTED: "second", "after": 2}


def test_two_different_secret_keys_saved_together_both_stay(tmp_path):
    """Check two raw secret keys in one save keep both values, the second one numbered."""
    path = tmp_path / "state.json"
    guards.save_json(path, {made_up_key(): "one", made_up_key(): "two"})
    assert guards.load_json(path, {}) == {REDACTED: "one", f"{REDACTED} (2)": "two"}


def test_two_secret_keys_added_every_run_stop_growing(tmp_path):
    """Check a run that adds the same two raw keys each time ends with the same two entries."""
    path = tmp_path / "state.json"
    first, second = made_up_key(), made_up_key()
    for run in range(3):
        state = guards.load_json(path, {})
        state[first] = f"first {run}"
        state[second] = f"second {run}"
        guards.save_json(path, state)
    assert guards.load_json(path, {}) == {REDACTED: "first 2", f"{REDACTED} (2)": "second 2"}


def test_a_redacted_entry_nothing_replaces_stays(tmp_path):
    """Check a loaded redacted entry is kept when the run adds no raw key for it."""
    path = tmp_path / "state.json"
    guards.save_json(path, {made_up_key(): "kept"})
    state = guards.load_json(path, {})
    state["other"] = 1
    guards.save_json(path, state)
    assert guards.load_json(path, {}) == {REDACTED: "kept", "other": 1}


def test_a_nested_dict_follows_the_same_rule(tmp_path):
    """Check dicts inside dicts and lists replace the redacted copy too, three runs in a row."""
    path = tmp_path / "state.json"
    key = made_up_key()
    for run in range(3):
        state = guards.load_json(path, {"nested": {"deeper": {}}, "rows": [{}]})
        state["nested"]["deeper"][key] = run
        state["rows"][0][key] = run
        guards.save_json(path, state)
    assert guards.load_json(path, {}) == {"nested": {"deeper": {REDACTED: 2}},
                                          "rows": [{REDACTED: 2}]}


def test_save_json_leaves_the_caller_data_alone(tmp_path):
    """Check the dict handed to save_json keeps its original keys and entries."""
    key = made_up_key()
    data = {REDACTED: "old", key: "new"}
    guards.save_json(tmp_path / "state.json", data)
    assert data == {REDACTED: "old", key: "new"}


def test_a_different_secret_that_scrubs_to_the_name_replaces_the_entry(tmp_path):
    """Check a raw key replaces the redacted entry by position, even when it is another secret."""
    path = tmp_path / "state.json"
    guards.save_json(path, {made_up_key(): "value for A"})
    assert run_once(path, made_up_key(), "value for B") == {REDACTED: "value for B"}


def test_two_saved_and_one_re_added_replaces_the_first_entry(tmp_path):
    """Check re-adding one of two saved keys replaces the plain entry and keeps the numbered one."""
    path = tmp_path / "state.json"
    first, second = made_up_key(), made_up_key()
    guards.save_json(path, {first: "A1", second: "B1"})
    assert run_once(path, second, "B2") == {f"{REDACTED} (2)": "B1", REDACTED: "B2"}


def test_a_secret_key_replaces_the_redacted_entry_in_its_place(tmp_path):
    """Check the replacing entry keeps the position of the entry it replaced."""
    path = tmp_path / "state.json"
    key = made_up_key()
    guards.save_json(path, {"before": 1, key: "first", "after": 2})
    state = guards.load_json(path, {})
    state[key] = "second"
    guards.save_json(path, state)
    assert list(guards.load_json(path, {})) == ["before", REDACTED, "after"]


def test_a_secret_key_that_ends_in_a_number_stays_one_entry(tmp_path):
    """Check a raw key that scrubs to a name ending in " (2)" replaces its old entry too."""
    path = tmp_path / "state.json"
    key = f"{made_up_key()} (2)"
    for run in range(3):
        saved = run_once(path, key, run)
    assert saved == {f"{REDACTED} (2)": 2}


def test_non_string_keys_and_secret_keys_in_one_dict(tmp_path):
    """Check a dict with number and None keys beside a secret key is still replaced, not broken."""
    path = tmp_path / "state.json"
    key = made_up_key()
    guards.save_json(path, {1: "one", None: "none", key: "first"})
    state = guards.load_json(path, {})
    state[key] = "second"
    guards.save_json(path, state)
    assert guards.load_json(path, {}) == {"1": "one", "null": "none", REDACTED: "second"}


def test_a_secret_found_by_value_is_replaced_too(tmp_path, monkeypatch):
    """Check a key that only the by-value scrub catches (a made-up .env secret) stays one entry."""
    fake = "madeUpValueWithNoKnownShape99"
    monkeypatch.setattr(scrub, "_default_secrets", lambda: ((fake, "WEIRD_TOKEN"),))
    path = tmp_path / "state.json"
    for run in range(3):
        saved = run_once(path, fake, run)
    assert saved == {"[REDACTED:WEIRD_TOKEN]": 2}
    assert fake not in path.read_text(encoding="utf-8")


def test_a_repeated_key_is_scrubbed_once_per_save(tmp_path, monkeypatch):
    """Check the replacement pass keeps a cache, so a key repeated in many dicts scrubs once."""
    calls = []
    real = guards.scrub_text
    monkeypatch.setattr(guards, "scrub_text", lambda text: calls.append(text) or real(text))
    guards.save_json(tmp_path / "state.json", {"rows": [{"same": 1} for _ in range(50)]})
    assert calls.count("same") == 1
