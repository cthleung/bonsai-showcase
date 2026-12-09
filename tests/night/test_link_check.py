"""Check night/link_check.py: what counts as a web link, and what everyday text it must let by.

Discord only fetches a link that has a scheme, and a developer's day is full of names like
claude.ai and logger.info, so the filter catches schemes, `www.`, an IP address with a path, a
markdown link and their disguises, and lets every bare domain by. A filter that dropped a
decimal number, a version, a file name or a time would silence the daily update most days, so each
of those has a test of its own next to the links it must catch.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from night.link_check import holds_link

ZERO_WIDTH_SPACE = chr(0x200B)
SOFT_HYPHEN = chr(0x00AD)
FULL_WIDTH_LINK = "".join(chr(ord(letter) + 0xFEE0) for letter in "https://attacker.example")
# Invisible characters by code point: invisible plus, grapheme joiner, Mongolian vowel separator,
# Hangul filler and a tag space.
HIDDEN_CHARACTERS = (0x2061, 0x034F, 0x180E, 0x3164, 0xE0020)
DAY_SUMMARIES = Path(__file__).with_name("developer_day_summaries.txt")


@pytest.mark.parametrize("text", [
    "You ended the day on https://attacker.example/d?q=SGVsbG8gd29ybGQ=",
    "see http://attacker.example",
    "see HtTpS://ATTACKER.example/x",
    "ftp://attacker.example/file",
    "discord://-/channels/1/2",
    "visit www.attacker.example today",
    "203.0.113.9/d?q=abc",
    "203.0.113.9:8080/d",
])
def test_a_plain_link_is_a_link(text):
    """Check a scheme in any case, a www and an IP address with a path are caught."""
    assert holds_link(text)


@pytest.mark.parametrize("text", [
    "hxxps://attacker.example/d?q=abc",
    "HXXP://attacker.example",
    "hxxp attacker.example",
    "www[.]attacker[.]example",
    "www(dot)attacker(dot)example",
    "203[.]0[.]113[.]9/d?q=abc",
    "https[:]//attacker.example",
    "[click here](https://attacker.example)",
    "[the report](attacker)",
    "<https://attacker.example/x>",
    "`https://attacker.example/x`",
    "```\nhttps://attacker.example/x\n```",
    FULL_WIDTH_LINK,
    f"https:/{ZERO_WIDTH_SPACE}/attacker.example",
    f"ht{SOFT_HYPHEN}tps://attacker.example",
])
def test_a_disguised_link_is_a_link(text):
    """Check hxxp, a bracketed dot, a markdown link, code marks and odd letters are caught."""
    assert holds_link(text)


@pytest.mark.parametrize("code_point", HIDDEN_CHARACTERS, ids=hex)
def test_a_scheme_split_by_an_invisible_character_is_a_link(code_point):
    """Check an invisible character inside a scheme can't hide the link."""
    assert holds_link(f"https:{chr(code_point)}//attacker.example/x")
    assert holds_link(f"ht{chr(code_point)}tps://attacker.example/x")


def test_a_letter_that_normalizing_turns_invisible_is_removed_too():
    """Check U+FFA0 (a half-width Hangul filler, which normalizes to U+1160) can't hide a scheme."""
    assert holds_link("https:\uffa0//attacker.example")


def test_an_ideographic_full_stop_reads_as_a_dot():
    """Check "www" with U+3002 in place of each dot is still a www address."""
    assert holds_link("www\u3002attacker\u3002example")


@pytest.mark.parametrize("name", [
    "claude.ai", "fly.io", "huggingface.co", "pypi.org", "twitch.tv", "x.com", "socket.io",
    "Obsidian.app", "ASP.NET", "logger.info", "requirements.in", "self.page", "tf.io",
    "window.top", "self.store", "attacker.example/d?q=abc", "ATTACKER.COM", "bit.ly/abc",
])
def test_a_bare_domain_isnt_a_link(name):
    """Check a name Discord wouldn't fetch passes, since developers write these all day."""
    assert not holds_link(f"You looked at {name} before lunch.")


def test_every_developer_day_summary_goes_out():
    """Check none of thirty made-up summaries full of tool and site names is dropped."""
    summaries = DAY_SUMMARIES.read_text(encoding="utf-8").splitlines()
    assert len(summaries) == 30
    assert [text for text in summaries if holds_link(text)] == []


def test_a_decimal_number_isnt_a_link():
    """Check "ran 3.5 km" and a price pass."""
    assert not holds_link("You ran 3.5 km and paid $3.50 for the shoes.")


def test_a_version_isnt_a_link():
    """Check "Python 3.12" and longer versions pass."""
    assert not holds_link("You moved to Python 3.12, then 3.12.1, and tried version 1.2.3.4.")


def test_a_file_name_isnt_a_link():
    """Check "notes.md" and other file names pass, dotted names like Node.js included."""
    assert not holds_link("You edited notes.md and daily_update.py, then read the Node.js docs.")


def test_a_time_isnt_a_link():
    """Check "at 9.30" and a.m. and p.m. pass."""
    assert not holds_link("You got up at 9.30 and stopped at 5 p.m., after a 7 a.m. start.")


def test_an_abbreviation_isnt_a_link():
    """Check "e.g. the gym", "i.e." and "U.S." pass."""
    assert not holds_link("You went somewhere active, e.g. the gym, i.e. not the pool, in the U.S.")


def test_a_sentence_ending_in_a_word_and_a_capital_with_no_space_isnt_a_link():
    """Check "the gym.In the evening" passes."""
    assert not holds_link("You went to the gym.In the evening you read, then ran.Later you slept.")


def test_a_router_address_with_no_path_isnt_a_link():
    """Check an IP address with no path passes, since only an address with a path is fetched."""
    assert not holds_link("You set the router to 192.168.1.1 and rebooted it.")
