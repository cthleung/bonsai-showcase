"""Check what the loader scrubs from a link, a title and a search term, and what it counts."""
from __future__ import annotations

import json

from ingest.scrub import LINK_LOGIN_MARKER, ONE_TIME_CODE_MARKER
from tests.ingest.chrome_history.history_files import MadeVisit, chrome_time
from tests.ingest.chrome_history.load_scene import visit_key

TIME = "2026-12-01 03:30:00"
# Made-up logins. Each has a letter and a digit in it, and none is a real value.
RESET_TOKEN = "Zq3mWk9RtXb2Lc8VnHd5Pj1S"
SESSION_VALUE = "sess8Kd2Qm5Lw9Xz3Bn6Tc1R"
ONE_TIME_CODE = "839201"
PASSWORD_LIKE = "sk-" + "Nm4Qx8Lw2Kd9Zb5Tc3Vp6Yr1"
FOREIGN_PASSWORD = "Hq9Zt3Wm5Lx2"
ALL_SECRETS = (RESET_TOKEN, SESSION_VALUE, ONE_TIME_CODE, PASSWORD_LIKE, FOREIGN_PASSWORD)


def read_whole_rows(loading) -> str:
    """Return every stored row as one string, so a search covers every column and the extra."""
    return json.dumps([list(row) for row in loading.read_items()], ensure_ascii=False)


def test_a_reset_link_a_session_link_a_code_title_and_a_search_term_leave_no_secret_behind(loading):
    """Check the stored rows hold none of the made-up logins, and hold the markers instead."""
    loading.add_copy("2026-12-02", [
        MadeVisit(chrome_time(TIME), f"https://example.test/reset/{RESET_TOKEN}/", "Reset it"),
        MadeVisit(chrome_time(TIME) + 1, f"https://example.test/app?sessionid={SESSION_VALUE}&p=2",
                  "App"),
        MadeVisit(chrome_time(TIME) + 2, "https://example.test/mail",
                  f"Your verification code is {ONE_TIME_CODE}"),
        MadeVisit(chrome_time(TIME) + 3, "https://search.example.test/s?q=vpn", "vpn",
                  term=f"best vpn {PASSWORD_LIKE}"),
        MadeVisit(chrome_time(TIME) + 4, f"https://me:{FOREIGN_PASSWORD}@example.test/files",
                  "Files")])
    loading.load()
    stored = read_whole_rows(loading)
    assert not [secret for secret in ALL_SECRETS if secret in stored]
    assert LINK_LOGIN_MARKER in stored and ONE_TIME_CODE_MARKER in stored


def test_the_rest_of_the_link_and_the_ordinary_title_stay_as_they_were(loading):
    """Check the scrub redacts a value and nothing else, so the page is still findable."""
    link = f"https://example.test/app?sessionid={SESSION_VALUE}&page=2"
    loading.add_copy("2026-12-02", [MadeVisit(chrome_time(TIME), link, "Dashboard - Example")])
    loading.load()
    row, = loading.read_items()
    assert row["opener"] == f"https://example.test/app?sessionid={LINK_LOGIN_MARKER}&page=2"
    assert row["title"] == "Dashboard - Example"


def test_key_shaped_left_counts_a_value_kept_where_a_login_could_be(loading):
    """Check `code=python` is kept and counted once, in the link and again in a title's link."""
    loading.add_copy("2026-12-02", [
        MadeVisit(chrome_time(TIME), "https://example.test/x?code=python", "Plain"),
        MadeVisit(chrome_time(TIME) + 1, "https://example.test/y", "See https://other.test/?code=java")])
    result = loading.load()
    assert result.report.key_shaped_left == 2
    assert result.lines[-1] == "values kept in places a login could be: 2"


def test_a_link_in_a_title_that_the_scrub_cant_read_is_counted_too(loading):
    """Check a broken address inside a title adds one to key_shaped_left and the visit is kept."""
    loading.add_copy("2026-12-02", [
        MadeVisit(chrome_time(TIME), "https://example.test/", "Docs at http://[::1/path")])
    result = loading.load()
    assert result.report.key_shaped_left == 1
    assert result.report.items_added == 1


def test_a_visit_that_is_not_written_adds_nothing_to_key_shaped_left(loading):
    """Check a stored visit seen again isn't scrubbed or counted a second time."""
    loading.add_copy("2026-12-02", [MadeVisit(chrome_time(TIME), "https://example.test/x?code=python")])
    loading.load()
    loading.add_copy("2026-12-03", [MadeVisit(chrome_time(TIME), "https://example.test/x?code=python")])
    assert loading.load().report.key_shaped_left == 0


def test_the_search_term_is_scrubbed_like_a_title_and_kept_in_the_extra(loading):
    """Check the term that is stored is the scrubbed one."""
    term = f"how to log in {PASSWORD_LIKE}"
    visit = MadeVisit(chrome_time(TIME), "https://search.example.test/s", "Search", term=term)
    loading.add_copy("2026-12-02", [visit])
    loading.load()
    stored = loading.read_extra(visit_key(chrome_time(TIME)))["search_term"]
    assert stored.startswith("how to log in ") and PASSWORD_LIKE not in stored


def read_scrub_line(result) -> str:
    """Return the log line with the scrub's six counts."""
    return next(line for line in result.lines if line.startswith("scrub kept: "))


def test_each_of_the_six_counts_lands_in_its_own_place_in_the_scrub_line(loading):
    """Check a run under another name and a run in plain text are counted in their own fields."""
    key_shaped = "aB3dE5gH7jK9mN1pQ3sT5vW7y"
    loading.add_copy("2026-12-02", [
        MadeVisit(chrome_time(TIME), f"https://example.test/x?zz={key_shaped}", "Plain"),
        MadeVisit(chrome_time(TIME) + 1, f"https://example.test/z?yy={key_shaped}", "Also plain"),
        MadeVisit(chrome_time(TIME) + 2, "https://example.test/y", f"notes on {key_shaped}")])
    assert read_scrub_line(loading.load()) == (
        "scrub kept: 0 short or plain under a login name, 0 under a name that is only sometimes "
        "a login, 0 after a login word in a path, 2 long runs under other names, 1 long runs "
        "elsewhere, 0 links it couldn't read")


def test_the_scrub_counts_come_from_the_scrubbed_text_and_not_the_raw_one(loading):
    """Check a key the scrub redacts adds nothing to the count of long runs in plain text."""
    token = "ghp_" + "a1" * 18
    loading.add_copy("2026-12-02", [MadeVisit(chrome_time(TIME), "https://example.test/",
                                              f"token {token} here")])
    assert ", 0 long runs elsewhere, " in read_scrub_line(loading.load())
