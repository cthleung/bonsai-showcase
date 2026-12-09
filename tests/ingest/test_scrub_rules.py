"""Check each link rule of ingest/scrub.py at its edges: names, values, path words and nesting.

Each table row sits on one side of one boundary, so a rule that moves a limit by one fails a row.
Every value is made up and built at run time, and each call passes its own `secrets` mapping.
"""
from __future__ import annotations

from urllib.parse import quote

import pytest

import ingest.scrub
from ingest.scrub import (
    KeptSpan,
    LinkReading,
    count_link_leftovers,
    find_password_span,
    has_file_extension,
    is_wordy,
    join_readings,
    join_spans,
    scrub_link,
)
from tests.ingest.scrub_made_up import (
    ALWAYS_LOGIN_NAMES,
    COUNTED,
    CURSOR_NAME_WORDS,
    FLAG_WORDS,
    HOST,
    KEPT,
    MARK,
    ORDINARY_NAME_WORDS,
    PATH_WORDS,
    REDACTED,
    SOMETIMES_LOGIN_NAMES,
    TICKET_WORDS,
    TOKEN,
    TRACKING_NAMES,
    UNCOUNTED_NAMES,
    UUID,
    find_outcome,
    make_leftovers,
    make_query_link,
)

FOUR_CHARACTERS = "a1B2"


def find_place_outcome(link: str) -> str:
    """Return how scrub_link treats a link: redacted, kept and counted in a place, or kept.

    A link counts when count_link_leftovers finds a kept value under a login name or after a path
    word.
    """
    return find_outcome(scrub_link(link, {}) != link, count_link_leftovers(link),
                        only_places=True)


def count_kept_values(link: str) -> int:
    """Return how many kept values count_link_leftovers finds in a link."""
    return count_link_leftovers(link).in_login_places


# --- the two tiers of names ----------------------------------------------------------------------

ALWAYS_VALUE_ROWS = [
    pytest.param("abcd", REDACTED, id="four characters"),
    pytest.param("abc", COUNTED, id="three characters"),
    pytest.param("%61%62%63%64", REDACTED, id="four characters once decoded"),
    pytest.param("%61%62%63", COUNTED, id="three characters once decoded"),
    pytest.param("", KEPT, id="empty"),
    pytest.param("[REDACTED:SOMETHING]", KEPT, id="a marker"),
    pytest.param("[REDACTED:ONE][REDACTED:TWO]", KEPT, id="two markers in a row"),
    pytest.param("ab[REDACTED:SOMETHING]", REDACTED, id="a marker with more after it"),
]


@pytest.mark.parametrize(("value", "expected"), ALWAYS_VALUE_ROWS)
def test_a_value_under_an_always_name_goes_from_four_characters(value, expected):
    """Redact a value of 4 characters or more, count a shorter one, and skip a marker."""
    assert find_place_outcome(make_query_link("token", value)) == expected


@pytest.mark.parametrize("name", ALWAYS_LOGIN_NAMES)
def test_every_always_name_redacts_a_short_value(name):
    """Redact a 4 character value under each name that is a login nearly every time."""
    for spelling in (name, f"x_{name}", f"x-{name}"):
        link = make_query_link(spelling, FOUR_CHARACTERS)
        assert scrub_link(link, {}) == make_query_link(spelling, MARK)


SOMETIMES_VALUE_ROWS = [
    pytest.param("123456", REDACTED, id="six digits"),
    pytest.param("1234567", REDACTED, id="seven digits"),
    pytest.param("12345678", REDACTED, id="eight digits"),
    pytest.param("12345", COUNTED, id="five digits"),
    pytest.param("123456789", COUNTED, id="nine digits"),
    pytest.param("%31%32%33%34%35%36", REDACTED, id="six digits once decoded"),
    pytest.param("a1" * 8, REDACTED, id="16 characters with a digit"),
    pytest.param("a1" * 7 + "b", COUNTED, id="15 characters with a digit"),
    pytest.param("Ab" * 8, REDACTED, id="16 characters in both cases"),
    pytest.param("ab" * 8, COUNTED, id="16 lower-case letters"),
    pytest.param("AB" * 8, COUNTED, id="16 upper-case letters"),
    pytest.param("ab12/cd34.ef56~gh78+ij90=kl12", REDACTED, id="slash, dot, tilde, plus, equals"),
    pytest.param("ab12cd34ef56gh78i!j", COUNTED, id="a character a token doesn't have"),
    pytest.param("ab12cd34ef56gh78i%20j", COUNTED, id="a space inside"),
    pytest.param("lecture-series-a1b2-c3d4", REDACTED, id="two words and two codes"),
    pytest.param("introduction-lecture1", REDACTED, id="two hyphen parts"),
    pytest.param("lectureseries-2024", REDACTED, id="a word and a year are two parts"),
    pytest.param("a-b-c-d-e-f-g1h2i3j4k5", REDACTED, id="single letters are no words"),
    pytest.param("intro-to-rust-2024", COUNTED, id="words and a year"),
    pytest.param("aa-bb-2024-2025-2026-xx1y2z3w", COUNTED, id="digit parts count for neither side"),
    pytest.param("abcdefab-abcd-abcd-abcd-abcdefab1234", REDACTED, id="a UUID is never a title"),
    pytest.param("keynote-day1", COUNTED, id="a short title"),
    pytest.param("[REDACTED:SOMETHING]", KEPT, id="a marker"),
    pytest.param("", KEPT, id="empty"),
]


@pytest.mark.parametrize(("value", "expected"), SOMETIMES_VALUE_ROWS)
def test_a_value_under_a_sometimes_name_goes_only_when_it_looks_like_a_login(value, expected):
    """Redact 6 to 8 digits or a long token, count what else a sometimes name keeps."""
    assert find_place_outcome(make_query_link("code", value)) == expected


@pytest.mark.parametrize("name", SOMETIMES_LOGIN_NAMES)
def test_every_sometimes_name_follows_the_same_value_rule(name):
    """Redact a code or a token under each sometimes name, and keep and count a word."""
    assert scrub_link(make_query_link(name, "482910"), {}) == make_query_link(name, MARK)
    assert scrub_link(make_query_link(f"x_{name}", TOKEN), {}) == make_query_link(f"x_{name}", MARK)
    assert scrub_link(make_query_link(f"x-{name}", TOKEN), {}) == make_query_link(f"x-{name}", MARK)
    assert find_place_outcome(make_query_link(name, "python")) == COUNTED


@pytest.mark.parametrize("word", ORDINARY_NAME_WORDS)
def test_an_ordinary_word_before_a_sometimes_name_makes_it_no_login(word):
    """Keep a value and not count it when the name is `<ordinary word>_code` or its kin."""
    for name in (f"{word}_code", f"{word}-key", f"{word}Session", f"{word}_sid"):
        link = make_query_link(name, "482910")
        assert scrub_link(link, {}) == link
        assert count_kept_values(link) == 0


@pytest.mark.parametrize("name", ["words_token", "sort_secret", "error-password", "lang_pass"])
def test_an_ordinary_word_before_an_always_name_changes_nothing(name):
    """Redact an always name even after an ordinary word, because it's still a login."""
    assert scrub_link(make_query_link(name, TOKEN), {}) == make_query_link(name, MARK)


@pytest.mark.parametrize("flag", FLAG_WORDS)
def test_a_flag_word_is_kept_and_not_counted_under_any_name(flag):
    """Keep `true`, `off` and the like under each tier of name, in three cases, uncounted."""
    for name in ("token", "x_password", "otp", "sig", "code", "x_key", "ticket", "pin"):
        for spelling in (flag, flag.upper(), flag.capitalize()):
            link = make_query_link(name, spelling)
            assert scrub_link(link, {}) == link
            assert count_link_leftovers(link) == make_leftovers()


def test_a_flag_word_with_more_in_the_value_is_not_a_flag():
    """Redact a value that only starts with a flag word, or a flag word and a token."""
    for value in ("true1", "falsey", f"on{TOKEN}", "no-more"):
        assert scrub_link(make_query_link("token", value), {}) == make_query_link("token", MARK)


@pytest.mark.parametrize("word", CURSOR_NAME_WORDS)
def test_a_page_cursor_word_before_an_always_name_makes_it_ordinary(word):
    """Keep the value of `pageToken`, `next_token` and the like, and count nothing."""
    for name in (f"{word}Token", f"{word}_token", f"{word}-secret", f"x_{word}_sig"):
        link = make_query_link(name, "CAoQAAx9")
        assert scrub_link(link, {}) == link
        assert count_link_leftovers(link) == make_leftovers()


def test_a_name_with_no_cursor_word_before_it_is_still_a_login():
    """Redact a `token` name after a word that only starts like a cursor word."""
    for name in ("token", "x_token", "pageless_token", "nextpage_token", "my-resume2_token"):
        link = make_query_link(name, "CAoQAAx9")
        assert scrub_link(link, {}) == make_query_link(name, MARK)


WORD_VALUE_ROWS = [
    pytest.param("auth", "google", COUNTED, id="auth and a word"),
    pytest.param("auth", "saml", COUNTED, id="auth and a short word"),
    pytest.param("x_auth", "google", COUNTED, id="a name that ends in auth"),
    pytest.param("season_pass", "gold", COUNTED, id="a name that ends in pass"),
    pytest.param("season_pass", "%67%6F%6C%64", COUNTED, id="a word written in percent signs"),
    pytest.param("seasonPass", "gold", COUNTED, id="a ticket word in camel case"),
    pytest.param("SKI-PASS", "gold", COUNTED, id="a ticket word with a hyphen, in capitals"),
    pytest.param("pass", "gold", REDACTED, id="pass and a word"),
    pytest.param("pass", "letmein", REDACTED, id="pass and a common password"),
    pytest.param("user_pass", "sunshine", REDACTED, id="a user pass"),
    pytest.param("db_pass", "hunter", REDACTED, id="a database pass"),
    pytest.param("my_season_pass", "gold", REDACTED, id="a ticket word that is not the first"),
    pytest.param("seasons_pass", "gold", REDACTED, id="a word that only starts like a ticket word"),
    pytest.param("guest_pass", "letmein", REDACTED, id="a guest pass is a guest password"),
    pytest.param("guestPass", "gold", REDACTED, id="a guest pass in camel case"),
    pytest.param("pass", "%67%6F%6C%64", REDACTED, id="pass and a word written in percent signs"),
    pytest.param("auth", "Google", REDACTED, id="a capital letter"),
    pytest.param("season_pass", "Gold", REDACTED, id="a capital letter under a ticket pass"),
    pytest.param("season_pass", "gold1", REDACTED, id="a digit under a ticket pass"),
    pytest.param("pass", "gold1", REDACTED, id="a digit"),
    pytest.param("pass", "gold-silver", REDACTED, id="a hyphen"),
    pytest.param("auth", "go_ogle", REDACTED, id="an underscore"),
    pytest.param("password", "hunter", REDACTED, id="password with a word"),
    pytest.param("token", "google", REDACTED, id="token with a word"),
    pytest.param("passcode", "gold", REDACTED, id="passcode with a word"),
    pytest.param("auth_key", "google", REDACTED, id="auth_key with a word"),
    pytest.param("authkey", "google", REDACTED, id="authkey with a word"),
    pytest.param("x_authtoken", "google", REDACTED, id="authtoken with a word"),
]


@pytest.mark.parametrize(("name", "value", "expected"), WORD_VALUE_ROWS)
def test_a_plain_word_under_auth_or_pass_is_kept_and_counted(name, value, expected):
    """Count `auth=google` and `season_pass=gold`, and redact any other value under a name."""
    link = make_query_link(name, value)
    assert find_place_outcome(link) == expected
    if expected == COUNTED:
        assert count_link_leftovers(link) == make_leftovers(short_under_always=1)


@pytest.mark.parametrize("word", TICKET_WORDS)
def test_a_plain_word_under_a_ticket_pass_is_kept_and_counted_and_under_any_other_pass_is_not(word):
    """Keep `ski_pass=gold` and its kind, and redact the same word under `word_pass`."""
    kept = make_query_link(f"{word}_pass", "gold")
    assert scrub_link(kept, {}) == kept
    assert count_link_leftovers(kept) == make_leftovers(short_under_always=1)
    assert scrub_link(make_query_link(f"x_{word}_pass", "gold"), {}) == (
        make_query_link(f"x_{word}_pass", MARK))
    for other in ("token", "password", "secret", "passcode"):
        assert scrub_link(make_query_link(f"{word}_{other}", "gold"), {}) == (
            make_query_link(f"{word}_{other}", MARK))


@pytest.mark.parametrize("name", TRACKING_NAMES + ("utm_source", "UTM_Campaign", "utm_x"))
def test_a_long_value_under_a_tracking_name_is_counted_nowhere(name):
    """Keep a long ad or search id and count it in no field, so no dry run shows it."""
    link = make_query_link(name, TOKEN * 2)
    assert scrub_link(link, {}) == link
    assert count_link_leftovers(link) == make_leftovers()


def test_a_tracking_name_is_read_after_percent_decoding():
    """Count nothing for a long value under `fbclid` written with an encoded letter."""
    link = make_query_link("%66bclid", TOKEN * 2)
    assert count_link_leftovers(link) == make_leftovers()


def test_a_long_value_under_any_other_name_is_counted_in_other_values():
    """Count a long value under a name that is no tracking name, `utm` without `_` included."""
    for name in ("utm", "utmx", "x_ved", "fbclids", "q", "my_utm_source"):
        link = make_query_link(name, TOKEN * 2)
        assert scrub_link(link, {}) == link
        assert count_link_leftovers(link) == make_leftovers(in_other_values=1)
    assert count_link_leftovers(make_query_link("q", "a1B2c3")) == make_leftovers()


@pytest.mark.parametrize("name", UNCOUNTED_NAMES)
def test_a_long_value_under_a_state_a_nonce_a_list_or_an_id_is_counted_nowhere(name):
    """Count nothing for a long value under a name that holds a state, a number, a list or an id."""
    link = make_query_link(name, TOKEN * 2)
    assert scrub_link(link, {}) == link
    assert count_link_leftovers(link) == make_leftovers()


@pytest.mark.parametrize("name", ["assessment_id", "sessions_id", "mySessionKind_id", "usess_id",
                                  "SessX_Id", "my-sess-x-id"])
def test_a_name_with_sess_in_it_is_never_counted_nowhere(name):
    """Count a long value under a name with `sess` in it, even when it ends in `_id`."""
    link = make_query_link(name, TOKEN * 2)
    assert scrub_link(link, {}) == link
    assert count_link_leftovers(link) == make_leftovers(in_other_values=1)


@pytest.mark.parametrize("name", ["session_id", "SessionId", "sess_id", "my_session_id"])
def test_a_session_id_is_asked_as_a_login_before_the_counted_nowhere_list(name):
    """Redact a session id, which ends in `_id` or `Id` and is still a login."""
    link = make_query_link(name, TOKEN * 2)
    assert scrub_link(link, {}) == make_query_link(name, MARK)


SEPARATED_ALWAYS_NAMES = ["pass_word", "pass-word", "passWord", "pass_code", "pass-code",
                          "oob_code", "auth_key", "auth-key", "authKey", "client_secret",
                          "app-secret", "access_token", "authToken", "api_key", "api-key",
                          "apiKey", "j_session_id", "php_sess_id", "asp_session_id", "SESS_ID"]


@pytest.mark.parametrize("name", SEPARATED_ALWAYS_NAMES)
def test_an_always_name_is_read_with_its_separators_taken_out(name):
    """Redact a 4 character value under an always name written with `_`, `-` or camel case."""
    assert scrub_link(make_query_link(name, FOUR_CHARACTERS), {}) == (
        make_query_link(name, MARK))


@pytest.mark.parametrize("name", ["auth_id", "token_id", "secret_id", "api_key_id",
                                  "refreshTokenId", "sso_id", "login_id", "access_key_id",
                                  "password_id", "my_auth_id"])
def test_an_id_that_names_a_login_word_is_no_login(name):
    """Keep a value under `auth_id` and the like, which no always name matches."""
    link = make_query_link(name, FOUR_CHARACTERS)
    assert scrub_link(link, {}) == link


class CountingNames(tuple):
    """Count how many times a name is looked up in the tuple, since a clock proves nothing."""

    lookups = 0

    def __contains__(self, item):
        """Count the lookup and answer it."""
        type(self).lookups += 1
        return super().__contains__(item)


def test_finding_an_always_name_looks_at_the_end_of_the_name_only(monkeypatch):
    """Join the last words of a name no further than the longest always name.

    The joining stops once the text is longer than the longest always name, so a name of 100,000
    words costs no more lookups than a short one.
    """
    monkeypatch.setattr(ingest.scrub, "ALWAYS_LOGIN_NAMES",
                        CountingNames(ingest.scrub.ALWAYS_LOGIN_NAMES))
    words = ["a"] * 100_000
    CountingNames.lookups = 0
    assert ingest.scrub.find_always_name(words) is None
    assert CountingNames.lookups <= ingest.scrub.MAX_ALWAYS_NAME_LENGTH + 1
    assert ingest.scrub.find_always_name(["a"] * 100_000 + ["session", "id"]) == "sessionid"
    assert ingest.scrub.find_always_name(["x" * 100_000]) is None


def test_a_name_that_only_looks_like_an_id_or_a_state_name_is_still_counted():
    """Count a long value under `grid`, `userID`, `states` and the like, which are none of those."""
    for name in ("grid", "userID", "uid", "idx", "identity", "states", "lists", "nonces",
                 "my_state_x", "x_list_y"):
        link = make_query_link(name, TOKEN * 2)
        assert count_link_leftovers(link) == make_leftovers(in_other_values=1), name


def test_a_path_to_a_file_under_a_sometimes_name_is_kept_and_counted():
    """Keep a value with a slash that ends in a file extension, and redact the rest."""
    for value in ("uploads/2025/holiday-photo.jpg", "a1/b2/c3d4e5f6g7h8i9.png",
                  "a/b/c1d2e3f4g5.py"):
        link = make_query_link("key", value)
        assert scrub_link(link, {}) == link
        assert count_link_leftovers(link) == make_leftovers(under_sometimes=1)
    for value in ("ab12/cd34/ef56gh78.ij901234", "a/b/c1d2e3f4g5h6i7j8k9", "ab12cd34ef56gh78ij.pdf",
                  "a1/b2/c3d4e5f6g7h8i9.c"):
        link = make_query_link("key", value)
        assert scrub_link(link, {}) == make_query_link("key", MARK)


NAME_SPELLING_ROWS = [
    pytest.param("accessToken", REDACTED, id="camel case"),
    pytest.param("AccessToken", REDACTED, id="pascal case"),
    pytest.param("clientSecret", REDACTED, id="client secret"),
    pytest.param("oobCode", REDACTED, id="oob code"),
    pytest.param("X-Sign-Security-Token", REDACTED, id="hyphen words"),
    pytest.param("APIKey", REDACTED, id="upper-case run"),
    pytest.param("apiKey", REDACTED, id="api key in camel case"),
    pytest.param("api-key", REDACTED, id="api key with a hyphen"),
    pytest.param("TOKEN", REDACTED, id="upper case"),
    pytest.param("%74oken", REDACTED, id="percent-encoded"),
    pytest.param("oauth2Token", REDACTED, id="a digit before the capital"),
    pytest.param("APIToken", REDACTED, id="a run of capitals and a capitalized word"),
    pytest.param("IDToken", REDACTED, id="two capitals and a capitalized word"),
    pytest.param("OAuthToken", REDACTED, id="a capital, a word and another word"),
    pytest.param("APIKEY", REDACTED, id="a run of capitals alone"),
    pytest.param("accesstoken", REDACTED, id="access token in one word"),
    pytest.param("nextPageToken", KEPT, id="a cursor word in camel case"),
    pytest.param("NextPageToken", KEPT, id="a cursor word in pascal case"),
    pytest.param("sync-token", KEPT, id="a cursor word with a hyphen"),
    pytest.param("cursorToken", KEPT, id="cursor"),
    pytest.param("resumeToken", KEPT, id="resume"),
    pytest.param("continuationToken", KEPT, id="continuation"),
    pytest.param("promoCode", KEPT, id="an ordinary word in camel case"),
    pytest.param("utm_promo_code", KEPT, id="an ordinary word after another word"),
    pytest.param("promo-sort-key", KEPT, id="two ordinary words"),
    pytest.param("sessionID", REDACTED, id="a session id in capitals"),
    pytest.param("session_id", REDACTED, id="a session id with an underscore"),
    pytest.param("session-id", REDACTED, id="a session id with a hyphen"),
    pytest.param("sessionId", REDACTED, id="a session id in camel case"),
    pytest.param("SessionId", REDACTED, id="a session id in pascal case"),
    pytest.param("SESSION_ID", REDACTED, id="a session id in upper case"),
    pytest.param("ASP.NET_SessionId", REDACTED, id="the ASP.NET session cookie"),
    pytest.param("sessId", REDACTED, id="a short session id"),
    pytest.param("PHPSESSID", REDACTED, id="the PHP session cookie"),
    pytest.param("ASPSESSIONID", REDACTED, id="the old ASP session cookie"),
    pytest.param("JSESSIONID", REDACTED, id="the Java session cookie"),
    pytest.param("pass_word", REDACTED, id="a password split by an underscore"),
    pytest.param("api_key", REDACTED, id="an api key with an underscore"),
    pytest.param("X-Api_Key", REDACTED, id="an api key with a hyphen and an underscore"),
    pytest.param("token_id", KEPT, id="an id after a login word"),
    pytest.param("tokenid", KEPT, id="a login word and an id with no separator"),
    pytest.param("sessions", KEPT, id="a longer word than session"),
    pytest.param("tokens", KEPT, id="a longer word"),
    pytest.param("mytoken", KEPT, id="no separator"),
    pytest.param("token_hint", KEPT, id="the login word first"),
    pytest.param("auth[token]", REDACTED, id="brackets"),
    pytest.param("user%5Breset_password_token%5D", REDACTED, id="encoded brackets"),
    pytest.param("a[b][token]", REDACTED, id="two brackets"),
    pytest.param("token[]", REDACTED, id="empty brackets"),
    pytest.param("token[0]", REDACTED, id="a number in brackets"),
    pytest.param("token[1][2]", REDACTED, id="two numbers in brackets"),
    pytest.param("a[token][]", REDACTED, id="a name then empty brackets"),
    pytest.param("[token]", REDACTED, id="only brackets"),
    pytest.param("token]", KEPT, id="a closing bracket alone"),
    pytest.param("a[b]", KEPT, id="brackets round another word"),
    pytest.param("+token", KEPT, id="a plus in front"),
    pytest.param("", KEPT, id="no name"),
]


@pytest.mark.parametrize(("name", "expected"), NAME_SPELLING_ROWS)
def test_a_name_is_read_in_other_spellings(name, expected):
    """Redact a login named in camel case, in brackets or encoded, and keep an ordinary name."""
    link = make_query_link(name, TOKEN)
    assert (scrub_link(link, {}) != link) == (expected == REDACTED)


# --- the path -----------------------------------------------------------------------------------

@pytest.mark.parametrize("word", PATH_WORDS)
def test_every_path_word_redacts_the_segment_after_it(word):
    """Redact a long random segment after each login page word, in three cases of the word."""
    for segment in (word, word.upper(), word.capitalize()):
        link = f"{HOST}/{segment}/{TOKEN}/end"
        assert scrub_link(link, {}) == f"{HOST}/{segment}/{MARK}/end"


@pytest.mark.parametrize("word", PATH_WORDS)
def test_a_path_word_in_a_longer_segment_keeps_and_counts_the_segment_after_it(word):
    """Keep a token after a word at the start or end of a segment, and count it after a word."""
    for segment in (f"{word}-help", f"{word}_help", f"my-{word}", f"my_{word}", f"{word}page"):
        link = f"{HOST}/{segment}/{TOKEN}/end"
        assert scrub_link(link, {}) == link
        assert count_link_leftovers(link) == make_leftovers(after_path_word=1)


EITHER_ORDER_PAIRS = (("verify", "account"), ("confirm", "account"), ("activate", "account"),
                      ("magic", "login"), ("login", "link"), ("confirm", "registration"),
                      ("email", "verification"))
LOGIN_PAGE_PAIRS = [f"{first}{separator}{second}" for separator in "-_" for first, second in
                    (("reset", "password"), ("password", "reset"), ("verify", "email"),
                     ("confirm", "email"), ("magic", "link")) + EITHER_ORDER_PAIRS
                    + tuple((second, first) for first, second in EITHER_ORDER_PAIRS)]
RUN_TOGETHER_PAIRS = ["resetpassword", "verifyemail", "confirmemail"]


@pytest.mark.parametrize("pair", LOGIN_PAGE_PAIRS)
def test_a_pair_of_words_people_write_for_a_login_page_redacts_like_one_word(pair):
    """Redact the segment after `reset-password`, `verify_email` and the other pairs."""
    for segment in (pair, pair.upper()):
        link = f"{HOST}/{segment}/{TOKEN}/end"
        assert scrub_link(link, {}) == f"{HOST}/{segment}/{MARK}/end"


def test_the_pairs_are_five_and_seven_in_both_orders_each_with_two_separators():
    """Hold the list of pairs at 38, so a pair that goes missing fails here and not by chance."""
    assert len(LOGIN_PAGE_PAIRS) == len(set(LOGIN_PAGE_PAIRS)) == 38


@pytest.mark.parametrize("segment", RUN_TOGETHER_PAIRS)
def test_a_pair_written_as_one_word_redacts_like_the_pair(segment):
    """Redact the segment after `resetpassword`, `verifyemail` and `confirmemail`."""
    for spelling in (segment, segment.upper(), segment.capitalize()):
        link = f"{HOST}/{spelling}/{TOKEN}/end"
        assert scrub_link(link, {}) == f"{HOST}/{spelling}/{MARK}/end"


@pytest.mark.parametrize("segment", ["reset-account", "verify-phone", "magic-the-gathering",
                                     "login-with-email", "email-verify", "reset-password-help",
                                     "my-password-reset", "loginwithemail", "confirm-emails",
                                     "invitation", "invitation-code", "team_invitation",
                                     "resetpasswords", "verify-accounts"])
def test_a_longer_segment_than_the_pairs_is_only_a_weak_path_word(segment):
    """Keep and count the segment after a word that is not one of the pairs."""
    link = f"{HOST}/{segment}/{TOKEN}"
    assert scrub_link(link, {}) == link
    assert count_link_leftovers(link) == make_leftovers(after_path_word=1)


def test_a_weak_path_word_still_keeps_a_short_segment_out_of_the_count():
    """Count nothing after a weak word when the segment is short or has no digit."""
    for segment in ("short1", "abcdefghijklmnopqrst", "abc"):
        link = f"{HOST}/magic-the-gathering/{segment}"
        assert count_link_leftovers(link) == make_leftovers()


@pytest.mark.parametrize("segment", ["preset", "resetting", "mylogin", "login2", "magical",
                                     "reset.html", "my-reset-page", "x"])
def test_a_word_inside_another_word_is_no_path_word(segment):
    """Keep the segment after a word that only has a login page word inside it."""
    link = f"{HOST}/{segment}/{TOKEN}"
    assert scrub_link(link, {}) == link


def test_an_encoded_path_word_counts():
    """Read a path word after percent-decoding and in lower case."""
    assert scrub_link(f"{HOST}/%72eset/{TOKEN}", {}) == f"{HOST}/%72eset/{MARK}"
    assert scrub_link(f"{HOST}/RESET/{TOKEN}", {}) == f"{HOST}/RESET/{MARK}"


ID_THEN_TOKEN_ROWS = [
    pytest.param("abcdefg1", REDACTED, id="an id of 8 characters"),
    pytest.param("abcdefg12", KEPT, id="an id of 9 characters"),
    pytest.param("%61%62%63%64%65%66%67%31", REDACTED, id="an id of 8 once decoded"),
    pytest.param("MQ", REDACTED, id="a short id"),
    pytest.param("a", REDACTED, id="a one character id"),
    pytest.param("7123456789012", REDACTED, id="13 digits"),
    pytest.param("1" * 200, REDACTED, id="200 digits"),
    pytest.param("%31%32%33%34%35%36%37%38%39%30", REDACTED, id="ten digits once decoded"),
    pytest.param("71234567890a", KEPT, id="digits and a letter, longer than 8"),
    pytest.param("１２３４５６７８９０", REDACTED, id="full-width digits are digits too"),
]


@pytest.mark.parametrize(("identifier", "expected"), ID_THEN_TOKEN_ROWS)
def test_a_token_after_an_id_is_found(identifier, expected):
    """Look past an id of 8 characters or fewer or of digits alone, and stop at a longer one."""
    link = f"{HOST}/account/reset/{identifier}/{TOKEN}/"
    assert (scrub_link(link, {}) != link) == (expected == REDACTED)


TENANT_ROWS = [
    pytest.param("login", COUNTED, id="login"),
    pytest.param("signin", COUNTED, id="signin"),
    pytest.param("LOGIN", COUNTED, id="login in capitals"),
    pytest.param("sign-in", REDACTED, id="sign-in is not one of the two"),
    pytest.param("reset", REDACTED, id="reset"),
    pytest.param("verify", REDACTED, id="verify"),
    pytest.param("confirm", REDACTED, id="confirm"),
    pytest.param("magic", REDACTED, id="magic"),
    pytest.param("activate", REDACTED, id="activate"),
    pytest.param("invite", REDACTED, id="invite"),
    pytest.param("invitations", REDACTED, id="invitations"),
]


@pytest.mark.parametrize(("word", "expected"), TENANT_ROWS)
def test_a_uuid_after_login_or_signin_is_a_tenant_id_and_after_other_words_a_token(word, expected):
    """Keep and count a UUID after `login` or `signin`, and redact one after the other words."""
    for uuid in (UUID, UUID.upper()):
        assert find_place_outcome(f"{HOST}/{word}/{uuid}") == expected


def test_a_page_word_written_with_an_encoded_letter_still_takes_a_tenant_id():
    """Read `%6Cogin` as `login` before deciding that a UUID after it is a tenant id."""
    assert find_place_outcome(f"{HOST}/%6Cogin/{UUID}") == COUNTED


def test_a_token_that_is_not_a_uuid_after_login_is_redacted():
    """Redact a 32 digit hex token after `login`, which is no UUID."""
    assert scrub_link(f"{HOST}/login/{UUID.replace('-', '')}", {}) == f"{HOST}/login/{MARK}"
    assert scrub_link(f"{HOST}/login/{UUID}-1", {}) == f"{HOST}/login/{MARK}"


def test_the_segment_right_after_the_word_and_the_one_after_it_are_both_read():
    """Redact each long segment after a short one, and no segment further out."""
    link = f"{HOST}/reset/{TOKEN}/{TOKEN}/{TOKEN}"
    assert scrub_link(link, {}) == f"{HOST}/reset/{MARK}/{TOKEN}/{TOKEN}"
    repeated = f"{HOST}/reset/reset/{TOKEN}"
    assert scrub_link(repeated, {}) == f"{HOST}/reset/reset/{MARK}"
    far = f"{HOST}/reset/MQ/ab/{TOKEN}"
    assert scrub_link(far, {}) == far


SEGMENT_ROWS = [
    pytest.param("fact-check-2024-election-claims", COUNTED, id="a title with a year"),
    pytest.param("order-2024-12-08-confirmation", COUNTED, id="a title with a date"),
    pytest.param("this-is-a-long-page-title-2", COUNTED, id="a title with a digit"),
    pytest.param("photo-2024-IMG-abcdefgh.jpg", COUNTED, id="a file name"),
    pytest.param(f"{TOKEN}.pdf", COUNTED, id="a token with a 3 letter extension"),
    pytest.param(f"{TOKEN}.html", COUNTED, id="a token with a 4 letter extension"),
    pytest.param(f"{TOKEN}.py", COUNTED, id="a token with a 2 letter extension"),
    pytest.param(f"{TOKEN}.c", REDACTED, id="a 1 letter extension"),
    pytest.param(f"{TOKEN}.abcde", REDACTED, id="a 5 letter extension"),
    pytest.param(f"{TOKEN}.p4f", REDACTED, id="an extension with a digit"),
    pytest.param(f"{TOKEN}.", REDACTED, id="a trailing dot"),
    pytest.param(f"{TOKEN}.éé", REDACTED, id="an extension with non-ASCII letters"),
    pytest.param(UUID, REDACTED, id="a UUID"),
    pytest.param("abcdefab-abcd-abcd-abcd-abcdefab1234", REDACTED, id="a UUID of letters"),
    pytest.param("aaaaaaaa-bbbbbbbb1", REDACTED, id="two parts"),
    pytest.param("lectureseries-2024", REDACTED, id="a word and a year are two parts"),
    pytest.param("a-b-c-d-e-f-g1h2i3j4k5", REDACTED, id="single letters are no words"),
    pytest.param("aa-bb-cc-dd-ee-f1-g2-h3", COUNTED, id="five of eight parts are words"),
    pytest.param("order-confirmation-2024", COUNTED, id="three parts are enough"),
    pytest.param("lecture-series-a1b2-c3d4", REDACTED, id="half the parts are words"),
    pytest.param("lecture--series-a1b2c3d4", REDACTED, id="an empty part is no number"),
    pytest.param("abcdefghijklmno", KEPT, id="15 letters"),
    pytest.param("abcdefghijklmnop", KEPT, id="16 letters and no digit"),
    pytest.param("abcdefghijklmn1", KEPT, id="a digit and 15 characters"),
    pytest.param("abcdefghijklmno1", REDACTED, id="a digit and 16 characters"),
    pytest.param("[REDACTED:ABCDEFGHIJ1]", KEPT, id="a marker with a digit"),
    pytest.param("[REDACTED:ONE1][REDACTED:TWO2]", KEPT, id="two markers"),
    pytest.param("%EC%9D%B4%EB%A9%94%EC%9D%BC%EC%9D%B4", KEPT, id="a long encoded word"),
]


@pytest.mark.parametrize(("segment", "expected"), SEGMENT_ROWS)
def test_the_segment_after_a_path_word_is_judged_by_its_look(segment, expected):
    """Redact a random segment, keep and count a title or a file name, keep a short one."""
    link = f"{HOST}/reset/{segment}"
    assert find_place_outcome(link) == expected


def test_a_matrix_parameter_in_the_path_is_read_like_a_query_parameter():
    """Redact the value of a `;name=value` piece on a path segment, and only that value."""
    session = f"{HOST}/app;jsessionid={TOKEN}?x=1"
    assert scrub_link(session, {}) == f"{HOST}/app;jsessionid={MARK}?x=1"
    assert scrub_link(f"{HOST}/a;x=1;token={TOKEN}/b", {}) == f"{HOST}/a;x=1;token={MARK}/b"
    assert scrub_link(f"{HOST}/a;code=482910/b", {}) == f"{HOST}/a;code={MARK}/b"
    kept = f"{HOST}/a;code=python/b;sort=asc"
    assert scrub_link(kept, {}) == kept
    assert count_kept_values(kept) == 1
    assert scrub_link(f"{HOST}/a;x=1;y=2/b", {}) == f"{HOST}/a;x=1;y=2/b"


def test_a_matrix_parameter_on_a_segment_that_is_already_gone_is_not_cut_twice():
    """Redact one segment whole when a login piece sits inside the segment after a path word."""
    link = f"{HOST}/reset/{TOKEN};jsessionid={TOKEN}/more"
    assert scrub_link(link, {}) == f"{HOST}/reset/{MARK}/more"


COUNT_PLACE_ROWS = [
    pytest.param(f"{HOST}/reset/fact-check-2024-election-claims;code=python", 1,
                 id="a title and a matrix value that sits inside it count once"),
    pytest.param(f"{HOST}/reset/{TOKEN};code=python", 0,
                 id="a matrix value inside a redacted segment is gone"),
    pytest.param(f"{HOST}/#/reset/xxxxxxxxxxxxxxxx_code=python12", 0,
                 id="a kept value inside a segment that is redacted whole is gone"),
    pytest.param(f"{HOST}/a;code=python/b;key=ArrowLeft", 2, id="two matrix values"),
]


@pytest.mark.parametrize(("link", "expected"), COUNT_PLACE_ROWS)
def test_a_kept_value_is_counted_once_and_not_when_it_is_gone(link, expected):
    """Join the places that overlap, and leave a kept value out when a redaction covers it."""
    assert count_kept_values(link) == expected


def test_overlapping_spans_are_joined_in_order():
    """Return spans sorted and joined where they overlap, with touching spans kept apart."""
    assert join_spans([(0, 10), (2, 5)]) == [(0, 10)]
    assert join_spans([(5, 8), (0, 6)]) == [(0, 8)]
    assert join_spans([(0, 5), (5, 8)]) == [(0, 5), (5, 8)]
    assert join_spans([(4, 6), (0, 2)]) == [(0, 2), (4, 6)]
    assert join_spans([]) == []


def test_a_kept_span_is_dropped_only_when_a_redacted_span_overlaps_it():
    """Keep a span that touches a redacted one at an end, and drop one that overlaps it."""
    cases = (((0, 10), True), ((20, 30), True), ((0, 5), True), ((5, 12), False),
             ((12, 14), False), ((18, 25), False), ((12, 20), False), ((10, 20), False))
    for span, survives in cases:
        kept = KeptSpan(*span, "under_sometimes")
        joined = join_readings([LinkReading([(10, 20)], [kept])])
        assert joined.redacted == [(10, 20)]
        assert (joined.kept == [kept]) == survives
    joined_two = join_readings([LinkReading([(0, 4)], []),
                                LinkReading([(8, 12)], [KeptSpan(9, 11, "after_path_word"),
                                                        KeptSpan(4, 8, "in_other_values")])])
    assert joined_two.kept == [KeptSpan(4, 8, "in_other_values")]


def test_kept_spans_that_overlap_join_into_one_with_the_field_of_the_first():
    """Join two kept spans that overlap, count the value once, and keep the first one's field."""
    first = KeptSpan(0, 10, "after_path_word")
    second = KeptSpan(5, 14, "in_other_values")
    joined = join_readings([LinkReading([], [second]), LinkReading([], [first])])
    assert joined.kept == [KeptSpan(0, 14, "after_path_word")]
    inside = join_readings([LinkReading([], [first, KeptSpan(2, 5, "in_other_values")])])
    assert inside.kept == [first]
    touching = join_readings([LinkReading([], [first, KeptSpan(10, 12, "under_sometimes")])])
    assert [span.field for span in touching.kept] == ["after_path_word", "under_sometimes"]


def test_the_file_extension_and_title_helpers_say_what_they_mean():
    """Check has_file_extension and is_wordy on their own."""
    for name in ("report.pdf", "a.py", "a.html"):
        assert has_file_extension(name)
    for name in ("abcd", "a.c", "a.abcde", "a.p4"):
        assert not has_file_extension(name)
    assert is_wordy("fact-check-2024-election-claims") and not is_wordy("fact-check")
    assert not is_wordy(UUID) and not is_wordy("")


def test_a_route_in_the_fragment_is_read_like_a_path():
    """Redact the token after a login page word in a single-page app's route."""
    assert scrub_link(f"{HOST}/#/reset-password/{TOKEN}", {}) == f"{HOST}/#/reset-password/{MARK}"
    assert scrub_link(f"{HOST}/#!/verify/{TOKEN}", {}) == f"{HOST}/#!/verify/{MARK}"
    assert scrub_link(f"{HOST}/#/reset/{TOKEN}?x=1", {}) == f"{HOST}/#/reset/{MARK}?x=1"
    assert scrub_link(f"{HOST}/#/reset/{TOKEN}&x=1", {}) == f"{HOST}/#/reset/{MARK}&x=1"
    assert scrub_link(f"{HOST}/#/reset/{TOKEN};x=1", {}) == f"{HOST}/#/reset/{MARK};x=1"
    assert scrub_link(f"{HOST}/#section/{TOKEN}", {}) == f"{HOST}/#section/{TOKEN}"


# --- the password in the address ----------------------------------------------------------------

ADDRESS_ROWS = [
    pytest.param("https://me:pw1234@host.test/", f"https://me:{MARK}@host.test/", id="a password"),
    pytest.param("https://me:p@ss1@host.test/", f"https://me:{MARK}@host.test/",
                 id="a password with an at sign in it"),
    pytest.param("https://me:a:b@host.test/", f"https://me:{MARK}@host.test/",
                 id="a password with a colon in it"),
    pytest.param("ftp://me:pw1234@host.test:21/x", f"ftp://me:{MARK}@host.test:21/x",
                 id="another scheme and a port"),
    pytest.param("//me:pw1234@host.test/x", f"//me:{MARK}@host.test/x", id="no scheme"),
    pytest.param("https://me:x@host.test/", f"https://me:{MARK}@host.test/",
                 id="a password of one character"),
    pytest.param("https://[REDACTED:NAME]:pw1234@host.test/",
                 f"https://[REDACTED:NAME]:{MARK}@host.test/", id="a user name that is a marker"),
    pytest.param("https://me:pw1234@host.test/a@b:c", f"https://me:{MARK}@host.test/a@b:c",
                 id="an at sign and a colon in the path stay"),
    pytest.param("https://me:pw1234@host.test?q=a@b:c#f@g", f"https://me:{MARK}@host.test?q=a@b:c#f@g",
                 id="an at sign in the query and the fragment stay"),
    pytest.param("https://me:[REDACTED:NAME]@host.test/", None, id="a password that is a marker"),
    pytest.param("https://me:[REDACTED:A][REDACTED:B]@host.test/", None,
                 id="a password of two markers"),
    pytest.param("https://me@host.test/", None, id="a user name and no password"),
    pytest.param("https://me:@host.test/", None, id="an empty password"),
    pytest.param("https://host.test:8080/a@b", None, id="a port and an at sign in the path"),
    pytest.param("https://host.test:8080?a@b", None, id="a port and an at sign in the query"),
    pytest.param("https://host.test:8080#a@b", None, id="a port and an at sign in the fragment"),
    pytest.param("mailto:me:pw1234@host.test", None, id="a scheme with no slashes"),
    pytest.param("https://[::1]:8080/a@b:c", None, id="an IPv6 host with a port"),
    pytest.param("/path/a@b:c", None, id="no address"),
]


@pytest.mark.parametrize(("link", "expected"), ADDRESS_ROWS)
def test_the_password_in_the_address_is_redacted_and_the_user_name_stays(link, expected):
    """Replace what sits between the first colon and the last at sign of the address."""
    assert scrub_link(link, {}) == (link if expected is None else expected)


def test_a_password_is_found_in_the_address_part_of_text():
    """Return the span between the colon and the last at sign, or None, from a start and an end."""
    text = "ssh://git:hunter22@host.test"
    assert find_password_span(text, 6, len(text)) == (10, 18)
    assert find_password_span(text, 6, 9) is None
    assert find_password_span("git@host.test", 0, 13) is None
    assert find_password_span("git:@host.test", 0, 14) is None


# --- a link inside a value ------------------------------------------------------------------------

def encode_once(link: str) -> str:
    """Return a link percent-encoded the way a click-tracking wrapper writes it."""
    return quote(link, safe="")


def nest(inner: str, levels: int, lead: str = "?") -> str:
    """Return a link whose `u` value holds the inner link, wrapped in that many links.

    The lead is `?` for the query, `#` for the fragment and `;` for a matrix parameter.
    """
    for _ in range(levels):
        inner = f"{HOST}/go{lead}u={encode_once(inner)}"
    return inner


NESTED_ROWS = [
    pytest.param(f"{HOST}/?u={HOST}/reset?token={TOKEN}", f"{HOST}/?u={HOST}/reset?token={MARK}",
                 id="a link that isn't encoded, found by its own parameter"),
    pytest.param(f"{HOST}/?u={encode_once(HOST + '/reset?token=' + TOKEN)}", f"{HOST}/?u={MARK}",
                 id="encoded once"),
    pytest.param(f"{HOST}/?u={encode_once(encode_once(HOST + '/?token=' + TOKEN))}",
                 f"{HOST}/?u={MARK}", id="encoded twice"),
    pytest.param(f"{HOST}/?u={encode_once(HOST + '/reset/' + TOKEN)}", f"{HOST}/?u={MARK}",
                 id="a path token inside"),
    pytest.param(f"{HOST}/?u=see+{encode_once(HOST + '/?token=' + TOKEN)}", f"{HOST}/?u={MARK}",
                 id="text then a link"),
    pytest.param(f"{HOST}/?u=HTTPS%3A%2F%2Fa.test%2F%3Ftoken%3D{TOKEN}", f"{HOST}/?u={MARK}",
                 id="an upper-case scheme"),
    pytest.param(f"{HOST}/?a=1&u={encode_once(HOST + '/?token=' + TOKEN)}&b=2",
                 f"{HOST}/?a=1&u={MARK}&b=2", id="other parameters stay"),
    pytest.param(f"{HOST}/?u={encode_once(HOST + '/?code=python')}", None,
                 id="a link with no login stays"),
    pytest.param(f"{HOST}/?u={encode_once(encode_once(encode_once(HOST + '/?token=' + TOKEN)))}",
                 None, id="encoded three times is left"),
    pytest.param(nest(f"{HOST}/?token={TOKEN}", 1), f"{HOST}/go?u={MARK}", id="one level"),
    pytest.param(nest(f"{HOST}/?token={TOKEN}", 2), f"{HOST}/go?u={MARK}", id="two levels"),
    pytest.param(nest(f"{HOST}/?token={TOKEN}", 4), f"{HOST}/go?u={MARK}", id="four levels"),
    pytest.param(nest(f"{HOST}/?token={TOKEN}", 5), None, id="five levels are left"),
    pytest.param(f"{HOST}/#u={encode_once(HOST + '/?token=' + TOKEN)}", f"{HOST}/#u={MARK}",
                 id="in the fragment"),
    pytest.param(f"{HOST}/a;u={encode_once(HOST + '/?token=' + TOKEN)}/b", f"{HOST}/a;u={MARK}/b",
                 id="in a matrix parameter"),
    pytest.param(f"{HOST}/?code={encode_once(HOST + '/?token=' + TOKEN)}", f"{HOST}/?code={MARK}",
                 id="under a sometimes name"),
    pytest.param(nest(f"{HOST}/?token={TOKEN}", 4, "#"), f"{HOST}/go#u={MARK}",
                 id="four levels in the fragment"),
    pytest.param(nest(f"{HOST}/?token={TOKEN}", 5, "#"), None,
                 id="five levels in the fragment are left"),
    pytest.param(nest(f"{HOST}/?token={TOKEN}", 4, ";"), f"{HOST}/go;u={MARK}",
                 id="four levels in a matrix parameter"),
    pytest.param(nest(f"{HOST}/?token={TOKEN}", 5, ";"), None,
                 id="five levels in a matrix parameter are left"),
    pytest.param(f"{HOST}/?u={encode_once(HOST + '/?token=' + TOKEN)};x&b=1",
                 f"{HOST}/?u={MARK};x&b=1", id="a piece after the value stays"),
    pytest.param(f"{HOST}/?u={encode_once('?' + HOST + '/reset/' + TOKEN)}", f"{HOST}/?u={MARK}",
                 id="a question mark before the link"),
    pytest.param(f"{HOST}/?{encode_once(HOST + '/reset?token=' + TOKEN)}", None,
                 id="a link with no parameter name is left"),
    pytest.param(f"{HOST}/?see+{encode_once(HOST + '/reset?token=' + TOKEN)}", None,
                 id="a piece with no equals sign is left"),
    pytest.param(f"{HOST}/?token=%5BREDACTED%3AX%5D", f"{HOST}/?token={MARK}",
                 id="a marker has to be written as it is"),
    pytest.param(f"{HOST}/?token={TOKEN}#x#y", f"{HOST}/?token={MARK}#x#y",
                 id="the first hash starts the fragment"),
    pytest.param(f"{HOST}/?u={encode_once(HOST + '/a?signature=true')}", None,
                 id="a flag word inside a link is no login"),
    pytest.param(f"{HOST}/?u={encode_once(HOST + '/a?page=2&pageToken=CAoQAAx9')}", None,
                 id="a page cursor inside a link is no login"),
    pytest.param(f"{HOST}/?u=www.a.test/reset/{TOKEN}", f"{HOST}/?u={MARK}",
                 id="a www address inside a value"),
    pytest.param(f"{HOST}/?u={encode_once('https://me:pw1234@a.test/')}", f"{HOST}/?u={MARK}",
                 id="a password in the address inside a value"),
    pytest.param(f"{HOST}/?u={encode_once('https://me@a.test/x?q=1')}", None,
                 id="a user name and no password inside a value"),
]


@pytest.mark.parametrize(("link", "expected"), NESTED_ROWS)
def test_a_value_that_holds_a_link_with_a_login_is_redacted_whole(link, expected):
    """Redact the whole value of a redirect parameter, and leave a link with no login alone."""
    assert scrub_link(link, {}) == (link if expected is None else expected)
