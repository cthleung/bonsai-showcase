"""Hold the made-up values, the name lists and the row type that the scrub tests share.

Every value is made at run time from a fixed label, so the same strings come out each run and no
key-shaped string sits in git. Each one has a letter and a digit in it, the way a real token does.
"""
from __future__ import annotations

import random
import re
from typing import NamedTuple

from ingest.scrub import LINK_LOGIN_MARKER, ONE_TIME_CODE_MARKER, Leftovers

LINK = "link"
TEXT = "text"
REDACTED = "redacted"
COUNTED = "kept and counted"
KEPT = "kept"

LETTERS_AND_DIGITS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
URL_SAFE = LETTERS_AND_DIGITS + "-_"
HEX_DIGITS = "0123456789abcdef"
UPPER_HEX_DIGITS = "0123456789ABCDEF"

# The invisible characters, named so that a test shows which one it uses.
SOFT_HYPHEN = "\N{SOFT HYPHEN}"
ZERO_WIDTH_SPACE = "\N{ZERO WIDTH SPACE}"
ZERO_WIDTH_NON_JOINER = "\N{ZERO WIDTH NON-JOINER}"
ZERO_WIDTH_JOINER = "\N{ZERO WIDTH JOINER}"
WORD_JOINER = "\N{WORD JOINER}"
BYTE_ORDER_MARK = "\N{ZERO WIDTH NO-BREAK SPACE}"

HOST = "https://example.test"
MARK = LINK_LOGIN_MARKER
CODE_MARK = ONE_TIME_CODE_MARKER
DOCUMENT_ID = "1AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"
SECRET_VALUE = "mZ4x" * 6

# The name lists are written out here on purpose, so a test fails when the scrub's lists change.
# The scrub compares an always name without its `_` and `-`, so it lists `apikey` and `authkey`
# only, and `api_key` and `auth_key` stay here to show the spelled-out forms still match.
ALWAYS_LOGIN_NAMES = ("token", "password", "passwd", "pwd", "pass", "passcode", "secret", "sig",
                      "signature", "otp", "auth", "bewit", "apikey", "api_key", "authkey",
                      "auth_key", "jsessionid", "phpsessid", "oobcode", "sessionid",
                      "authorization", "bearer", "ott", "appsecret", "clientsecret", "authtoken",
                      "accesstoken", "sessid", "aspsessionid")
SOMETIMES_LOGIN_NAMES = ("code", "key", "session", "sid", "ticket", "pin")
ORDINARY_NAME_WORDS = ("promo", "discount", "coupon", "tracking", "error", "country", "lang",
                       "language", "currency", "postal", "zip", "product", "status", "sort",
                       "primary", "cache", "partition", "public", "publishable", "site", "object",
                       "item", "file", "voucher", "referral")
FLAG_WORDS = ("true", "false", "yes", "no", "on", "off", "none", "null", "enabled", "disabled")
CURSOR_NAME_WORDS = ("page", "next", "continuation", "cursor", "sync", "resume")
TRACKING_NAMES = ("fbclid", "gclid", "dclid", "msclkid", "twclid", "ttclid", "yclid", "ved", "ei",
                  "sca_esv", "gs_lcrp", "mc_cid", "mc_eid")
TICKET_WORDS = ("season", "day", "boarding", "ski", "bus")
UNCOUNTED_NAMES = ("state", "nonce", "client_id", "list", "id", "user_id", "listId", "CLIENT_ID",
                   "ID", "State", "auth_id", "token_id", "secret_id", "api_key_id",
                   "refreshTokenId", "sso_id", "login_id", "access_key_id")
ORDINARY_CODE_WORDS = ("zip", "postal", "post", "area", "country", "error", "status", "exit",
                       "promo", "discount", "coupon", "product", "course", "source", "qr",
                       "meeting", "my")
PATH_WORDS = ("reset", "verify", "magic", "login", "confirm", "signin", "sign-in", "activate",
              "invite", "invitations")


class Row(NamedTuple):
    """Say what must happen to one made-up link or text: redacted, kept and counted, or kept.

    A redacted row also names `hidden`, the made-up value that must be gone from the output. A row
    that is kept and counted names `field`, the `Leftovers` field that shows it, and that field has
    to be above zero. A kept row can have a key-shaped run left in `elsewhere`, which no source
    reports. A row can also name `survives`, a made-up value next to what is redacted that has to
    come out whole.
    """

    name: str
    kind: str
    text: str
    outcome: str
    hidden: str = ""
    field: str = ""
    survives: str = ""


def make_query_link(name: str, value: str) -> str:
    """Return a link with one parameter, for a name and a value."""
    return f"{HOST}/?{name}={value}"


def make_leftovers(**counts: int) -> Leftovers:
    """Return a Leftovers with every field at zero except the ones given by name."""
    return Leftovers(**{field: counts.get(field, 0) for field in Leftovers._fields})


def find_outcome(changed: bool, left: Leftovers, only_places: bool = False) -> str:
    """Return how the scrub treated a text, from whether it changed and what is left in it.

    A text that changed is redacted. One that stayed is kept and counted when count_leftovers found
    a value in any field but `elsewhere`, or only a kept value in a login place when `only_places`
    is set, and it is kept otherwise.
    """
    if changed:
        return REDACTED
    if only_places:
        found = left.in_login_places > 0
    else:
        found = left.in_login_places + left.in_other_values + left.unreadable_links > 0
    return COUNTED if found else KEPT


def make_value(label: str, length: int, alphabet: str = LETTERS_AND_DIGITS) -> str:
    """Return the same made-up string on every run for a label, with a letter and a digit in it."""
    generator = random.Random(label)
    while True:
        value = "".join(generator.choice(alphabet) for _ in range(length))
        if re.search("[A-Za-z]", value) and re.search("[0-9]", value):
            return value


TOKEN = "a1B2c3D4" * 3
TOKEN32 = make_value("token32", 32, URL_SAFE)
TOKEN22 = make_value("token22", 22)
TOKEN20 = make_value("token20", 20)
TOKEN16 = make_value("token16", 16)
TOKEN6 = make_value("token6", 6, "abcdefghijklmnopqrstuvwxyz0123456789")
HEX32 = make_value("hex32", 32, HEX_DIGITS)
HEX40 = make_value("hex40", 40, HEX_DIGITS)
HEX64 = make_value("hex64", 64, HEX_DIGITS)
HEX512 = make_value("hex512", 512, HEX_DIGITS)
UPPER_HEX32 = make_value("upper-hex32", 32, UPPER_HEX_DIGITS)
UUID = "-".join(make_value(f"uuid{size}", size, HEX_DIGITS) for size in (8, 4, 4, 4, 12))
BASE64_VALUE = make_value("base64-a", 30) + "+/" + make_value("base64-b", 10) + "=="
JWT = ("eyJ" + make_value("jwt-a", 20) + ".eyJ" + make_value("jwt-b", 30) + "."
       + make_value("jwt-c", 43, URL_SAFE))
LONG_CODE = make_value("long-code", 54, URL_SAFE)
SLASH_CODE = "4/0Ad" + make_value("slash-code", 60, URL_SAFE)
DOT_CODE = "0.A" + make_value("dot-code", 80, URL_SAFE)
PASSWORD = "Hunter2" + make_value("password", 6)
KEY_VALUE = "AIza" + make_value("key-value", 35, URL_SAFE)
