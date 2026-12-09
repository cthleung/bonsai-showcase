"""Give an email address, a phone number and a host name the one form the store keeps them in.

ingest/handles.py, ingest/settings.py and ingest/visibility.py all need the same answer, so the
cleaners live here and import nothing but the standard library and ingest/spec.py:

    clean_address("Me@Bücher.TEST")       # me@xn--bcher-kva.test
    clean_phone("+82 010-0000-0000")      # +821000000000
    clean_phone("(555) 010-0000", 1)      # +15550100000, a number without + needs its calling code
    clean_handle_text("Profile 1")        # Profile 1, a name stays as written

Every cleaner returns the empty string for text it can't make into the thing it names, so the
caller words its own refusal and no error ever holds the text. The text is nearly always an address
or a number that belongs to someone. The one thing that raises is a phone number on a computer
without the `phonenumbers` package: clean_phone imports it inside itself, so this module and
everything that imports it work without the package, and only a phone number needs it.
read_phone_if_installed is the same without the raise, for code that has to carry on.
"""
from __future__ import annotations

import importlib
import os
import re
import sys
import unicodedata
from pathlib import Path
from types import ModuleType

from ingest.spec import ItemError, normalize_key

# What turns text into something other than one address: a display name, a mailto: link, a quote.
NOT_IN_AN_ADDRESS = '<>()[]\\,;:"'
NOT_IN_A_WRITTEN_HANDLE = '<>"'
# The first letters of the Unicode categories for control and format characters (a zero-width
# space is one) and for separators, none of which belong in an address.
UNSEEN_CATEGORIES = "CZ"
# Python's IDNA codec follows the 2003 standard, which turns ß into ss and a final sigma into σ and
# drops the zero-width joiner and non-joiner, where browsers and registries keep all four. Folding
# them would make straße.test and strasse.test one domain, so a domain with one matches nothing.
IDNA_DEVIATIONS = ("\N{LATIN SMALL LETTER SHARP S}\N{GREEK SMALL LETTER FINAL SIGMA}"
                   "\N{ZERO WIDTH NON-JOINER}\N{ZERO WIDTH JOINER}")
# What a phone number is written with besides its digits.
NUMBER_SEPARATORS = " -.()[]"


def has_unseen_character(text: str) -> bool:
    """Say whether the text has a space, a control character or a zero-width character in it."""
    return any(unicodedata.category(char)[0] in UNSEEN_CATEGORIES for char in text)


DOMAIN_LABEL = re.compile(r"[a-z0-9-]+")


def encode_domain(domain: str) -> str:
    """Return a domain in lower case and IDNA form, or '' when it isn't a plain domain.

    A plain domain is dot-separated labels of letters, digits and hyphens once it's encoded. The
    encoder is the one in the standard library, which lets a `/`, a `\\` or a `:` through and keeps
    a trailing dot, so the labels are checked after it. Its error can quote the text, so it is
    caught here and nothing is raised from inside the handler. A domain holding a character the
    codec folds (see IDNA_DEVIATIONS) comes back empty before it is encoded.
    """
    lowered = domain.lower()
    if any(char in lowered for char in IDNA_DEVIATIONS):
        return ""
    try:
        encoded = lowered.encode("idna").decode("ascii")
    except UnicodeError:
        return ""
    labels = encoded.split(".")
    return encoded if all(DOMAIN_LABEL.fullmatch(label) for label in labels) else ""


def clean_address(text: str) -> str:
    """Return the text as one email address in stored form, or '' when it isn't exactly one.

    The stored form is NFC with the local part in lower case and the domain in IDNA form, so the
    Unicode and punycode spellings of one domain are one address. Dots and `+tags` stay, because
    folding them would turn two people into one. A display name, a `mailto:`, a quote, a trailing
    dot, a second `@` and any space, a zero-width one included, all leave the text not one address.
    """
    text = normalize_key(text.strip())
    local, _, domain = text.partition("@")
    refused = "@" in domain or not local or has_unseen_character(text)
    if refused or any(char in text for char in NOT_IN_AN_ADDRESS):
        return ""
    encoded = encode_domain(domain)
    return f"{normalize_key(local.lower())}@{encoded}" if encoded else ""


PHONE_PACKAGE = "phonenumbers"
# What a phone number may be written with besides its digits: a slash is a separator too.
PHONE_SEPARATORS = NUMBER_SEPARATORS + "/"
# Look-alikes of a space, a hyphen and a plus sign, which the package would refuse or misread.
LOOK_ALIKES = str.maketrans({
    "\N{NO-BREAK SPACE}": " ", "\N{IDEOGRAPHIC SPACE}": " ", "\N{HYPHEN}": "-",
    "\N{NON-BREAKING HYPHEN}": "-", "\N{EN DASH}": "-", "\N{FULLWIDTH PLUS SIGN}": "+",
    "\N{SMALL PLUS SIGN}": "+", "\N{SUPERSCRIPT PLUS SIGN}": "+", "\N{HEAVY PLUS SIGN}": "+"})
# A `+` and then only digits and separators up to the end of the value, as in `Mobile +44 20 ...`.
PLUS_NUMBER_TO_THE_END = re.compile(r"\+[\d" + re.escape(PHONE_SEPARATORS) + r"]*\Z")
# The least digits such a tail has for the value to be a phone number written wrongly and not a
# name with a plus in it (`c++17`, `Profile+1`, `Photos+2023`).
MIN_DIGITS_IN_A_TAIL = 7
# The least digits after a slash for it to be an area code's separator (`030/0000000`).
MIN_DIGITS_AFTER_SLASH = 4
# E.164 allows 15 digits after the `+`, and the package's own length rules go past that.
MAX_PHONE_DIGITS = 15
# The region the package answers with for a calling code that no country has.
NO_SUCH_REGION = "ZZ"


class PhonePackageMissing(ItemError):
    """Say the phonenumbers package isn't installed, in words that hold no number."""


def make_install_commands() -> str:
    """Return the two pip commands that install the package, for the gateway's venv and the jobs.

    Nothing installs packages after a pull, so both are run by hand.
    """
    repo = Path(__file__).resolve().parent.parent
    python_in_venv = Path("Scripts", "python.exe") if os.name == "nt" else Path("bin", "python")
    requirements = repo / "requirements.txt"
    return (f"\"{repo / '.venv' / python_in_venv}\" -m pip install -r \"{requirements}\" "
            f"(the gateway's venv) and \"{sys.executable}\" -m pip install -r \"{requirements}\" "
            "(the Python the scheduled jobs run on)")


def load_phone_package() -> ModuleType:
    """Return the phonenumbers module, or raise PhonePackageMissing when it isn't installed.

    The import is here and nowhere else, so everything in `ingest/` still imports on a computer
    that doesn't have the package, and only a phone number needs it.
    """
    try:
        return importlib.import_module(PHONE_PACKAGE)
    except ImportError:
        installed = False
    if not installed:
        raise PhonePackageMissing(
            f"a phone handle needs the {PHONE_PACKAGE} package, which isn't installed here, so "
            f"run both of these by hand: {make_install_commands()}")


def has_phone_package() -> bool:
    """Say whether the phonenumbers package can be imported here."""
    try:
        load_phone_package()
    except PhonePackageMissing:
        return False
    return True


def tidy_number_text(text: str) -> str:
    """Return the text with invisible marks taken out and look-alike characters made plain.

    A zero-width space or a direction mark (every format character) comes out, a non-breaking or
    ideographic space becomes a space, a non-breaking hyphen and an en dash become a hyphen, and a
    full-width, small, superscript or heavy plus becomes `+`. Those are copy-paste leftovers, and
    the number is still the same.
    """
    visible = "".join(char for char in text if unicodedata.category(char) != "Cf")
    return visible.translate(LOOK_ALIKES).strip()


def is_phone_value(text: str) -> bool:
    """Say whether a handle written by hand is a phone number, so it never quietly becomes a name.

    That is a value that starts with a plus sign (of any width) or with `tel:`, or one with no `@`
    that has a plus sign further in with only digits and separators from there to the end, and at
    least 7 digits in them, such as `(+44) 20 ...` or `Mobile +44 20 ...`. Every other value with
    a plus inside it is a name, as it was before: `c++17`, `Profile+1`, `Photos+2023` and
    `rank +1`. Any other value with an `@` is left to the email rule, so `name+1@x.test` is an
    address. A number written without a plus is not told apart from an account id, so a bare run
    of digits stays a name.
    """
    tidy = tidy_number_text(text)
    if tidy.startswith("+") or tidy.lower().startswith("tel:"):
        return True
    tail = PLUS_NUMBER_TO_THE_END.search(tidy) if "@" not in tidy else None
    digits = sum(char.isdecimal() for char in tail.group()) if tail else 0
    return digits >= MIN_DIGITS_IN_A_TAIL


def strip_leading_separators(text: str) -> str:
    """Return the text without the spaces and brackets in front of its first digit or `+`."""
    return text.lstrip(NUMBER_SEPARATORS)


def is_written_as_a_number(text: str) -> bool:
    """Say whether the text is an optional `+` and then digits and separators, and nothing else.

    A letter, a `#`, a `*` or a second `+` is where the package would read an extension, turn
    `FLOWERS` into digits or drop a character, which is a guess, so the text is refused before it
    gets there. A digit written in another script (a full-width one) is a digit. A slash is
    accepted only straight after the area code (see is_area_code_slash), because anything else
    after a slash is an alternative ending that would be glued onto the number.
    """
    body = strip_leading_separators(text).removeprefix("+")
    before, slash, after = body.partition("/")
    has_plus = strip_leading_separators(text).startswith("+")
    if slash and not is_area_code_slash(before, after, has_plus):
        return False
    return bool(body) and all(char.isdecimal() or char in PHONE_SEPARATORS for char in body)


def is_area_code_slash(before: str, after: str, has_plus: bool) -> bool:
    """Say whether a slash sits straight after the area code, as in `030/0000000`.

    Before it there is one group of digits, or two (the calling code and the group) when the value
    starts with `+`, and a `(0)` counts as part of the group it is attached to. At least 4 digits
    have to follow it and no second slash. `+43 1 000 0000/0001` has more groups in front of its
    slash, so its tail is an alternative ending and not a separator.
    """
    groups = re.findall(r"\d+", before.replace("(0)", ""))
    allowed = (1, 2) if has_plus else (1,)
    digits_after = sum(char.isdecimal() for char in after)
    return len(groups) in allowed and "/" not in after and digits_after >= MIN_DIGITS_AFTER_SLASH


def find_region(package: ModuleType, calling_code: int | None) -> str | None:
    """Return the region to read a number written without `+` in, or None when there isn't one.

    The calling code is the caller's claim about where the number was written, such as 1 or 82,
    and a code that no country has gives None, the same as no code.
    """
    if calling_code is None or isinstance(calling_code, bool):
        return None
    region = package.region_code_for_country_code(calling_code)
    return None if region == NO_SUCH_REGION else region


def clean_phone(text: str, calling_code: int | None = None) -> str:
    """Return a phone number in E.164 (`+` and digits), or '' when it isn't one possible number.

    A number with a `+` needs nothing else, and one without is read with `calling_code`, such as 1
    or 82, and refused when there is none. The number has to be possible for its calling code and
    needn't be valid, because the package's list of valid ranges goes out of date and a real new
    number must not be refused for it. A local-only number, an extension, a letter, two numbers in
    one text and a result of more than 15 digits are refused too, after the invisible marks and
    look-alike characters a copy-paste leaves (see tidy_number_text) are taken out.
    """
    package = load_phone_package()
    text = tidy_number_text(text)
    region = find_region(package, calling_code)
    has_plus = strip_leading_separators(text).startswith("+")
    if not is_written_as_a_number(text) or (region is None and not has_plus):
        return ""
    try:
        number = package.parse(text, region)
    except package.NumberParseException:
        return ""
    if package.is_possible_number_with_reason(number) != package.ValidationResult.IS_POSSIBLE:
        return ""
    stored = package.format_number(number, package.PhoneNumberFormat.E164)
    return stored if len(stored) <= MAX_PHONE_DIGITS + 1 else ""


def read_phone_if_installed(text: str) -> str:
    """Return a `+` number in E.164, or '' when it isn't one or the package isn't installed here.

    This is for code that has to carry on without the package and treat the number as written,
    where clean_phone would raise.
    """
    try:
        return clean_phone(text) if is_phone_value(text) else ""
    except PhonePackageMissing:
        return ""


def is_number_without_plus(text: str) -> bool:
    """Say whether the text is only digits and separators, with at least one separator in it.

    That is a phone number written the way a person writes one, such as `010-0000-0000`, which
    never matches the `+` form a source stores. A run of digits alone is left out, because some
    services use a number as an account id.
    """
    return (any(char in NUMBER_SEPARATORS for char in text)
            and all(char.isdigit() or char in NUMBER_SEPARATORS for char in text))


def clean_handle_text(text: str) -> str:
    """Return a handle that was written by hand in the form a source stores it, or '' to refuse it.

    This is for accounts.json and the patterns of a visibility rule. A value starting with `+` (of
    either width) or `tel:` is a phone number, read as one or refused, and one holding an `@` is an
    address, so both get their stored form. An `@` with a space, `<`, `>` or a double quote next
    to it is refused, and so is one between other characters when the text still isn't an address.
    A number written without its `+` is refused too, unless it is only digits. Every other value,
    such as a profile folder's name or a username, stays as written apart from NFC.
    """
    text = normalize_key(text.strip())
    if is_phone_value(text):
        return clean_phone(text)
    if "@" not in text:
        return "" if is_number_without_plus(text) else text
    if has_unseen_character(text) or any(char in text for char in NOT_IN_A_WRITTEN_HANDLE):
        return ""
    return clean_address(text) or ("" if "@" in text[1:-1] else text)
