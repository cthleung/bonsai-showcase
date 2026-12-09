"""List made-up ordinary links and texts, and what the scrub must do with each one.

This table is frozen: a row can be added and never removed. A row that is `redacted` is ordinary
data the scrub destroys on purpose, because the same shape is a login nearly every time. A row that
is `kept and counted` is a shape that is sometimes a login, and it names the `Leftovers` field that
shows it in a source's dry run. A row that is `kept` leaves nothing in the fields a source
reports, though its long values can still show in `elsewhere`. Every value is made up and built
at run time.
"""
from __future__ import annotations

from urllib.parse import quote

from tests.ingest.scrub_made_up import (
    DOCUMENT_ID,
    COUNTED,
    HEX40,
    KEPT,
    LINK,
    MARK,
    REDACTED,
    TEXT,
    TOKEN16,
    TOKEN32,
    UUID,
    Row,
    make_value,
)

OPAQUE = make_value("opaque", 64)
OPAQUE_SHORT = make_value("opaque-short", 30)
PLAYLIST = "PL" + make_value("playlist", 32)
CLICK_ID = "IwAR" + make_value("click-id", 36)
AD_CLICK_ID = "Cj0K" + make_value("ad-click-id", 40) + "_BwE"
SHEET_KEY = "0" + make_value("sheet-key", 25)
COMMIT_ID = "0123456789abcdef0123456789abcdef01234567"
HEX_ID = "5f3c2a1b9e8d7c6b5a4f3e2d1c0b9a8f"
FILE_NAME = "tf_" + "record_creation_util"
PAGE_CURSOR = make_value("page-cursor", 30)
SITE_KEY = make_value("site-key", 40)
FILE_KEY = "uploads/2025/holiday-photo.jpg"

ORDINARY_LINK_ROWS = [
    Row("search with an opaque parameter", LINK,
        f"https://search.test/search?q=bonsai+tree+care&oq=bonsai&gs_lcrp={OPAQUE}"
        "&sourceid=chrome&ie=UTF-8", KEPT),
    Row("search with a quoted phrase and a long ved", LINK,
        f"https://search.test/search?q=%22reset+token%22+python&sca_esv=abc123"
        f"&ei=XyZ123abcDEF456ghiJKL&ved=0ahUKEw{OPAQUE_SHORT}", KEPT),
    Row("video with a playlist", LINK,
        f"https://video.test/watch?v=dQw4w9WgXcQ&t=42s&list={PLAYLIST}&index=3", KEPT),
    Row("short video link", LINK, "https://video.test/clip?si=AbCdEfGh12345678", KEPT),
    Row("forum thread with a sort and a page", LINK,
        "https://forum.test/r/bonsai/comments/1abc2de/first_tree/?sort=top&page=2", KEPT),
    Row("map position", LINK,
        "https://maps.test/maps/@43.0618,141.3545,15z?entry=ttu&g_ep=EgoyMDI0MTIwMi4wIKXMDSoAS"
        "AFQAw%3D%3D", COUNTED, field="in_other_values"),
    Row("map place with a data path", LINK,
        "https://maps.test/maps/place/Sapporo/@43.0,141.3,11z/data=!3m1!4b1!4m6!3m5!1s0x5f0b2a7c3d4e"
        "39cf:0x7e11eca1405bf29b!8m2!3d43.0!4d141.3", KEPT),
    Row("document edit with a sharing flag", LINK,
        f"https://docs.test/document/d/{DOCUMENT_ID}/edit?usp=sharing", KEPT),
    Row("spreadsheet with a range in the fragment", LINK,
        f"https://docs.test/spreadsheets/d/{DOCUMENT_ID}/edit#gid=123456789&range=A1:B2",
        KEPT),
    Row("old spreadsheet link with a 26 character key", LINK,
        f"https://sheets.test/ccc?key={SHEET_KEY}&hl=en", REDACTED, SHEET_KEY),
    Row("shop item with a reference and a query", LINK,
        "https://shop.test/dp/B0ABCDEFGH/ref=sr_1_3?crid=2ABCDEF&keywords=bonsai+shears"
        "&qid=1700000000&sprefix=bons%2Caps%2C250&sr=8-3", KEPT),
    Row("promo_code with a campaign", LINK,
        "https://shop.test/cart?promo_code=SUMMER2024&utm_source=newsletter&utm_campaign=xmas",
        KEPT),
    Row("discount_code", LINK, "https://shop.test/checkout?discount_code=WELCOME10", KEPT),
    Row("a plain code that is a coupon", LINK, "https://shop.test/?code=WELCOME10", COUNTED,
        field="under_sometimes"),
    Row("tracking_code", LINK, "https://track.test/?tracking_code=1Z999AA10123456784", KEPT),
    Row("a tracking number", LINK, "https://track.test/track?tracknum=1Z999AA10123456784", KEPT),
    Row("error and error_code in a callback", LINK,
        "https://app.test/cb?error=access_denied&error_code=user_cancelled"
        "&error_description=User+cancelled", KEPT),
    Row("a click id", LINK, f"https://social.test/x?fbclid={CLICK_ID}", KEPT),
    Row("an ad click id", LINK, f"https://shop.test/?gclid={AD_CLICK_ID}", KEPT),
    Row("a commit page", LINK, f"https://code.test/someone/project/commit/{COMMIT_ID}", KEPT),
    Row("a source file with a line range", LINK,
        "https://code.test/someone/project/blob/main/ingest/scrub.py#L120-L135", KEPT),
    Row("a long source path", LINK,
        f"https://code.test/someone/models/blob/master/research/object_detection/dataset_tools/"
        f"{FILE_NAME}.py", REDACTED, FILE_NAME),
    Row("a repo named like a reset page", LINK,
        "https://code.test/someone/password-reset/blob/main/src/reset2fa.py", KEPT),
    Row("a search for code", LINK, "https://code.test/search?q=reset+token&type=code", KEPT),
    Row("a package page", LINK, "https://packages.test/project/requests/2.32.3/", KEPT),
    Row("a docs page with a fragment", LINK,
        "https://docs.test/3/library/urllib.parse.html#urllib.parse.urlsplit", KEPT),
    Row("a docs page with key=ArrowLeft", LINK,
        "https://docs.test/en-US/docs/Web/API/KeyboardEvent/key?key=ArrowLeft", COUNTED,
        field="under_sometimes"),
    Row("a key tool with key and code", LINK, "https://keys.test/?key=Escape&code=Escape",
        COUNTED, field="under_sometimes"),
    Row("a spec fragment named code-KeyA", LINK, "https://spec.test/TR/uievents-code/#code-KeyA",
        KEPT),
    Row("session=keynote-day1", LINK, "https://conf.test/schedule?session=keynote-day1", COUNTED,
        field="under_sometimes"),
    Row("session=intro-to-rust-2024", LINK,
        "https://conf.test/schedule?session=intro-to-rust-2024", COUNTED,
        field="under_sometimes"),
    Row("session and sid that are short", LINK, "https://conf.test/talks?session=a12&sid=abc",
        COUNTED, field="under_sometimes"),
    Row("a translate link", LINK, "https://translate.test/?sl=auto&tl=ko&text=hello&op=translate",
        KEPT),
    Row("lang_code, country_code and currency_code", LINK,
        "https://site.test/?lang_code=en-US&country_code=KR&currency_code=KRW", KEPT),
    Row("code=python", LINK, "https://site.test/docs?code=python", COUNTED,
        field="under_sometimes"),
    Row("code=javascript", LINK, "https://site.test/docs?code=javascript", COUNTED,
        field="under_sometimes"),
    Row("code=en;foo", LINK, "https://site.test/?code=en;foo", COUNTED, field="under_sometimes"),
    Row("key=ab;cdef", LINK, "https://site.test/?key=ab;cdef", COUNTED, field="under_sometimes"),
    Row("sort_key", LINK, "https://api.test/items?sort_key=created_at&order=desc", KEPT),
    Row("primary_key", LINK, "https://api.test/items?primary_key=12345678", KEPT),
    Row("session_id with a short checkout id", LINK,
        "https://shop.test/success?session_id=cs_test_a1B2c3D4e5", REDACTED, "cs_test_a1B2c3D4e5"),
    Row("a login page", LINK, "https://site.test/login/", KEPT),
    Row("a login page with a return path", LINK, "https://site.test/login?next=/dashboard", KEPT),
    Row("a verify page that holds a hyphenated title", LINK,
        "https://news.test/verify/fact-check-2024-election-claims", COUNTED,
        field="after_path_word"),
    Row("a confirm page that holds an order title", LINK,
        "https://news.test/confirm/order-2024-12-08-confirmation", COUNTED,
        field="after_path_word"),
    Row("a magic page that holds a title", LINK,
        "https://blog.test/magic/the-gathering-2024-set-review", COUNTED,
        field="after_path_word"),
    Row("a tag page", LINK, "https://blog.test/tags/magic/card-game-reviews-2023", COUNTED,
        field="after_path_word"),
    Row("an asset under login", LINK, "https://cdn.test/login/assets/logo-2x-1024w.png",
        COUNTED, field="after_path_word"),
    Row("an image under verify", LINK,
        "https://images.test/verify/aGVsbG8gd29ybGQgaW1hZ2UgMTIz.jpg", COUNTED,
        field="after_path_word"),
    Row("a 32 hex id after reset", LINK, f"https://news.test/reset/{HEX_ID}", REDACTED, HEX_ID),
    Row("a wiki page with brackets", LINK, "https://wiki.test/wiki/Python_(programming_language)",
        KEPT),
    Row("a wiki page named magic", LINK, "https://wiki.test/wiki/Magic_(illusion)", KEPT),
    Row("a notes page with a long id after reset", LINK,
        "https://notes.test/Reset-plan-2024-0123456789abcdef0123456789abcdef", KEPT),
    Row("a settings route", LINK, "https://app.test/#/settings?tab=security", KEPT),
    Row("a text fragment", LINK, "https://app.test/#:~:text=reset%20code", KEPT),
    Row("an igsh parameter", LINK, "https://social.test/p/C1aBcDeFgHi/?igsh=MTc4MmM1YmI2Ng%3D%3D",
        KEPT),
    Row("a status page with s and t", LINK,
        "https://social.test/user/status/1866123456789012345?s=20&t=AbCdEfGhIjKlMnOpQrStUv",
        KEPT),
    Row("a track page with si", LINK,
        "https://music.test/track/4uLU6hMCjMI75M1A2tKUQC?si=1a2b3c4d5e6f7a8b", KEPT),
    Row("a drive file with a resource key", LINK,
        "https://drive.test/file/d/1AbCdEfGhIjKlMnOpQrStUvWxYz0123/view?usp=drive_link"
        "&resourcekey=0-AbCdEfGhIjK", KEPT),
    Row("a Korean search", LINK,
        "https://portal.test/search?query=%EB%B6%84%EC%9E%AC&where=nexearch&sm=top_hty&fbm=0"
        "&ie=utf8", KEPT),
    Row("odd query separators", LINK, "https://site.test/a?b=1&b=2&c=&d&e==f&&g=%2B+%20", KEPT),
    Row("an empty query", LINK, "https://site.test/a?", KEPT),
    Row("an empty fragment", LINK, "https://site.test/a#", KEPT),
    Row("an upper-case link", LINK, "HTTPS://SITE.TEST/A?Q=X", KEPT),
    Row("a question mark in the fragment", LINK, "https://site.test/a?q=x#frag?with=question",
        KEPT),
    Row("auth_type and authuser", LINK, "https://site.test/a?auth_type=reauthenticate&authuser=0",
        KEPT),
    Row("a sign-in page with a continue link", LINK,
        "https://accounts.test/v3/signin/identifier?continue=https%3A%2F%2Fmail.test"
        "&service=mail&flowName=GlifWebSignIn", KEPT),
    Row("signature=true and sig=1", LINK, "https://site.test/a?signature=true&sig=1", COUNTED,
        field="short_under_always"),
    Row("pwd with an encoded path", LINK, "https://site.test/a?pwd=%2Fhome%2Fme", REDACTED,
        "%2Fhome%2Fme"),
    Row("passcode_hint", LINK, "https://site.test/a?passcode_hint=on", KEPT),
    Row("secret=santa-2024", LINK, "https://site.test/a?secret=santa-2024", REDACTED,
        "santa-2024"),
]

ORDINARY_TEXT_ROWS = [
    Row("zip code with a colon", TEXT, "Ship to: 12 Main St, Springfield, zip code: 12345", KEPT),
    Row("ZIP Code in capitals", TEXT, "ZIP Code: 90210", KEPT),
    Row("postal code with a colon", TEXT, "Postal code: 06123, Sapporo", KEPT),
    Row("postal code is", TEXT, "Postal code is 06123", KEPT),
    Row("area code and a phone number", TEXT, "Area code: 415 555 0100", KEPT),
    Row("country code and a phone number", TEXT, "Country code: +82 10 0000 0000", KEPT),
    Row("error code", TEXT, "Error code: 1603", KEPT),
    Row("error code with eight digits", TEXT, "error code: 80070005", KEPT),
    Row("status code", TEXT, "Status code: 2001", KEPT),
    Row("HTTP status code", TEXT, "HTTP status code: 404", KEPT),
    Row("exit code", TEXT, "exit code: 1", KEPT),
    Row("promo code", TEXT, "Promo code: 2024 gets 20% off", KEPT),
    Row("product code", TEXT, "Product code: 12345678", KEPT),
    Row("course code", TEXT, "Course code: CS 1010", KEPT),
    Row("a code that is 2000 lines long", TEXT, "the code is 2000 lines long", KEPT),
    Row("my code is 1500 lines", TEXT, "my code is 1500 lines of python", KEPT),
    Row("a bug at a line", TEXT, "the bug in my code is at line 1205", KEPT),
    Row("the code is on a line", TEXT, "the code is on line 1234", KEPT),
    Row("source code with a year", TEXT, "source code: 2019 edition", KEPT),
    Row("a version after code", TEXT, "code: v1.2.3", KEPT),
    Row("a version number after code is", TEXT, "code is 3.11.4", KEPT),
    Row("meeting code in three groups", TEXT, "Meeting code: 812 3456 7890", KEPT),
    Row("a meeting passcode", TEXT, "Room passcode: 123456", REDACTED, "123456"),
    Row("a gate code", TEXT, "Gate code: 1234#", REDACTED, "1234"),
    Row("a door code", TEXT, "Door code is 4321", REDACTED, "4321"),
    Row("a wi-fi passcode", TEXT, "Wi-Fi passcode is 12345678", REDACTED, "12345678"),
    Row("a price and a code", TEXT, "Price: $1,299 with code: 2020", REDACTED, "2020"),
    Row("a phone number before code", TEXT, "Call 010-0000-0000 for the code: we open at 0900",
        KEPT),
    Row("a conference named OTP", TEXT, "The OTP 2023 conference was great", REDACTED, "2023"),
    Row("OTP and a date", TEXT, "OTP: see attachment 2024-12-08", KEPT),
    Row("a zip code with a four digit extension", TEXT, "the zip code is 94110-1234", KEPT),
    Row("a date and a code", TEXT, "Date: 2024-12-08, code: 2024", REDACTED, "code: 2024"),
    Row("a time after code", TEXT, "code: 12:30", KEPT),
    Row("QR code", TEXT, "QR code: 2468", KEPT),
    Row("barcode", TEXT, "barcode: 0123456789012", KEPT),
    Row("a phone number", TEXT, "Phone: +82-2-0000-0000", KEPT),
    Row("an order number", TEXT, "Order #12345678 confirmed", KEPT),
    Row("a tracking number in text", TEXT, "Tracking: 1Z999AA10123456784", KEPT),
    Row("a room code", TEXT, "Room code is 2B", KEPT),
    Row("a section code", TEXT, "Section code 1234", KEPT),
]

# One row for each ordinary shape that the security reviews of the scrub showed the scrub could take
# for a login, and for each ordinary value it still redacts on purpose: flags, page cursors, file
# paths, path words, nested links and numbers that go on after a mark.
FLAG_CURSOR_PATH_NESTED_LINK_AND_NUMBER_ROWS = [
    Row("pageToken with a page size", LINK,
        "https://api.test/v1/items?pageToken=CAoQAA&maxResults=30", KEPT),
    Row("nextPageToken", LINK, f"https://console.test/list?nextPageToken={PAGE_CURSOR}", COUNTED,
        field="in_other_values"),
    Row("continuationToken", LINK, f"https://app.test/feed?continuationToken={PAGE_CURSOR}",
        COUNTED, field="in_other_values"),
    Row("showPassword=false", LINK, "https://app.test/settings?showPassword=false", KEPT),
    Row("resetPassword=true", LINK, "https://app.test/settings?resetPassword=true", KEPT),
    Row("requireAuth=true", LINK, "https://app.test/page?requireAuth=true", KEPT),
    Row("otp=enabled and signature=none", LINK, "https://app.test/a?otp=enabled&signature=none",
        KEPT),
    Row("a flag word under a sometimes name", LINK, "https://app.test/a?code=true&key=none", KEPT),
    Row("auth=google", LINK, "https://app.test/login?auth=google", COUNTED,
        field="short_under_always"),
    Row("season_pass and day_pass", LINK, "https://travel.test/book?season_pass=gold&day_pass=weekend",
        COUNTED, field="short_under_always"),
    Row("auth with a word that has a capital", LINK, f"https://app.test/login?auth=Google{UUID[:4]}",
        REDACTED, f"Google{UUID[:4]}"),
    Row("object_key with a path to a file", LINK,
        f"https://files.test/bucket?object_key={FILE_KEY}", KEPT),
    Row("key with a path to a file", LINK, f"https://files.test/bucket?key={FILE_KEY}", COUNTED,
        field="under_sometimes"),
    Row("publishable_key", LINK, f"https://pay.test/checkout?publishable_key={SITE_KEY}", COUNTED,
        field="in_other_values"),
    Row("public_key", LINK, f"https://chain.test/address?public_key={SITE_KEY}", COUNTED,
        field="in_other_values"),
    Row("site_key", LINK, f"https://form.test/?site_key={SITE_KEY}", COUNTED,
        field="in_other_values"),
    Row("voucherCode and referral_code", LINK,
        f"https://shop.test/?voucherCode={SITE_KEY[:20]}&referral_code={SITE_KEY[20:]}", KEPT),
    Row("item_key and file_key", LINK,
        f"https://app.test/?item_key={SITE_KEY[:20]}&file_key={SITE_KEY[20:]}", KEPT),
    Row("a UUID after login", LINK, f"https://app.test/login/{UUID}", COUNTED,
        field="after_path_word"),
    Row("a UUID after signin", LINK, f"https://app.test/signin/{UUID}", COUNTED,
        field="after_path_word"),
    Row("a magic page that is a card game", LINK,
        "https://shop.test/magic-the-gathering/dmu2022boosterbox01", COUNTED,
        field="after_path_word"),
    Row("a verify page with a word between", LINK,
        "https://certs.test/verify/specialization/ABCD1234EFGH5678", KEPT),
    Row("a link in a value that holds signature=true", LINK,
        "https://redirect.test/?url=" + quote("https://site.test/a?signature=true", safe="")
        + "&x=1", KEPT),
    Row("a user name and no password in the address", LINK, "https://me@host.test/a", KEPT),
    Row("a port and an at sign in the path", LINK, "https://host.test:8080/a@b:c", KEPT),
    Row("a tracking id under a name made of capitals", LINK,
        f"https://social.test/x?FBCLID={PAGE_CURSOR}&utm_content={SITE_KEY}", KEPT),
    # --- ordinary values the scrub still redacts, on purpose -------------------------------------
    Row("a redirect to a page with a reset-shaped path", LINK,
        "https://redirect.test/?url=" + quote(f"https://news.test/reset/{HEX_ID}", safe=""),
        REDACTED, HEX_ID),
    Row("a search query that quotes a token link", LINK,
        "https://search.test/search?q="
        + quote(f"why does https://app.test/reset?token={TOKEN32} fail", safe=""), REDACTED,
        TOKEN32),
    Row("a search query with a www address that has a reset-shaped path", LINK,
        f"https://search.test/search?q=www.news.test/reset/{HEX_ID}", REDACTED, HEX_ID),
    Row("a redacted link and then an ordinary line", TEXT,
        f"see https://app.test/reset?token={TOKEN32}\nThanks for reading, see you soon", REDACTED,
        TOKEN32),
    Row("a www address with no login in it", TEXT, "visit www.example.test/about for details",
        KEPT),
    Row("a www address after an at sign", TEXT, "write to me@www.example.test/about", KEPT),
    Row("an address with a port and no user", TEXT, "ssh://host.test:22/repo", KEPT),
    # --- a number that goes on after a dot, a slash or the like --------------------------------
    Row("a tariff code", TEXT, "HS code: 8471.30.0100", KEPT),
    Row("a date after code", TEXT, "code: 2024/12/08", KEPT),
    Row("two numbers split by an underscore", TEXT, "Item code: 1234_5678", KEPT),
    Row("two numbers split by a comma", TEXT, "code: 1234,5678 units", KEPT),
    Row("a number and letters split by a slash", TEXT, "Booking code: 1234/AB", KEPT),
    Row("a decimal after code is", TEXT, "code is 12345678.90", KEPT),
    Row("a number with a dot before its wording", TEXT, "1234.5678 is your verification code",
        KEPT),
    Row("a capital code that goes on after a dot", TEXT, "verification code: AB12CD.EF", KEPT),
    Row("two numbers split by a plus", TEXT, "Ref code: 1234+5678", KEPT),
    Row("two numbers split by a colon", TEXT, "code: 1234:5678", KEPT),
    Row("a capital code that goes on after a hyphen", TEXT, "verification code: 7JR-W2Q-ABC", KEPT),
]

# One row for each shape the third security read of the scrub asked for: what stands after a line
# that ends in a redacted link, and the names that hold a state, a number used once, a list or an
# id.
LONG_LINE_START = "Here is the link to the page you asked for, it's quite long: "
APP = "https://app.test"
THIRD_READ_ROWS = [
    Row("a commit hash after a link at the end of a short line", TEXT,
        f"Fixed in {APP}/c?sig={TOKEN16}\n{HEX40}\nbye", REDACTED, TOKEN16, survives=HEX40),
    Row("a www address after a link at the end of a long line", TEXT,
        f"{LONG_LINE_START}{APP}/c?sig={TOKEN16}\nwww.example2024site.test/page", REDACTED,
        TOKEN16, survives="www.example2024site.test/page"),
    Row("a file name and a colon after a link at the end of a long line", TEXT,
        f"{LONG_LINE_START}{APP}/c?sig={TOKEN16}\nreport_2024_final_v2.pdf: attached",
        REDACTED, TOKEN16, survives="report_2024_final_v2.pdf: attached"),
    Row("a link after a link at the end of a long line", TEXT,
        f"{LONG_LINE_START}{APP}/c?sig={TOKEN16}\nhttps://b.test/next-link-2024", REDACTED,
        TOKEN16, survives="https://b.test/next-link-2024"),
    Row("a marker typed at the end of a long line, and a hash after it", TEXT,
        f"{LONG_LINE_START}{MARK}\n{HEX40}", KEPT),
    Row("a state, a nonce and a client id on an OAuth link", LINK,
        f"{APP}/cb?state={TOKEN32}&nonce={TOKEN32}&client_id={TOKEN32}", KEPT),
    Row("a list id and a user id", LINK,
        f"{APP}/feed?list={TOKEN32}&userId={TOKEN32}&user_id={TOKEN32}", KEPT),
    Row("a plain id", LINK, f"{APP}/item?id={TOKEN32}", KEPT),
    Row("a ticket pass that holds a word", LINK, "https://ski.test/buy?ski_pass=gold", COUNTED,
        field="short_under_always"),
]

# Rows for the shapes the fourth security read of the scrub asked for: the names that stay ids while
# a session id goes, the ticket passes, two codes side by side, and what stands after a line that is
# too long for a wrap (81 characters, or 100 because of the link on it) or that a wrap could have
# cut (76, with a typed marker, a file name, a version or a www address on the next line).
LONG_LINE = f"{LONG_LINE_START}{APP}/c?sig={TOKEN16}"
WRAPPED_LINE = f"{APP}/c?sig={TOKEN16}".rjust(76)
LINE_OF_81 = f"{APP}/c?sig={TOKEN16}".rjust(81)
ORDINARY_NEXT_LINES = (
    ("a commit hash", HEX40),
    ("a file name", "report_2024_final_v2.pdf"),
    ("a version", "v1.2.3-beta.4+build.5678.abc"),
    ("an invoice number", "INV-2024-000123456-ABCDEF"),
    ("a mixed id", "a1B2c3D4e5F6g7H8i9J0k1L2"),
)
ID_NAMES = ("auth_id", "token_id", "secret_id", "api_key_id", "refreshTokenId", "sso_id",
            "login_id", "access_key_id")
FOURTH_READ_ROWS = [
    Row("a checkout page's session_id", LINK,
        f"https://shop.test/success?session_id=cs_live_{TOKEN32}", REDACTED, TOKEN32),
    Row("two codes side by side", TEXT,
        "verification code: 80145098 123456 is your verification code", KEPT),
    Row("a ticket pass that is a day pass", LINK, "https://ski.test/buy?day_pass=weekend", COUNTED,
        field="short_under_always"),
    Row("a ticket pass that is a boarding pass", LINK, "https://air.test/trip?boarding_pass=gold",
        COUNTED, field="short_under_always"),
    Row("a ticket pass that is a bus pass", LINK, "https://bus.test/buy?bus_pass=monthly", COUNTED,
        field="short_under_always"),
    Row("a marker typed at the end of a wrapped line, and a hash after it", TEXT,
        f"{MARK}".rjust(76) + f"\n{HEX40}", KEPT),
    Row("a line of 81 characters, and an id after it", TEXT,
        f"{LINE_OF_81}\n{TOKEN32}", REDACTED, TOKEN16, survives=TOKEN32),
    Row("a file name after a wrapped line", TEXT, f"{WRAPPED_LINE}\nreport_2024_final_v2.pdf",
        REDACTED, TOKEN16, survives="report_2024_final_v2.pdf"),
    Row("a version after a wrapped line", TEXT, f"{WRAPPED_LINE}\nv1.2.3-beta.4+build.5678.abc",
        REDACTED, TOKEN16, survives="v1.2.3-beta.4+build.5678.abc"),
    Row("a www address with a path after a wrapped line", TEXT,
        f"{WRAPPED_LINE}\nwww.example2024site.test/page", REDACTED, TOKEN16,
        survives="www.example2024site.test/page"),
] + [
    Row(f"{label} after a link at the end of a line of 100 characters", TEXT,
        f"{LONG_LINE}\n{next_line}", REDACTED, TOKEN16, survives=next_line)
    for label, next_line in ORDINARY_NEXT_LINES
] + [
    Row(f"{name} holds an id", LINK, f"{APP}/x?{name}={TOKEN32}", KEPT) for name in ID_NAMES
]

# Rows for the three small points the fifth read left open: a page cursor word keeps
# a name that is only a cursor, and an always name that ends in `code` or `key` still gets the
# sometimes tier's verdict, split or joined. A quoted line after a line too long for a wrap, after
# a line of another depth, or a quoted file name, stays whole. A link with a code wording in it
# stays whole after a wrapped rest has been redacted.
QUOTED_WRAPPED_LINE = f"> {'x' * (76 - len(f'{APP}/c?sig={TOKEN16}') - 1)} {APP}/c?sig={TOKEN16}"
FIFTH_READ_ROWS = [
    Row("sync_oob_code with a plain word", LINK, f"{APP}/list?sync_oob_code=python", COUNTED,
        field="under_sometimes"),
    Row("next_apikey with a plain word", LINK, f"{APP}/list?next_apikey=python", COUNTED,
        field="under_sometimes"),
    Row("an ordinary code wording on the line after a wrapped line", TEXT,
        f"{WRAPPED_LINE}\nMeeting code: 482910", REDACTED, TOKEN16,
        survives="Meeting code: 482910"),
    Row("a quoted file name after a quoted wrapped line", TEXT,
        f"{QUOTED_WRAPPED_LINE}\n> report_2024_final_v2.pdf", REDACTED, TOKEN16,
        survives="report_2024_final_v2.pdf"),
    Row("a quoted id after a quoted line of another depth", TEXT,
        f"> {QUOTED_WRAPPED_LINE}\n> {TOKEN32}", REDACTED, TOKEN16, survives=TOKEN32),
    Row("next_page_token", LINK, f"{APP}/list?next_page_token={PAGE_CURSOR}", COUNTED,
        field="in_other_values"),
    Row("page_token", LINK, f"{APP}/list?page_token={PAGE_CURSOR}", COUNTED,
        field="in_other_values"),
    Row("next_pass_code with a plain word", LINK, f"{APP}/list?next_pass_code=python", COUNTED,
        field="under_sometimes"),
    Row("a quoted id after a line of 81 characters", TEXT,
        f"{LINE_OF_81}\n> {TOKEN32}", REDACTED, TOKEN16, survives=TOKEN32),
    Row("a quoted file name after a wrapped line", TEXT,
        f"{WRAPPED_LINE}\n> report_2024_final_v2.pdf", REDACTED, TOKEN16,
        survives="report_2024_final_v2.pdf"),
    Row("a link with a code wording in it, after a wrapped rest", TEXT,
        f"{WRAPPED_LINE}\n{TOKEN32}\n{APP}/docs/otp:482910", REDACTED, TOKEN16,
        survives=f"{APP}/docs/otp:482910"),
]

ORDINARY_TABLE = (ORDINARY_LINK_ROWS + ORDINARY_TEXT_ROWS
                  + FLAG_CURSOR_PATH_NESTED_LINK_AND_NUMBER_ROWS + THIRD_READ_ROWS
                  + FOURTH_READ_ROWS + FIFTH_READ_ROWS)
