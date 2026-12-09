"""List made-up links and texts that hold a login, and what the scrub must do with each one.

This table is frozen: a row can be added and never removed. A row that is not `redacted` is a
login the scrub leaves in place on purpose until a better rule exists. A row that is `kept and
counted` names the `Leftovers` field that shows it, and a row that is `kept` is not shown in any
field a source reports. Every value is made up and built at run time.
"""
from __future__ import annotations

from urllib.parse import quote

from tests.ingest.scrub_made_up import (
    BASE64_VALUE,
    COUNTED,
    DOT_CODE,
    HEX32,
    HEX40,
    HEX64,
    HEX512,
    JWT,
    KEPT,
    KEY_VALUE,
    LINK,
    LONG_CODE,
    PASSWORD,
    REDACTED,
    SLASH_CODE,
    SOFT_HYPHEN,
    WORD_JOINER,
    ZERO_WIDTH_JOINER,
    ZERO_WIDTH_NON_JOINER,
    ZERO_WIDTH_SPACE,
    BYTE_ORDER_MARK,
    Row,
    TEXT,
    TOKEN6,
    TOKEN16,
    TOKEN20,
    TOKEN22,
    TOKEN32,
    UPPER_HEX32,
    URL_SAFE,
    UUID,
    make_value,
)

APP = "https://app.test"
API = "https://api.test/v1"
# The first line of a wrapped token is 60 to 80 characters before the scrub, as mail wrapped at
# 72 to 78 characters makes it.
WRAPPED_LEAD = "Reset your password with this link: "
CAS_TICKET = f"ST-12345-{TOKEN22}-cas"
SECURITY_TOKEN = make_value("security-token", 300)
UNSUBSCRIBE_PART = make_value("unsubscribe", 25, "0123456789abcdef")
SAML_VALUE = make_value("saml", 200)
CLOUD_SIGNATURE = make_value("cloud-signature", 200, URL_SAFE + "~")

LOGIN_ROWS = [
    # --- a reset, sign-in or confirm page with the login in the path ---------------------------
    Row("reset word with an underscore, 40 hex", LINK,
        f"https://app.test/password_reset/{HEX40}", REDACTED, HEX40),
    Row("reset deeper in the path, email kept", LINK,
        f"{APP}/password/reset/{HEX64}?email=a%40b.test", REDACTED, HEX64),
    Row("reset, short id then token", LINK,
        f"{APP}/reset/MQ/{TOKEN6}-{HEX32}/", REDACTED, HEX32),
    Row("account reset, 10 digit id then token", LINK,
        f"https://shop.test/account/reset/7123456789/{HEX32}-1700000000", REDACTED, HEX32),
    Row("account activate, 10 digit id then token", LINK,
        f"https://shop.test/account/activate/7123456789/{HEX32}-1700000000", REDACTED, HEX32),
    Row("reset-password after a path word", LINK,
        f"https://org.test/signin/reset-password/{TOKEN20}", REDACTED, TOKEN20),
    Row("welcome page", LINK, f"https://org.test/welcome/{TOKEN20}", KEPT, TOKEN20),
    Row("sign-in page name run into one word", LINK,
        f"https://www.notes.test/loginwithemail/{TOKEN32}", COUNTED, TOKEN32,
        field="after_path_word"),
    Row("reset-password in a hash route", LINK, f"{APP}/#/reset-password/{TOKEN32}", REDACTED,
        TOKEN32),
    Row("verify in a hash-bang route", LINK, f"{APP}/#!/verify/{TOKEN32}", REDACTED, TOKEN32),
    Row("reset with a token in a hash route query", LINK, f"{APP}/#/reset?token={TOKEN32}",
        REDACTED, TOKEN32),
    Row("activate", LINK, f"{APP}/activate/{TOKEN32}", REDACTED, TOKEN32),
    Row("invitation, token then accept", LINK, f"{APP}/invitations/{TOKEN32}/accept", REDACTED,
        TOKEN32),
    Row("signin", LINK, f"{APP}/signin/{TOKEN32}", REDACTED, TOKEN32),
    Row("sign-in under another word", LINK, f"{APP}/auth/sign-in/{TOKEN32}", REDACTED, TOKEN32),
    Row("verify-email", LINK, f"{APP}/verify-email/{TOKEN32}", REDACTED, TOKEN32),
    Row("confirm after another word", LINK, f"{APP}/email/confirm/{TOKEN32}", REDACTED, TOKEN32),
    Row("confirm-email", LINK, f"{APP}/confirm-email/{TOKEN32}", REDACTED, TOKEN32),
    Row("magic-link", LINK, f"{APP}/magic-link/{TOKEN32}", REDACTED, TOKEN32),
    Row("reset with a UUID", LINK, f"{APP}/reset/{UUID}", REDACTED, UUID),
    Row("verify with a token and a file ending", LINK, f"{APP}/verify/{TOKEN32}.html", COUNTED,
        TOKEN32, field="after_path_word"),
    Row("token after a word that is not a path word", LINK, f"{APP}/auth/token/{TOKEN32}",
        KEPT, TOKEN32),
    Row("one long segment that starts with a word and a dash", LINK,
        f"https://team.test/z-app-{'1' * 12}-{'2' * 13}-{HEX64}", KEPT, HEX64),
    Row("unsubscribe path", LINK, f"https://list.test/unsubscribe/{TOKEN32}", KEPT, TOKEN32),
    Row("token in the path after a plain word", LINK, f"{APP}/s/{TOKEN32}/inbox", KEPT,
        TOKEN32),
    Row("JWT as a path segment after a path word", LINK, f"{APP}/magic/{JWT}", REDACTED, JWT),
    # --- a login in a query or a fragment, by name ----------------------------------------------
    Row("reset_password_token", LINK, f"{APP}/users/password/edit?reset_password_token={TOKEN20}",
        REDACTED, TOKEN20),
    Row("confirmation_token", LINK, f"{APP}/users/confirmation?confirmation_token={TOKEN20}",
        REDACTED, TOKEN20),
    Row("key and login in one query", LINK,
        f"https://blog.test/wp-login.php?action=rp&key={TOKEN20}&login=me", REDACTED, TOKEN20),
    Row("ticket after reset, empty fragment", LINK,
        f"https://tenant.test/lo/reset?ticket={TOKEN32}#", REDACTED, TOKEN32),
    Row("ticket on an email check page", LINK,
        f"https://tenant.test/u/email-verification?ticket={TOKEN32}#", REDACTED, TOKEN32),
    Row("oobCode and apiKey in a query", LINK,
        f"https://proj.test/__/auth/action?mode=resetPassword&oobCode={LONG_CODE}"
        f"&apiKey={KEY_VALUE}&lang=en", REDACTED, LONG_CODE),
    Row("oobCode before the continue link", LINK,
        f"https://proj.test/__/auth/action?apiKey={KEY_VALUE}&mode=signIn&oobCode={LONG_CODE}"
        f"&continueUrl=https://app.test/", REDACTED, LONG_CODE),
    Row("token with type and redirect", LINK,
        f"https://xyz.test/auth/v1/verify?token={HEX40}&type=magiclink&redirect_to={APP}",
        REDACTED, HEX40),
    Row("implicit grant in the fragment", LINK,
        f"{APP}/#access_token={JWT}&expires_in=3600&refresh_token={TOKEN22}&token_type=bearer",
        REDACTED, TOKEN22),
    Row("token and email after a callback URL", LINK,
        f"{APP}/api/auth/callback/email?callbackUrl=https%3A%2F%2Fapp.test&token={HEX64}"
        f"&email=a%40b.test", REDACTED, HEX64),
    Row("short hex token with a state", LINK,
        f"{APP}/m/callback/email?token={HEX40[:16]}&operation=login&state=medium", REDACTED,
        HEX40[:16]),
    Row("code in a query beside a state", LINK,
        f"{APP}/cb?state=xyz&code={SLASH_CODE}&scope=email%20profile&authuser=0&prompt=none",
        REDACTED, SLASH_CODE),
    Row("code with dots and a session_state", LINK,
        f"{APP}/cb?code={DOT_CODE}&state=abc&session_state={UUID}", REDACTED, DOT_CODE),
    Row("access_token in the fragment", LINK,
        f"{APP}/cb#access_token=at.{LONG_CODE}&token_type=Bearer&expires_in=3599&scope=email",
        REDACTED, LONG_CODE),
    Row("id_token in the fragment", LINK, f"{APP}/cb#id_token={JWT}&state=s", REDACTED, JWT),
    Row("oauth_token and oauth_verifier", LINK,
        f"{APP}/cb?oauth_token={TOKEN22}&oauth_verifier={TOKEN20}", REDACTED, TOKEN22),
    Row("five digit code", LINK, f"{APP}/cb?code=12345&state=s", COUNTED, "12345",
        field="under_sometimes"),
    Row("six digit pin", LINK, f"{API}?pin=123456", REDACTED, "123456"),
    Row("four digit otp", LINK, f"{API}?otp=4321", REDACTED, "4321"),
    Row("pass beside a user", LINK, f"{API}?user=me&pass={PASSWORD}", REDACTED, PASSWORD),
    Row("passcode", LINK, f"{API}?passcode={TOKEN20}", REDACTED, TOKEN20),
    Row("apikey", LINK, f"{API}?apikey={TOKEN32}", REDACTED, TOKEN32),
    Row("apiKey in camel case", LINK, f"{API}?apiKey={TOKEN32}", REDACTED, TOKEN32),
    Row("accessToken in camel case", LINK, f"{API}?accessToken={TOKEN32}", REDACTED, TOKEN32),
    Row("authToken in camel case", LINK, f"{API}?authToken={TOKEN32}", REDACTED, TOKEN32),
    Row("access_key", LINK, f"{API}?access_key={TOKEN32}", REDACTED, TOKEN32),
    Row("api-key", LINK, f"{API}?api-key={TOKEN32}", REDACTED, TOKEN32),
    Row("x-api-key", LINK, f"{API}?x-api-key={TOKEN32}", REDACTED, TOKEN32),
    Row("private_token", LINK, f"{API}/projects?private_token=pat-{TOKEN22}", REDACTED,
        TOKEN22),
    Row("client_secret", LINK, f"{APP}/oauth?client_id=abc&client_secret={TOKEN32}", REDACTED,
        TOKEN32),
    Row("clientSecret in camel case", LINK, f"{APP}/oauth?clientId=abc&clientSecret={TOKEN32}",
        REDACTED, TOKEN32),
    Row("authkey", LINK, f"{API}?authkey={TOKEN32}", REDACTED, TOKEN32),
    Row("appkey and appsecret", LINK, f"{API}?appkey={TOKEN32}&appsecret={TOKEN32}", REDACTED,
        f"appsecret={TOKEN32}"),
    Row("JWT in a jwt parameter", LINK, f"{API}?jwt={JWT}", REDACTED, JWT),
    Row("bearer parameter", LINK, f"{API}?bearer={TOKEN32}", REDACTED, TOKEN32),
    Row("nested name in brackets", LINK, f"{API}?auth[token]={TOKEN32}", REDACTED, TOKEN32),
    Row("nested name in encoded brackets", LINK,
        f"{API}?user%5Breset_password_token%5D={TOKEN32}", REDACTED, TOKEN32),
    Row("hmac", LINK,
        f"{APP}/install?hmac={HEX64}&shop=s.example.test&timestamp=1700000000", COUNTED, HEX64,
        field="in_other_values"),
    Row("credential", LINK, f"{API}?credential={TOKEN32}", COUNTED, TOKEN32,
        field="in_other_values"),
    Row("cas-style ticket", LINK, f"{APP}/cas/login?service=x&ticket={CAS_TICKET}", REDACTED,
        TOKEN22),
    Row("a response value", LINK, f"{APP}/acs?SAMLResponse={SAML_VALUE}", COUNTED, SAML_VALUE,
        field="in_other_values"),
    Row("ott", LINK, f"{APP}/login?ott={TOKEN32}", REDACTED, TOKEN32),
    Row("t", LINK, f"{APP}/login?t={TOKEN32}", COUNTED, TOKEN32, field="in_other_values"),
    Row("authorization", LINK, f"{APP}/v1?authorization={TOKEN32}", REDACTED, TOKEN32),
    Row("a name with an encoded space", LINK, f"{APP}/v1?api%20key={TOKEN32}", COUNTED, TOKEN32,
        field="in_other_values"),
    Row("a name with a plus", LINK, f"{APP}/v1?+token={TOKEN32}", COUNTED, TOKEN32,
        field="in_other_values"),
    Row("a name and its equals sign encoded", LINK, f"{APP}/v1?token%3D{TOKEN32}", KEPT,
        TOKEN32),
    Row("a value cut by a literal question mark", LINK, f"{APP}/v1?token=ab?{TOKEN32}", REDACTED,
        TOKEN32),
    Row("a value with an encoded ampersand", LINK, f"{APP}/v1?token=ab%26{TOKEN32}", REDACTED,
        TOKEN32),
    Row("pwd after a path number", LINK, f"https://meet.test/j/81234567890?pwd={TOKEN32}.1",
        REDACTED, TOKEN32),
    Row("JWT in a short name", LINK, f"https://list.test/u?t={JWT}", REDACTED, JWT),
    Row("signed parts with plain names", LINK,
        f"https://list.test/unsubscribe?u={UNSUBSCRIBE_PART}&id={HEX40[:10]}&e={HEX40[10:20]}"
        f"&c={HEX40[20:30]}", COUNTED, UNSUBSCRIBE_PART, field="in_other_values"),
    # --- signed downloads ----------------------------------------------------------------------
    Row("signed download, long security token and signature", LINK,
        f"https://bucket.test/f.pdf?X-Sign-Algorithm=HMAC-SHA256&X-Sign-Date=20261208T000000Z"
        f"&X-Sign-Expires=604800&X-Sign-Security-Token={SECURITY_TOKEN}&X-Sign-Headers=host"
        f"&X-Sign-Signature={HEX64}", REDACTED, HEX64),
    Row("signed download, old style, encoded base64 signature", LINK,
        f"https://bucket.test/f.pdf?Expires=1800000000&Signature={quote(BASE64_VALUE, safe='')}",
        REDACTED, BASE64_VALUE),
    Row("signed download, long hex signature", LINK,
        f"https://storage.test/b/o?X-Cloud-Algorithm=RSA-SHA256&X-Cloud-Expires=604800"
        f"&X-Cloud-Headers=host&X-Cloud-Signature={HEX512}", REDACTED, HEX512),
    Row("signed download, sig with an encoded base64 value", LINK,
        f"https://acct.test/c/f.pdf?sv=2022-11-02&ss=b&sp=r&se=2027-01-01T00:00:00Z&spr=https"
        f"&sig={quote(BASE64_VALUE, safe='')}", REDACTED, BASE64_VALUE),
    Row("signed download, signature then key pair", LINK,
        f"https://cdn.test/f.mp4?Expires=1800000000&Signature={CLOUD_SIGNATURE}"
        f"&Key-Pair-Id=K2{TOKEN16}", REDACTED, CLOUD_SIGNATURE),
    Row("a key named rlkey", LINK,
        f"https://files.test/scl/fi/{TOKEN22.lower()}/f.pdf?rlkey={TOKEN20.lower()}&dl=0",
        KEPT, TOKEN20.lower()),
    # --- invitations ------------------------------------------------------------------------
    Row("invite with a long last segment", LINK,
        f"https://join.test/t/ws/shared_invite/zt-{TOKEN16.lower()}-{TOKEN22}", COUNTED,
        TOKEN22, field="after_path_word"),
    Row("invite code as the whole path", LINK, f"https://chat.test/{TOKEN22}", KEPT, TOKEN22),
    # --- sessions ------------------------------------------------------------------------------
    Row("jsessionid as a matrix parameter", LINK,
        f"https://bank.test/app;jsessionid={UPPER_HEX32}?x=1", REDACTED, UPPER_HEX32),
    Row("jsessionid in the query", LINK, f"https://bank.test/app?jsessionid={UPPER_HEX32}",
        REDACTED, UPPER_HEX32),
    Row("PHPSESSID", LINK, f"https://forum.test/index.php?PHPSESSID={HEX32[:26]}", REDACTED,
        HEX32[:26]),
    Row("a session id inside parentheses in the path", LINK,
        f"https://old.test/(S({TOKEN22.lower()}))/default.aspx", KEPT, TOKEN22.lower()),
    # --- a login inside a link inside a value -------------------------------------------------
    Row("a reset link in an unencoded value", LINK,
        f"{APP}/login?next=https://b.test/reset?token={TOKEN32}", REDACTED, TOKEN32),
    Row("a reset link in an encoded value", LINK,
        "https://redirect.test/?url=" + quote(f"{APP}/reset?token={TOKEN32}", safe=""), REDACTED,
        TOKEN32),
    Row("a reset link in a safe-link wrapper", LINK,
        "https://wrap.test/?url=" + quote(f"{APP}/password/reset/{HEX64}?email=a@b.test", safe="")
        + "&data=05%7C02%7C&sdata=abc%3D&reserved=0", REDACTED, HEX64),
    Row("a reset link in a redirect with q and sa", LINK,
        "https://search.test/url?q=" + quote(f"{APP}/reset/{TOKEN32}", safe=":/")
        + "&sa=D&source=editors", REDACTED, TOKEN32),
    Row("a code link in a click-tracking wrapper", LINK,
        "https://click.test/ls/click?url=" + quote(f"{APP}/verify?code={TOKEN32}", safe=""),
        REDACTED, TOKEN32),
    Row("a link encoded twice", LINK,
        "https://r.test/?u=" + quote(quote(f"{APP}/?token={TOKEN32}", safe=""), safe=""),
        REDACTED, TOKEN32),
    # --- a login in the address ----------------------------------------------------------------
    Row("a password in the address", LINK, f"https://me:{PASSWORD}@host.test/", REDACTED,
        PASSWORD),
    Row("a password in an ftp address", LINK, f"ftp://me:{PASSWORD}@files.test/", REDACTED,
        PASSWORD),
]

TEXT_ROWS = [
    # --- a code, before and after its wording ---------------------------------------------------
    Row("code on the line after its wording", TEXT, "Your verification code is:\n\n482910\n",
        KEPT, "482910"),
    Row("code before its wording", TEXT, "482910 is your verification code", REDACTED, "482910"),
    Row("code with a letter before it and a word between", TEXT,
        "G-482910 is your example verification code.", REDACTED, "482910"),
    Row("a for-clause between the wording and the code", TEXT,
        "Your verification code for Example is 482910.", KEPT, "482910"),
    Row("a sentence between the wording and the code", TEXT,
        "Enter this code to sign in: 482910", KEPT, "482910"),
    Row("a longer lead-in", TEXT, "Use this code to verify your email: 482910", KEPT, "482910"),
    Row("a dash after the word code", TEXT, "Your code - 482910", KEPT, "482910"),
    Row("two groups with no colon", TEXT, "Your chat app code 482-910", KEPT, "482-910"),
    Row("five digits after a name and code", TEXT, "Messenger code 48291", KEPT, "48291"),
    Row("login code", TEXT, "Your login code: 482910", REDACTED, "482910"),
    Row("one-time password", TEXT, "Your one-time password is 482910", REDACTED, "482910"),
    Row("one-time PIN", TEXT, "Your one-time PIN is 482910", KEPT, "482910"),
    Row("PIN is", TEXT, "Your PIN is 4829", KEPT, "4829"),
    Row("2FA code is", TEXT, "Your 2FA code is 482910", REDACTED, "482910"),
    Row("authentication code with a colon", TEXT, "Your authentication code: 482910", REDACTED,
        "482910"),
    Row("OTP followed by a long clause", TEXT, "Your OTP for transaction at SHOP is 482910",
        KEPT, "482910"),
    Row("a note in brackets between the wording and the code", TEXT,
        "Your one-time code (valid 10 min) is 482910", KEPT, "482910"),
    Row("an upper-case code with a hyphen", TEXT, "Your confirmation code is 7JR-W2Q", REDACTED,
        "7JR-W2Q"),
    Row("an upper-case code after a game-style wording", TEXT, "Game guard code: F4K2M", KEPT,
        "F4K2M"),
    Row("three pairs of digits", TEXT, "Your code is 48 29 10", KEPT, "48 29 10"),
    Row("a no-break space inside the code", TEXT, "Your code is 482 910", KEPT, "482"),
    Row("full-width digits", TEXT, "Your code is ４８２９１０", KEPT, "４８２９１０"),
    Row("a code in a Korean message", TEXT, "[Web발신] [Example] 인증번호 [482910]를 입력해주세요",
        KEPT, "482910"),
    Row("a code in a Japanese message", TEXT, "認証コード：482910", KEPT, "482910"),
    Row("a code in a French message", TEXT, "Votre code de vérification est 482910", KEPT,
        "482910"),
    Row("a code in a German message", TEXT, "Ihr Bestätigungscode lautet 482910", KEPT, "482910"),
    Row("a code in a Spanish message", TEXT, "Tu código es 482910", KEPT, "482910"),
    Row("a code in a Chinese message", TEXT, "您的验证码是 482910", KEPT, "482910"),
    # --- a link in text ------------------------------------------------------------------------
    Row("a link right after Korean text", TEXT,
        f"재설정은 여기{APP}/reset?token={TOKEN32}", REDACTED, TOKEN32),
    Row("a link right after Japanese text", TEXT,
        f"パスワードの再設定はこちら{APP}/reset?token={TOKEN32}", REDACTED, TOKEN32),
    Row("a link right after a letter", TEXT, f"Reset your password{APP}/reset?token={TOKEN32}",
        REDACTED, TOKEN32),
    Row("a link right after a digit", TEXT, f"step1{APP}/reset?token={TOKEN32}", REDACTED,
        TOKEN32),
    Row("a link with no scheme, www", TEXT, f"www.app.test/reset?token={TOKEN32}", REDACTED,
        TOKEN32),
    Row("a link with no scheme, bare host", TEXT, f"app.test/reset/{TOKEN32}", KEPT, TOKEN32),
    Row("a mailto link", TEXT, f"mailto:a@b.test?token={TOKEN32}", KEPT, TOKEN32),
    Row("a link wrapped over two lines", TEXT, f"{APP}/reset/{TOKEN32[:16]}\n{TOKEN32[16:]}",
        REDACTED, TOKEN32[:16]),
    Row("a link in a double-quoted href", TEXT, f'<a href="{APP}/?token={TOKEN32}">x</a>',
        REDACTED, TOKEN32),
    Row("a link in a single-quoted href", TEXT, f"<a href='{APP}/?token={TOKEN32}'>x</a>",
        REDACTED, TOKEN32),
    Row("a link in an href with an encoded ampersand", TEXT,
        f'<a href="{APP}/?a=1&amp;token={TOKEN32}">x</a>', REDACTED, TOKEN32),
    Row("a link followed by Korean text", TEXT, f"링크: {APP}/?token={TOKEN32}입니다", REDACTED,
        TOKEN32),
    Row("a password in the address, in text", TEXT, f"https://me:{PASSWORD}@host.test/", REDACTED,
        PASSWORD),
    Row("a key in prose", TEXT, f"my api key is {TOKEN32}", KEPT, TOKEN32),
    Row("a password in prose", TEXT, f"password: {PASSWORD}", KEPT, PASSWORD),
]

# One row for each shape the security review of the scrub found, fixed or left open.
EXTRA_SHAPE_ROWS = [
    Row("a login after a raw Korean path in text", TEXT,
        f"{APP}/위키/{TOKEN6}?token={TOKEN32}", KEPT, TOKEN32),
    Row("two links split by a comma", TEXT,
        f"{APP}/?token={TOKEN32},{APP}/?sig={HEX40}", REDACTED, HEX40),
    Row("a link with no parameter name as the whole query", LINK,
        f"{APP}/?" + quote(f"{APP}/reset?token={TOKEN32}", safe=""), KEPT, TOKEN32),
    Row("a bare token as the whole query", LINK, f"{APP}/verify?{TOKEN32}", KEPT, TOKEN32),
    Row("a letter and a hyphen before the code", TEXT, "Your code is G-482910", KEPT, "482910"),
    Row("a letter and a hyphen before the code after otp", TEXT, "OTP: G-482910", KEPT,
        "482910"),
    Row("letters then digits after passcode", TEXT, "passcode AB1234", KEPT, "AB1234"),
    Row("digits then letters after a plain code wording", TEXT, "Your code: 1234AB", KEPT,
        "1234AB"),
]

# One row for each shape that the security reviews of the scrub found after the first version, fixed
# or left open: codes, addresses, names, path words, cut tokens and www links.
CODE_ADDRESS_NAME_PATH_AND_CUT_TOKEN_ROWS = [
    # --- a code that is followed by a mark and more is whole; closing marks still redact -------
    Row("a code with a full stop after it", TEXT, "code: 1234.", REDACTED, "1234"),
    Row("a code with a comma and a space after it", TEXT, "code: 1234, thanks", REDACTED, "1234"),
    Row("a code that ends a sentence", TEXT, "Your code is 482910. Thanks", REDACTED, "482910"),
    Row("a code with an invisible character inside", TEXT,
        f"Your code is 4821{ZERO_WIDTH_SPACE}56 ok", REDACTED, "56"),
    # --- a password in the address --------------------------------------------------------------
    Row("a token as the password of a clone address", LINK,
        f"https://x-access-token:{TOKEN20}@code.test/o/r.git", REDACTED, TOKEN20),
    Row("a password with an at sign in it", LINK, f"https://me:p@{TOKEN16}@host.test/", REDACTED,
        f"p@{TOKEN16}"),
    Row("a password after a user name that is a marker", LINK,
        f"https://[REDACTED:MADE_UP_NAME]:{PASSWORD}@host.test/", REDACTED, PASSWORD),
    Row("a password in an address with no scheme", LINK, f"//me:{PASSWORD}@host.test/x", REDACTED,
        PASSWORD),
    Row("a password in an ssh address in text", TEXT,
        f"git clone ssh://git:{PASSWORD}@host.test:22/repo now", REDACTED, PASSWORD),
    Row("a password in a link in text", TEXT, f"clone https://me:{PASSWORD}@host.test/ now",
        REDACTED, PASSWORD),
    # --- names -----------------------------------------------------------------------------------
    Row("APIToken", LINK, f"{API}?APIToken={TOKEN32}", REDACTED, TOKEN32),
    Row("IDToken", LINK, f"{API}?IDToken={TOKEN32}", REDACTED, TOKEN32),
    Row("authtoken in one word", LINK, f"{API}?authtoken={TOKEN32}", REDACTED, TOKEN32),
    Row("accesstoken in one word", LINK, f"{API}?accesstoken={TOKEN32}", REDACTED, TOKEN32),
    Row("clientsecret in one word", LINK, f"{API}?clientsecret={TOKEN32}", REDACTED, TOKEN32),
    Row("a token with an underscore in front", LINK, f"{APP}/form?_token={TOKEN16}&name=a",
        REDACTED, TOKEN16),
    # --- the path --------------------------------------------------------------------------------
    Row("reset, a 13 digit id then token", LINK,
        f"https://shop.test/account/reset/7123456789012/{HEX32}-1700000000", REDACTED, HEX32),
    Row("verify with a UUID", LINK, f"{APP}/verify/{UUID}", REDACTED, UUID),
    Row("confirm with a UUID", LINK, f"{APP}/confirm/{UUID}", REDACTED, UUID),
    Row("magic with a UUID", LINK, f"{APP}/magic/{UUID}", REDACTED, UUID),
    Row("activate with a UUID", LINK, f"{APP}/activate/{UUID}", REDACTED, UUID),
    Row("invite with a UUID", LINK, f"{APP}/invite/{UUID}", REDACTED, UUID),
    Row("reset_password with an underscore", LINK, f"{APP}/reset_password/{TOKEN32}", REDACTED,
        TOKEN32),
    Row("verify_email with an underscore", LINK, f"{APP}/verify_email/{TOKEN32}", REDACTED,
        TOKEN32),
    Row("confirm_email with an underscore", LINK, f"{APP}/confirm_email/{TOKEN32}", REDACTED,
        TOKEN32),
    Row("a reset page run into one word", LINK, f"{APP}/resetpassword/{TOKEN32}", REDACTED,
        TOKEN32),
    Row("a verify page run into one word", LINK, f"{APP}/verifyemail/{TOKEN32}", REDACTED,
        TOKEN32),
    Row("a path word at the end of a segment", LINK, f"{APP}/team-invite/{TOKEN32}", COUNTED,
        TOKEN32, field="after_path_word"),
    Row("a path word at the start of a segment", LINK, f"{APP}/login-with/{TOKEN32}", COUNTED,
        TOKEN32, field="after_path_word"),
    # --- invisible characters and wrapped lines cut a token in two -----------------------------
    Row("a link cut by a zero-width space", TEXT,
        f"{APP}/reset?token={TOKEN32[:12]}{ZERO_WIDTH_SPACE}{TOKEN32[12:]}", REDACTED,
        TOKEN32[12:]),
    Row("a link cut by a soft hyphen", TEXT,
        f"{APP}/reset?token={TOKEN32[:12]}{SOFT_HYPHEN}{TOKEN32[12:]}", REDACTED, TOKEN32[12:]),
    Row("a link cut by a zero-width joiner and a non-joiner", TEXT,
        f"{APP}/reset?token={TOKEN32[:8]}{ZERO_WIDTH_JOINER}{TOKEN32[8:16]}"
        f"{ZERO_WIDTH_NON_JOINER}{TOKEN32[16:]}", REDACTED, TOKEN32[16:]),
    Row("a link cut by a word joiner and a byte order mark", TEXT,
        f"{APP}/reset?token={TOKEN32[:8]}{WORD_JOINER}{TOKEN32[8:16]}{BYTE_ORDER_MARK}"
        f"{TOKEN32[16:]}", REDACTED, TOKEN32[16:]),
    Row("a path cut by a zero-width space", TEXT,
        f"{APP}/reset/{TOKEN32[:16]}{ZERO_WIDTH_SPACE}{TOKEN32[16:]}", REDACTED, TOKEN32[16:]),
    Row("a link wrapped, and the rest of the token on the next line", TEXT,
        f"{WRAPPED_LEAD}{APP}/reset?token={TOKEN32[:10]}\n{TOKEN32[10:]}\nbye", REDACTED,
        TOKEN32[10:]),
    Row("a link wrapped over three lines", TEXT,
        f"{WRAPPED_LEAD}{APP}/reset?token={TOKEN32[:10]}\n{TOKEN32}{TOKEN32}\n{TOKEN16}\nbye",
        REDACTED, TOKEN16),
    Row("a link wrapped with a carriage return", TEXT,
        f"{WRAPPED_LEAD}{APP}/reset?token={TOKEN32[:10]}\r\n{TOKEN32[10:]}.\r\nbye", REDACTED,
        TOKEN32[10:]),
    # --- a www address ----------------------------------------------------------------------------
    Row("a www address in a sentence", TEXT, f"open www.app.test/reset/{TOKEN32}, then", REDACTED,
        TOKEN32),
    Row("a www address inside a value", LINK,
        f"https://search.test/search?q=www.news.test/reset/{TOKEN32}", REDACTED, TOKEN32),
]

# One row for each shape the third security read of the scrub asked for: more pairs of login page
# words, a password under `pass`, and a wrapped token that a short first line doesn't show.
THIRD_READ_ROWS = [
    Row("verify-account", LINK, f"{APP}/verify-account/{TOKEN32}", REDACTED, TOKEN32),
    Row("account-verify", LINK, f"{APP}/account-verify/{TOKEN32}", REDACTED, TOKEN32),
    Row("confirm_account", LINK, f"{APP}/confirm_account/{TOKEN32}", REDACTED, TOKEN32),
    Row("activate-account", LINK, f"{APP}/activate-account/{TOKEN32}", REDACTED, TOKEN32),
    Row("magic-login", LINK, f"{APP}/magic-login/{TOKEN32}", REDACTED, TOKEN32),
    Row("login_link", LINK, f"{APP}/login_link/{TOKEN32}", REDACTED, TOKEN32),
    Row("confirm-registration", LINK, f"{APP}/confirm-registration/{TOKEN32}", REDACTED,
        TOKEN32),
    Row("email-verification", LINK, f"{APP}/email-verification/{TOKEN32}", REDACTED, TOKEN32),
    Row("verification_email", LINK, f"{APP}/verification_email/{TOKEN32}", REDACTED, TOKEN32),
    Row("confirmemail in one word", LINK, f"{APP}/confirmemail/{TOKEN32}", REDACTED, TOKEN32),
    Row("an invitation page", LINK, f"{APP}/invitation/{TOKEN32}", COUNTED, TOKEN32,
        field="after_path_word"),
    Row("the weak pass in a query", LINK, "https://old.test/login.php?user=me&pass=letmein",
        REDACTED, "letmein"),
    Row("the weak pass in a user_pass", LINK, f"{APP}/x?user_pass=sunshine", REDACTED, "sunshine"),
    Row("a wrapped token whose first line is long, a hash line after it", TEXT,
        f"{WRAPPED_LEAD}{APP}/reset?token={TOKEN32[:10]}\n{TOKEN32[10:]}\n{HEX40}", REDACTED,
        TOKEN32[10:], survives=HEX40),
]

# Rows for the shapes the fourth security read of the scrub asked for: session ids, a guest pass, a
# code after a time or a step number, a wrapped token that a bracket, a quote or another mark of a
# link follows, a wrapped link in angle brackets, a wrapped path token, and a wrapped token after a
# line of exactly 60 and of exactly 80 characters. Most wrapped tokens here start on a line of 75
# characters, as mail wrapped at 72 to 78 characters makes it.
WRAPPED_START = f"{WRAPPED_LEAD}{APP}/reset?token={TOKEN32[:10]}"
PATH_LEAD = "Your reset link is: "
PATH_TOKEN = TOKEN32 + TOKEN16
SESSION_NAMES = ("session_id", "sessionId", "session-id", "SessionId", "ASP.NET_SessionId",
                 "sessId", "sessid", "aspsessionid")
WRAPPED_TAILS = (
    ("a close bracket", ")"), ("an angle bracket", ">"), ("a square bracket", "]"),
    ("a double quote", '"'), ("a single quote", "'"), ("a semicolon", ";"),
    ("a next parameter", "&email=a%40b.test"), ("a fragment", "#top"), ("a query", "?x=1"),
    ("a slash", "/more"),
)
FOURTH_READ_ROWS = [
    Row("guest_pass holds a password", LINK, f"{APP}/wifi?guest_pass=letmein", REDACTED, "letmein"),
    Row("guestPass holds a password", LINK, f"{APP}/wifi?guestPass=hunter22", REDACTED, "hunter22"),
    Row("a code after a time", TEXT, "10:24 G-482910 is your Google verification code", REDACTED,
        "482910"),
    Row("a code after a step number", TEXT, "Step 2 482910 is your verification code", REDACTED,
        "482910"),
    Row("a wrapped link in angle brackets", TEXT,
        f"<{WRAPPED_LEAD}{APP}/reset?token={TOKEN32[:9]}\n{TOKEN32[9:]}>", REDACTED, TOKEN32[9:]),
    Row("a wrapped path token", TEXT,
        f"{PATH_LEAD}{APP}/reset/MQ/{PATH_TOKEN[:20]}\n{PATH_TOKEN[20:]}/", REDACTED,
        PATH_TOKEN[20:]),
    Row("a wrapped token after a line of 60 characters", TEXT,
        f"{APP}/c?sig={TOKEN16}".rjust(60) + f"\n{TOKEN32}", REDACTED, TOKEN32),
    Row("a wrapped token after a line of 80 characters", TEXT,
        f"{APP}/c?sig={TOKEN16}".rjust(80) + f"\n{TOKEN32}", REDACTED, TOKEN32),
] + [
    Row(f"{name} holds a login", LINK, f"{APP}/x?{name}={TOKEN32}", REDACTED, TOKEN32)
    for name in SESSION_NAMES
] + [
    Row(f"a wrapped token followed by {label}", TEXT, f"{WRAPPED_START}\n{TOKEN32[10:]}{tail}",
        REDACTED, TOKEN32[10:])
    for label, tail in WRAPPED_TAILS
]

# Rows for the three small points the fifth read left open: a code that sits after a
# wrapped rest, a page cursor word before an always name that ends in `code`, `key` or `sid` (split
# or joined), and a wrapped rest on a quoted line, which has the same marks as the line it came
# from. The rest in the first row ends in 4 digits, so the code after it used to be kept until the
# code step ran again once the rest was gone.
QUOTE_MARK_LABELS = (("a quote mark and a space", "> ", "> "),
                     ("a quote mark and no space", ">", ">"),
                     ("two quote marks", ">> ", ">> "),
                     ("a quote mark, a space and another", "> > ", "> > "),
                     ("the same two marks written two ways", "> > ", ">>"),
                     ("three levels, so that the line has 82 characters", "> > > ", "> > > "))
FIFTH_READ_ROWS = [
    Row("a code after a wrapped rest that ends in digits", TEXT,
        f"{WRAPPED_START}\n{TOKEN32[10:]}x9Y81234 482910 is your verification code", REDACTED,
        "482910"),
    Row("a code after a short rest that ends in digits", TEXT,
        f"{WRAPPED_START}\n{TOKEN32[10:20]}1234 482910 is your verification code", REDACTED,
        "482910"),
] + [
    Row(f"{name} holds a login after a cursor word", LINK, f"{APP}/x?{name}={TOKEN32}", REDACTED,
        TOKEN32)
    for name in ("next_pass_code", "nextPassCode", "page_pass_code", "pagePassCode",
                 "sync_oob_code", "next_passcode", "next_apikey")
] + [
    Row(f"a wrapped token on a quoted line with {label}", TEXT,
        f"{first_marks}{WRAPPED_START}\n{rest_marks}{TOKEN32[10:]}", REDACTED, TOKEN32[10:])
    for label, first_marks, rest_marks in QUOTE_MARK_LABELS
]

LOGIN_TABLE = (LOGIN_ROWS + TEXT_ROWS + EXTRA_SHAPE_ROWS
               + CODE_ADDRESS_NAME_PATH_AND_CUT_TOKEN_ROWS + THIRD_READ_ROWS + FOURTH_READ_ROWS
               + FIFTH_READ_ROWS)
