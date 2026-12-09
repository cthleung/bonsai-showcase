"""Draw the README diagrams as plain SVG files in docs/img/.

    python docs/diagrams/build.py

Needs Pillow (`pip install pillow`, not in requirements.txt: only these drawings use it). Text
in an SVG doesn't wrap by itself, so every line is measured and broken here. It's measured with
Verdana, which is wider than the fonts most screens actually use (SF, Segoe UI, Helvetica), so a
line never runs past its box on any computer. Edit the words in CREW and TRUST below and run it
again.

GitHub shows an SVG in a README as an image, so these use no scripts, no web fonts and no
foreignObject, and each one has its own light background.
"""
from __future__ import annotations

from dataclasses import dataclass
from html import escape
from pathlib import Path

from PIL import ImageFont

IMAGE_FOLDER = Path(__file__).resolve().parents[1] / "img"
FONT_DIRS = [
    Path("/System/Library/Fonts/Supplemental"),
    Path("C:/Windows/Fonts"),
    Path("/usr/share/fonts/truetype/msttcorefonts"),
]
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"

PAGE_WIDTH = 1000
MARGIN = 32

INK = "#1F2328"
SOFT = "#59636E"
FAINT = "#8C959F"
PAPER = "#FBF9F4"
EDGE = "#E4DED0"
VAULT_GREEN = "#3B4A3F"
VAULT_TEXT = "#E6ECE7"
WHITE = "#FFFFFF"

# kind: (accent, fill, tag)
KINDS = {
    "claude": ("#B4472A", "#FCEEE8", "AI · Claude"),
    "small": ("#B4472A", "#FCEEE8", "AI · a smaller Claude"),
    "cold": ("#B4472A", "#FCEEE8", "AI · Claude, a separate call"),
    "local": ("#5E4BA8", "#F1EEFA", "AI · on your own GPU"),
    "code": ("#23704F", "#E8F4EE", "Plain code · no AI"),
    "you": ("#9A5B00", "#FFF3D6", "Your call"),
    "agents": ("#245FA8", "#E8F0FB", "Your everyday agents"),
    "cloudagents": ("#245FA8", "#E8F0FB", "Agents in the cloud"),
    "storage": ("#7A6440", "#FBF5EA", "Cloud storage"),
    "person": ("#9A5B00", "#FFF3D6", "You"),
}


@dataclass(frozen=True)
class TextStyle:
    """Hold how a piece of text looks: its size, color, weight, alignment and letter spacing."""

    size: float
    color: str = INK
    bold: bool = False
    anchor: str = "start"
    spacing: str | None = None


@dataclass(frozen=True)
class Badge:
    """Hold where an icon's picture goes and the color it is drawn in."""

    center_x: float
    center_y: float
    accent: str


@dataclass(frozen=True)
class Box:
    """Hold where a card goes: its left edge, its top edge and its width."""

    left: float
    top: float
    width: float


@dataclass(frozen=True)
class Spot:
    """Hold where a drawn card ended up, so a link can be drawn to it afterwards."""

    left: float
    top: float
    height: float


def find_font_file(bold: bool) -> Path:
    """Return the path to Verdana, or its bold cut, from the first font folder that has it."""
    name = "Verdana Bold.ttf" if bold else "Verdana.ttf"
    short_name = "verdanab.ttf" if bold else "verdana.ttf"
    for font_folder in FONT_DIRS:
        for file_name in (name, short_name, short_name.capitalize()):
            if (font_folder / file_name).exists():
                return font_folder / file_name
    raise SystemExit("Verdana not found: it's used to measure text so it never overflows")


FONT_CACHE: dict = {}


def text_width(text: str, size: float, bold: bool = False) -> float:
    """Measure how wide a line of text is at a font size, in Verdana."""
    key = (size, bold)
    if key not in FONT_CACHE:
        FONT_CACHE[key] = ImageFont.truetype(str(find_font_file(bold)), 200)
    return FONT_CACHE[key].getlength(text) * size / 200


def wrap_text(text: str, size: float, room: float, bold: bool = False) -> list[str]:
    """Break text into lines that each fit inside the room."""
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if line and text_width(trial, size, bold) > room:
            lines.append(line)
            line = word
        else:
            line = trial
    if line:
        lines.append(line)
    return lines


HEADING_STYLE = TextStyle(30, INK, bold=True)
SUBTITLE_STYLE = TextStyle(15.5, SOFT)
BLURB_STYLE = TextStyle(13.5, SOFT)
FOOTER_STYLE = TextStyle(15, VAULT_GREEN, bold=True, anchor="middle")
VAULT_TITLE_STYLE = TextStyle(20, WHITE, bold=True)
VAULT_BODY_STYLE = TextStyle(14.5, VAULT_TEXT)
TIER_VAULT_TITLE_STYLE = TextStyle(18, WHITE, bold=True)
TIER_VAULT_BODY_STYLE = TextStyle(14, VAULT_TEXT)
LEGEND_STYLE = TextStyle(13, SOFT)
LINK_STYLE = TextStyle(13, VAULT_GREEN, bold=True)
LEFT_LINK_STYLE = TextStyle(13, VAULT_GREEN, bold=True, anchor="end")


def draw_text(left: float, baseline: float, content: str, style: TextStyle) -> str:
    """Return one line of text as an SVG text element."""
    bold_attr = ' font-weight="700"' if style.bold else ""
    spacing_attr = f' letter-spacing="{style.spacing}"' if style.spacing else ""
    return (f'<text x="{left:.1f}" y="{baseline:.1f}" font-size="{style.size}" '
            f'fill="{style.color}"{bold_attr}{spacing_attr} '
            f'text-anchor="{style.anchor}">{escape(content)}</text>')


def draw_lines(left: float, top: float, lines: list[str], style: TextStyle, lead: float) -> str:
    """Return several lines of text, each one a line-height below the one before."""
    pieces = []
    for position, line in enumerate(lines):
        pieces.append(draw_text(left, top + position * lead, line, style))
    return "".join(pieces)


# --- icons, drawn as paths so no font is needed -------------------------------------------------

def draw_sparkle(badge: Badge) -> str:
    """Return the four-pointed star that marks a step done by an AI model."""
    center_x, center_y, accent = badge.center_x, badge.center_y, badge.accent
    reach = 7.5
    path = (f"M{center_x} {center_y - reach} "
            f"Q{center_x + 1.6} {center_y - 1.6} {center_x + reach} {center_y} "
            f"Q{center_x + 1.6} {center_y + 1.6} {center_x} {center_y + reach} "
            f"Q{center_x - 1.6} {center_y + 1.6} {center_x - reach} {center_y} "
            f"Q{center_x - 1.6} {center_y - 1.6} {center_x} {center_y - reach}Z")
    return f'<path d="{path}" fill="{accent}"/>'


def draw_code_brackets(badge: Badge) -> str:
    """Return the pair of angle brackets that marks a step done by plain code."""
    center_x, center_y, accent = badge.center_x, badge.center_y, badge.accent
    return (f'<path d="M{center_x - 3} {center_y - 5} L{center_x - 7.5} {center_y} '
            f'L{center_x - 3} {center_y + 5} M{center_x + 3} {center_y - 5} '
            f'L{center_x + 7.5} {center_y} L{center_x + 3} {center_y + 5}" fill="none" '
            f'stroke="{accent}" stroke-width="2" stroke-linecap="round" '
            f'stroke-linejoin="round"/>')


def draw_person(badge: Badge) -> str:
    """Return the head-and-shoulders figure that marks a step done by you."""
    center_x, center_y, accent = badge.center_x, badge.center_y, badge.accent
    return (f'<circle cx="{center_x}" cy="{center_y - 3.2}" r="3.4" fill="{accent}"/>'
            f'<path d="M{center_x - 6.5} {center_y + 7.5} Q{center_x} {center_y - 1.5} '
            f'{center_x + 6.5} {center_y + 7.5}Z" fill="{accent}"/>')


def draw_cloud(badge: Badge) -> str:
    """Return the cloud that marks cloud storage."""
    center_x, center_y, accent = badge.center_x, badge.center_y, badge.accent
    return (f'<path d="M{center_x - 7} {center_y + 4.5} H{center_x + 6.5} '
            f'A3.6 3.6 0 0 0 {center_x + 5.5} {center_y - 2.6} '
            f'A5 5 0 0 0 {center_x - 3.5} {center_y - 3} '
            f'A3.8 3.8 0 0 0 {center_x - 7} {center_y + 4.5}Z" fill="{accent}"/>')


def draw_laptop(badge: Badge) -> str:
    """Return the laptop that marks agents."""
    center_x, center_y, accent = badge.center_x, badge.center_y, badge.accent
    return (f'<rect x="{center_x - 6.5}" y="{center_y - 5}" width="13" height="8.5" rx="1.5" '
            f'fill="none" stroke="{accent}" stroke-width="1.8"/>'
            f'<path d="M{center_x - 8.5} {center_y + 6} H{center_x + 8.5}" stroke="{accent}" '
            f'stroke-width="1.8" stroke-linecap="round"/>')


def draw_icon(kind: str, center_x: float, center_y: float) -> str:
    """Return a round badge for a kind of step, with its picture inside."""
    accent, _, _ = KINDS[kind]
    badge = Badge(center_x, center_y, accent)
    ring = (f'<circle cx="{center_x}" cy="{center_y}" r="13" fill="#FFFFFF" stroke="{accent}" '
            f'stroke-width="1.6"/>')
    if kind in ("claude", "small", "cold", "local"):
        return ring + draw_sparkle(badge)
    if kind == "code":
        return ring + draw_code_brackets(badge)
    if kind in ("you", "person"):
        return ring + draw_person(badge)
    if kind == "storage":
        return ring + draw_cloud(badge)
    if kind in ("agents", "cloudagents"):
        return ring + draw_laptop(badge)
    return ring


# --- a card -------------------------------------------------------------------------------------

TITLE_SIZE, TAG_SIZE, BODY_SIZE, LEAD = 16, 11.5, 14, 19.5
CARD_TITLE_STYLE = TextStyle(TITLE_SIZE, INK, bold=True)
CARD_BODY_STYLE = TextStyle(BODY_SIZE, "#2D333B")


def draw_card(box: Box, kind: str, title: str, body: str,
              min_height: float = 0) -> tuple[str, float]:
    """Return a card as SVG, with its height so the caller can stack the next one below it."""
    accent, fill, tag = KINDS[kind]
    padding = 16
    # 1. Wrap the title narrower than the body, because the icon takes the left side of it.
    title_room = box.width - padding * 2 - 34
    title_lines = wrap_text(title, TITLE_SIZE, title_room, bold=True)
    body_lines = wrap_text(body, BODY_SIZE, box.width - padding * 2)
    # 2. Work out how tall the card needs to be, unless the caller wants it taller.
    top = box.top + padding
    height = max(min_height, padding + len(title_lines) * 20 + 4 + 16 + 8
                 + len(body_lines) * LEAD + padding - 6)
    # 3. Draw the box, then the icon, the title, the tag and the body.
    pieces = [f'<rect x="{box.left}" y="{box.top}" width="{box.width}" height="{height:.1f}" '
              f'rx="12" fill="{fill}" stroke="{accent}" '
              f'stroke-opacity="0.35" stroke-width="1.2"/>',
              draw_icon(kind, box.left + padding + 13, top + 11),
              draw_lines(box.left + padding + 34, top + 15, title_lines, CARD_TITLE_STYLE, 20)]
    tag_baseline = top + len(title_lines) * 20 + 14
    tag_style = TextStyle(TAG_SIZE, accent, bold=True, spacing="0.6")
    pieces.append(draw_text(box.left + padding + 34, tag_baseline, tag.upper(), tag_style))
    pieces.append(draw_lines(box.left + padding, tag_baseline + 26, body_lines,
                             CARD_BODY_STYLE, LEAD))
    return "".join(pieces), height


def draw_arrow_down(center_x: float, start_y: float, end_y: float, color: str = FAINT) -> str:
    """Return a straight arrow that points down from one y position to another."""
    return (f'<path d="M{center_x} {start_y} V{end_y - 6}" stroke="{color}" stroke-width="1.8"/>'
            f'<path d="M{center_x - 5} {end_y - 8} L{center_x} {end_y} L{center_x + 5} '
            f'{end_y - 8}" fill="none" stroke="{color}" '
            f'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>')


def make_svg(page_width: float, page_height: float, title: str, description: str,
             body: str) -> str:
    """Wrap a drawing in an SVG page with a light background and a title for screen readers."""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{page_width}" '
            f'height="{page_height:.0f}" viewBox="0 0 {page_width} {page_height:.0f}" '
            f'role="img" aria-labelledby="t d" font-family="{FONT}">'
            f'<title id="t">{escape(title)}</title><desc id="d">{escape(description)}</desc>'
            f'<rect x="0.5" y="0.5" width="{page_width - 1}" height="{page_height - 1:.0f}" '
            f'rx="20" fill="{PAPER}" stroke="{EDGE}"/>'
            f'{body}</svg>\n')


LEGEND_LABELS = {"you": "You"}


def draw_legend(left: float, top: float, kinds: list[str],
                max_width: float) -> tuple[str, float]:
    """Draw a row of icons with their labels, wrapping to a new row, and return its height."""
    pieces, item_left, item_top = [], left, top
    for kind in kinds:
        label = LEGEND_LABELS.get(kind, KINDS[kind][2])
        item_width = 30 + text_width(label, 13) + 22
        if item_left + item_width > left + max_width:
            item_left, item_top = left, item_top + 34
        pieces.append(draw_icon(kind, item_left + 13, item_top))
        pieces.append(draw_text(item_left + 32, item_top + 4.5, label, LEGEND_STYLE))
        item_left += item_width
    return "".join(pieces), item_top - top + 20


def draw_heading(title: str, subtitle: str) -> tuple[list[str], float]:
    """Draw a page's title and subtitle, and return them with the y position under them."""
    subtitle_lines = wrap_text(subtitle, SUBTITLE_STYLE.size, PAGE_WIDTH - 2 * MARGIN)
    pieces = [draw_text(MARGIN, 62, title, HEADING_STYLE),
              draw_lines(MARGIN, 92, subtitle_lines, SUBTITLE_STYLE, 22)]
    return pieces, 92 + len(subtitle_lines) * 22


# --- 1. the crew --------------------------------------------------------------------------------

CREW_TITLE = "One vault, a whole crew"
CREW_SUB = ("Bonsai runs a crew of small helpers, each with one job. Some are AI models, some are "
            "plain code that checks the models' work, and you sign off on anything that changes.")
CREW = [
    ("ALL DAY", "Getting your chats in, and letting your agents find them.", [
        ("code", "Capture",
         "Every hour, copies new chats from Claude Code, Codex and Copilot into the vault. "
         "ChatGPT comes in from its export. Keys and passwords are scrubbed out first."),
        ("code", "Index builder",
         "Re-reads the notes that changed, so search always matches the vault."),
        ("local", "Search helpers",
         "Two small models find notes by meaning and rank the best matches. "
         "They run on your computer, so search never leaves it."),
        ("code", "Gateway",
         "The one door your agents use: search, read a note, see what's new. "
         "Read only, and off-limits notes stay off limits."),
        ("agents", "Claude Code, Codex, Copilot",
         "Look things up through the gateway while they work, and "
         "leave notes in their own inbox folder."),
    ]),
    ("EVERY NIGHT", "Turning the day's chats into memory, with you deciding.", [
        ("claude", "Night proposer",
         "Reads what's new and suggests memory changes. Tools off, answers in a "
         "fixed format, and a hard dollar cap per night."),
        ("claude", "Reworder", "Rewrites any suggestion that breaks the house writing rules."),
        ("code", "Digest writer",
         "Turns the suggestions into a morning checklist, and checks it before "
         "it's written."),
        ("you", "You, in the morning", "Tick the boxes you agree with, and leave the rest."),
        ("code", "Apply",
         "Next night, first thing: takes a snapshot, then makes only the ticked changes. "
         "Any change can be undone."),
    ]),
    ("WHEN YOU ASK FOR A PROFILE", "Replaying old chats to learn who you are.", [
        ("small", "Chat scorer",
         "Scores every chat: how much does it say about you, and is it even yours?"),
        ("claude", "Claim extractor",
         "Replays one month at a time and pulls out claims, each backed by "
         "your exact words."),
        ("code", "Quote checker",
         "Throws out any claim whose quote isn't word for word in a message "
         "you wrote."),
        ("cold", "Fact-checker",
         "Never sees the extractor's work, only the claims and your messages. "
         "Marks each one supported, unsupported or invented."),
        ("claude", "Question writer",
         "Turns the hunches into a few questions for you, quoting you back."),
        ("you", "You", "Answer the questions. A hunch never turns into a fact on its own."),
    ]),
]
CREW_FOOT = "Eight AI jobs in all, and none of them can change a note on its own."
CREW_VAULT_TEXT = ("A plain folder of markdown notes, synced by Google Drive. Chats come in "
                   "through capture, your agents write only to their own inbox folders, and "
                   "every other change goes through Apply.")
CREW_DESC = ("A diagram of everything that works on the Bonsai vault, in three columns. All day: "
             "capture copies chats in, an index builder and two local search models keep search "
             "current, and a read-only gateway lets Claude Code, Codex and Copilot search the "
             "vault. Every night: Claude proposes memory changes, a reworder fixes the wording, "
             "plain code writes a morning checklist, you tick boxes, and the next night only the "
             "ticked changes are applied after a snapshot. For a profile: a smaller Claude scores "
             "chats, Claude extracts claims with quotes, plain code checks every quote word for "
             "word, a separate Claude fact-checks, Claude writes questions, and you answer them. "
             "None of the AI can change a note on its own.")
CREW_COLUMN_GAP = 20


def draw_crew_column(column_box: Box, header: str, blurb: str,
                     cards: list[tuple[str, str, str]]) -> tuple[list[str], float]:
    """Draw one column of the crew diagram, and return it with the y position of its last card."""
    left, top, column_width = column_box.left, column_box.top, column_box.width
    header_style = TextStyle(13, VAULT_GREEN, bold=True, spacing="1")
    blurb_lines = wrap_text(blurb, BLURB_STYLE.size, column_width)
    pieces = [f'<rect x="{left}" y="{top}" width="{column_width:.1f}" height="4" rx="2" '
              f'fill="{VAULT_GREEN}"/>',
              draw_text(left, top + 28, header, header_style),
              draw_lines(left, top + 50, blurb_lines, BLURB_STYLE, 19)]
    card_top = top + 50 + len(blurb_lines) * 19 + 8
    for position, (kind, title, body) in enumerate(cards):
        if position:
            pieces.append(draw_arrow_down(left + column_width / 2, card_top - 22, card_top - 2))
        card_svg, card_height = draw_card(Box(left, card_top, column_width), kind, title, body)
        pieces.append(card_svg)
        card_top += card_height + 24
    return pieces, card_top - 24


def draw_crew_vault(column_bottoms: list[tuple[float, float]],
                    column_width: float) -> tuple[list[str], float]:
    """Draw the vault bar under the crew columns, and return it with the y of its bottom edge."""
    vault_top = max(bottom for _, bottom in column_bottoms) + 30
    pieces = []
    for left, bottom in column_bottoms:
        pieces.append(draw_arrow_down(left + column_width / 2, bottom + 4, vault_top - 2,
                                      VAULT_GREEN))
    vault_height = 92
    pieces.append(f'<rect x="{MARGIN}" y="{vault_top}" width="{PAGE_WIDTH - 2 * MARGIN}" '
                  f'height="{vault_height}" rx="14" fill="{VAULT_GREEN}"/>')
    pieces.append(draw_text(MARGIN + 24, vault_top + 38, "The vault", VAULT_TITLE_STYLE))
    text_lines = wrap_text(CREW_VAULT_TEXT, VAULT_BODY_STYLE.size,
                           PAGE_WIDTH - 2 * MARGIN - 48 - 120)
    pieces.append(draw_lines(MARGIN + 24 + 120, vault_top + 36, text_lines,
                             VAULT_BODY_STYLE, 21))
    return pieces, vault_top + vault_height


def draw_crew() -> str:
    """Draw the diagram of every helper that works on the vault, and return it as SVG."""
    column_width = (PAGE_WIDTH - 2 * MARGIN - 2 * CREW_COLUMN_GAP) / 3
    # 1. Draw the title, the subtitle and the legend.
    pieces, subtitle_bottom = draw_heading(CREW_TITLE, CREW_SUB)
    top = subtitle_bottom + 14
    legend_svg, legend_height = draw_legend(
        MARGIN, top + 6, ["claude", "local", "code", "you", "agents"], PAGE_WIDTH - 2 * MARGIN)
    pieces.append(legend_svg)
    top += legend_height + 26
    # 2. Draw the three columns side by side, remembering where each one ends.
    column_bottoms = []
    for position, (header, blurb, cards) in enumerate(CREW):
        left = MARGIN + position * (column_width + CREW_COLUMN_GAP)
        column_pieces, bottom = draw_crew_column(Box(left, top, column_width), header, blurb, cards)
        pieces.extend(column_pieces)
        column_bottoms.append((left, bottom))
    # 3. Draw the vault under all three columns, then the closing line.
    vault_pieces, vault_bottom = draw_crew_vault(column_bottoms, column_width)
    pieces.extend(vault_pieces)
    footer_baseline = vault_bottom + 40
    pieces.append(draw_text(PAGE_WIDTH / 2, footer_baseline, CREW_FOOT, FOOTER_STYLE))
    return make_svg(PAGE_WIDTH, footer_baseline + 30, CREW_TITLE, CREW_DESC, "".join(pieces))


# --- 2. how a claim earns its place -------------------------------------------------------------

TRUST_TITLE = "How a claim about you earns its place"
TRUST_SUB = ("Models make up a lot about people, and their own self-checks miss it. So every "
             "claim has to get past plain code and a second, separate model before you ever "
             "see it.")
TRUST = [
    ("claude", "1. Claim extractor",
     "Reads one month of your chats and writes claims about you, each "
     "with the exact words of yours it's based on.", None),
    ("code", "2. Quote checker",
     "Is every quote word for word in a message you wrote, in the chat it "
     "names? One bad quote and the whole claim goes.", "Quote not found"),
    ("code", "3. Rule checks",
     "A hunch needs two or more separate chats, and can't guess at motives "
     "or feelings. Nothing you've rejected before, and no topic you've asked "
     "it to leave out.",
     "Breaks a rule"),
    ("cold", "4. Fact-checker",
     "A separate call that never saw step 1. It sees the claims and your "
     "messages, and marks each one supported, unsupported or invented.",
     "Not supported"),
]
TRUST_END = [
    ("code", "Facts",
     "Written up by code, not by a model, with a link to every chat behind them."),
    ("claude", "Questions",
     "Hunches come back as a few questions that quote you, checked again so none "
     "of them lead you."),
]
TRUST_YOU = ("you", "You",
             "Everything lands in a drafts folder for you to read. The job is never "
             "allowed to write into your profile.")
TRUST_NOTE = "Code sets each claim's date, confidence and privacy label. A model never does."
TRUST_DESC = ("A flow diagram of the profile checks. Step 1, Claude extracts claims about you, "
              "each with your exact words. Step 2, plain code drops any claim whose quote isn't "
              "word for word in your own message. Step 3, plain code drops hunches with fewer "
              "than two chats behind them, guesses at motives or feelings, and anything on your "
              "rejected or private lists. Step 4, a separate Claude call that never saw step 1 "
              "drops anything it can't support. What survives becomes facts written up by code "
              "and questions for you, and it all goes to a drafts folder, never straight into "
              "your profile. Code, not a model, sets each claim's date, confidence and privacy "
              "label.")
DROP_COLOR = "#B9B2A3"
DROP_TITLE_STYLE = TextStyle(14, "#6E675A", bold=True)
DROP_REASON_STYLE = TextStyle(12, "#8A8273")


def draw_drop_pill(card_right: float, pill_left: float, middle_y: float, reason: str) -> list[str]:
    """Draw the dashed arrow and the pill that show where a claim goes when a check drops it."""
    return [
        f'<path d="M{card_right + 4} {middle_y} H{pill_left - 8}" stroke="{DROP_COLOR}" '
        f'stroke-width="1.8" stroke-dasharray="5 4"/>',
        f'<path d="M{pill_left - 14} {middle_y - 5} L{pill_left - 6} {middle_y} '
        f'L{pill_left - 14} {middle_y + 5}" fill="none" '
        f'stroke="{DROP_COLOR}" stroke-width="1.8" stroke-linecap="round"/>',
        f'<rect x="{pill_left}" y="{middle_y - 22}" '
        f'width="{PAGE_WIDTH - MARGIN - pill_left - 8}" height="44" rx="22" '
        f'fill="#F2EFE8" stroke="#D9D2C3"/>',
        draw_text(pill_left + 20, middle_y - 1, reason, DROP_TITLE_STYLE),
        draw_text(pill_left + 20, middle_y + 15, "dropped, and the reason kept",
                  DROP_REASON_STYLE),
    ]


def draw_trust_steps(box: Box, pill_left: float) -> tuple[list[str], float]:
    """Draw the four checks one under another, and return them with the y position below them."""
    pieces = []
    top = box.top
    for position, (kind, title, body, reason) in enumerate(TRUST):
        if position:
            pieces.append(draw_arrow_down(box.left + box.width / 2, top - 26, top - 2))
        card_svg, card_height = draw_card(Box(box.left, top, box.width), kind, title, body)
        pieces.append(card_svg)
        if reason:
            middle_y = top + card_height / 2
            pieces.extend(draw_drop_pill(box.left + box.width, pill_left, middle_y, reason))
        top += card_height + 30
    return pieces, top


def draw_trust_results(box: Box) -> tuple[list[str], float]:
    """Draw the facts and questions side by side, and return them with the y position below."""
    pair_width = (box.width - 20) / 2
    split_top = box.top
    pieces = [f'<path d="M{box.left + box.width / 2} {split_top - 30} V{split_top - 16} '
              f'M{box.left + pair_width / 2} {split_top - 16} '
              f'H{box.left + box.width - pair_width / 2}" '
              f'stroke="{FAINT}" stroke-width="1.8" fill="none"/>']
    heights = []
    for position, (kind, title, body) in enumerate(TRUST_END):
        left = box.left + position * (pair_width + 20)
        pieces.append(draw_arrow_down(left + pair_width / 2, split_top - 16, split_top - 2))
        card_svg, card_height = draw_card(Box(left, split_top, pair_width), kind, title, body)
        pieces.append(card_svg)
        heights.append(card_height)
    bottom = split_top + max(heights) + 30
    pieces.append(f'<path d="M{box.left + pair_width / 2} {split_top + heights[0] + 4} '
                  f'V{bottom - 16} M{box.left + box.width - pair_width / 2} '
                  f'{split_top + heights[1] + 4} V{bottom - 16} '
                  f'M{box.left + pair_width / 2} {bottom - 16} '
                  f'H{box.left + box.width - pair_width / 2}" '
                  f'stroke="{FAINT}" stroke-width="1.8" fill="none"/>')
    return pieces, bottom


def draw_trust() -> str:
    """Draw the diagram of the checks a claim has to pass, and return it as SVG."""
    # 1. Draw the title, the subtitle and the four checks.
    pieces, subtitle_bottom = draw_heading(TRUST_TITLE, TRUST_SUB)
    top = subtitle_bottom + 22
    card_width, card_left = 560, MARGIN + 40
    pill_left = card_left + card_width + 70
    step_pieces, top = draw_trust_steps(Box(card_left, top, card_width), pill_left)
    pieces.extend(step_pieces)
    # 2. Draw the facts and questions that come out of the last check.
    result_pieces, top = draw_trust_results(Box(card_left, top, card_width))
    pieces.extend(result_pieces)
    # 3. Draw the drafts folder card that everything lands in, then the closing line.
    pieces.append(draw_arrow_down(card_left + card_width / 2, top - 16, top - 2))
    you_svg, you_height = draw_card(Box(card_left, top, card_width), *TRUST_YOU)
    pieces.append(you_svg)
    top += you_height + 44
    pieces.append(draw_text(PAGE_WIDTH / 2, top, TRUST_NOTE, FOOTER_STYLE))
    return make_svg(PAGE_WIDTH, top + 30, TRUST_TITLE, TRUST_DESC, "".join(pieces))


# --- 3. the three tiers -------------------------------------------------------------------------

TIERS_TITLE = "Three tiers, one rule"
TIERS_SUB = ("Split the way Apple Intelligence splits on-device, private cloud and third-party "
             "work. The closer a tier sits to the open internet, the less of you it gets to see.")
TIERS = [
    ("EDGE", "Where you work. It reads context and leaves notes, and runs no jobs.",
     "#EEF3FA", "#245FA8", [
         [("person", "You", "Work the way you already do. The context comes along with you."),
          ("agents", "Phone, car, voice",
           "Wherever you work next picks up the same context, so nothing "
           "starts from scratch."),
          ("agents", "Claude Code, Codex, Copilot",
           "Search and read the vault while they work, and leave "
           "notes in their own inbox folder.")],
     ]),
    ("PRIVATE COMPUTE",
     "Hardware you own: a PC today, a NAS later. Your raw history lives and gets read "
     "here, and nowhere else.", "#ECF5EF", "#23704F", [
         [("code", "Capture",
           "Copies every new chat in from the tools you use, with keys and passwords "
           "scrubbed out."),
          ("local", "Night job and profile",
           "Learns from your chats while you sleep, and proposes changes "
           "for you to approve."),
          "GATEWAY"],
         ["VAULT",
          ("local", "Search", "Finds notes by meaning, with models running on your own GPU."),
          None],
     ]),
    ("CLOUD", "Really useful, so it gets the smallest slice it needs.",
     "#F7F2E8", "#7A6440", [
         [("storage", "Google Drive", "Keeps the vault in sync between your computers."),
          None,
          ("cloudagents", "ChatGPT and other cloud agents",
           "Ask through the gateway's one door, and get "
           "answers back, never your raw chats.")],
     ]),
]
GATEWAY = ("code", "Gateway",
           "The only door out. Your own trusted agents get search and read. Everyone "
           "else gets one question at a time, ask(question, purpose), and a short "
           "answer with citations.")
VAULT = ("The vault", "Plain markdown notes: the one store everything reads from.")
TIERS_FOOT = "Raw material stays on hardware you own. Answers are what travel."
TIERS_DESC = ("A diagram of Bonsai's three tiers, stacked. Edge, where you work: your phone, car "
              "or voice assistant, and Claude Code, Codex and Copilot, which search and read the "
              "vault and leave notes in their own inbox. Private compute, hardware you own: "
              "capture, the night job and profile, local search models, the vault itself, and "
              "the gateway, the only door out. Cloud: Google Drive keeps the vault in sync, and "
              "cloud agents like ChatGPT ask the gateway one question at a time and get short "
              "answers with citations, never raw chats.")
TIERS_COLUMN_GAP = 18
BAND_PADDING = 18
MIN_ROW_HEIGHT = 104
ROW_GAP = 18


@dataclass
class DrawnBand:
    """Hold one tier's drawing, where the band sits, and where its cards and gateway ended up."""

    pieces: list[str]
    top: float
    height: float
    card_spots: dict[tuple[int, int], Spot]
    gateway_spot: Spot | None


@dataclass(frozen=True)
class LinkLabel:
    """Hold the words beside an arrow, where they sit and which side of the arrow they are on."""

    text: str
    baseline: float
    on_left: bool


@dataclass(frozen=True)
class Link:
    """Hold an arrow between two tiers and the words beside it."""

    center_x: float
    start_y: float
    end_y: float
    label: LinkLabel


def draw_link(link: Link) -> str:
    """Draw an arrow that points both ways, with its label on one side."""
    center_x, start_y = link.center_x, link.start_y
    arrow = draw_arrow_down(center_x, start_y, link.end_y, VAULT_GREEN)
    arrow += (f'<path d="M{center_x - 5} {start_y + 8} L{center_x} {start_y} '
              f'L{center_x + 5} {start_y + 8}" fill="none" stroke="{VAULT_GREEN}" '
              f'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>')
    label = link.label
    if label.on_left:
        return arrow + draw_text(center_x - 14, label.baseline, label.text, LEFT_LINK_STYLE)
    return arrow + draw_text(center_x + 14, label.baseline, label.text, LINK_STYLE)


def draw_tier_vault(box: Box, height: float) -> list[str]:
    """Draw the dark vault box that sits in the middle tier's second row."""
    body_lines = wrap_text(VAULT[1], TIER_VAULT_BODY_STYLE.size, box.width - 36)
    return [f'<rect x="{box.left}" y="{box.top}" width="{box.width:.1f}" height="{height:.1f}" '
            f'rx="12" fill="{VAULT_GREEN}"/>',
            draw_text(box.left + 18, box.top + 34, VAULT[0], TIER_VAULT_TITLE_STYLE),
            draw_lines(box.left + 18, box.top + 60, body_lines, TIER_VAULT_BODY_STYLE, LEAD)]


def measure_row_height(row: list, row_top: float, column_lefts: list[float],
                       column_width: float) -> float:
    """Return the height of a row of cards, which is its tallest card or the minimum."""
    heights = []
    for column, cell in enumerate(row):
        if isinstance(cell, tuple):
            box = Box(column_lefts[column], row_top, column_width)
            heights.append(draw_card(box, *cell)[1])
    return max(heights + [MIN_ROW_HEIGHT])


def draw_tier_row(row: list, row_top: float, column_lefts: list[float],
                  column_width: float) -> tuple[list[str], float, dict[int, Spot]]:
    """Draw one row of a tier, and return it with its height and where each card landed."""
    row_height = measure_row_height(row, row_top, column_lefts, column_width)
    pieces, spots = [], {}
    for column, cell in enumerate(row):
        box = Box(column_lefts[column], row_top, column_width)
        if isinstance(cell, tuple):
            card_svg, _ = draw_card(box, *cell, min_height=row_height)
            pieces.append(card_svg)
            spots[column] = Spot(box.left, row_top, row_height)
        elif cell == "VAULT":
            pieces.extend(draw_tier_vault(box, row_height))
            spots[column] = Spot(box.left, row_top, row_height)
    return pieces, row_height, spots


def draw_band(band_top: float, tier: tuple, column_lefts: list[float],
              column_width: float) -> DrawnBand:
    """Draw one tier as a tinted band holding its title, its blurb and its rows of cards."""
    name, blurb, tint, accent, rows = tier
    # 1. Draw the tier's name and blurb across the top of the band.
    blurb_left = MARGIN + BAND_PADDING + 190
    blurb_lines = wrap_text(
        blurb, BLURB_STYLE.size, column_lefts[2] + column_width / 2 - blurb_left - 24)
    body = [draw_text(MARGIN + BAND_PADDING, band_top + 30, name,
                      TextStyle(13, accent, bold=True, spacing="1")),
            draw_lines(blurb_left, band_top + 30, blurb_lines, BLURB_STYLE, 19)]
    # 2. Draw each row of cards under it, remembering where every card landed.
    row_top = band_top + 30 + max(1, len(blurb_lines)) * 19 + 8
    row_spans, card_spots = [], {}
    for row_number, row in enumerate(rows):
        row_pieces, row_height, spots = draw_tier_row(row, row_top, column_lefts, column_width)
        body.extend(row_pieces)
        for column, spot in spots.items():
            card_spots[(row_number, column)] = spot
        row_spans.append((row_top, row_height))
        row_top += row_height + ROW_GAP
    # 3. Draw the gateway card tall enough to span every row, in the cloud-facing column.
    gateway_spot = None
    if any(cell == "GATEWAY" for row in rows for cell in row):
        gateway_top = row_spans[0][0]
        gateway_height = row_spans[-1][0] + row_spans[-1][1] - gateway_top
        gateway_box = Box(column_lefts[2], gateway_top, column_width)
        gateway_svg, _ = draw_card(gateway_box, *GATEWAY, min_height=gateway_height)
        body.append(gateway_svg)
        gateway_spot = Spot(column_lefts[2], gateway_top, gateway_height)
    # 4. Put the tinted band behind everything drawn for the tier.
    band_height = row_top - ROW_GAP + BAND_PADDING - band_top
    band_rect = (f'<rect x="{MARGIN}" y="{band_top}" width="{PAGE_WIDTH - 2 * MARGIN}" '
                 f'height="{band_height:.1f}" rx="16" fill="{tint}"/>')
    return DrawnBand([band_rect] + body, band_top, band_height, card_spots, gateway_spot)


def make_link(upper: Spot, lower: Spot, column_width: float, label: LinkLabel) -> Link:
    """Return a link that runs from the bottom of one card to the top of another."""
    return Link(upper.left + column_width / 2, upper.top + upper.height + 4, lower.top - 4,
                label)


def draw_tier_links(bands: list[DrawnBand], column_width: float) -> list[str]:
    """Draw the three arrows that join the tiers, each placed in the gap between two bands."""
    edge_band, private_band, cloud_band = bands
    gap_middle = private_band.top + private_band.height + 31 + 5
    edge_gap_middle = edge_band.top + edge_band.height + 31 + 5
    links = [
        make_link(edge_band.card_spots[(0, 2)], private_band.gateway_spot, column_width,
                  LinkLabel("search, read, notes into their inbox", edge_gap_middle, True)),
        make_link(private_band.gateway_spot, cloud_band.card_spots[(0, 2)], column_width,
                  LinkLabel("a question in, a short answer out", gap_middle, True)),
        make_link(private_band.card_spots[(1, 0)], cloud_band.card_spots[(0, 0)], column_width,
                  LinkLabel("kept in sync", gap_middle, False)),
    ]
    return [draw_link(link) for link in links]


def draw_tiers() -> str:
    """Draw the diagram of the three tiers, and return it as SVG."""
    column_width = (PAGE_WIDTH - 2 * MARGIN - 2 * BAND_PADDING - 2 * TIERS_COLUMN_GAP) / 3
    column_lefts = [MARGIN + BAND_PADDING + position * (column_width + TIERS_COLUMN_GAP)
                    for position in range(3)]
    # 1. Draw the title, the subtitle and the legend.
    pieces, subtitle_bottom = draw_heading(TIERS_TITLE, TIERS_SUB)
    top = subtitle_bottom + 14
    legend_svg, legend_height = draw_legend(
        MARGIN, top + 6, ["local", "code", "agents", "storage"], PAGE_WIDTH - 2 * MARGIN)
    pieces.append(legend_svg)
    top += legend_height + 22
    # 2. Draw the three bands from top to bottom, leaving a gap for the arrows between them.
    bands = []
    for tier in TIERS:
        band = draw_band(top, tier, column_lefts, column_width)
        pieces.extend(band.pieces)
        bands.append(band)
        top = band.top + band.height + 62
    # 3. Draw the arrows between the bands, then the closing line.
    pieces.extend(draw_tier_links(bands, column_width))
    footer_baseline = top - 62 + 46
    pieces.append(draw_text(PAGE_WIDTH / 2, footer_baseline, TIERS_FOOT, FOOTER_STYLE))
    return make_svg(PAGE_WIDTH, footer_baseline + 30, TIERS_TITLE, TIERS_DESC, "".join(pieces))


def main() -> None:
    """Draw every diagram and write each one into docs/img/."""
    IMAGE_FOLDER.mkdir(parents=True, exist_ok=True)
    for name, draw in (("crew", draw_crew), ("trust", draw_trust), ("tiers", draw_tiers)):
        path = IMAGE_FOLDER / f"{name}.svg"
        path.write_text(draw(), encoding="utf-8")
        print(f"wrote {path.relative_to(IMAGE_FOLDER.parents[1])}")


if __name__ == "__main__":
    main()
