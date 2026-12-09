"""Pin what parse_turns returns for tricky chats, so splitting it into steps can be checked.

These were written before parse_turns was split, and each expected value is what the old code
returned. Every chat is made up.
"""
from __future__ import annotations

import pytest

from common.turns import parse_turns

FENCE = "```"


def build_turn(number, you, answer, who="ChatGPT", date="2026-11-10"):
    """Return the text of one turn: the question, then the answer under its heading."""
    return f"## {number}. You ({date})\n\n{you}\n\n### {who}\n\n{answer}\n\n"


def build_chat(*pieces):
    """Return a made-up chat note that holds these pieces."""
    return "# chat\n\n" + "".join(pieces)


CHATS = {
    "empty": ("", None),
    "no body": (None, "3"),
    "no turn 1": (build_chat(build_turn(3, "third", "c"), build_turn(4, "fourth", "d")), None),
    "pasted heading for the last turn": (
        build_chat(build_turn(1, "a", "x"), build_turn(2, "b", "y"),
                   "## 1. You (2026-11-10)\n\npasted again\n\n"),
        None),
    "two real headings for one number": (
        build_chat(build_turn(1, "a", "x"), build_turn(2, "b", "y"),
                   build_turn(2, "b again", "z")), 2),
    "several fenced headings": (
        build_chat(build_turn(1, "a", f"{FENCE}\n## 2. You (2026-11-10)\nx\n"
                                      f"## 2. You (2026-11-10)\ny\n{FENCE}\n")), 5),
    "fenced heading and no count": (
        build_chat(build_turn(1, "a", f"{FENCE}\n## 2. You (2026-11-10)\nx\n")), None),
    "fenced heading and a count that drops it": (
        build_chat(build_turn(1, "a", f"{FENCE}\n## 2. You (2026-11-10)\nx\n{FENCE}\n")), 1),
    "count too high": (build_chat(build_turn(1, "a", "x"), build_turn(2, "b", "y")), 5),
    "count as text": (build_chat(build_turn(1, "a", "x")), "1"),
    "count that is no number": (build_chat(build_turn(1, "a", "x")), "many"),
    "answer heading in a fence nobody closes": (
        f"## 1. You (2026-11-10)\n\n{FENCE}\nopen\n### Maybe\n{FENCE}\n### Real\nans\n"
        f"{FENCE}\ntail", 1),
    "heading with no date": ("## 1. You\n\nhello\n### Bot\nhi\n", 1),
    "quoted lines": (build_turn(1, "> quoted\nmine", "ans"), 1),
}

EXPECTED = {'empty': (False, [], []),
 'no body': (False, [], []),
 'no turn 1': (True,
               ['no turn 1'],
               [(3,
                 '2026-11-10',
                 '## 3. You (2026-11-10)',
                 '## 3. You (2026-11-10)\n\nthird\n\n### ChatGPT\n\nc\n',
                 'third',
                 'c',
                 False),
                (4,
                 '2026-11-10',
                 '## 4. You (2026-11-10)',
                 '## 4. You (2026-11-10)\n\nfourth\n\n### ChatGPT\n\nd\n\n',
                 'fourth',
                 'd',
                 False)]),
 'pasted heading for the last turn': (False,
                                      [],
                                      [(1,
                                        '2026-11-10',
                                        '## 1. You (2026-11-10)',
                                        '## 1. You (2026-11-10)\n\na\n\n### ChatGPT\n\nx\n',
                                        'a',
                                        'x',
                                        False),
                                       (2,
                                        '2026-11-10',
                                        '## 2. You (2026-11-10)',
                                        '## 2. You (2026-11-10)\n'
                                        '\n'
                                        'b\n'
                                        '\n'
                                        '### ChatGPT\n'
                                        '\n'
                                        'y\n'
                                        '\n'
                                        '## 1. You (2026-11-10)\n'
                                        '\n'
                                        'pasted again\n'
                                        '\n',
                                        'b',
                                        'y\n\n## 1. You (2026-11-10)\n\npasted again',
                                        False)]),
 'two real headings for one number': (True,
                                      ['two headings outside a fence could be turn 2'],
                                      [(1,
                                        '2026-11-10',
                                        '## 1. You (2026-11-10)',
                                        '## 1. You (2026-11-10)\n\na\n\n### ChatGPT\n\nx\n',
                                        'a',
                                        'x',
                                        False),
                                       (2,
                                        '2026-11-10',
                                        '## 2. You (2026-11-10)',
                                        '## 2. You (2026-11-10)\n'
                                        '\n'
                                        'b\n'
                                        '\n'
                                        '### ChatGPT\n'
                                        '\n'
                                        'y\n'
                                        '\n'
                                        '## 2. You (2026-11-10)\n'
                                        '\n'
                                        'b again\n'
                                        '\n'
                                        '### ChatGPT\n'
                                        '\n'
                                        'z\n'
                                        '\n',
                                        'b\n'
                                        '\n'
                                        '### ChatGPT\n'
                                        '\n'
                                        'y\n'
                                        '\n'
                                        '## 2. You (2026-11-10)\n'
                                        '\n'
                                        'b again',
                                        'z',
                                        False)]),
 'several fenced headings': (True,
                             ['several headings inside code fences could be turn 2',
                              'two headings outside a fence could be turn 2',
                              '2 turns found, message_count says 5'],
                             [(1,
                               '2026-11-10',
                               '## 1. You (2026-11-10)',
                               '## 1. You (2026-11-10)\n\na\n\n### ChatGPT\n\n```',
                               'a',
                               '```',
                               False),
                              (2,
                               '2026-11-10',
                               '## 2. You (2026-11-10)',
                               '## 2. You (2026-11-10)\n'
                               'x\n'
                               '## 2. You (2026-11-10)\n'
                               'y\n'
                               '```\n'
                               '\n'
                               '\n',
                               'x\n## 2. You (2026-11-10)\ny\n```',
                               '',
                               False)]),
 'fenced heading and no count': (True,
                                 ["turn 2 is only inside a code fence, and there's no "
                                  'message_count'],
                                 [(1,
                                   '2026-11-10',
                                   '## 1. You (2026-11-10)',
                                   '## 1. You (2026-11-10)\n\na\n\n### ChatGPT\n\n```',
                                   'a',
                                   '```',
                                   False),
                                  (2,
                                   '2026-11-10',
                                   '## 2. You (2026-11-10)',
                                   '## 2. You (2026-11-10)\nx\n\n\n',
                                   'x',
                                   '',
                                   False)]),
 'fenced heading and a count that drops it': (False,
                                              [],
                                              [(1,
                                                '2026-11-10',
                                                '## 1. You (2026-11-10)',
                                                '## 1. You (2026-11-10)\n'
                                                '\n'
                                                'a\n'
                                                '\n'
                                                '### ChatGPT\n'
                                                '\n'
                                                '```\n'
                                                '## 2. You (2026-11-10)\n'
                                                'x\n'
                                                '```\n'
                                                '\n'
                                                '\n',
                                                'a',
                                                '```\n## 2. You (2026-11-10)\nx\n```',
                                                False)]),
 'count too high': (True,
                    ['2 turns found, message_count says 5'],
                    [(1,
                      '2026-11-10',
                      '## 1. You (2026-11-10)',
                      '## 1. You (2026-11-10)\n\na\n\n### ChatGPT\n\nx\n',
                      'a',
                      'x',
                      False),
                     (2,
                      '2026-11-10',
                      '## 2. You (2026-11-10)',
                      '## 2. You (2026-11-10)\n\nb\n\n### ChatGPT\n\ny\n\n',
                      'b',
                      'y',
                      False)]),
 'count as text': (False,
                   [],
                   [(1,
                     '2026-11-10',
                     '## 1. You (2026-11-10)',
                     '## 1. You (2026-11-10)\n\na\n\n### ChatGPT\n\nx\n\n',
                     'a',
                     'x',
                     False)]),
 'count that is no number': (False,
                             [],
                             [(1,
                               '2026-11-10',
                               '## 1. You (2026-11-10)',
                               '## 1. You (2026-11-10)\n\na\n\n### ChatGPT\n\nx\n\n',
                               'a',
                               'x',
                               False)]),
 'answer heading in a fence nobody closes': (True,
                                             ["turn 1: where the answer starts can't be told"],
                                             [(1,
                                               '2026-11-10',
                                               '## 1. You (2026-11-10)',
                                               '## 1. You (2026-11-10)\n'
                                               '\n'
                                               '```\n'
                                               'open\n'
                                               '### Maybe\n'
                                               '```\n'
                                               '### Real\n'
                                               'ans\n'
                                               '```\n'
                                               'tail',
                                               '```\nopen\n### Maybe\n```',
                                               'ans\n```\ntail',
                                               True)]),
 'heading with no date': (False,
                          [],
                          [(1,
                            None,
                            '## 1. You',
                            '## 1. You\n\nhello\n### Bot\nhi\n',
                            'hello',
                            'hi',
                            False)]),
 'quoted lines': (False,
                  [],
                  [(1,
                    '2026-11-10',
                    '## 1. You (2026-11-10)',
                    '## 1. You (2026-11-10)\n\n> quoted\nmine\n\n### ChatGPT\n\nans\n\n',
                    'mine',
                    'ans',
                    False)])}


@pytest.mark.parametrize("name", list(CHATS))
def test_parse_turns_gives_what_it_always_gave(name):
    """Check parse_turns gives, for each tricky chat, the same turns it gave before it was split."""
    body, message_count = CHATS[name]
    chat = parse_turns(body, message_count)
    found = [(parsed_turn.number, parsed_turn.date, parsed_turn.heading, parsed_turn.text,
              parsed_turn.you, parsed_turn.answer, parsed_turn.ambiguous)
             for parsed_turn in chat.turns]
    assert (chat.ambiguous, chat.why, found) == EXPECTED[name]
