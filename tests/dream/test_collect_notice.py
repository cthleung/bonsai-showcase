"""Check the dream skips every notice a job writes in the inbox.
"""
from dream import collect


def test_a_notice_note_is_skipped():
    """Check a note a job wrote as a notice is skipped, whatever its case."""
    assert collect.skip_note({"source": "night", "type": "notice", "tags": ["vault"]})
    assert collect.skip_note({"source": "update", "type": "Notice"})


def test_an_ordinary_inbox_note_is_read():
    """Check an ordinary inbox note is read."""
    assert not collect.skip_note({"source": "agent", "type": "feedback", "tags": ["memory"]})
