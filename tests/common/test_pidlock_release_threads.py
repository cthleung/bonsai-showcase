"""A second taker inside the same process is refused while the first is still letting go.

pid_lock forgot its hold before it had removed the file. A second thread that tried in that gap
saw a file naming this process that "nobody held", took it back, and the first thread then deleted
or marked the second thread's live lock. The second taker here
runs from inside the first one's delete, which is the same moment without needing two threads.
"""
from __future__ import annotations

from common import pidlock


def test_a_taker_during_the_release_is_refused(tmp_path, monkeypatch):
    """Check a second taker inside the first one's release is refused."""
    path = tmp_path / "x.lock"
    real_unlink = pidlock._unlink
    seen = []

    def unlink_with_a_taker_in_the_gap(target):
        """Try to take the lock from inside the first release's delete, then delete for real."""
        if not seen:
            seen.append("trying")
            with pidlock.pid_lock(path) as second:
                seen.append(second)
        return real_unlink(target)
    monkeypatch.setattr(pidlock, "_unlink", unlink_with_a_taker_in_the_gap)
    with pidlock.pid_lock(path) as first:
        assert first
    assert seen == ["trying", False]
    assert not path.exists()


def test_the_lock_is_free_again_once_the_release_is_done(tmp_path):
    """Check the lock is free again once the release is done."""
    path = tmp_path / "x.lock"
    with pidlock.pid_lock(path) as first:
        assert first
    assert pidlock._key(path) not in pidlock._held
    with pidlock.pid_lock(path) as again:
        assert again


def test_an_error_inside_the_release_still_forgets_the_hold(tmp_path, monkeypatch):
    """Check an error inside the release still forgets the hold."""
    path = tmp_path / "x.lock"

    def broken_release(target, mine, log):
        """Fail the way a disk that went away does."""
        raise OSError("the disk went away")
    monkeypatch.setattr(pidlock, "_release", broken_release)
    try:
        with pidlock.pid_lock(path) as got:
            assert got
    except OSError:
        pass
    assert pidlock._key(path) not in pidlock._held
