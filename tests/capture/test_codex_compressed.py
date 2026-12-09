"""Check that capture/codex.py reads the rollouts Codex has compressed to `.jsonl.zst`."""
import sys
import types
from pathlib import Path

import pytest

from capture import codex
from common import notes
from tests.capture.test_codex import SEG, SUB, TID, Rollout, basic, codex_notes, load

ANSWER = "They're saved as JSONL, one record a line."


@pytest.fixture
def sessions(tmp_path, monkeypatch):
    """Make a Codex sessions folder and set it as the only input."""
    root = tmp_path / "codex-home" / "sessions"
    root.mkdir(parents=True)
    monkeypatch.setenv("BONSAI_CODEX_SESSIONS", str(root))
    return root


def run(today="2026-11-19"):
    """Run the Codex reader on the test settings, as the other Codex tests do."""
    return codex.run(load(), today=today, host="testhost")


def compress(data: bytes) -> bytes:
    """Compress bytes as two zstd frames, so a reader that stops after the first one gets caught.

    Python 3.14 and newer has zstd built in, and older versions use the zstandard package, which
    writes its frames here without the content size, the way a streaming writer does.
    """
    middle = len(data) // 2
    pieces = [data[:middle], data[middle:]]
    try:
        from compression import zstd
    except ImportError:
        import zstandard
        compressor = zstandard.ZstdCompressor(write_content_size=False)
        return b"".join(compressor.compress(piece) for piece in pieces)
    return b"".join(zstd.compress(piece) for piece in pieces)


def compress_file(plain: Path, keep_plain: bool = False) -> Path:
    """Write a `.jsonl.zst` copy of a rollout next to it, and remove the plain one unless asked."""
    packed = plain.with_name(plain.name + ".zst")
    packed.write_bytes(compress(plain.read_bytes()))
    if not keep_plain:
        plain.unlink()
    return packed


def write_other_thread(sessions: Path) -> Path:
    """Write a second, compressed thread next to the plain one, and return its `.jsonl.zst`."""
    other = Rollout(thread=SUB).turn().user("another question").say("Another answer.")
    return compress_file(other.write(sessions, f"rollout-2026-11-10T12-00-00-{SUB}.jsonl"))


def test_a_compressed_rollout_is_captured_like_a_plain_one(settings, sessions):
    """Check that a `.jsonl.zst` rollout gets the same note a plain one would, with raw on it."""
    packed = compress_file(basic().write(sessions, f"rollout-2026-11-10T10-00-00-{TID}.jsonl"))
    report = run()
    assert report.files == 1 and report.counts["new"] == 1 and report.counts["failed"] == 0
    [path] = codex_notes(settings)
    meta, body = notes.read_note(path)
    assert meta["raw"] == packed.as_posix() and meta["chat_id"] == TID
    assert meta["message_count"] == 1 and meta["model"] == "gpt-test"
    assert "how do the sessions get saved?" in body and body.count(ANSWER) == 1
    assert "*[changed files: a.py, b.md]*" in body


def test_compressing_a_captured_rollout_leaves_the_note_as_it_was(settings, sessions):
    """Check that the compressed file is read again, and the note stays since only raw differs.

    The note's raw: keeps naming the deleted plain file, which is a known bug. When it is fixed,
    the last assert here flips.
    """
    plain = basic().write(sessions, f"rollout-2026-11-10T10-00-00-{TID}.jsonl")
    run()
    [path] = codex_notes(settings)
    before = path.read_bytes()
    compress_file(plain)
    report = run(today="2026-11-20")
    assert report.read == 1 and report.counts["failed"] == 0
    assert report.counts["unchanged"] == 1 and codex_notes(settings) == [path]
    assert path.read_bytes() == before


def test_a_compressed_parent_and_a_plain_continuation_join_into_one_note(settings, sessions):
    """Check that a thread whose first file is compressed still joins its plain continuation."""
    parent = Rollout().turn().user("first question").say("First answer.")
    cut = parent.ordinal
    parent.user("second question").say("An answer that was redone.")
    compress_file(parent.write(sessions, f"rollout-2026-11-10T10-00-00-{TID}.jsonl"))
    continuation = Rollout(start="2026-11-10T16:00:00.000Z", ordinal=cut,
                           history_base={"thread_id": TID, "end_ordinal_exclusive": cut})
    continuation.turn("gpt-later").user("second question").say("The answer that stayed.")
    continuation.write(sessions, f"rollout-2026-11-10T11-00-00-{TID}_{SEG}.jsonl")
    report = run()
    [path] = codex_notes(settings)
    meta, body = notes.read_note(path)
    assert report.sessions == 1 and report.counts["new"] == 1 and meta["message_count"] == 2
    assert [Path(raw).name.endswith(".zst") for raw in meta["raw"]] == [True, False]
    assert "An answer that was redone." not in body
    assert body.index("First answer.") < body.index("The answer that stayed.")


def test_a_file_there_in_both_forms_is_read_once_from_the_plain_copy(settings, sessions):
    """Check that a rollout there as `.jsonl` and `.jsonl.zst` counts once, with turns once."""
    plain = basic().write(sessions, f"rollout-2026-11-10T10-00-00-{TID}.jsonl")
    compress_file(plain, keep_plain=True)
    report = run()
    assert report.files == 1 and report.sessions == 1 and report.counts["new"] == 1
    [path] = codex_notes(settings)
    meta, body = notes.read_note(path)
    assert meta["raw"] == plain.as_posix() and meta["message_count"] == 1
    assert body.count(ANSWER) == 1


def test_codex_temporary_files_are_not_read(settings, sessions):
    """Check that the temporary file Codex writes while it compresses a rollout is left alone."""
    plain = basic().write(sessions, f"rollout-2026-11-10T10-00-00-{TID}.jsonl")
    temporary = plain.with_name(plain.name + ".zst.compress.1.0.tmp")
    temporary.write_bytes(b"not finished")
    report = run()
    assert report.files == 1 and report.counts["new"] == 1 and report.counts["failed"] == 0
    assert len(codex_notes(settings)) == 1


def test_a_truncated_compressed_file_fails_its_thread_and_the_others_go_on(settings, sessions):
    """Check that a cut-off `.jsonl.zst` fails its own thread instead of giving an empty one."""
    basic().write(sessions, f"rollout-2026-11-10T10-00-00-{TID}.jsonl")
    packed = write_other_thread(sessions)
    packed.write_bytes(packed.read_bytes()[:-6])
    report = run()
    assert report.counts["new"] == 1 and report.counts["failed"] == 1
    [path] = codex_notes(settings)
    assert notes.read_note(path)[0]["chat_id"] == TID


def test_without_a_zstd_reader_only_the_compressed_thread_fails(settings, sessions, monkeypatch):
    """Check that a computer with no zstd reader still captures its plain threads."""
    basic().write(sessions, f"rollout-2026-11-10T10-00-00-{TID}.jsonl")
    write_other_thread(sessions)
    # A None in sys.modules makes the import fail, the way a missing package does.
    monkeypatch.setitem(sys.modules, "compression.zstd", None)
    monkeypatch.setitem(sys.modules, "zstandard", None)
    report = run()
    assert report.counts["new"] == 1 and report.counts["failed"] == 1
    [path] = codex_notes(settings)
    assert notes.read_note(path)[0]["chat_id"] == TID
    assert run().counts["failed"] == 1


def test_claude_code_leaves_a_compressed_codex_thread_to_the_codex_reader(settings, sessions):
    """Check that the SpecStory reader counts a compressed Codex thread as Codex's own."""
    from capture import claude_code
    compress_file(basic().write(sessions, f"rollout-2026-11-10T10-00-00-{TID}.jsonl"))
    assert claude_code.codex_ids(load()) == {TID}


def test_an_empty_compressed_file_is_an_error_whichever_reader_is_used(monkeypatch):
    """Check that a zero-byte `.jsonl.zst` is refused on every Python, never read as empty."""
    with pytest.raises(ValueError, match="empty"):
        codex.decompress_zstd(b"")
    monkeypatch.setitem(sys.modules, "compression.zstd", None)
    with pytest.raises(ValueError, match="empty"):
        codex.decompress_zstd(b"")


def test_a_compressed_file_that_unpacks_past_the_size_limit_is_an_error(monkeypatch):
    """Check that a file which unpacks past the size limit fails, and one at the limit reads."""
    data = b"x" * 5000
    monkeypatch.setattr(codex, "MAX_DECOMPRESSED_BYTES", len(data))
    assert codex.decompress_zstd(compress(data)) == data
    monkeypatch.setattr(codex, "MAX_DECOMPRESSED_BYTES", len(data) - 1)
    with pytest.raises(ValueError, match="limit"):
        codex.decompress_zstd(compress(data))


def test_the_size_limit_also_holds_with_the_zstandard_package(monkeypatch):
    """Check that the zstandard reader stops at the size limit too, where both readers exist."""
    pytest.importorskip("zstandard")
    monkeypatch.setitem(sys.modules, "compression.zstd", None)
    data = b"y" * 5000
    monkeypatch.setattr(codex, "MAX_DECOMPRESSED_BYTES", len(data) - 1)
    with pytest.raises(ValueError, match="limit"):
        codex.decompress_zstd(compress(data))


def test_a_python_before_3_14_never_imports_the_standard_library_reader(monkeypatch):
    """Check that older Pythons go straight to zstandard, so a stray `compression` is never run."""
    pytest.importorskip("zstandard")
    data = b"z" * 100
    packed = compress(data)

    class Intruder:
        """Stand in for a third-party `compression.zstd` that must never run."""

        @staticmethod
        def decompress(_data):
            """Fail the test, since nothing should call this."""
            raise AssertionError("the standard library reader ran on an old Python")

    monkeypatch.setattr(codex, "sys", types.SimpleNamespace(version_info=(3, 12, 0, "final", 0)))
    monkeypatch.setitem(sys.modules, "compression", types.SimpleNamespace(zstd=Intruder))
    monkeypatch.setitem(sys.modules, "compression.zstd", Intruder)
    assert codex.decompress_zstd(packed) == data


def test_frames_that_end_between_feed_chunks_and_inside_them_both_read(monkeypatch):
    """Check that frame ends, a skippable frame and the cut-off check work at a tiny chunk size."""
    pytest.importorskip("zstandard")
    monkeypatch.setitem(sys.modules, "compression.zstd", None)
    monkeypatch.setattr(codex, "FEED_BYTES", 7)
    data = bytes(range(256)) * 20
    packed = compress(data)
    skippable = b"P*M" + (3).to_bytes(4, "little") + b"abc"
    assert codex.decompress_zstd(packed) == data
    assert codex.decompress_zstd(skippable + packed) == data
    with pytest.raises(ValueError, match="part way"):
        codex.decompress_zstd(packed[:-1])
    with pytest.raises(Exception):
        codex.decompress_zstd(packed + b"junk")
