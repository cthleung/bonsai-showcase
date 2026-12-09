"""Check the streaming JSON reader: records at every chunk size, damaged documents and memory."""
from __future__ import annotations

import io
import json

import pytest

from ingest import takeout
from tests.ingest.takeout_zips import first_member, read_until_error, track_zip_files, write_zip

CHUNK_SIZES = (1, 2, 3, 7, 4096)
KEY = "Browser History"
RECORDS = [
    {"title": "Visited ]}[{ and \"quoted\" \\", "n": 1}, {"café": "漢字😀", "tab": "a\tb\n"},
    12, -3.5e2, True, None, "text", [1, [2]], {}, 1234,
]
PRETTY = json.dumps(RECORDS, ensure_ascii=False, indent=2)
OTHER_KEYS = {"first": {KEY: [99]}, KEY: RECORDS, "after": [1, {KEY: [5]}], "last": "x"}
WHOLE_DOCUMENTS = [json.dumps(RECORDS, ensure_ascii=False), json.dumps(RECORDS), PRETTY,
                   "[1234]", " [ 1, 22 , 333 ] ", "[1.5, -0.25e-2, 7e3]"]
KEYED_DOCUMENTS = [json.dumps(OTHER_KEYS, ensure_ascii=False), json.dumps(OTHER_KEYS, indent=1),
                   json.dumps({KEY: RECORDS}), json.dumps({"z": 1, KEY: RECORDS[:2], "a": []})]


def expected_for(text: str, key: str | None) -> list:
    """Return the records the standard library finds in the document, the answer to match."""
    document = json.loads(text)
    return document if key is None else document[key]


@pytest.mark.parametrize("chunk_size", CHUNK_SIZES)
@pytest.mark.parametrize("bom", [b"", b"\xef\xbb\xbf"])
@pytest.mark.parametrize(("text", "key"), [(text, None) for text in WHOLE_DOCUMENTS]
                         + [(text, KEY) for text in KEYED_DOCUMENTS])
def test_records_come_out_the_same_at_every_chunk_size_with_or_without_a_bom(
        text, key, bom, chunk_size):
    """Check splits at every boundary: numbers, escapes, brackets in strings, multi-byte text."""
    raw = bom + text.encode("utf-8")
    assert read_until_error(raw, key, chunk_size) == (expected_for(text, key), None)


@pytest.mark.parametrize(("text", "key", "expected"), [
    ("[]", None, []), (" [ ] ", None, []), ('{"k": []}', "k", []), ('{"k": [], "x": 1}', "k", []),
    ('[{"a": 1}]', None, [{"a": 1}]), ('{"x": 1, "k": [{"a": 1}]}', "k", [{"a": 1}]),
])
def test_empty_arrays_and_single_records_read(text, key, expected):
    """Check the small documents: an empty array, one record, one record under a key."""
    assert read_until_error(text.encode("utf-8"), key) == (expected, None)


def test_a_nested_object_with_the_same_key_name_is_not_taken_for_the_array():
    """Check that only the top-level key counts, and the same name deeper down is read past."""
    text = '{"a": {"k": [1]}, "k": [2, 3], "b": [{"k": [4]}]}'
    assert read_until_error(text.encode("utf-8"), "k") == ([2, 3], None)


@pytest.mark.parametrize("chunk_size", [1, 7, 4096])
def test_a_second_top_level_copy_of_the_key_is_the_wrong_shape(chunk_size):
    """Check that json.loads takes the last copy, so this reader refuses instead of guessing."""
    text = '{"k": [1, 2], "k": [3]}'
    assert read_until_error(text.encode("utf-8"), "k", chunk_size) == ([1, 2], takeout.WRONG_SHAPE)
    after_a_sibling = '{"k": [1], "x": 0, "k": 5}'
    assert read_until_error(after_a_sibling.encode("utf-8"), "k", chunk_size) == (
        [1], takeout.WRONG_SHAPE)


@pytest.mark.parametrize(("text", "key", "expected", "kind"), [
    ('{"a": 1}', None, [], takeout.WRONG_SHAPE),
    ('"just a string"', None, [], takeout.WRONG_SHAPE),
    ("[1, 2]", "k", [], takeout.WRONG_SHAPE),
    ('{"a": [1]}', "k", [], takeout.WRONG_SHAPE),
    ("{}", "k", [], takeout.WRONG_SHAPE),
    ('{"k": 5}', "k", [], takeout.WRONG_SHAPE),
    ('{"k": null}', "k", [], takeout.WRONG_SHAPE),
    ("[1, 2] [3]", None, [1, 2], takeout.WRONG_SHAPE),
    ('{"k": [1, 2]} extra', "k", [1, 2], takeout.WRONG_SHAPE),
    ("", None, [], takeout.TRUNCATED), ("  \n ", "k", [], takeout.TRUNCATED),
    ("[1 2]", None, [], takeout.BAD_RECORD),
    ('[{"a": 1}, {bad}, {"a": 3}, {"a": 4}, {"a": 5}, {"a": 6}]', None, [{"a": 1}],
     takeout.BAD_RECORD),
    ('{"k": [{"a": 1}, {"a" 2}, {"a": 3}, {"a": 4}, {"a": 5}]}', "k", [{"a": 1}],
     takeout.BAD_RECORD),
])
def test_a_document_of_the_wrong_shape_or_with_a_bad_record_stops_with_its_kind(
        text, key, expected, kind):
    """Check the records before the error come out first, then one error of the right kind."""
    assert read_until_error(text.encode("utf-8"), key) == (expected, kind)


@pytest.mark.parametrize(("raw", "kind"), [
    (b'[{"a": "\xff"}]', takeout.BAD_RECORD), (b'["\xc3("]', takeout.BAD_RECORD),
    (b'["caf\xc3', takeout.TRUNCATED), (b'[1, 2, "\xe6\xbc', takeout.TRUNCATED),
    (b"[1]\xc3", takeout.TRUNCATED),
])
def test_bytes_that_are_not_utf8_never_give_a_unicode_error(raw, kind):
    """Check that a bad byte is a bad record and a character cut off at the end is truncated."""
    assert read_until_error(raw, None, 3)[1] == kind


@pytest.mark.parametrize("chunk_size", [1, 5, 4096])
def test_a_file_cut_off_anywhere_gives_good_records_and_then_an_error(chunk_size):
    """Check every cut of a document: only whole records come out, then always an error."""
    raw = json.dumps(OTHER_KEYS, ensure_ascii=False).encode("utf-8")
    full = expected_for(raw.decode("utf-8"), KEY)
    for cut in range(len(raw)):
        records, kind = read_until_error(raw[:cut], KEY, chunk_size)
        assert kind == takeout.TRUNCATED
        assert records == full[:len(records)]


@pytest.mark.parametrize("chunk_size", [1, 7, 4096])
def test_a_record_past_the_size_limit_stops_the_read_and_one_under_it_reads(
        monkeypatch, chunk_size):
    """Check the single-record guard with a small limit, on the key's records and a sibling."""
    monkeypatch.setattr(takeout, "MAX_RECORD_BYTES", 100)
    small = {"a": "x" * 40}
    big = {"a": "y" * 500}
    ok = json.dumps({"s": small, KEY: [small, small]}).encode("utf-8")
    assert read_until_error(ok, KEY, chunk_size) == ([small, small], None)
    too_big = json.dumps({KEY: [small, big, small]}).encode("utf-8")
    assert read_until_error(too_big, KEY, chunk_size) == ([small], takeout.RECORD_TOO_BIG)
    sibling = json.dumps({"s": big, KEY: [small]}).encode("utf-8")
    assert read_until_error(sibling, KEY, chunk_size) == ([], takeout.RECORD_TOO_BIG)


def make_big_document(count: int) -> tuple[bytes, int]:
    """Return a document of `count` small records and one big one, and the big one's length."""
    records = [{"id": number, "text": "abc" * 20} for number in range(count)]
    records[count // 2] = {"id": -1, "text": "z" * 2000}
    return json.dumps(records).encode("utf-8"), len(json.dumps(records[count // 2]))


def test_memory_stays_near_the_biggest_record_however_long_the_array_is():
    """Check by counting held characters, not measuring the process, that the buffer stays small."""
    raw, biggest = make_big_document(5000)
    reader = takeout.RecordReader(io.BytesIO(raw), None, 1024)
    assert sum(1 for _ in reader) == 5000
    assert len(raw) > 100 * biggest
    assert reader.peak_chars <= 3 * biggest + 1024


def test_one_long_record_read_in_small_chunks_is_decoded_only_a_few_times(monkeypatch):
    """Check the doubling: a 100000-character record at 100 bytes a read takes few attempts."""
    attempts = []
    real = takeout.try_decode
    monkeypatch.setattr(takeout, "try_decode", lambda *given: attempts.append(1) or real(*given))
    raw = json.dumps([{"text": "a" * 100_000}]).encode("utf-8")
    assert len(read_until_error(raw, None, 100)[0]) == 1
    assert len(attempts) < 40


def test_a_runaway_string_stops_at_the_limit_without_reading_the_rest(monkeypatch):
    """Check that a string that never closes is stopped by the limit, with memory held small."""
    monkeypatch.setattr(takeout, "MAX_RECORD_BYTES", 100)
    reader = takeout.RecordReader(io.BytesIO(b'["' + b"x" * 50_000), None, 16)
    with pytest.raises(takeout.TakeoutError) as caught:
        list(reader)
    assert caught.value.kind == takeout.RECORD_TOO_BIG
    assert reader.peak_chars < 1000


@pytest.mark.parametrize("chunk", [75, 16, 100])
def test_a_runaway_string_is_never_read_past_the_limit_by_more_than_one_chunk(
        monkeypatch, chunk):
    """Check that a string that never closes holds at most the limit plus one chunk of text."""
    monkeypatch.setattr(takeout, "MAX_RECORD_BYTES", 1000)
    reader = takeout.RecordReader(io.BytesIO(b'["' + b"x" * 50_000), None, chunk)
    with pytest.raises(takeout.TakeoutError) as caught:
        list(reader)
    assert caught.value.kind == takeout.RECORD_TOO_BIG
    assert 1000 < reader.peak_chars <= 1000 + chunk + 2


def test_a_record_just_under_the_limit_still_reads_after_the_cap_on_growth(monkeypatch):
    """Check the cap leaves room: records of every length near the limit read whole."""
    monkeypatch.setattr(takeout, "MAX_RECORD_BYTES", 1000)
    for length in range(950, 999):
        raw = json.dumps(["x" * (length - 2)]).encode()
        assert read_until_error(raw, None, 75) == (["x" * (length - 2)], None), length


def test_a_long_sibling_array_beside_the_key_is_read_past_without_being_held():
    """Check that Android's `rawSignals` beside the array we want doesn't fill memory."""
    raw, biggest = make_big_document(5000)
    document = b'{"rawSignals": ' + raw + b', "' + KEY.encode() + b'": [1, 2]}'
    reader = takeout.RecordReader(io.BytesIO(document), KEY, 1024)
    assert list(reader) == [1, 2]
    assert reader.peak_chars <= 3 * biggest + 1024


def test_records_stream_out_of_a_zip_member_and_the_zip_closes_when_the_read_stops(
        tmp_path, monkeypatch):
    """Check the whole route: a member's stream into the reader, stopped early, zip freed."""
    text = json.dumps({"other": 1, KEY: RECORDS})
    path = write_zip(tmp_path / "takeout-X-001.zip", {"Takeout/Chrome/History.json": text})
    member = first_member(tmp_path, "Takeout/Chrome/History.json")
    opened = track_zip_files(monkeypatch)
    with member.open_stream() as stream:
        records = takeout.read_records(stream, KEY, 16)
        assert next(records) == RECORDS[0]
    assert opened and all(archive.fp is None for archive in opened)
    path.unlink()
    assert not path.exists()
