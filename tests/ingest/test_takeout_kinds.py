"""Pin each error kind of the record reader, its stop callable, byte limit and foreign errors."""
from __future__ import annotations

import io
import json
import shutil

import pytest

from ingest import takeout
from tests.ingest.takeout_zips import (
    catch_takeout_error, first_export, first_member, list_folder, read_member, read_until_error,
    write_export)

BACKSLASH = "\\"
CHUNK_SIZES = (1, 5, 4096)
ARRAY_CUTS = [
    "[", "[1, 2", "[1, 2,", '[{"a": 1}', "[tru", "[nul", "[fals", "[-", "[1.", "[1e", "[1e+",
    "[-Infinit", "[Infin", "[NaN", '[{"a"', '[{"a":', "[{", '["abc', '["abc' + BACKSLASH,
    '["' + BACKSLASH + "u12", '["' + BACKSLASH + "ud83d" + BACKSLASH + "ude00",
    "[1, 2.5e", "[[1, [2", '[{"a": 1.', '[{"a": 1e', '[{"a": [1.5e+', '[[2e-', "",
    "[1E", "[1E+", "[1E-", "[1.5E", "[2, 3.25E+", '[{"a": 1E', '[{"a": [1.5E-', "[[2E+"]
KEYED_CUTS = [
    "{", '{"k"', '{"k":', '{"k": [', '{"k": [1]', '{"k": [1],', '{"k": [1], "x"',
    '{"k": [1], "x":', '{"k": [1], "x": [1, 2', '{"k": [1], "x": tru']
ARRAY_BAD = [
    "[tru]", "[nul,", '[{"a" 2}]', '[{"a": }]', "[1,]", "[,1]", "[1 2]", "[01]", "[--1]", "[.5]",
    "[1.]", '["' + BACKSLASH + 'x"]', '["a\nb"]', "[Nope]", '[{"a": 1,}]',
    '[{"a" 2}, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]']
KEYED_BAD = [
    '{"k": [1],}', '{"k": [1] "x": 2}', "{'k': [1]}", '{"x": 1, 5}', '{"k" [1]}',
    '{"k": [1], 2: 3}', '{1: [9], "k": [1]}', '{[1]: 2, "k": [1]}', '{null: 1, "k": [1]}',
    '{{}: 1, "k": [1]}', '{,"k": [1]}']


@pytest.mark.parametrize("chunk_size", CHUNK_SIZES)
@pytest.mark.parametrize(("text", "key"), [(text, None) for text in ARRAY_CUTS]
                         + [(text, "k") for text in KEYED_CUTS])
def test_a_document_that_ends_before_it_is_whole_is_truncated(text, key, chunk_size):
    """Check that TRUNCATED is the text running out, wherever the cut falls."""
    assert read_until_error(text.encode("utf-8"), key, chunk_size)[1] == takeout.TRUNCATED


@pytest.mark.parametrize("chunk_size", CHUNK_SIZES)
@pytest.mark.parametrize(("text", "key"), [(text, None) for text in ARRAY_BAD]
                         + [(text, "k") for text in KEYED_BAD])
def test_text_no_json_can_continue_from_is_a_bad_record_even_at_the_very_end(
        text, key, chunk_size):
    """Check that BAD_RECORD is a character that can't belong, however near the end of the file."""
    assert read_until_error(text.encode("utf-8"), key, chunk_size)[1] == takeout.BAD_RECORD


@pytest.mark.parametrize("text", ["[1, 2]", " [1, 2] \n", "[]", "[[], {}]"])
def test_no_error_means_the_closing_bracket_and_the_end_of_the_file_were_both_seen(text):
    """Check the reverse promise: a whole document gives its records and no error."""
    assert read_until_error(text.encode("utf-8"), None, 3)[1] is None


@pytest.mark.parametrize("text", ["[1] x", "[1][2]", "[1]]", "[1] \"a\""])
def test_anything_after_the_array_is_the_wrong_shape(text):
    """Check that the end of the array is not the end of the file when something follows."""
    assert read_until_error(text.encode("utf-8"), None, 3) == ([1], takeout.WRONG_SHAPE)


def test_a_key_that_is_not_a_string_stops_the_read_and_keeps_the_records_before_it():
    """Check that the records read before an invalid key come out first, then BAD_RECORD."""
    assert read_until_error(b'{"k": [1, 2], 3: 4}', "k") == ([1, 2], takeout.BAD_RECORD)


@pytest.mark.parametrize("chunk_size", CHUNK_SIZES)
def test_a_record_nested_too_deep_is_a_bad_record_not_a_recursion_error(chunk_size):
    """Check that 100,000 levels of brackets raise our error, in the key's array and a sibling.

    Windows refuses that depth by itself and macOS on 3.15 reads it, so the reader's own limit is
    what makes the two agree.
    """
    deep = "[" * 100_000 + "]" * 100_000
    inside = '{"k": [' + deep + "]}"
    beside = '{"s": ' + deep + ', "k": [1]}'
    assert read_until_error(inside.encode("utf-8"), "k", chunk_size) == ([], takeout.BAD_RECORD)
    assert read_until_error(beside.encode("utf-8"), "k", chunk_size) == ([], takeout.BAD_RECORD)


def nest(levels: int, kind: str = "[]") -> str:
    """Return the text of a made-up record nested that many levels deep, as lists or as objects.

    The innermost one holds a string with a bracket in it, so the text has one more opening bracket
    than the record has levels, and a record at the limit is still walked level by level.
    """
    if kind == "[]":
        return "[" * (levels - 1) + '["["]' + "]" * (levels - 1)
    return '{"a": ' * (levels - 1) + '{"b": "{"}' + "}" * (levels - 1)


@pytest.mark.parametrize("kind", ["[]", "{}"])
def test_a_record_at_the_depth_limit_is_read_and_one_level_deeper_is_a_bad_record(kind):
    """Check the reader's own depth limit at its edge, for lists and for objects."""
    at_limit = nest(takeout.MAX_RECORD_DEPTH, kind)
    over = nest(takeout.MAX_RECORD_DEPTH + 1, kind)
    records, kind_of_error = read_until_error(f"[1, {at_limit}]".encode("utf-8"), None)
    assert (records[0], len(records), kind_of_error) == (1, 2, None)
    assert read_until_error(f"[1, {over}, 2]".encode("utf-8"), None) == ([1], takeout.BAD_RECORD)
    # a sibling array is skipped one item at a time, so the sibling here holds the deep record
    beside = f'{{"s": [{over}], "k": [1]}}'.encode("utf-8")
    assert read_until_error(beside, "k") == ([], takeout.BAD_RECORD)


def test_a_deep_branch_is_found_after_a_shallow_one_and_with_no_string_in_it():
    """Check the walk goes on past a branch it has finished, and a plain record over the limit."""
    over_lists = nest(takeout.MAX_RECORD_DEPTH)
    over_objects = nest(takeout.MAX_RECORD_DEPTH, "{}")
    plain = "[" * (takeout.MAX_RECORD_DEPTH + 1) + "]" * (takeout.MAX_RECORD_DEPTH + 1)
    deep_second = [f"[[1], {over_lists}]", f'{{"a": {{}}, "b": {over_objects}}}', plain]
    for record in deep_second:
        text = f"[1, {record}, 2]".encode("utf-8")
        assert read_until_error(text, None) == ([1], takeout.BAD_RECORD)


def test_many_brackets_side_by_side_or_inside_a_string_are_not_depth():
    """Check that a wide record, and one whose text holds brackets, are read at any count."""
    wide = [[index] for index in range(takeout.MAX_RECORD_DEPTH * 3)]
    quoted = {"a": "[" * (takeout.MAX_RECORD_DEPTH * 3), "b": "{" * 500}
    text = json.dumps([wide, quoted, "[[[" * 300]).encode("utf-8")
    assert read_until_error(text, None) == ([wide, quoted, "[[[" * 300], None)


@pytest.mark.parametrize("chunk_size", CHUNK_SIZES)
def test_an_integer_of_more_than_4300_digits_is_a_bad_record_not_a_value_error(chunk_size):
    """Check the digit limit of Python's int reaches the caller as our kind, wherever it sits."""
    big = "9" * 5000
    for text, key in ((f"[1, {big}]", None), (f'{{"s": {big}, "k": [1]}}', "k")):
        assert read_until_error(text.encode("utf-8"), key, chunk_size)[1] == takeout.BAD_RECORD


class Trickle(io.RawIOBase):
    """Stand in for a pipe or a socket that gives only a few bytes for each read."""

    def __init__(self, unread: bytes, most: int) -> None:
        """Hold the bytes still to give and the most bytes one read gives."""
        super().__init__()
        self.unread = unread
        self.most = most
        self.reads = 0

    def readable(self) -> bool:
        """Say that the stream can be read."""
        return True

    def readinto(self, buffer: memoryview) -> int:
        """Give at most `most` of the next bytes."""
        chunk = self.unread[: min(len(buffer), self.most)]
        self.unread = self.unread[len(chunk):]
        buffer[: len(chunk)] = chunk
        self.reads += 1
        return len(chunk)


def test_a_stream_with_short_reads_is_decoded_a_few_times_not_once_per_read(monkeypatch):
    """Check that a read that runs short is asked again, so growth stays doubling, not squared."""
    attempts = []
    real = takeout.try_decode
    monkeypatch.setattr(takeout, "try_decode", lambda *given: attempts.append(1) or real(*given))
    raw = json.dumps([{"text": "a" * 60_000}, 2]).encode("utf-8")
    stream = Trickle(raw, 3)
    assert list(takeout.read_records(stream, None, 1024)) == [{"text": "a" * 60_000}, 2]
    assert len(attempts) < 40
    assert stream.reads > len(raw) // 3


def test_short_reads_give_the_same_records_as_whole_reads():
    """Check records and kinds for a document read in two-byte pieces, whole and cut off."""
    raw = json.dumps({"x": [1, {"k": [3]}], "k": [{"a": "é😀"}, 5]}, ensure_ascii=False).encode()
    assert list(takeout.read_records(Trickle(raw, 2), "k", 7)) == [{"a": "é😀"}, 5]
    reader = takeout.read_records(Trickle(raw[:-1], 2), "k", 7)
    assert [next(reader), next(reader)] == [{"a": "é😀"}, 5]
    assert catch_takeout_error(lambda: next(reader)).kind == takeout.TRUNCATED


@pytest.mark.parametrize("chunk_size", CHUNK_SIZES)
def test_a_cut_number_is_never_taken_for_a_whole_one_at_the_edge_of_the_buffer(chunk_size):
    """Check an exponent mark at the very end is truncated, and inside a number it reads."""
    for tail in ("E", "E+", "E-", "e", "e+", "e-", "."):
        cut = f"[1{tail}".encode()
        assert read_until_error(cut, None, chunk_size) == ([], takeout.TRUNCATED)
        whole = f"[1{tail}5]" if tail != "." else "[1.5]"
        assert read_until_error(whole.encode(), None, chunk_size) == ([json.loads(whole)[0]], None)


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 7, 4096])
@pytest.mark.parametrize(("text", "key"), [
    ("[NaN, Infinity, -Infinity]", None), ("[[NaN], {\"a\": -Infinity}, 1E+5, 2E-3]", None),
    ('{"k": [NaN, Infinity, -Infinity, {"a": [NaN]}], "z": NaN}', "k"),
    ('{"z": [Infinity, NaN], "k": [-Infinity]}', "k"), (" [ NaN , -Infinity ] ", None),
])
def test_nan_and_the_infinities_read_like_json_loads(text, key, chunk_size):
    """Check the words the standard library accepts, compared by repr because NaN isn't equal."""
    document = json.loads(text)
    expected = document if key is None else document[key]
    records, kind = read_until_error(text.encode("utf-8"), key, chunk_size)
    assert kind is None and repr(records) == repr(expected)


@pytest.mark.parametrize("chunk_size", CHUNK_SIZES)
def test_a_special_number_cut_off_anywhere_is_truncated_and_never_a_wrong_record(chunk_size):
    """Check every cut of a document full of NaN and the infinities, record by record."""
    raw = b'{"k": [NaN, Infinity, -Infinity, [NaN, -Infinity], {"a": Infinity}, 1E+5], "z": NaN}'
    expected = json.loads(raw)["k"]
    for cut in range(len(raw)):
        records, kind = read_until_error(raw[:cut], "k", chunk_size)
        assert kind == takeout.TRUNCATED
        assert repr(records) == repr(expected[:len(records)])


def count_stops(after: int) -> tuple[list[int], object]:
    """Return a list that counts calls and a callable that says stop from the call after `after`."""
    calls: list[int] = []

    def should_stop() -> bool:
        """Count the call and say whether the budget is spent."""
        calls.append(1)
        return len(calls) > after

    return calls, should_stop


def test_a_stop_callable_ends_the_read_between_records_with_its_own_kind():
    """Check that STOPPED comes after the records read so far, and is no damage."""
    calls, should_stop = count_stops(6)
    reader = takeout.read_records(io.BytesIO(json.dumps(list(range(500))).encode()), None, 64,
                                  should_stop)
    records = []
    with pytest.raises(takeout.TakeoutError) as caught:
        for record in reader:
            records.append(record)
    assert caught.value.kind == takeout.STOPPED
    assert 0 < len(records) < 50
    assert records == list(range(len(records)))


def test_a_stop_callable_is_checked_while_a_long_sibling_array_is_skipped():
    """Check that a 50,000-item array beside the key can't take the caller's time budget with it."""
    raw = b'{"junk": [' + b"0," * 50_000 + b'0], "k": [1]}'
    calls, should_stop = count_stops(5)
    reader = takeout.read_records(io.BytesIO(raw), "k", 64, should_stop)
    assert catch_takeout_error(lambda: next(reader)).kind == takeout.STOPPED
    assert len(calls) < 100


def test_a_stop_callable_is_checked_before_each_read_of_a_slow_stream():
    """Check the stop while one long string trickles in, with no record boundary to wait for."""
    calls, should_stop = count_stops(10)
    stream = Trickle(b'["' + b"x" * 5000 + b'"]', 1)
    reader = takeout.read_records(stream, None, 64, should_stop)
    assert catch_takeout_error(lambda: next(reader)).kind == takeout.STOPPED
    assert stream.reads <= 12


def test_a_stop_callable_that_never_stops_changes_nothing():
    """Check the records come out the same with a callable that always says go on."""
    raw = json.dumps({"x": [1], "k": [1, [2], {"a": 3}]}).encode()
    reader = takeout.read_records(io.BytesIO(raw), "k", 5, lambda: False)
    assert list(reader) == [1, [2], {"a": 3}]


BIG_SIBLING = b'"z": [' + b"0, " * 2000 + b"0]"
EVERY_RECORD_DOCUMENTS = [
    ("[1, 2, 3]", None), (" [1, 2, 3] \n\n  ", None), ("[1,2,3]\n", None),
    ('{"k": [1, 2, 3]}', "k"), ('{"k": [1, 2, 3], "z": [4, 5]}', "k"),
    ('{"z": [4, 5], "k": [1, 2, 3]}', "k"), ('{"k": [1, 2, 3], "z": {"a": [4]}, "y": 7}', "k"),
    ('{"z": 1, "k": [1, 2, 3], "y": [], "x": "text"}\n', "k"),
    ('{"k": [1, 2, 3], ' + BIG_SIBLING.decode() + "}", "k")]


@pytest.mark.parametrize(("text", "key"), EVERY_RECORD_DOCUMENTS)
@pytest.mark.parametrize("chunk_size", [1, 2, 5])
def test_a_read_that_gave_every_record_never_ends_in_stopped(text, key, chunk_size):
    """Check that however late the stop fires, all records and no error go together."""
    for after in range(80):
        calls, should_stop = count_stops(after)
        records, kind = [], None
        try:
            for record in takeout.read_records(io.BytesIO(text.encode()), key, chunk_size,
                                               should_stop):
                records.append(record)
        except takeout.TakeoutError as error:
            kind = error.kind
        assert (len(records) == 3) == (kind is None)
        assert kind in (None, takeout.STOPPED)


def test_a_stop_before_the_keys_array_ends_still_stops_a_keyed_read():
    """Check the stop callable still ends a read that is inside the key's array."""
    raw = b'{"k": [' + b"1, " * 3000 + b"1], " + BIG_SIBLING + b"}"
    calls, should_stop = count_stops(30)
    records = []
    with pytest.raises(takeout.TakeoutError) as caught:
        for record in takeout.read_records(io.BytesIO(raw), "k", 5, should_stop):
            records.append(record)
    assert caught.value.kind == takeout.STOPPED
    assert 0 < len(records) < 3000


@pytest.mark.parametrize(("document", "key"), [(b"[1, 2, 3]", None), (b'{"k": [1, 2, 3]}', "k"),
                                               (b"[]", None), (b'{"k": []}', "k")])
def test_white_space_after_the_closing_bracket_costs_no_call_to_the_stop_callable(document, key):
    """Check that the callable isn't asked about a document's end once its last bracket is read."""

    def count_calls(trailing: int) -> int:
        """Read the document with this much white space after it, and return how often it asked."""
        calls, should_stop = count_stops(10_000)
        list(takeout.read_records(io.BytesIO(document + b" " * trailing), key, 1, should_stop))
        return len(calls)

    assert count_calls(0) == count_calls(40) > 0


@pytest.mark.parametrize(("document", "key"), [
    (b'{"k": [1], "z": [2, 3]}', "k"), (b'{"k": [1], "z": {"a": [2, 3]}, "y": 4}', "k"),
    (b'{"k": [1], ' + BIG_SIBLING + b"}", "k")])
def test_what_follows_the_keys_array_costs_no_call_to_the_stop_callable(document, key):
    """Check that once the array has closed the callable isn't asked, however much follows."""
    calls, should_stop = count_stops(40)
    reader = takeout.read_records(io.BytesIO(document), key, 3, should_stop)
    assert list(reader) == [1]
    assert len(calls) < 10


def end_with_tail(head: bytes, core: bytes, size: int) -> bytes:
    """Return a document whose tail, what follows the array's closing bracket, is `size` bytes.

    The tail starts with `core` and runs on in white space, which JSON allows after the end.
    """
    return head + core + b" " * (size - len(core))


TAIL_SHAPES = [
    pytest.param(b'{"k": [1]', b"}", "k", id="white space after the object"),
    pytest.param(b'{"k": [1]', b', "z": [0' + b", 0" * 20 + b"]}", "k", id="a sibling array"),
    pytest.param(b'{"k": [1]', b', "z": "' + "é".encode() * 20 + b'"}', "k", id="a sibling string"),
    pytest.param(b"[1]", b" ", None, id="white space after the whole array")]


@pytest.mark.parametrize(("head", "core", "key"), TAIL_SHAPES)
@pytest.mark.parametrize("chunk_size", [1, 7, 64, 4096])
def test_a_tail_at_the_record_limit_reads_and_one_byte_over_it_is_a_record_too_big(
        monkeypatch, head, core, key, chunk_size):
    """Check the edge of the tail cap, counted in bytes, with every record given before an error."""
    monkeypatch.setattr(takeout, "MAX_RECORD_BYTES", 100)
    at_the_limit = end_with_tail(head, core, 100)
    assert read_until_error(at_the_limit, key, chunk_size) == ([1], None)
    one_over = end_with_tail(head, core, 101)
    assert read_until_error(one_over, key, chunk_size) == ([1], takeout.RECORD_TOO_BIG)


def test_a_tail_is_counted_in_bytes_and_not_in_characters(monkeypatch):
    """Check that a tail of two-byte characters is over the cap when its character count is not."""
    monkeypatch.setattr(takeout, "MAX_RECORD_BYTES", 100)
    for characters, kind in ((45, None), (46, takeout.RECORD_TOO_BIG)):
        raw = b'{"k": [1], "z": "' + "é".encode() * characters + b'"}'
        assert read_until_error(raw, "k", 7) == ([1], kind)


@pytest.mark.parametrize(("character", "split"), [("é", 1), ("😀", 1), ("😀", 2), ("😀", 3)])
@pytest.mark.parametrize(("extra", "kind"), [(0, None), (1, takeout.RECORD_TOO_BIG)])
def test_a_tail_counts_the_bytes_of_a_character_cut_by_the_first_read(
        monkeypatch, character, split, extra, kind):
    """Check that bytes the decoder holds when the array closes are counted, at the cap and over.

    The first read ends `split` bytes into the first character after the array, so the array's
    closing bracket is read while the decoder still holds the front of that character.
    """
    monkeypatch.setattr(takeout, "MAX_RECORD_BYTES", 100)
    unit = character.encode()
    opening = b', "z": "'
    room = 100 - len(opening) - len(b'"}') + extra
    body = unit * (room // len(unit)) + b"x" * (room % len(unit))
    raw = b'{"k": [1]' + opening + body + b'"}'
    chunk_size = len(b'{"k": [1]') + len(opening) + split
    assert read_until_error(raw, "k", chunk_size) == ([1], kind)


def test_a_tail_longer_than_the_record_limit_is_refused_even_with_no_stop_callable(monkeypatch):
    """Check that the cap needs no callable, since a caller with no budget gets no other limit."""
    monkeypatch.setattr(takeout, "MAX_RECORD_BYTES", 1000)
    raw = b'{"k": [1], "z": [' + b"0," * 2000 + b"0]}"
    assert read_until_error(raw, "k", 64) == ([1], takeout.RECORD_TOO_BIG)


def test_the_record_limit_counts_utf8_bytes_and_not_characters(monkeypatch):
    """Check records under the limit in characters and over it in bytes, and the edges."""
    monkeypatch.setattr(takeout, "MAX_RECORD_BYTES", 100)

    def error_kind_of(body: str) -> str | None:
        """Read one string record and return the kind of the error, if any."""
        text = '{"k": ["' + body + '"]}'
        return read_until_error(text.encode("utf-8"), "k", 7)[1]

    assert error_kind_of("a" * 98) is None
    assert error_kind_of("a" * 99) == takeout.RECORD_TOO_BIG
    assert error_kind_of("é" * 49) is None
    assert error_kind_of("é" * 50) == takeout.RECORD_TOO_BIG
    assert error_kind_of("😀" * 24) is None
    assert error_kind_of("😀" * 25) == takeout.RECORD_TOO_BIG
    assert error_kind_of("a" * 101) == takeout.RECORD_TOO_BIG


@pytest.mark.parametrize(("body", "over"), [
    ("a" * 25, False), ("a" * 100, False), ("a" * 101, True), ("é" * 50, False), ("é" * 51, True),
    ("😀" * 25, False), ("😀" * 26, True), ("a" * 99 + "😀", True),
])
@pytest.mark.parametrize("block", [1, 7, 1024 * 1024])
def test_the_limit_check_encodes_only_when_the_character_count_cannot_decide(
        monkeypatch, body, over, block):
    """Check a stretch of text against a limit of 100 bytes, at the edges and in small blocks."""
    monkeypatch.setattr(takeout, "MAX_RECORD_BYTES", 100)
    monkeypatch.setattr(takeout, "ENCODE_BLOCK_CHARS", block)
    assert takeout.is_over_limit("xx" + body + "yy", 2, 2 + len(body)) is over


def test_public_functions_report_a_vanished_folder_by_kind_and_never_raise_others(tmp_path):
    """Check that every public call on an export whose folder is gone gives a kind, not an error."""
    folder = tmp_path / "private-user-folder"
    write_export(folder, "takeout-X", [{"Takeout/a.json": "[1]"}, {"Takeout/b.json": "[2]"}])
    export = first_export(folder)
    member = first_member(folder, "Takeout/a.json")
    shutil.rmtree(folder)
    assert list_folder(folder) == takeout.Listing((), ())
    found = takeout.find_members(export, "Takeout/")
    assert found.members == () and {skip.kind for skip in found.skipped} == {takeout.DAMAGED_ZIP}
    for call in (lambda: takeout.fingerprint(export), lambda: read_member(member),
                 lambda: takeout.check_member(member)):
        error = catch_takeout_error(call)
        assert error.kind == takeout.DAMAGED_ZIP and str(tmp_path) not in str(error)


def test_a_part_replaced_by_a_folder_is_reported_by_kind(tmp_path):
    """Check that a zip turned into a folder gives our kinds, not an operating system error."""
    write_export(tmp_path, "takeout-X", [{"Takeout/a.json": "[1]"}])
    export = first_export(tmp_path)
    member = first_member(tmp_path, "Takeout/a.json")
    export.parts[0].unlink()
    export.parts[0].mkdir()
    assert catch_takeout_error(lambda: takeout.fingerprint(export)).kind == takeout.DAMAGED_ZIP
    assert catch_takeout_error(lambda: read_member(member)).kind == takeout.DAMAGED_ZIP
    assert takeout.find_members(export, "Takeout/").members == ()


def test_every_kind_constant_has_fixed_words_that_build_an_error():
    """Check that no kind can be added without its words, which would make raising it a KeyError."""
    kinds = {value for name, value in vars(takeout).items()
             if isinstance(value, str) and name.isupper() and value == name.lower()}
    assert len(kinds) >= 17 and kinds == set(takeout.MESSAGES)
    for kind in kinds:
        error = takeout.TakeoutError(kind)
        assert error.kind == kind and error.args == (takeout.MESSAGES[kind],)
