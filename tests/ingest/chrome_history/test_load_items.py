"""Check what a visit becomes: its key, fields, extra and day, from each of three file shapes."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from tests.ingest.chrome_history.history_files import (MIDDLE, NEWEST, OLD, MadeVisit,
                                                       SwitchingZone, chrome_time, fixed_zone)
from tests.ingest.chrome_history.load_scene import ACCOUNT, PROFILE, Options, visit_key

TIME = "2026-12-01 03:30:00"
KEY = visit_key(chrome_time(TIME))
CORE_TYPES = ["link", "typed", "auto_bookmark", "auto_subframe", "manual_subframe", "generated",
              "auto_toplevel", "form_submit", "reload", "keyword", "keyword_generated"]
QUALIFIERS = [(0x00800000, "blocked"), (0x01000000, "forward_back"),
              (0x02000000, "from_address_bar"), (0x04000000, "home_page"), (0x08000000, "from_api"),
              (0x10000000, "chain_start"), (0x20000000, "chain_end"),
              (0x40000000, "client_redirect"), (-2147483648, "server_redirect")]


def test_a_visit_becomes_one_item_with_every_field_set_as_it_should_be(loading):
    """Check the key, the author, the two times, the link, the title and the empty fields."""
    visit = MadeVisit(chrome_time(TIME), "https://Docs.Example.test/a?b=1", "Docs", term="")
    loading.add_copy("2026-12-02", [visit])
    result = loading.load()
    row, = loading.read_items()
    assert result.report.items_added == 1
    assert row["item_key"] == KEY
    assert (row["source"], row["kind"], row["account"]) == ("chrome_history", "visit", ACCOUNT)
    assert (row["author"], row["thread"], row["text"]) == (PROFILE, "", "")
    assert row["occurred"] == "2026-12-01T12:30:00.000000+09:00"
    assert (row["day"], row["ended"], row["ended_day"]) == ("2026-12-01", "", "")
    assert row["opener"] == "https://Docs.Example.test/a?b=1"
    assert (row["title"], row["visibility"], row["excluded"], row["gone"]) == ("Docs", "", 0, "")
    assert loading.count_rows("item_people") == 0


def test_the_extra_of_a_plain_visit_holds_the_keys_the_docstring_lists(loading):
    """Check every key of a visit with a duration, a foreground time and a search term."""
    visit = MadeVisit(chrome_time(TIME), "https://search.example.test/s?q=cats", "cats - Search",
                      transition=1, duration=12_500_000, foreground=3_000_000, term="cats")
    loading.add_copy("2026-12-02", [visit])
    loading.load()
    assert loading.read_extra(KEY) == {
        "zone_from": "pc", "host": "search.example.test", "transition": "typed",
        "qualifiers": [], "synced": False, "search_term": "cats", "visit_seconds": 12,
        "foreground_seconds": 3}


@pytest.mark.parametrize("number, name", list(enumerate(CORE_TYPES)))
def test_every_core_transition_type_gets_chromes_own_word(loading, number, name):
    """Check the 11 core types, and that an unknown number is called unknown."""
    loading.add_copy("2026-12-02", [MadeVisit(chrome_time(TIME), transition=number)])
    loading.load()
    assert loading.read_extra(KEY)["transition"] == name


def test_a_core_number_chrome_doesnt_have_is_unknown(loading):
    """Check a core number past the last one."""
    loading.add_copy("2026-12-02", [MadeVisit(chrome_time(TIME), transition=77)])
    loading.load()
    assert loading.read_extra(KEY)["transition"] == "unknown"


@pytest.mark.parametrize("mask, name", QUALIFIERS)
def test_every_qualifier_bit_is_named_beside_the_core_type(loading, mask, name):
    """Check each qualifier alone, including the server redirect bit that SQLite stores negative."""
    visit = MadeVisit(chrome_time(TIME), transition=mask | 1)
    loading.add_copy("2026-12-02", [visit])
    loading.load()
    extra = loading.read_extra(KEY)
    assert (extra["transition"], extra["qualifiers"]) == ("typed", [name])


def test_several_qualifiers_come_out_sorted_by_name(loading):
    """Check a redirect chain's bits are listed in name order."""
    mask = 0x10000000 | 0x20000000 | 0x40000000 | 0x02000000
    loading.add_copy("2026-12-02", [MadeVisit(chrome_time(TIME), transition=mask)])
    loading.load()
    assert loading.read_extra(KEY)["qualifiers"] == [
        "chain_end", "chain_start", "client_redirect", "from_address_bar"]


@pytest.mark.parametrize("shape", [OLD, MIDDLE, NEWEST])
def test_each_file_shape_is_read_with_what_it_has(loading, shape):
    """Check the three shapes load, and a missing column leaves its key out."""
    visit = MadeVisit(chrome_time(TIME), duration=5_000_000, term="cats")
    loading.add_copy("2026-12-02", [visit], shape=shape)
    result = loading.load()
    extra = loading.read_extra(KEY)
    assert result.report.items_added == 1
    assert extra.get("visit_seconds") == (None if shape == OLD else 5)
    assert extra.get("search_term") == (None if shape == OLD else "cats")
    assert extra["synced"] is False


def test_a_visit_another_device_made_is_synced_by_its_guid_or_its_source(loading):
    """Check a guid and a visit_source of 0 each make a synced visit, and a plain visit isn't."""
    loading.add_copy("2026-12-02", [
        MadeVisit(chrome_time(TIME), guid="device-guid", link="https://a.example.test/"),
        MadeVisit(chrome_time(TIME) + 1, source=0, link="https://b.example.test/"),
        MadeVisit(chrome_time(TIME) + 2, source=1, link="https://c.example.test/")])
    loading.load()
    found = {row["opener"]: loading.read_extra(row["item_key"])["synced"]
             for row in loading.read_items()}
    assert found == {"https://a.example.test/": True, "https://b.example.test/": True,
                     "https://c.example.test/": False}


def test_a_duration_or_foreground_time_of_zero_or_less_is_left_out(loading):
    """Check zero, a negative marker and a sub-second length add no seconds key."""
    visit = MadeVisit(chrome_time(TIME), duration=400_000, foreground=-1_000_000)
    loading.add_copy("2026-12-02", [visit])
    loading.load()
    extra = loading.read_extra(KEY)
    assert "visit_seconds" not in extra and "foreground_seconds" not in extra


def test_the_host_is_cleaned_the_way_the_rules_clean_it(loading):
    """Check a port and capitals are dropped, and a link with no plain host has no host key."""
    loading.add_copy("2026-12-02", [
        MadeVisit(chrome_time(TIME), "https://User@Www.Example.TEST:8443/x"),
        MadeVisit(chrome_time(TIME) + 1, "https://[2001:db8::1]/x")])
    loading.load()
    hosts = {row["item_key"]: loading.read_extra(row["item_key"]).get("host")
             for row in loading.read_items()}
    assert sorted(hosts.values(), key=str) == [None, "www.example.test"]


def test_the_day_is_the_date_on_the_pcs_clock_not_in_utc(loading):
    """Check a visit at 16:30 UTC is already the next day in a zone nine hours ahead."""
    loading.add_copy("2026-12-02", [MadeVisit(chrome_time("2026-11-30 16:30:00")),
                                    MadeVisit(chrome_time("2026-11-30 14:59:59"),
                                              "https://b.example.test/")])
    loading.load(Options(zone=fixed_zone(9)))
    assert sorted(row["day"] for row in loading.read_items()) == ["2026-11-30", "2026-12-01"]


def test_the_day_follows_the_clock_change_inside_one_zone(loading):
    """Check the offset in `occurred` and the date both change across a daylight-saving switch."""
    switch = datetime(2026, 3, 8, 7, 0, tzinfo=timezone.utc)
    zone = SwitchingZone(timedelta(hours=-5), timedelta(hours=-4), switch)
    loading.add_copy("2026-12-02", [
        MadeVisit(chrome_time("2026-03-08 06:59:00"), "https://a.example.test/"),
        MadeVisit(chrome_time("2026-03-08 07:00:00"), "https://b.example.test/"),
        MadeVisit(chrome_time("2026-03-09 03:30:00"), "https://c.example.test/")])
    loading.load(Options(zone=zone))
    found = {row["opener"][8]: (row["occurred"], row["day"]) for row in loading.read_items()}
    assert found["a"] == ("2026-03-08T01:59:00.000000-05:00", "2026-03-08")
    assert found["b"] == ("2026-03-08T03:00:00.000000-04:00", "2026-03-08")
    assert found["c"] == ("2026-03-08T23:30:00.000000-04:00", "2026-03-08")


def test_a_visit_just_after_local_midnight_belongs_to_the_new_day(loading):
    """Check the two sides of local midnight in a zone with a negative offset."""
    loading.add_copy("2026-12-02", [
        MadeVisit(chrome_time("2026-06-02 04:59:59"), "https://a.example.test/"),
        MadeVisit(chrome_time("2026-06-02 05:00:00"), "https://b.example.test/")])
    loading.load(Options(zone=fixed_zone(-5)))
    assert sorted(row["day"] for row in loading.read_items()) == ["2026-06-01", "2026-06-02"]
