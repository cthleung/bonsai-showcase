"""Pin the stored names the package defines, since renaming one changes stored data."""
from __future__ import annotations

import dataclasses

import pytest

from common import config
from ingest import catalog, merge, pointers, settings, spec

STORED_NAMES = {
    "spec.LAT": (spec.LAT, "lat"),
    "spec.LON": (spec.LON, "lon"),
    "spec.ZONE_FROM": (spec.ZONE_FROM, "zone_from"),
    "spec.FILE_SHA256": (spec.FILE_SHA256, "file_sha256"),
    "spec.CUT": (spec.CUT, "cut"),
    "spec.BEFORE": (spec.BEFORE, "before"),
    "spec.HOST": (spec.HOST, "host"),
    "spec.ZONE_OFFSET": (spec.ZONE_OFFSET, "offset"),
    "spec.ZONE_LOCAL": (spec.ZONE_LOCAL, "local"),
    "spec.ZONE_GPS": (spec.ZONE_GPS, "gps"),
    "spec.ZONE_PC": (spec.ZONE_PC, "pc"),
    "spec.ROLE_TO": (spec.ROLE_TO, "to"),
    "spec.ROLE_CC": (spec.ROLE_CC, "cc"),
    "spec.ROLE_MEMBER": (spec.ROLE_MEMBER, "member"),
    "spec.ROLE_IN_PHOTO": (spec.ROLE_IN_PHOTO, "in_photo"),
    "merge.REPLACED": (merge.REPLACED, "replaced"),
    "merge.SAME_AS": (merge.SAME_AS, "same_as"),
    "pointers.PREFIX": (pointers.PREFIX, "store:"),
    "pointers.TEXT_KINDS": (pointers.TEXT_KINDS, ("raw", "rollup", "caption", "timeline")),
    "pointers.BARE_KINDS": (pointers.BARE_KINDS, ("raw", "rollup")),
    "settings.SWITCH_PREFIX": (settings.SWITCH_PREFIX, "BONSAI_INGEST_"),
    "settings.STORE_KEY": (settings.STORE_KEY, "BONSAI_STORE"),
    "settings.DATABASE_NAME": (settings.DATABASE_NAME, "store.sqlite"),
    "settings.ACCOUNTS_NAME": (settings.ACCOUNTS_NAME, "accounts.json"),
    "settings.LOCK_NAME": (settings.LOCK_NAME, "ingest.lock"),
    "settings.STORE_FOLDER": (settings.STORE_FOLDER, "store"),
    "catalog.SCHEMA_VERSION": (catalog.SCHEMA_VERSION, "1"),
}


@pytest.mark.parametrize("name", sorted(STORED_NAMES))
def test_a_stored_name_has_the_value_the_record_gives_it(name):
    """Fail when one of the names that ends up in stored rows, pointers or files is renamed."""
    found, expected = STORED_NAMES[name]
    assert found == expected


def test_the_source_name_pattern_takes_lower_case_letters_digits_and_underscores():
    """Check which names count as a source's name."""
    assert all(spec.is_source_name(name) for name in ("games", "chat_dms", "a1", "x_"))
    assert not any(spec.is_source_name(name) for name in
                   ("", "Games", "1games", "_games", "my-source", "café", "a b", "a.b"))


def test_the_main_config_knows_nothing_about_ingest():
    """Check that common/config.py has no ingest or store field, key or switch.

    A new setting there closes the dream's rehearsal gate, so the ingest settings read their own.
    """
    fields = {field.name for field in dataclasses.fields(config.Config)}
    assert not {name for name in fields if "ingest" in name or "store" in name}
    source = open(config.__file__, encoding="utf-8").read()
    assert "INGEST" not in source and "BONSAI_STORE" not in source
