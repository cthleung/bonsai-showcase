"""Check the guard in tests/conftest.py that keeps every test off the real `.env` secrets.

`common.scrub` loads its secrets from the real `.env` files when a call leaves `secrets` out, and
the ingest scrub calls it for every link and text, so the top-level conftest swaps the loader for
one made-up secret in every test. The one test that needs the real loader says so with a marker.
"""
import common.scrub
import pytest

from tests.conftest import GUARD_SECRETS

REAL_LOADER = common.scrub._default_secrets


def test_a_test_gets_one_made_up_secret_and_never_the_real_loader():
    """Return the made-up pairs from the loader, so a call with no secrets can't read `.env`."""
    assert common.scrub._default_secrets is not REAL_LOADER
    assert common.scrub._default_secrets() == GUARD_SECRETS
    value, name = GUARD_SECRETS[0]
    assert common.scrub.scrub_text(f"see {value} here") == f"see [REDACTED:{name}] here"


@pytest.mark.real_secrets_loader
def test_a_marked_test_keeps_the_real_loader():
    """Leave the loader alone for a test that says it needs it, and call nothing on it."""
    assert common.scrub._default_secrets is REAL_LOADER
