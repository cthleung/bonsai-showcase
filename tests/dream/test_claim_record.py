"""Pin the claim's run record entry, so a rename of a Claim field can't change what gets stored.

The run record is written into BONSAI_STATE and read back by the cross-check (`read_claims` in
`dream/crosscheck.py`), and each claim's dict goes into the stability check's pairs file, so its
keys and their order are a stored format. Every claim here is made up.
"""
import dream.filter
from dream import guards, reflect
from tests.dream.test_reflect import (DAY, JULY, Model, months, no_real_claude,  # noqa: F401
                                      run)

RECORD_KEYS = ["id", "month", "kind", "theme", "text", "quotes", "status", "evidence",
               "checker_source", "checker_note", "dropped", "visibility"]


def test_a_claim_dict_stores_its_id_under_the_key_id_and_keeps_the_key_order():
    """Check to_dict writes the claim's id under "id", with the other keys in the same order."""
    quotes = [{"rel": "a.md", "stem": "a", "turn": 1, "date": "2025-07-02", "quote": "I water"}]
    claim = reflect.Claim("2025-07#03", "2025-07", "said", "taste", "The user waters.", quotes,
                          status="supported", evidence="turn 1", checker_source="a.md",
                          checker_note="a note", dropped="a reason", visibility="public")
    assert claim.to_dict() == {
        "id": "2025-07#03", "month": "2025-07", "kind": "said", "theme": "taste",
        "text": "The user waters.", "quotes": quotes, "status": "supported", "evidence": "turn 1",
        "checker_source": "a.md", "checker_note": "a note", "dropped": "a reason",
        "visibility": "public"}
    assert list(claim.to_dict()) == RECORD_KEYS


def test_the_run_record_stores_every_claims_id_under_the_key_id(settings, months,
                                                                tmp_path):  # noqa: F811
    """Check the record reflect.run writes holds "id" on each claim, kept or dropped."""
    run(settings, Model({"2025-07": JULY}), tmp_path / "out")
    record_path = dream.filter.profile_state(settings.state, settings.vault,
                                             settings.vault) / "reflect" / f"run {DAY}.json"
    record = guards.load_json(record_path, {})
    assert record["claims"] and record["dropped"]
    for claim in record["claims"] + record["dropped"]:
        assert list(claim) == RECORD_KEYS
        assert claim["id"].startswith("2025-07#")
    watering = next(claim for claim in record["claims"]
                    if claim["text"] == "The user waters the tomatoes every morning before work.")
    assert watering["id"] == "2025-07#01"
