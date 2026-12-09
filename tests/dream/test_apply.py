"""Check the dream applies a ticked digest to the vault, and that undo puts it back."""
from common.notes import read_note
from dream import apply, digest, guards
from tests.dream.conftest import INBOX_REL, MEMORY_REL
from tests.dream.test_digest import DAY, props


def setup_digest(vault_root, state, items):
    """Write a digest for these proposals and return its path."""
    path, _ = digest.write(
        vault_root, state, digest.DigestRun(DAY, "03:00", items, [], [], "Stats.")
    )
    return path


def tick(path, *ids):
    """Tick the boxes of the digest lines that end in ^ids."""
    text = path.read_text(encoding="utf-8")
    for proposal_id in ids:
        lines = [line.replace("- [ ]", "- [x]", 1) if line.endswith(f"^{proposal_id}") else line
                 for line in text.splitlines()]
        text = "\n".join(lines) + "\n"
    path.write_text(text, encoding="utf-8")


def real_items():
    """Return the sample proposals with their targets pointed at notes the vault fixture has."""
    proposals = props()
    proposals[2]["target"] = MEMORY_REL       # merge into the fixture's memory note
    proposals[3]["target"] = INBOX_REL        # move the fixture's inbox note
    proposals[4]["target"] = MEMORY_REL       # flag
    return proposals


def test_ticked_in_reads_only_ticked_boxes_whose_line_matches():
    """Check only a ticked box whose line matches its proposal counts as ticked."""
    def make_proposal(pid):
        """Return a made-up proposal with an unticked box line for this id."""
        return {"id": pid, "line": f"- [ ] add | a{pid} | b | source: [[c]] ^{pid}"}
    props_ = [make_proposal("p01"), make_proposal("p02"), make_proposal("p03"), {"id": "p04"}]
    text = (
        "- [x] add | ap01 | b | source: [[c]] ^p01\n- [ ] add | ap02 | b | source: [[c]] ^p02\n"
        "- [X] add | ap03 | b | source: [[c]] ^p03  \n- [x] add | ap04 | b | source: [[c]] ^p04\n"
    )
    assert [proposal["id"] for proposal in apply.ticked_in(text, props_)] == ["p01", "p03"]


def test_nothing_ticked_changes_nothing(vault_root, state):
    """Check applying a digest with nothing ticked changes nothing and makes no snapshot."""
    setup_digest(vault_root, state, real_items())
    rep = apply.apply_ticked(guards.VaultPlaces(vault_root, state, state / "vault-history"), DAY,
                             log=lambda message: None)
    assert rep["done"] == [] and not (state / "vault-history").exists()


def test_apply_snapshots_first_and_does_each_action(vault_root, state):
    """Check apply takes a snapshot first, does every ticked action and marks them applied."""
    path = setup_digest(vault_root, state, real_items())
    tick(path, "p01", "p02", "p03", "p04", "p05")
    before_memory = (vault_root / MEMORY_REL).read_text(encoding="utf-8")
    rep = apply.apply_ticked(guards.VaultPlaces(vault_root, state, state / "vault-history"), DAY,
                             log=lambda message: None)
    assert len(rep["done"]) == 5 and rep["failed"] == []

    meta, body = read_note(vault_root / "1 Projects/Garden/memory/tomatoes.md")
    assert meta == {"name": "tomatoes", "description": "where the tomatoes go", "type": "project",
                    "source": "author-approved", "date": "2026-11-12", "visibility": "private"}
    assert (
        body.startswith("Tomatoes go along the south fence.") and "Source: [[garden idea]]" in body
    )
    assert read_note(vault_root / "2 Areas/Profile/likes-ramen.md")[0]["type"] == "user"
    assert "Water before 07:00 in summer." in (vault_root / MEMORY_REL).read_text(encoding="utf-8")
    assert (
        not (vault_root / INBOX_REL).exists()
        and (vault_root / "1 Projects/Garden/garden idea.md").exists()
    )

    snap = apply.Snapshot(state / "vault-history", vault_root)
    assert snap.blob(rep["before"], MEMORY_REL).decode("utf-8") == before_memory
    side = guards.load_json(digest.sidecar_path(state, DAY), {})
    assert all(proposal.get("applied") == DAY for proposal in side["proposals"])

    again = apply.apply_ticked(guards.VaultPlaces(vault_root, state, state / "vault-history"), DAY,
                               log=lambda message: None)
    assert again["done"] == []


def test_dry_run_changes_nothing(vault_root, state):
    """Check a dry run reports the ticked actions and changes nothing."""
    path = setup_digest(vault_root, state, real_items())
    tick(path, "p01", "p04")
    rep = apply.apply_ticked(guards.VaultPlaces(vault_root, state, state / "vault-history"), DAY,
                             dry_run=True, log=lambda message: None)
    assert len(rep["done"]) == 2
    assert (vault_root / INBOX_REL).exists() and not (
        vault_root / "1 Projects/Garden/memory/tomatoes.md"
    ).exists()
    assert not (state / "vault-history").exists()


def test_a_proposal_that_no_longer_fits_is_skipped_not_forced(vault_root, state):
    """Check a proposal that no longer fits is skipped and the existing note is left alone."""
    path = setup_digest(vault_root, state, real_items())
    tick(path, "p01", "p02")
    (vault_root / "1 Projects/Garden/memory/tomatoes.md").write_text("The user wrote this first.\n",
                                                                     encoding="utf-8")
    rep = apply.apply_ticked(guards.VaultPlaces(vault_root, state, state / "vault-history"), DAY,
                             log=lambda message: None)
    assert len(rep["done"]) == 1 and "exists now" in rep["failed"][0]
    assert (vault_root / "1 Projects/Garden/memory/tomatoes.md").read_text(
        encoding="utf-8"
    ) == "The user wrote this first.\n"


def test_undo_puts_things_back_but_leaves_later_edits_alone(vault_root, state):
    """Check undo puts back what apply changed, and keeps a note the user edited since."""
    path = setup_digest(vault_root, state, real_items())
    tick(path, "p01", "p03", "p04")
    memory_before = (vault_root / MEMORY_REL).read_bytes()
    apply.apply_ticked(guards.VaultPlaces(vault_root, state, state / "vault-history"), DAY,
                       log=lambda message: None)
    (vault_root / "1 Projects/Garden/memory/tomatoes.md").write_text("edited by the user\n",
                                                                     encoding="utf-8")
    result = apply.undo_last(guards.VaultPlaces(vault_root, state, state / "vault-history"),
                             log=lambda message: None)
    assert (vault_root / MEMORY_REL).read_bytes() == memory_before
    assert (vault_root / INBOX_REL).exists() and not (
        vault_root / "1 Projects/Garden/garden idea.md"
    ).exists()
    assert result["kept"] == ["1 Projects/Garden/memory/tomatoes.md"]
    assert (vault_root / "1 Projects/Garden/memory/tomatoes.md").read_text(
        encoding="utf-8"
    ) == "edited by the user\n"
    side = guards.load_json(digest.sidecar_path(state, DAY), {})
    assert not any(proposal.get("applied") for proposal in side["proposals"])
    again = apply.apply_ticked(guards.VaultPlaces(vault_root, state, state / "vault-history"), DAY,
                               log=lambda message: None)
    assert again["done"] == [], "an undone tick is not applied again by the next night"
    assert digest.pending_keys(state) == {(proposal["action"], proposal["target"])
                                          for proposal in real_items()
                                          if proposal["action"] in ("profile", "flag")}
    assert apply.undo_last(guards.VaultPlaces(vault_root, state, state / "vault-history"),
                           log=lambda message: None) == {"restored": [], "kept": [], "record": None}


def test_snapshot_leaves_out_obsidian_config(vault_root, state):
    """Check the snapshot leaves out the Obsidian config folders."""
    (vault_root / ".obsidian-win").mkdir()
    (vault_root / ".obsidian-win" / "workspace.json").write_text("{}", encoding="utf-8")
    snap = apply.Snapshot(state / "vault-history", vault_root)
    sha = snap.commit("test")
    files = snap.git("ls-tree", "-r", "--name-only", sha).splitlines()
    assert MEMORY_REL in files and not any(file_name.startswith(".obsidian") for file_name in files)


def test_apply_rebuilds_the_index_inside_the_snapshot(vault_root, state):
    """Check apply rebuilds Index.md inside the snapshot, and undo removes it again."""
    path = setup_digest(vault_root, state, real_items())
    tick(path, "p01")
    rep = apply.apply_ticked(guards.VaultPlaces(vault_root, state, state / "vault-history"), DAY,
                             log=lambda message: None)
    index = (vault_root / "Index.md").read_text(encoding="utf-8")
    assert "tomatoes" in index
    snap = apply.Snapshot(state / "vault-history", vault_root)
    assert snap.blob(rep["after"], "Index.md") is not None and snap.blob(rep["before"],
                                                                         "Index.md") is None
    apply.undo_last(
        guards.VaultPlaces(vault_root, state, state / "vault-history"), log=lambda message: None
    )
    assert not (vault_root / "Index.md").exists()


def test_links_are_built_in_one_place():
    """Check wikilinks and the source line are built by one function each."""
    assert digest.wikilink("2026-11-10 ramen (AbCdEfGh)") == "[[2026-11-10 ramen (AbCdEfGh)]]"
    assert apply._source_line({"links": ["a", "b"]}) == "Source: [[a]], [[b]]"


def test_apply_rechecks_moves_against_this_computers_inbox(vault_root, state):
    """Check a move out of another computer's inbox is refused."""
    (vault_root / "0 Inbox/mac").mkdir(parents=True, exist_ok=True)
    (vault_root / "0 Inbox/mac/from the mac.md").write_text(
        "A note from the Mac.\n", encoding="utf-8"
    )
    items = real_items()
    # a sidecar entry that slipped past validate
    items[3]["target"] = "0 Inbox/mac/from the mac.md"
    path = setup_digest(vault_root, state, items)
    tick(path, "p04")
    rep = apply.apply_ticked(guards.VaultPlaces(vault_root, state, state / "vault-history"), DAY,
                             log=lambda message: None, inbox="win")
    assert rep["done"] == [] and "another computer's inbox" in rep["failed"][0]
    assert (vault_root / "0 Inbox/mac/from the mac.md").exists()
    assert not (vault_root / "1 Projects/Garden/from the mac.md").exists()


def test_apply_moves_from_its_own_inbox(vault_root, state):
    """Check a move out of this computer's own inbox goes through."""
    path = setup_digest(vault_root, state, real_items())   # p04 moves 0 Inbox/win/garden idea.md
    tick(path, "p04")
    rep = apply.apply_ticked(guards.VaultPlaces(vault_root, state, state / "vault-history"), DAY,
                             log=lambda message: None, inbox="win")
    assert rep["failed"] == [] and (vault_root / "1 Projects/Garden/garden idea.md").exists()
    assert not (vault_root / INBOX_REL).exists()
