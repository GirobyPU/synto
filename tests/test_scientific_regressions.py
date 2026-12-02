import pytest

from synto.models import (
    ItemMentionRecord,
    KnowledgeItemRecord,
    RawNoteRecord,
)
from synto.state import StateDB
from synto.vault import ensure_wikilinks


@pytest.fixture
def db(tmp_path):
    database = StateDB(tmp_path / "state.db")
    try:
        yield database
    finally:
        database.close()


def test_protect_existing_source_link():
    text = "[[sources/Example Concept study|S1]] Example Concept"

    result = ensure_wikilinks(text, ["Example Concept"])

    assert result == (
        "[[sources/Example Concept study|S1]] [[Example Concept]]"
    )


@pytest.mark.parametrize("status", ["confirmed", "ignored"])
def test_prevent_candidate_downgrade(db, status):
    name = "Example Concept"

    db.upsert_item(
        KnowledgeItemRecord(
            name=name,
            kind="concept",
            status=status,
            confidence=1.0,
        )
    )

    db.upsert_item(
        KnowledgeItemRecord(
            name=name,
            kind="ambiguous",
            subtype="named_reference",
            status="candidate",
            confidence=0.5,
        )
    )

    item = db.get_item(name)

    assert item.status == status
    assert item.kind == "concept"
    assert item.subtype is None


@pytest.mark.parametrize(
    "method_name",
    ["upsert_concepts", "replace_concepts_for_source"],
)
def test_candidate_promotion_preserves_mentions(db, method_name):
    name = "Example Concept"
    source = "raw/example.md"

    db.upsert_raw(
        RawNoteRecord(
            path=source,
            content_hash="h1",
            status="ingested",
        )
    )

    db.upsert_item(
        KnowledgeItemRecord(
            name=name,
            subtype="named_reference",
            status="candidate",
        )
    )

    db.add_item_mention(
        ItemMentionRecord(
            item_name=name,
            source_path=source,
            mention_text=name,
            evidence_level="source_supported",
        )
    )

    getattr(db, method_name)(source, [name])

    item = db.get_item(name)

    assert item.kind == "concept"
    assert item.status == "confirmed"
    assert item.subtype is None
    assert item.confidence == 1.0
    assert len(db.get_item_mentions(name)) == 1

def test_preserve_short_scientific_alias():
    from synto.pipeline.ingest import _validate_aliases

    result = _validate_aliases("amyloid-beta", ["Aβ"])

    assert result == ["Aβ"]

def test_preserve_concept_with_unilateral_alias():
    from synto.models import Concept
    from synto.pipeline.ingest import _dedup_by_shared_alias

    a = Concept(name="Amyloid-beta", aliases=["APP"])
    b = Concept(name="APP", aliases=[])

    result = _dedup_by_shared_alias([a, b])

    assert [c.name for c in result] == ["Amyloid-beta", "APP"]