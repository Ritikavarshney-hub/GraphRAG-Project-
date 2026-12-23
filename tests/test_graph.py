from __future__ import annotations

import os

import pytest

from app.knowledge_graph.extractor import (
    EntityResolver,
    ExtractionResult,
    GraphExtractor,
    build_windows,
    canonical_key,
    clean_name,
)
from app.knowledge_graph.schema import is_allowed, normalize_relation, normalize_type
from app.models import Chunk, DocumentMetadata
from tests.fakes import ScriptedLLM

META = DocumentMetadata(doc_id="testdoc1", doc_name="rag.pdf", title="Retrieval-Augmented Generation", page_count=10)


def test_schema_normalisation():
    assert normalize_type("architecture") == "Model"
    assert normalize_type("Benchmark") == "Dataset"
    assert normalize_type("spaceship") is None
    assert normalize_relation("outperforms") == "IMPROVES"
    assert normalize_relation("evaluated on") == "EVALUATED_ON"
    assert normalize_relation("DESTROYS") is None
    assert is_allowed("EVALUATED_ON", "Model", "Dataset")
    assert not is_allowed("AUTHORS", "Model", "Dataset")


def test_name_cleaning_and_keys():
    assert clean_name("Masked Language Model (MLM)") == ("MLM", ["Masked Language Model"])
    assert canonical_key("Transformers") == canonical_key("transformer")
    assert canonical_key("BERT") != canonical_key("BART")


def test_resolver_merges_duplicates():
    r = EntityResolver()
    k1 = r.resolve("Dense Passage Retriever", ["DPR"])
    assert r.resolve("dense passage retrievers") == k1  # plural / case
    assert r.resolve("Dense Passage Retriver") == k1  # fuzzy typo
    assert r.resolve("BERT") != r.resolve("BART")  # short names never fuzzy-merged


def test_merge_raw_validates_relations():
    res = ExtractionResult()
    raw = {
        "entities": [{"name": "RAG", "type": "Model"}, {"name": "Natural Questions", "type": "Dataset"}],
        "relationships": [
            {"source": "THIS_PAPER", "source_type": "ResearchPaper", "relation": "PROPOSES", "target": "RAG", "target_type": "Model", "page": 1, "evidence": "We introduce RAG"},
            {"source": "RAG", "relation": "EVALUATED_ON", "target": "Natural Questions", "page": 4},
            {"source": "RAG", "relation": "EATS", "target": "Natural Questions"},  # unknown relation
            {"source": "RAG", "relation": "USES", "target": "RAG"},  # self loop
            {"source": "Natural Questions", "source_type": "Dataset", "relation": "PROPOSES", "target": "RAG"},  # disallowed pattern -> downgraded
            {"source": "RAG", "relation": "USES", "target": "DPR", "target_type": "Model", "page": 999},  # page out of range
        ],
    }
    GraphExtractor.merge_raw(raw, META, "paper:testdoc1", EntityResolver(), res, default_page=2)
    rels = {(r.source_key, r.relation, r.target_key): r for r in res.relations}
    assert ("paper:testdoc1", "PROPOSES", "rag") in rels
    assert ("rag", "EVALUATED_ON", "natural question") in rels
    assert rels[("rag", "USES", "dpr")].page_number == 2  # clamped to the window's default page
    reasons = " ".join(r["reason"] for r in res.rejected)
    assert "unknown relation" in reasons and "self loop" in reasons
    # Dataset-PROPOSES->Model is not in the schema: kept only as a generic RELATED_TO link
    assert ("natural question", "RELATED_TO", "rag") in rels
    assert not any(r.relation == "PROPOSES" and r.source_key == "natural question" for r in res.relations)
    assert len(res.relations) == 4


def test_build_windows_marks_pages_and_respects_budget():
    chunks = [Chunk(chunk_id=f"d:p{p}:c0", doc_id="d", doc_name="d.pdf", page_number=p, chunk_index=0, text="word " * 300) for p in range(1, 21)]
    wins = build_windows(chunks, max_words=700, max_windows=4)
    assert len(wins) == 4
    assert wins[0][0].startswith("[Page 1]")
    assert wins[0][1] == [1, 2]


def test_extractor_with_scripted_llm_and_bad_json():
    replies = iter([
        "not json at all",  # first attempt fails to parse
        '{"entities": [], "relationships": [{"source": "THIS_PAPER", "relation": "USES", "target": "BART", "target_type": "Model"}]}',
    ])
    llm = ScriptedLLM(lambda *a: next(replies))
    chunks = [Chunk(chunk_id="d:p1:c0", doc_id="testdoc1", doc_name="rag.pdf", page_number=1, chunk_index=0, text="We use BART as generator.")]
    meta = META.model_copy(update={"authors": ["Patrick Lewis"]})
    res = GraphExtractor(llm, max_calls_per_doc=2).extract_document(meta, chunks)
    assert any(r.relation == "USES" and r.target_key == "bart" for r in res.relations)
    assert any(r.relation == "AUTHORS" for r in res.relations)
    assert llm.calls == ["kg_extraction", "kg_extraction_retry"]


# ------------------------------------------------------------------ Neo4j integration
def _neo4j():
    from app.config.settings import get_settings
    from app.knowledge_graph.neo4j_client import GraphUnavailableError, Neo4jClient

    s = get_settings()
    try:
        return Neo4jClient(s.neo4j_uri, s.neo4j_user, s.neo4j_password.get_secret_value(), s.neo4j_database)
    except GraphUnavailableError as exc:
        pytest.skip(f"Neo4j unavailable: {exc}")


@pytest.mark.integration
def test_neo4j_build_query_multihop():
    from app.knowledge_graph.extractor import Entity, Relation
    from app.knowledge_graph.graph_builder import GraphBuilder
    from app.knowledge_graph.graph_queries import GraphQueries

    client = _neo4j()
    builder, queries = GraphBuilder(client), GraphQueries(client)
    p = "zztest"
    cleanup = "MATCH (e:Entity) WHERE e.key STARTS WITH $p DETACH DELETE e"
    client.write(cleanup, p=p)
    try:
        ents = {
            f"{p}paper": Entity(key=f"{p}paper", name="Zz RAG Paper", type="ResearchPaper"),
            f"{p}rag": Entity(key=f"{p}rag", name="ZzRAG", type="Model"),
            f"{p}dpr": Entity(key=f"{p}dpr", name="ZzDPR", type="Model"),
            f"{p}bert": Entity(key=f"{p}bert", name="ZzBERT", type="Model"),
        }
        rels = [
            Relation(source_key=f"{p}paper", relation="PROPOSES", target_key=f"{p}rag", doc_id="zzdoc", page_number=1),
            Relation(source_key=f"{p}rag", relation="USES", target_key=f"{p}dpr", doc_id="zzdoc", page_number=3, evidence="based on DPR"),
            Relation(source_key=f"{p}dpr", relation="USES", target_key=f"{p}bert", doc_id="zzdoc2", page_number=3),
        ]
        counts = builder.write(ExtractionResult(entities=ents, relations=rels), "zzdoc", "zz.pdf")
        assert counts["relationships"] == 3
        builder.write(ExtractionResult(entities=ents, relations=rels), "zzdoc", "zz.pdf")  # idempotent MERGE
        assert client.read("MATCH (e:Entity) WHERE e.key STARTS WITH $p RETURN count(e) AS n", p=p)[0]["n"] == 4
        assert client.read("MATCH (:Entity {key: $k})-[r]->() RETURN count(r) AS n", k=f"{p}rag")[0]["n"] == 1

        hits = queries.entity_search("zzdpr")
        assert hits and hits[0]["name"] == "ZzDPR" and hits[0]["type"] == "Model"

        facts = queries.relationship_search("ZzRAG", relation="USES")
        assert len(facts) == 1 and facts[0].object == "ZzDPR" and facts[0].page_number == 3 and facts[0].doc_id == "zzdoc"

        paths = queries.multi_hop("ZzRAG", "ZzBERT", max_hops=3)
        assert paths and [f.relation for f in paths[0]] == ["USES", "USES"]

        linked = queries.link_entities("How does ZzRAG relate to ZzBERT?")
        assert {h["name"] for h in linked} >= {"ZzRAG", "ZzBERT"}

        # Injection-shaped input is just a parameter value: no error, no match.
        assert queries.entity_search("x' }) DETACH DELETE (n) //") == []
    finally:
        client.write(cleanup, p=p)
        client.close()


def test_truncated_json_is_salvaged():
    from app.llm.base import parse_json_object

    cut = '{"entities": [{"name": "BERT", "type": "Model"}], "relationships": [{"source": "THIS_PAPER", "relation": "USES", "target": "BERT"}, {"source": "BERT", "rel'
    obj = parse_json_object(cut)
    assert obj["entities"][0]["name"] == "BERT"
    assert len(obj["relationships"]) == 1


def test_bibliography_chunks_are_skipped():
    from app.knowledge_graph.extractor import is_bibliography

    bib = ("Jacob Devlin, Ming-Wei Chang, Kenton Lee. 2019. BERT: Pre-training of deep bidirectional transformers. "
           "In Proceedings of NAACL. Kelvin Guu et al. 2020. REALM. arXiv preprint arXiv:2002.08909. "
           "Vladimir Karpukhin et al. 2020. Dense passage retrieval. In Proceedings of EMNLP 2020.")
    body = "We introduce RAG, which combines a dense retriever with a BART generator and is evaluated on NQ in 2020."
    assert is_bibliography(bib) and not is_bibliography(body)


def test_entity_name_filter():
    from app.knowledge_graph.extractor import valid_entity_name

    assert valid_entity_name("Dense Passage Retriever", "Model")
    assert not valid_entity_name("Lee et al. (2019", "ResearchPaper")
    assert not valid_entity_name("Lee et al. (2019) jointly train the question encoder and reader", "Method")
    assert not valid_entity_name("pretrain even longer on much more data than before", "Method")


def test_proposes_requires_mention_in_abstract():
    res = ExtractionResult()
    raw = {"relationships": [
        {"source": "THIS_PAPER", "relation": "PROPOSES", "target": "RAG", "target_type": "Model"},
        {"source": "THIS_PAPER", "relation": "PROPOSES", "target": "FAISS", "target_type": "Method"},
    ]}
    GraphExtractor.merge_raw(raw, META, "paper:testdoc1", EntityResolver(), res,
                             abstract_text="Retrieval-Augmented Generation. We introduce RAG models ...")
    rels = {(r.relation, r.target_key) for r in res.relations}
    assert ("PROPOSES", "rag") in rels and ("USES", "faiss") in rels


def test_clean_authors_filters_non_names():
    from app.knowledge_graph.extractor import clean_authors, valid_entity_name

    assert clean_authors(["Ashish Vaswani∗", "Google Brain", "avaswani@google.com", "Noam Shazeer1", 3]) == ["Ashish Vaswani", "Noam Shazeer"]
    assert not valid_entity_name("FooNet", "Model")  # prompt-example leakage guard
