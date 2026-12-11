"""Unit test vector_store/models.py against the data prep schema."""

from dataclasses import fields

from rag_explorer.data_prep.schema import CHUNK_FIELDS

from rag_explorer.vector_store.models import RetrievalResult


def test_retrieval_result_matches_chunk_fields():
    """RetrievalResult has the chunk schema's fields, in order, plus score.

    This test fails if the RetrievalResult fields and CHUNK_FILEDS ever stop matching.
    """
    assert [f.name for f in fields(RetrievalResult)] == CHUNK_FIELDS + ["score"]
