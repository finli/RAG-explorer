"""Data models for vector store retrieval results."""

from dataclasses import dataclass


@dataclass
class RetrievalResult:
    """A single retrieved text chunk and its associated metadata.

    Fields are ``CHUNK_FIELDS`` from ``data_prep/schema.py``, in the same order,
    followed by the similarity score.
    """

    parent_id: str
    title: str
    chunk_id: str
    text: str
    source: str
    links: list[str]
    doc_type: str
    source_url: str | None
    time_utc: float | None
    upvote: float | None
    num_comments: int | None
    score: float
