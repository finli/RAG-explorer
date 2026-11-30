"""Embed data, store in FAISS index, store metadata in .json file."""

import faiss
from sentence_transformers import SentenceTransformer

from rag_explorer.data_prep.schema import VECTOR_FIELDS, validate

from .jsonl import read_jsonl, write_jsonl


def build_vector_index(
    in_file: str,
    out_metadata: str,
    out_embedding: str,
    embedding_model: SentenceTransformer,
    batch_size: int = 32,
):
    """Build a FAISS index and metadata file from chunked JSONL input.

    This function loads all text chunks, embeds them in batches, stores them in a
    FAISS inner-product index (cosine similarity on normalized vectors), and
    writes a metadata JSONL file containing vector IDs and chunk attributes.
    Embed after data quality is checked.

    Args:
        in_file (str): Path to the chunked JSONL file.
        out_metadata (str): Filename of the JSONL medata output file
        out_embedding (str): Filename of the embedding output file.
        embedding_model (SentenceTransformer): Model used to generate embeddings.
        batch_size (int): Number of chunks encoded per forward pass.
    """
    metadata = []
    texts = []

    # --- Load chunked JSONL
    for line in read_jsonl(in_file):
        text = line.get("text", "").strip()
        if not text:
            continue

        # --- Store metadata; vector_id is the row of this vector in the FAISS index
        record = {
            "vector_id": len(texts),
            "parent_id": line.get("parent_id"),
            "title": line.get("title"),
            "chunk_id": line.get("chunk_id"),
            "text": text,
            "source": line.get("source"),
            "links": line.get("links"),
            "doc_type": line.get("doc_type"),
            "source_url": line.get("source_url"),
            "time_utc": line.get("time_utc"),
            "upvote": line.get("upvote"),
            "num_comments": line.get("num_comments"),
        }
        validate(record=record, fields=VECTOR_FIELDS)
        metadata.append(record)
        texts.append(text)

    if not texts:
        raise ValueError(
            f"No text chunks were embedded from {in_file}: the file is empty "
            "or every record has an empty 'text' field."
        )

    # --- Embed all chunks in batches (normalized for cosine similarity)
    embs = embedding_model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    ).astype("float32")

    # --- Create FAISS index and add all vectors
    dim = embedding_model.get_embedding_dimension()
    index = faiss.IndexFlatIP(dim)
    index.add(embs)

    # --- Save FAISS + metadata
    faiss.write_index(index, out_embedding)
    write_jsonl(metadata, out_metadata)
