"""
Multi-source retrieval system for retrieval-constrained generation.

Retrieves relevant academic chunks from:
- Notes
- Question Banks
- Previous Papers
- Syllabus

Merges and ranks results before passing to the LLM.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from .embeddings import cosine_similarity, generate_embedding
from .models import (
    AcademicDocument,
    ChunkApprovalStatus,
    DocumentType,
    KnowledgeChunk,
    QuestionGenerationProfile,
    SubjectSyllabus,
)

logger = logging.getLogger("app.academic.retrieval")


def _normalize_chunk_key(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text).strip().lower()
    return normalized[:220]


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class RetrievedContext:
    """A ranked chunk with source metadata for generation."""
    chunk_id: int
    text: str
    relevance_score: float
    source_type: str  # notes, question_bank, previous_paper, syllabus
    document_name: str
    module_number: int | None = None
    topic_name: str | None = None
    bloom_level: str | None = None
    co_mapping: str | None = None


@dataclass
class RetrievalResult:
    """Complete retrieval result for a generation request."""
    contexts: list[RetrievedContext]
    total_retrieved: int
    sources_used: list[str]
    topics_covered: list[str]


# ---------------------------------------------------------------------------
# Source type mapping
# ---------------------------------------------------------------------------

_DOC_TYPE_TO_SOURCE = {
    DocumentType.NOTES: "notes",
    DocumentType.QUESTION_BANK: "question_bank",
    DocumentType.PREVIOUS_PAPER: "previous_paper",
    DocumentType.SYLLABUS: "syllabus",
    DocumentType.LAB_MANUAL: "notes",
    DocumentType.PPT: "notes",
    DocumentType.OTHER: "notes",
}


# ---------------------------------------------------------------------------
# Multi-source retrieval
# ---------------------------------------------------------------------------

def retrieve_for_generation(
    db: Session,
    subject_id: int,
    query: str,
    *,
    use_notes: bool = True,
    use_question_bank: bool = True,
    use_previous_papers: bool = False,
    use_syllabus: bool = True,
    module_filter: int | None = None,
    bloom_filter: str | None = None,
    co_filter: str | None = None,
    top_k: int = 30,
    min_relevance: float = 0.25,
) -> RetrievalResult:
    """
    Retrieve relevant academic chunks for question generation.

    This is the core retrieval function that feeds the constrained LLM.

    Args:
        db: Database session.
        subject_id: Subject to retrieve from.
        query: Generation prompt / topic query.
        use_notes: Include notes chunks.
        use_question_bank: Include question bank chunks.
        use_previous_papers: Include previous paper chunks.
        use_syllabus: Include syllabus content.
        module_filter: Optional module number filter.
        bloom_filter: Optional Bloom level filter.
        co_filter: Optional CO filter.
        top_k: Max number of chunks to return.
        min_relevance: Minimum relevance score threshold.

    Returns:
        RetrievalResult with ranked contexts.
    """
    # Determine which document types to include
    allowed_types: set[DocumentType] = set()
    if use_notes:
        allowed_types.update({DocumentType.NOTES, DocumentType.LAB_MANUAL, DocumentType.PPT})
    if use_question_bank:
        allowed_types.add(DocumentType.QUESTION_BANK)
    if use_previous_papers:
        allowed_types.add(DocumentType.PREVIOUS_PAPER)
    if use_syllabus:
        allowed_types.add(DocumentType.SYLLABUS)

    if not allowed_types:
        return RetrievalResult(
            contexts=[], total_retrieved=0, sources_used=[], topics_covered=[]
        )

    # Get document IDs for allowed types
    doc_ids_stmt = (
        select(AcademicDocument.id, AcademicDocument.document_type, AcademicDocument.file_name)
        .where(
            AcademicDocument.subject_id == subject_id,
            AcademicDocument.document_type.in_(allowed_types),
        )
    )
    doc_rows = db.execute(doc_ids_stmt).all()
    doc_info = {row.id: (row.document_type, row.file_name) for row in doc_rows}

    if not doc_info:
        return RetrievalResult(
            contexts=[], total_retrieved=0, sources_used=[], topics_covered=[]
        )

    # Fetch approved chunks from allowed documents
    chunks_stmt = (
        select(KnowledgeChunk)
        .where(
            KnowledgeChunk.subject_id == subject_id,
            KnowledgeChunk.document_id.in_(doc_info.keys()),
            KnowledgeChunk.approval_status.in_([
                ChunkApprovalStatus.AUTO_APPROVED,
                ChunkApprovalStatus.APPROVED,
                ChunkApprovalStatus.EDITED,
            ]),
        )
    )

    if bloom_filter:
        chunks_stmt = chunks_stmt.where(KnowledgeChunk.bloom_level == bloom_filter)
    if co_filter:
        chunks_stmt = chunks_stmt.where(KnowledgeChunk.co_mapping == co_filter)

    chunks = list(db.scalars(chunks_stmt))

    if not chunks:
        return RetrievalResult(
            contexts=[], total_retrieved=0, sources_used=[], topics_covered=[]
        )

    query_embedding = None
    if any(chunk.embedding_vector for chunk in chunks):
        query_embedding = generate_embedding(query)

    # Score and rank chunks
    scored_contexts: list[RetrievedContext] = []

    for chunk in chunks:
        doc_type, doc_name = doc_info.get(chunk.document_id, (DocumentType.NOTES, "Unknown"))
        source_type = _DOC_TYPE_TO_SOURCE.get(doc_type, "notes")

        # Compute relevance score
        score = 0.0
        if query_embedding and chunk.embedding_vector:
            score = cosine_similarity(query_embedding, chunk.embedding_vector)
        else:
            # Text-based fallback
            query_lower = query.lower()
            chunk_lower = chunk.chunk_text.lower()
            query_words = set(query_lower.split())
            chunk_words = set(chunk_lower.split())
            overlap = len(query_words & chunk_words)
            score = min(1.0, overlap / max(len(query_words), 1) * 0.8)

        # Boost scores
        if chunk.confidence_score >= 0.7:
            score *= 1.1
        if source_type == "notes":
            score *= 1.05  # Slight preference for notes
        if source_type == "question_bank":
            score *= 1.1  # Stronger preference for question banks
        if module_filter is not None:
            if chunk.module_number == module_filter:
                score *= 1.25
            elif chunk.module_number is not None:
                score *= 0.7

        if score < min_relevance:
            continue

        scored_contexts.append(RetrievedContext(
            chunk_id=chunk.id,
            text=chunk.chunk_text,
            relevance_score=round(score, 4),
            source_type=source_type,
            document_name=doc_name,
            module_number=chunk.module_number,
            topic_name=chunk.topic_name,
            bloom_level=chunk.bloom_level,
            co_mapping=chunk.co_mapping,
        ))

    # Sort by relevance
    scored_contexts.sort(key=lambda c: c.relevance_score, reverse=True)
    deduped_contexts: list[RetrievedContext] = []
    seen_keys: set[str] = set()
    for context in scored_contexts:
        key = _normalize_chunk_key(context.text)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        deduped_contexts.append(context)
        if len(deduped_contexts) >= top_k:
            break
    top_contexts = deduped_contexts

    # Collect metadata
    sources_used = sorted(set(c.source_type for c in top_contexts))
    topics_covered = sorted(set(c.topic_name for c in top_contexts if c.topic_name))

    return RetrievalResult(
        contexts=top_contexts,
        total_retrieved=len(top_contexts),
        sources_used=sources_used,
        topics_covered=topics_covered,
    )


def get_generation_sources(
    db: Session, subject_id: int
) -> dict[str, bool]:
    """Get the configured source toggles for a subject."""
    profile = db.scalar(
        select(QuestionGenerationProfile).where(
            QuestionGenerationProfile.subject_id == subject_id
        )
    )
    if profile:
        return {
            "use_notes": profile.use_notes,
            "use_question_bank": profile.use_question_bank,
            "use_previous_papers": profile.use_previous_papers,
            "use_syllabus": profile.use_syllabus,
        }
    return {
        "use_notes": True,
        "use_question_bank": True,
        "use_previous_papers": False,
        "use_syllabus": True,
    }
