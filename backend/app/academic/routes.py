"""
API routes for the Academic Knowledge Intelligence Layer.

Provides endpoints for:
- Document upload and ingestion
- Knowledge chunk management (list, search, approve, edit)
- Syllabus management
- Generation profile configuration
- Topic coverage analytics
"""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..auth import get_current_user, require_roles
from ..config import settings
from ..database import get_db
from ..models import Role, Subject, User
from .embeddings import generate_embedding, generate_embeddings_batch
from .ingestion import create_document_record, process_document_background
from .models import (
    AcademicDocument,
    ChunkApprovalStatus,
    DocumentType,
    KnowledgeChunk,
    ProcessingStatus,
    QuestionGenerationProfile,
    SubjectSyllabus,
)
from .schemas import (
    AcademicDocumentListResponse,
    AcademicDocumentResponse,
    ChunkApprovalRequest,
    ChunkEditRequest,
    ChunkSearchResponse,
    GenerationProfileResponse,
    GenerationProfileUpdate,
    KnowledgeChunkResponse,
    RAGGeneratedQuestionResponse,
    RAGGenerationRequest,
    RAGGenerationResponse,
    SubjectSyllabusResponse,
    SyllabusUploadRequest,
    TopicCoverageItem,
    TopicCoverageResponse,
)

logger = logging.getLogger("app.academic.routes")

router = APIRouter(prefix="/api/v1/academic", tags=["academic"])


# ---------------------------------------------------------------------------
# Document Upload
# ---------------------------------------------------------------------------

@router.post("/documents/upload", response_model=AcademicDocumentResponse)
async def upload_academic_document(
    background_tasks: BackgroundTasks,
    subject_id: int = Form(...),
    document_type: str = Form("notes"),
    file: UploadFile = File(...),
    user: User = Depends(require_roles(Role.TEACHER, Role.HOD, Role.ADMIN)),
    db: Session = Depends(get_db),
) -> AcademicDocumentResponse:
    """Upload and ingest an academic document."""
    # Validate subject
    subject = db.get(Subject, subject_id)
    if not subject:
        raise HTTPException(status_code=404, detail="Subject not found")

    # Validate file type
    filename = file.filename or "upload"
    suffix = Path(filename).suffix.lower()
    allowed = {".pdf", ".docx", ".pptx", ".txt", ".md", ".png", ".jpg", ".jpeg", ".gif", ".webp"}
    if suffix not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {suffix}. Allowed: {', '.join(sorted(allowed))}",
        )

    content = await file.read()
    if len(content) > 50 * 1024 * 1024:  # 50MB limit
        raise HTTPException(status_code=400, detail="File too large (max 50MB)")

    # Parse document type
    try:
        doc_type = DocumentType(document_type)
    except ValueError:
        doc_type = DocumentType.NOTES

    # Create the record immediately and return
    doc = create_document_record(
        db=db,
        subject_id=subject_id,
        user_id=user.id,
        file_name=filename,
        content=content,
        document_type=doc_type,
    )

    if len(content) <= settings.academic_sync_processing_limit_bytes:
        process_document_background(doc.id)
        db.refresh(doc)
        logger.info("Processed document %d inline for immediate retrieval readiness", doc.id)
    else:
        background_tasks.add_task(process_document_background, doc.id)
        logger.info("Queued background processing for document %d", doc.id)

    return AcademicDocumentResponse.model_validate(doc)


def _generate_chunk_embeddings_bg(document_id: int) -> None:
    """Generate embeddings for all chunks of a document (background task).
    
    Creates its own database session since this runs outside the request context.
    """
    from ..database import SessionLocal
    
    db = SessionLocal()
    try:
        _generate_chunk_embeddings(db, document_id)
    finally:
        db.close()


def _generate_chunk_embeddings(db: Session, document_id: int) -> None:
    """Generate embeddings for all chunks of a document."""
    chunks = list(
        db.scalars(
            select(KnowledgeChunk)
            .where(KnowledgeChunk.document_id == document_id)
            .order_by(KnowledgeChunk.chunk_index)
        )
    )
    if not chunks:
        return

    texts = [c.chunk_text for c in chunks]
    embeddings = generate_embeddings_batch(texts)

    for chunk, embedding in zip(chunks, embeddings):
        if embedding is not None:
            chunk.embedding_vector = embedding

    db.commit()
    logger.info("Generated embeddings for %d chunks (doc=%d)", len(chunks), document_id)


# ---------------------------------------------------------------------------
# Document Listing
# ---------------------------------------------------------------------------

@router.get("/documents", response_model=AcademicDocumentListResponse)
def list_academic_documents(
    subject_id: int | None = None,
    document_type: str | None = None,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    """List academic documents with optional filters."""
    stmt = select(AcademicDocument).order_by(AcademicDocument.created_at.desc())

    if subject_id:
        stmt = stmt.where(AcademicDocument.subject_id == subject_id)
    if document_type:
        try:
            stmt = stmt.where(AcademicDocument.document_type == DocumentType(document_type))
        except ValueError:
            pass

    # Access control
    if user.role == Role.TEACHER:
        stmt = stmt.where(AcademicDocument.uploaded_by == user.id)
    elif user.role == Role.HOD and user.dept_id:
        subject_ids = select(Subject.id).where(Subject.dept_id == user.dept_id)
        stmt = stmt.where(AcademicDocument.subject_id.in_(subject_ids))

    docs = list(db.scalars(stmt))
    return {"documents": docs, "total": len(docs)}


@router.delete("/documents/{document_id}", status_code=200)
def delete_academic_document(
    document_id: int,
    user: User = Depends(require_roles(Role.TEACHER, Role.HOD, Role.ADMIN)),
    db: Session = Depends(get_db),
) -> dict:
    """Delete an academic document and its chunks."""
    doc = db.get(AcademicDocument, document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    if user.role == Role.TEACHER and doc.uploaded_by != user.id:
        raise HTTPException(status_code=403, detail="Not authorized to delete this document")

    db.delete(doc)
    db.commit()
    return {"deleted": True, "document_id": document_id}


# ---------------------------------------------------------------------------
# Knowledge Chunks
# ---------------------------------------------------------------------------

@router.get("/chunks", response_model=list[KnowledgeChunkResponse])
def list_knowledge_chunks(
    document_id: int | None = None,
    subject_id: int | None = None,
    module_number: int | None = None,
    approval_status: str | None = None,
    limit: int = 50,
    offset: int = 0,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list:
    """List knowledge chunks with filtering."""
    stmt = select(KnowledgeChunk).order_by(
        KnowledgeChunk.document_id, KnowledgeChunk.chunk_index
    )

    if document_id:
        stmt = stmt.where(KnowledgeChunk.document_id == document_id)
    if subject_id:
        stmt = stmt.where(KnowledgeChunk.subject_id == subject_id)
    if module_number:
        stmt = stmt.where(KnowledgeChunk.module_number == module_number)
    if approval_status:
        try:
            stmt = stmt.where(
                KnowledgeChunk.approval_status == ChunkApprovalStatus(approval_status)
            )
        except ValueError:
            pass

    stmt = stmt.limit(limit).offset(offset)
    return list(db.scalars(stmt))


@router.get("/chunks/search", response_model=ChunkSearchResponse)
def search_knowledge_chunks(
    query: str,
    subject_id: int | None = None,
    module_number: int | None = None,
    limit: int = 20,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    """Semantic search across knowledge chunks."""
    # Generate query embedding
    query_embedding = generate_embedding(query)

    # Build base filter
    stmt = select(KnowledgeChunk)
    if subject_id:
        stmt = stmt.where(KnowledgeChunk.subject_id == subject_id)
    if module_number:
        stmt = stmt.where(KnowledgeChunk.module_number == module_number)

    # Only search approved/auto-approved chunks
    stmt = stmt.where(
        KnowledgeChunk.approval_status.in_([
            ChunkApprovalStatus.AUTO_APPROVED,
            ChunkApprovalStatus.APPROVED,
            ChunkApprovalStatus.EDITED,
        ])
    )

    all_chunks = list(db.scalars(stmt))

    if query_embedding and all_chunks:
        # Semantic search using embeddings
        from .embeddings import cosine_similarity

        scored = []
        for chunk in all_chunks:
            if chunk.embedding_vector:
                score = cosine_similarity(query_embedding, chunk.embedding_vector)
                scored.append((chunk, score))
            else:
                # Fallback: text matching
                if query.lower() in chunk.chunk_text.lower():
                    scored.append((chunk, 0.5))

        scored.sort(key=lambda x: x[1], reverse=True)
        results = [c for c, _ in scored[:limit]]
    else:
        # Text-based fallback search
        stmt = stmt.where(KnowledgeChunk.chunk_text.ilike(f"%{query}%"))
        results = list(db.scalars(stmt.limit(limit)))

    return {"chunks": results, "total": len(results), "query": query}


@router.put("/chunks/{chunk_id}/approve")
def approve_chunk(
    chunk_id: int,
    payload: ChunkApprovalRequest,
    user: User = Depends(require_roles(Role.TEACHER, Role.HOD, Role.ADMIN)),
    db: Session = Depends(get_db),
) -> KnowledgeChunkResponse:
    """Approve or reject a knowledge chunk."""
    chunk = db.get(KnowledgeChunk, chunk_id)
    if not chunk:
        raise HTTPException(status_code=404, detail="Chunk not found")

    chunk.approval_status = payload.approval_status
    chunk.reviewed_by = user.id
    chunk.review_notes = payload.review_notes
    db.commit()
    db.refresh(chunk)
    return KnowledgeChunkResponse.model_validate(chunk)


@router.put("/chunks/{chunk_id}/edit")
def edit_chunk(
    chunk_id: int,
    payload: ChunkEditRequest,
    user: User = Depends(require_roles(Role.TEACHER, Role.HOD, Role.ADMIN)),
    db: Session = Depends(get_db),
) -> KnowledgeChunkResponse:
    """Edit a knowledge chunk's content or metadata."""
    chunk = db.get(KnowledgeChunk, chunk_id)
    if not chunk:
        raise HTTPException(status_code=404, detail="Chunk not found")

    if payload.chunk_text is not None:
        chunk.chunk_text = payload.chunk_text
        # Re-generate embedding
        new_embedding = generate_embedding(payload.chunk_text)
        if new_embedding:
            chunk.embedding_vector = new_embedding
    if payload.module_number is not None:
        chunk.module_number = payload.module_number
    if payload.topic_name is not None:
        chunk.topic_name = payload.topic_name
    if payload.bloom_level is not None:
        chunk.bloom_level = payload.bloom_level
    if payload.co_mapping is not None:
        chunk.co_mapping = payload.co_mapping

    chunk.approval_status = ChunkApprovalStatus.EDITED
    chunk.reviewed_by = user.id
    db.commit()
    db.refresh(chunk)
    return KnowledgeChunkResponse.model_validate(chunk)


# ---------------------------------------------------------------------------
# Syllabus Management
# ---------------------------------------------------------------------------

@router.post("/syllabus", response_model=SubjectSyllabusResponse)
def upload_syllabus(
    payload: SyllabusUploadRequest,
    user: User = Depends(require_roles(Role.TEACHER, Role.HOD, Role.ADMIN)),
    db: Session = Depends(get_db),
) -> SubjectSyllabus:
    """Create or update a subject syllabus."""
    subject = db.get(Subject, payload.subject_id)
    if not subject:
        raise HTTPException(status_code=404, detail="Subject not found")

    existing = db.scalar(
        select(SubjectSyllabus).where(SubjectSyllabus.subject_id == payload.subject_id)
    )

    if existing:
        if payload.syllabus_text is not None:
            existing.syllabus_text = payload.syllabus_text
        if payload.modules is not None:
            existing.modules_json = [m.model_dump() for m in payload.modules]
        if payload.co_definitions is not None:
            existing.co_json = payload.co_definitions
        if payload.rbt_rules is not None:
            existing.rbt_rules = payload.rbt_rules
        db.commit()
        db.refresh(existing)
        return existing

    syllabus = SubjectSyllabus(
        subject_id=payload.subject_id,
        syllabus_text=payload.syllabus_text,
        modules_json=[m.model_dump() for m in payload.modules] if payload.modules else None,
        co_json=payload.co_definitions,
        rbt_rules=payload.rbt_rules,
        uploaded_by=user.id,
    )
    db.add(syllabus)
    db.commit()
    db.refresh(syllabus)
    return syllabus


@router.get("/syllabus/{subject_id}", response_model=SubjectSyllabusResponse)
def get_syllabus(
    subject_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> SubjectSyllabus:
    """Get syllabus for a subject."""
    syllabus = db.scalar(
        select(SubjectSyllabus).where(SubjectSyllabus.subject_id == subject_id)
    )
    if not syllabus:
        raise HTTPException(status_code=404, detail="Syllabus not found for this subject")
    return syllabus


# ---------------------------------------------------------------------------
# Generation Profile
# ---------------------------------------------------------------------------

@router.get("/profile/{subject_id}", response_model=GenerationProfileResponse)
def get_generation_profile(
    subject_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> QuestionGenerationProfile:
    """Get or create generation profile for a subject."""
    profile = db.scalar(
        select(QuestionGenerationProfile).where(
            QuestionGenerationProfile.subject_id == subject_id
        )
    )
    if not profile:
        profile = QuestionGenerationProfile(subject_id=subject_id)
        db.add(profile)
        db.commit()
        db.refresh(profile)
    return profile


@router.put("/profile/{subject_id}", response_model=GenerationProfileResponse)
def update_generation_profile(
    subject_id: int,
    payload: GenerationProfileUpdate,
    user: User = Depends(require_roles(Role.TEACHER, Role.HOD, Role.ADMIN)),
    db: Session = Depends(get_db),
) -> QuestionGenerationProfile:
    """Update generation profile for a subject."""
    profile = db.scalar(
        select(QuestionGenerationProfile).where(
            QuestionGenerationProfile.subject_id == subject_id
        )
    )
    if not profile:
        profile = QuestionGenerationProfile(subject_id=subject_id)
        db.add(profile)
        db.flush()

    for field, value in payload.model_dump(exclude_none=True).items():
        setattr(profile, field, value)

    db.commit()
    db.refresh(profile)
    return profile


# ---------------------------------------------------------------------------
# Topic Coverage Analytics
# ---------------------------------------------------------------------------

@router.get("/coverage/{subject_id}", response_model=TopicCoverageResponse)
def get_topic_coverage(
    subject_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    """Get topic coverage analysis for a subject."""
    # Total counts
    total_chunks = db.scalar(
        select(func.count(KnowledgeChunk.id)).where(
            KnowledgeChunk.subject_id == subject_id
        )
    ) or 0

    total_docs = db.scalar(
        select(func.count(AcademicDocument.id)).where(
            AcademicDocument.subject_id == subject_id
        )
    ) or 0

    # Coverage by module and topic
    coverage_query = (
        select(
            KnowledgeChunk.module_number,
            KnowledgeChunk.topic_name,
            func.count(KnowledgeChunk.id).label("chunk_count"),
            func.count(func.distinct(KnowledgeChunk.document_id)).label("doc_count"),
            func.avg(KnowledgeChunk.confidence_score).label("avg_conf"),
        )
        .where(KnowledgeChunk.subject_id == subject_id)
        .group_by(KnowledgeChunk.module_number, KnowledgeChunk.topic_name)
        .order_by(KnowledgeChunk.module_number)
    )

    rows = db.execute(coverage_query).all()
    coverage = [
        TopicCoverageItem(
            module_number=row.module_number or 0,
            topic_name=row.topic_name or "Unclassified",
            chunk_count=row.chunk_count,
            document_count=row.doc_count,
            avg_confidence=round(float(row.avg_conf or 0), 3),
        )
        for row in rows
    ]

    # Gap detection
    gaps: list[str] = []
    covered_modules = {item.module_number for item in coverage if item.module_number}
    for module in range(1, 6):
        if module not in covered_modules:
            gaps.append(f"Module {module} has no content chunks")
    
    low_coverage = [
        item for item in coverage if item.chunk_count < 3
    ]
    for item in low_coverage:
        gaps.append(f"Module {item.module_number} topic '{item.topic_name}' has only {item.chunk_count} chunk(s)")

    return {
        "subject_id": subject_id,
        "total_chunks": total_chunks,
        "total_documents": total_docs,
        "coverage": coverage,
        "gaps": gaps,
    }


# ---------------------------------------------------------------------------
# Retrieval-Constrained Generation (Phase 6)
# ---------------------------------------------------------------------------

@router.post("/generate", response_model=None)
def generate_questions_rag(
    payload: RAGGenerationRequest,
    user: User = Depends(require_roles(Role.TEACHER, Role.HOD, Role.ADMIN)),
    db: Session = Depends(get_db),
) -> dict:
    """
    Generate questions using retrieval-constrained generation.

    The LLM NEVER generates from memory. All output is:
    1. Sourced from retrieved academic chunks
    2. Validated against the knowledge base
    3. Traced back to source documents

    Returns questions with full traceability and validation results.
    """
    from .generation import generate_questions_from_retrieval

    # Validate subject exists
    subject = db.get(Subject, payload.subject_id)
    if not subject:
        raise HTTPException(status_code=404, detail="Subject not found")

    # Check we have content to generate from
    chunk_count = db.scalar(
        select(func.count(KnowledgeChunk.id)).where(
            KnowledgeChunk.subject_id == payload.subject_id,
            KnowledgeChunk.approval_status.in_([
                ChunkApprovalStatus.AUTO_APPROVED,
                ChunkApprovalStatus.APPROVED,
                ChunkApprovalStatus.EDITED,
            ]),
        )
    ) or 0

    if chunk_count == 0:
        raise HTTPException(
            status_code=400,
            detail="No approved knowledge chunks found for this subject. Upload and approve academic materials first.",
        )

    result = generate_questions_from_retrieval(
        db=db,
        subject_id=payload.subject_id,
        num_questions=payload.num_questions,
        marks_distribution=payload.marks_distribution,
        bloom_levels=payload.bloom_levels,
        co_targets=payload.co_targets,
        question_types=payload.question_types,
        module_filter=payload.module_filter,
        additional_instructions=payload.additional_instructions,
        creativity_override=payload.creativity_override,
        existing_questions=payload.existing_question_texts,
    )

    # Build response — serialize ValidationIssue objects to strings
    questions_out = []
    for q in result.questions:
        questions_out.append(
            RAGGeneratedQuestionResponse(
                text=q.text,
                marks=q.marks,
                bloom_level=q.bloom_level,
                co_mapping=q.co_mapping,
                module_number=q.module_number,
                question_type=q.question_type,
                topic_name=q.topic_name,
                source_chunk_ids=q.source_chunk_ids,
                source_documents=q.source_documents,
                confidence=q.confidence,
                is_valid=q.validation.is_valid if q.validation else True,
                validation_errors=[i.message for i in q.validation.errors] if q.validation else [],
                validation_warnings=[i.message for i in q.validation.warnings] if q.validation else [],
            )
        )

    return RAGGenerationResponse(
        questions=questions_out,
        retrieval_summary=result.retrieval_summary,
        validation_summary=result.validation_summary,
        generation_time=result.generation_time,
        model_used=result.model_used,
        creativity_level=result.creativity_level,
        temperature=result.temperature,
    ).model_dump()

