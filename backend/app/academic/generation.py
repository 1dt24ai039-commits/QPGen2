"""
Retrieval-Constrained Generation Engine (Phase 6).

CORE PRINCIPLE: The LLM NEVER generates from memory alone.
All questions MUST be sourced from retrieved academic chunks.

Pipeline:
  1. Receive generation request (subject, module, bloom, CO, marks)
  2. Retrieve relevant chunks from the knowledge base
  3. Build a constrained prompt with ONLY retrieved content
  4. Call LLM with strict instructions to use ONLY provided context
  5. Validate output against retrieved context (anti-hallucination)
  6. Return structured questions with full source traceability
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy.orm import Session

from ..config import settings
from ..llm_pipeline import LLMCall
from .retrieval import RetrievedContext, retrieve_for_generation, get_generation_sources
from .style_profiles import VTU_PROFILE, get_creativity_level, get_temperature
from .validation import validate_question, ValidationResult

logger = logging.getLogger("app.academic.generation")


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class GeneratedQuestion:
    """A single generated question with full traceability."""
    text: str
    marks: int
    bloom_level: str
    co_mapping: str
    module_number: int | None
    question_type: str  # theory, numerical, case_study, programming, diagram
    topic_name: str | None
    # Source traceability
    source_chunk_ids: list[int] = field(default_factory=list)
    source_documents: list[str] = field(default_factory=list)
    confidence: float = 0.0
    # Validation
    validation: ValidationResult | None = None


@dataclass
class GenerationResult:
    """Complete result of a retrieval-constrained generation run."""
    questions: list[GeneratedQuestion]
    retrieval_summary: dict[str, Any]
    validation_summary: dict[str, Any]
    generation_time: float
    model_used: str
    creativity_level: float
    temperature: float


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a VTU question paper expert. Generate questions ONLY from the provided CONTEXT chunks below.
Do NOT use training knowledge. Each question MUST trace to a context chunk.
Output ONLY valid JSON:
{"questions":[{"text":"...","marks":5,"bloom_level":"L3","co_mapping":"CO1","module_number":1,"question_type":"theory","topic_name":"...","source_indices":[0]}]}"""



def _build_generation_prompt(
    contexts: list[RetrievedContext],
    num_questions: int,
    marks_distribution: dict[int, int] | None,
    bloom_levels: list[str] | None,
    co_targets: list[str] | None,
    question_types: list[str] | None,
    module_filter: int | None,
    additional_instructions: str | None,
) -> str:
    """Build the constrained generation prompt with retrieved context."""
    # Format contexts with indices for traceability
    context_block = ""
    for i, ctx in enumerate(contexts):
        meta_parts = []
        if ctx.module_number is not None:
            meta_parts.append(f"M{ctx.module_number}")
        if ctx.topic_name:
            meta_parts.append(ctx.topic_name)
        if ctx.bloom_level:
            meta_parts.append(ctx.bloom_level)
        if ctx.co_mapping:
            meta_parts.append(ctx.co_mapping)
        meta_parts.append(f"src:{ctx.document_name}")

        meta_str = " | ".join(meta_parts)
        chunk_text = ctx.text[:350].replace("\n", " ").strip()
        context_block += f"[{i}]({meta_str}) {chunk_text}\n"

    # Build constraints
    constraints: list[str] = []
    constraints.append(f"Generate exactly {num_questions} questions.")

    if marks_distribution:
        dist_str = ", ".join(f"{count}x {marks}-mark" for marks, count in marks_distribution.items())
        constraints.append(f"Marks distribution: {dist_str}")

    if bloom_levels:
        constraints.append(f"Bloom's taxonomy levels to cover: {', '.join(bloom_levels)}")

    if co_targets:
        constraints.append(f"Course Outcomes to cover: {', '.join(co_targets)}")

    if question_types:
        constraints.append(f"Question types: {', '.join(question_types)}")

    if module_filter:
        constraints.append(f"All questions MUST be from Module {module_filter}")

    if additional_instructions:
        constraints.append(f"Additional instructions: {additional_instructions}")

    constraints_block = "\n".join(f"- {c}" for c in constraints)

    return f"""ACADEMIC CONTEXT (use ONLY this content):
{context_block}

GENERATION CONSTRAINTS:
{constraints_block}

Generate VTU-style questions based ONLY on the above context chunks.
For each question, include the source_indices array listing which CHUNK indices were used.
"""


def _topic_from_context(context: RetrievedContext) -> str:
    if context.topic_name:
        return context.topic_name.strip()[:140]

    first_sentence = re.split(r"(?<=[.!?])\s+", context.text.strip())[0]
    cleaned = re.sub(r"^\W+|\W+$", "", first_sentence)
    if cleaned:
        return cleaned[:140]

    return "the uploaded academic material"


def _normalize_marks_distribution(
    marks_distribution: dict[int, int] | None,
    num_questions: int,
) -> list[int]:
    if not marks_distribution:
        return [5] * num_questions

    marks_plan: list[int] = []
    for raw_marks, raw_count in marks_distribution.items():
        try:
            marks = max(1, int(raw_marks))
            count = max(0, int(raw_count))
        except (TypeError, ValueError):
            continue
        marks_plan.extend([marks] * count)

    if not marks_plan:
        marks_plan = [5] * num_questions

    if len(marks_plan) < num_questions:
        marks_plan.extend([marks_plan[-1]] * (num_questions - len(marks_plan)))
    return marks_plan[:num_questions]


def _build_slot_plan(
    num_questions: int,
    marks_distribution: dict[int, int] | None,
    bloom_levels: list[str] | None,
    co_targets: list[str] | None,
    question_types: list[str] | None,
) -> list[dict[str, Any]]:
    marks_plan = _normalize_marks_distribution(marks_distribution, num_questions)
    bloom_plan = bloom_levels or ["L2", "L3", "L4"]
    co_plan = co_targets or ["CO1", "CO2", "CO3"]
    qtype_plan = question_types or ["theory"]

    slots: list[dict[str, Any]] = []
    for index in range(num_questions):
        slots.append(
            {
                "marks": marks_plan[index],
                "bloom_level": bloom_plan[index % len(bloom_plan)],
                "co_mapping": co_plan[index % len(co_plan)],
                "question_type": qtype_plan[index % len(qtype_plan)],
            }
        )
    return slots


def _build_fallback_question_text(
    topic: str,
    bloom_level: str,
    marks: int,
    *,
    secondary_topic: str | None = None,
    question_type: str = "theory",
) -> str:
    verbs = VTU_PROFILE.verbs.get(bloom_level, VTU_PROFILE.verbs["L2"])
    verb = verbs[0]
    secondary = secondary_topic or "the retrieved material"

    if question_type in {"numerical", "problem"} or marks >= 10 and bloom_level in {"L3", "L4"}:
        return f"{verb} {topic} for a suitable problem scenario and justify each step."
    if bloom_level in {"L1", "L2"}:
        return f"{verb} {topic} with suitable examples."
    if bloom_level in {"L3", "L4"}:
        return f"{verb} {topic} in the context of {secondary}."
    return f"{verb} a solution for {topic} considering {secondary}."


def _generate_fallback_questions(
    retrieval_contexts: list[RetrievedContext],
    *,
    num_questions: int,
    marks_distribution: dict[int, int] | None,
    bloom_levels: list[str] | None,
    co_targets: list[str] | None,
    question_types: list[str] | None,
    existing_questions: list[str] | None,
) -> list[GeneratedQuestion]:
    if not retrieval_contexts:
        return []

    slots = _build_slot_plan(
        num_questions,
        marks_distribution,
        bloom_levels,
        co_targets,
        question_types,
    )
    generated: list[GeneratedQuestion] = []
    seen_texts = {question.lower().strip() for question in (existing_questions or [])}

    for index, slot in enumerate(slots):
        context = retrieval_contexts[index % len(retrieval_contexts)]
        related_context = retrieval_contexts[(index + 1) % len(retrieval_contexts)]
        topic = _topic_from_context(context)
        related_topic = _topic_from_context(related_context)

        text = _build_fallback_question_text(
            topic,
            str(slot["bloom_level"]),
            int(slot["marks"]),
            secondary_topic=related_topic if related_topic != topic else None,
            question_type=str(slot["question_type"]),
        )
        if text.lower().strip() in seen_texts:
            text = f"{text.rstrip('.')} with reference to the given academic content."

        validation = validate_question(
            question_text=text,
            marks=int(slot["marks"]),
            bloom_level=str(slot["bloom_level"]),
            co_mapping=str(slot["co_mapping"]),
            retrieved_contexts=[context],
            existing_questions=list(seen_texts),
            topic_name=topic,
            module_number=context.module_number,
        )
        seen_texts.add(text.lower().strip())

        generated.append(
            GeneratedQuestion(
                text=text,
                marks=int(slot["marks"]),
                bloom_level=str(slot["bloom_level"]),
                co_mapping=str(slot["co_mapping"]),
                module_number=context.module_number,
                question_type=str(slot["question_type"]),
                topic_name=topic,
                source_chunk_ids=[context.chunk_id],
                source_documents=[context.document_name],
                confidence=max(validation.confidence, min(0.92, context.relevance_score + 0.18)),
                validation=validation,
            )
        )

    return generated


# ---------------------------------------------------------------------------
# Core generation function
# ---------------------------------------------------------------------------

def generate_questions_from_retrieval(
    db: Session,
    subject_id: int,
    *,
    num_questions: int = 10,
    marks_distribution: dict[int, int] | None = None,
    bloom_levels: list[str] | None = None,
    co_targets: list[str] | None = None,
    question_types: list[str] | None = None,
    module_filter: int | None = None,
    additional_instructions: str | None = None,
    creativity_override: float | None = None,
    existing_questions: list[str] | None = None,
    use_notes: bool | None = None,
    use_question_bank: bool | None = None,
    use_previous_papers: bool | None = None,
    use_syllabus: bool | None = None,
) -> GenerationResult:
    """
    Generate questions using retrieval-constrained generation.

    This is the PRIMARY generation function. It:
    1. Retrieves relevant chunks from the knowledge base
    2. Builds a constrained prompt with ONLY retrieved content
    3. Calls the LLM with strict anti-hallucination instructions
    4. Validates each generated question against source context
    5. Returns structured questions with full traceability

    Args:
        db: Database session.
        subject_id: Target subject.
        num_questions: How many questions to generate.
        marks_distribution: e.g. {2: 5, 5: 3, 10: 2} = 5x2-mark, 3x5-mark, 2x10-mark.
        bloom_levels: Bloom levels to target (e.g. ["L1", "L2", "L3"]).
        co_targets: COs to cover (e.g. ["CO1", "CO2"]).
        question_types: Types (e.g. ["theory", "numerical"]).
        module_filter: Restrict to specific module.
        additional_instructions: Free-text instructions.
        creativity_override: Override auto creativity level (0.0–1.0).
        existing_questions: Existing question texts for dedup.

    Returns:
        GenerationResult with questions and metadata.
    """
    start = time.time()

    # ---- 1. Get source configuration ----
    profile_sources = get_generation_sources(db, subject_id)
    sources = {
        "use_notes": profile_sources["use_notes"] if use_notes is None else use_notes,
        "use_question_bank": (
            profile_sources["use_question_bank"]
            if use_question_bank is None
            else use_question_bank
        ),
        "use_previous_papers": (
            profile_sources["use_previous_papers"]
            if use_previous_papers is None
            else use_previous_papers
        ),
        "use_syllabus": profile_sources["use_syllabus"] if use_syllabus is None else use_syllabus,
    }

    # ---- 2. Build retrieval query ----
    query_parts: list[str] = []
    if bloom_levels:
        query_parts.append(f"Bloom levels: {', '.join(bloom_levels)}")
    if co_targets:
        query_parts.append(f"Course outcomes: {', '.join(co_targets)}")
    if module_filter:
        query_parts.append(f"Module {module_filter}")
    if question_types:
        query_parts.append(f"Question types: {', '.join(question_types)}")
    if additional_instructions:
        query_parts.append(additional_instructions)

    retrieval_query = " ".join(query_parts) if query_parts else "academic questions all modules"

    # ---- 3. Retrieve relevant chunks ----
    retrieval = retrieve_for_generation(
        db,
        subject_id,
        retrieval_query,
        use_notes=sources.get("use_notes", True),
        use_question_bank=sources.get("use_question_bank", True),
        use_previous_papers=sources.get("use_previous_papers", False),
        use_syllabus=sources.get("use_syllabus", True),
        module_filter=module_filter,
        top_k=min(12, num_questions * 2),  # cap at 12 chunks; each is 500 chars ≈ manageable prompt
    )

    if not retrieval.contexts:
        return GenerationResult(
            questions=[],
            retrieval_summary={"total_retrieved": 0, "error": "No relevant content found"},
            validation_summary={"total": 0, "valid": 0, "errors": 0},
            generation_time=time.time() - start,
            model_used="retrieval-empty",
            creativity_level=0.0,
            temperature=0.1,
        )

    # ---- 4. Determine creativity ----
    target_bloom = bloom_levels[0] if bloom_levels else "L3"
    creativity = creativity_override if creativity_override is not None else get_creativity_level(target_bloom)
    temperature = get_temperature(creativity)

    # ---- 5. Build constrained prompt ----
    prompt = _build_generation_prompt(
        contexts=retrieval.contexts,
        num_questions=num_questions,
        marks_distribution=marks_distribution,
        bloom_levels=bloom_levels,
        co_targets=co_targets,
        question_types=question_types,
        module_filter=module_filter,
        additional_instructions=additional_instructions,
    )

    # ---- 6. Call LLM ----
    llm = LLMCall(
        model=settings.ollama_model,
        timeout=settings.ollama_generation_timeout_seconds,
    )
    raw_result: dict[str, Any] | None = None
    model_used = settings.ollama_model
    llm_error: str | None = None

    if llm.is_available():
        raw_result = llm(prompt=prompt, system=SYSTEM_PROMPT, timeout=settings.ollama_generation_timeout_seconds)
        if not raw_result or "questions" not in raw_result:
            logger.error("LLM returned invalid response: %s", raw_result)
            llm_error = "Invalid LLM response"
    else:
        llm_error = "Ollama is unavailable"
        logger.warning("Skipping LLM generation because Ollama is unavailable")

    # ---- 7. Parse and validate questions ----
    generated: list[GeneratedQuestion] = []
    valid_count = 0
    error_count = 0

    for q_data in (raw_result or {}).get("questions", []):
        text = q_data.get("text", "").strip()
        if not text:
            continue

        marks = int(q_data.get("marks", 5))
        bloom = q_data.get("bloom_level", target_bloom)
        co = q_data.get("co_mapping", "CO1")
        module = q_data.get("module_number")
        q_type = q_data.get("question_type", "theory")
        topic = q_data.get("topic_name")
        source_indices = q_data.get("source_indices", [])

        # Map source indices to chunk IDs and document names
        chunk_ids = []
        doc_names = []
        for idx in source_indices:
            if 0 <= idx < len(retrieval.contexts):
                ctx = retrieval.contexts[idx]
                chunk_ids.append(ctx.chunk_id)
                if ctx.document_name not in doc_names:
                    doc_names.append(ctx.document_name)

        # If no source indices provided, use top relevant contexts
        if not chunk_ids and retrieval.contexts:
            chunk_ids = [retrieval.contexts[0].chunk_id]
            doc_names = [retrieval.contexts[0].document_name]

        # Validate
        validation = validate_question(
            question_text=text,
            marks=marks,
            bloom_level=bloom,
            co_mapping=co,
            retrieved_contexts=retrieval.contexts,
            existing_questions=existing_questions,
            topic_name=topic,
            module_number=module,
        )

        if validation.is_valid:
            valid_count += 1
        else:
            error_count += 1

        gq = GeneratedQuestion(
            text=text,
            marks=marks,
            bloom_level=bloom,
            co_mapping=co,
            module_number=module,
            question_type=q_type,
            topic_name=topic,
            source_chunk_ids=chunk_ids,
            source_documents=doc_names,
            confidence=validation.confidence,
            validation=validation,
        )
        generated.append(gq)

    if not generated or valid_count == 0:
        generated = _generate_fallback_questions(
            retrieval.contexts,
            num_questions=num_questions,
            marks_distribution=marks_distribution,
            bloom_levels=bloom_levels,
            co_targets=co_targets,
            question_types=question_types,
            existing_questions=existing_questions,
        )
        valid_count = sum(1 for question in generated if question.validation and question.validation.is_valid)
        error_count = sum(1 for question in generated if question.validation and not question.validation.is_valid)
        model_used = "heuristic-fallback"
    elif len(generated) < num_questions:
        remaining_questions = _generate_fallback_questions(
            retrieval.contexts,
            num_questions=num_questions - len(generated),
            marks_distribution=None,
            bloom_levels=bloom_levels,
            co_targets=co_targets,
            question_types=question_types,
            existing_questions=(existing_questions or []) + [question.text for question in generated],
        )
        generated.extend(remaining_questions)
        valid_count = sum(1 for question in generated if question.validation and question.validation.is_valid)
        error_count = sum(1 for question in generated if question.validation and not question.validation.is_valid)

    elapsed = time.time() - start

    return GenerationResult(
        questions=generated,
        retrieval_summary={
            "total_retrieved": retrieval.total_retrieved,
            "sources_used": retrieval.sources_used,
            "topics_covered": retrieval.topics_covered,
        },
        validation_summary={
            "total": len(generated),
            "valid": valid_count,
            "errors": error_count,
            "warnings": sum(1 for q in generated if q.validation and q.validation.warnings),
            **({"llm_error": llm_error} if llm_error else {}),
        },
        generation_time=elapsed,
        model_used=model_used,
        creativity_level=creativity,
        temperature=temperature,
    )
