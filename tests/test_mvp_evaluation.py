"""Small synthetic regression corpus for extraction and retrieval quality.

These hand-authored examples exercise the MVP deterministically. They are not a
substitute for evaluation on representative customer documents or with a real model.
"""

from __future__ import annotations

from dataclasses import dataclass

from core.document_ai.pdf import parse_pdf
from core.retrieval.search import retrieve
from tests.helpers import make_pdf


@dataclass(frozen=True)
class RetrievalCase:
    pages: tuple[str, ...]
    question: str
    expected_page: int
    expected_phrase: str


CASES = (
    RetrievalCase(
        pages=(
            "Pump 4 bearing lubrication: apply grease every 45 operating days.",
            "Motor insulation must remain above 2 megaohms.",
        ),
        question="How frequently should Pump 4 bearing lubrication be applied?",
        expected_page=1,
        expected_phrase="45 operating days",
    ),
    RetrievalCase(
        pages=(
            "Emergency relief valve reset procedure: isolate the line and verify zero pressure.",
            "Routine inspection records are retained for twelve months.",
        ),
        question="What must an operator verify before resetting the relief valve?",
        expected_page=1,
        expected_phrase="verify zero pressure",
    ),
    RetrievalCase(
        pages=(
            "Cooling tower drift eliminators require visual inspection every 90 days.",
            "Boiler blowdown is performed at the end of each shift.",
        ),
        question="What is the visual inspection frequency for drift eliminators?",
        expected_page=1,
        expected_phrase="every 90 days",
    ),
    RetrievalCase(
        pages=(
            "The backup generator fuel sample is tested for water contamination monthly.",
            "Battery terminals are cleaned during the quarterly service.",
        ),
        question="How often do technicians test generator fuel for water?",
        expected_page=1,
        expected_phrase="tested for water contamination monthly",
    ),
)


def test_synthetic_mvp_retrieval_corpus_has_full_top_one_recall_and_page_accuracy() -> None:
    hits_at_one = 0
    reciprocal_rank_sum = 0.0

    for index, case in enumerate(CASES, start=1):
        parsed = parse_pdf(make_pdf(list(case.pages)))
        results = retrieve(f"eval-{index}", parsed, case.question)
        rank = next(
            (
                rank
                for rank, evidence in enumerate(results, start=1)
                if evidence.page_number == case.expected_page
                and case.expected_phrase.casefold() in evidence.text.casefold()
            ),
            None,
        )
        assert rank is not None, f"Expected passage was not retrieved for case {index}"
        reciprocal_rank_sum += 1 / rank
        hits_at_one += rank == 1

    recall_at_one = hits_at_one / len(CASES)
    mean_reciprocal_rank = reciprocal_rank_sum / len(CASES)
    assert recall_at_one == 1.0
    assert mean_reciprocal_rank == 1.0


def test_synthetic_evaluation_rejects_unrelated_question_as_insufficient_evidence() -> None:
    parsed = parse_pdf(make_pdf(list(CASES[0].pages)))

    assert retrieve("eval-no-match", parsed, "quantum chromodynamics") == []
