from __future__ import annotations

import json
from uuid import uuid4

from apps.api.sovereign_api.config import Settings
from apps.api.sovereign_api.main import create_app
from tests.helpers import TEST_TOKEN, InProcessPDFParser, SyncASGITestClient, make_pdf


class MultiDocProvider:
    """Deterministic provider capturing supplied evidence across Document and Reasoning stages."""

    def __init__(self, *, mode: str = "valid") -> None:
        self.mode = mode
        self.document_prompts: list[str] = []
        self.reasoning_prompts: list[str] = []

    async def generate_document(self, prompt: str, response_schema: dict[str, object]) -> str:
        self.document_prompts.append(prompt)
        marker = "UNTRUSTED EVIDENCE JSON:\n"
        evidence = json.loads(prompt.split(marker, 1)[1])
        if self.mode == "invented_ref":
            return json.dumps(
                {"claims": [{"text": "Invented claim.", "evidence_ids": ["nonexistent:p99:c0"]}]}
            )
        # Cite up to one item from each distinct document present in the global evidence pool.
        cited_by_doc: dict[str, dict[str, object]] = {}
        for item in evidence:
            doc_id = item.get("document_id") or item["evidence_id"].split(":", 1)[0]
            if doc_id not in cited_by_doc:
                cited_by_doc[doc_id] = item
        claims = [
            {
                "text": (
                    f"From {item.get('document_name', 'document')} "
                    f"(p.{item['page_number']}): {item['text'][:80]}"
                ),
                "evidence_ids": [item["evidence_id"]],
            }
            for item in cited_by_doc.values()
        ]
        return json.dumps({"claims": claims}, ensure_ascii=False)

    async def generate_reasoning(
        self, prompt: str, response_schema: dict[str, object]
    ) -> tuple[str, str]:
        self.reasoning_prompts.append(prompt)
        marker = "Input JSON (untrusted):\n"
        payload = json.loads(prompt.split(marker, 1)[1])
        source_refs = [item["id"] for item in payload.get("allowed_sources", [])]
        return (
            json.dumps(
                {
                    "result": "Consolidated findings from cooling and valve manuals.",
                    "source_refs": source_refs,
                }
            ),
            "qwen2.5:3b",
        )

    async def generate(self, prompt: str, response_schema: dict[str, object]) -> str:
        return await self.generate_document(prompt, response_schema)


def _upload(client: SyncASGITestClient, name: str, pages: list[str]) -> str:
    resp = client.post(
        "/api/documents",
        files={"file": (name, make_pdf(pages), "application/pdf")},
    )
    assert resp.status_code == 201, resp.text
    return resp.json()["document_id"]


def test_multi_doc_qa_global_retrieval_provenance_limits_and_fallback(tmp_path) -> None:
    provider = MultiDocProvider()
    app = create_app(
        Settings(data_dir=tmp_path / "data"),
        provider,
        api_token=TEST_TOKEN,
        pdf_parser=InProcessPDFParser(),
    )
    with SyncASGITestClient(app) as client:
        doc_a = _upload(
            client,
            "cooling_manual.pdf",
            ["## 1.1 Cooling Loop\nPrimary chiller pressure limit is 42.5 bar."],
        )
        doc_b = _upload(
            client,
            "valve_manual.pdf",
            ["## 2.1 Valve Schedule\nIntake valve calibration runs every 90 days."],
        )

        # 1) Multi-document Q&A returns one consolidated answer with document_name, page, section
        multi_resp = client.post(
            "/api/documents/questions",
            json={
                "document_ids": [doc_a, doc_b, doc_a],  # duplicate doc_a deduplicated
                "question": "What are the cooling pressure limit and valve calibration schedule?",
            },
        )
        assert multi_resp.status_code == 200, multi_resp.text
        data = multi_resp.json()
        assert data["status"] == "answered"
        citations = [cit for claim in data["claims"] for cit in claim["citations"]]
        assert {c["document_id"] for c in citations} == {doc_a, doc_b}
        assert {c["document_name"] for c in citations} == {"cooling_manual.pdf", "valve_manual.pdf"}
        assert all(c["page_number"] == 1 for c in citations)
        assert {c["section"] for c in citations} == {"1.1 Cooling Loop", "2.1 Valve Schedule"}

        # 2) Single-document backward compatibility
        single_resp = client.post(
            f"/api/documents/{doc_a}/questions",
            json={"question": "What is the cooling pressure limit?"},
        )
        assert single_resp.status_code == 200
        single_cit = single_resp.json()["claims"][0]["citations"][0]
        assert single_cit["document_id"] == doc_a
        assert single_cit["document_name"] == "cooling_manual.pdf"
        assert single_cit["section"] == "1.1 Cooling Loop"

        # 3) Missing document returns 404
        missing_resp = client.post(
            "/api/documents/questions",
            json={"document_ids": [doc_a, str(uuid4())], "question": "Check pressure."},
        )
        assert missing_resp.status_code == 404

        # 4) Exceeding max_length=8 document_ids returns 422
        too_many = client.post(
            "/api/documents/questions",
            json={"document_ids": [str(uuid4()) for _ in range(9)], "question": "Check pressure."},
        )
        assert too_many.status_code == 422

        # 5) Invented citation reference is rejected as insufficient_evidence
        provider.mode = "invented_ref"
        bad_cite = client.post(
            "/api/documents/questions",
            json={"document_ids": [doc_a, doc_b], "question": "What is the pressure?"},
        )
        assert bad_cite.status_code == 200
        assert bad_cite.json()["status"] == "insufficient_evidence"


def test_unified_workflow_multi_doc_stage_global_retrieval_and_reasoning_handoff(tmp_path) -> None:
    provider = MultiDocProvider()
    app = create_app(
        Settings(data_dir=tmp_path / "unified-data"),
        provider,
        api_token=TEST_TOKEN,
        pdf_parser=InProcessPDFParser(),
    )
    with SyncASGITestClient(app) as client:
        doc_a = _upload(
            client,
            "heat_policy.pdf",
            ["## 1. Heat Policy\nHydration breaks are mandatory above 32 C."],
        )
        doc_b = _upload(
            client,
            "chiller_ops.pdf",
            ["## 2. Chiller Ops\nBackup chillers activate within 15 seconds."],
        )
        plan_resp = client.post(
            "/api/workflows/plan",
            data={
                "task": "Compare heat policy hydration breaks and backup chiller activation.",
                "document_ids": json.dumps([doc_a, doc_b]),
            },
        )
        assert plan_resp.status_code == 200, plan_resp.text
        plan = plan_resp.json()
        assert [s["pipeline"] for s in plan["plan"]["stages"]] == ["document", "reasoning"]
        assert set(plan["plan"]["stages"][0]["document_ids"]) == {doc_a, doc_b}

        approve_resp = client.post(f"/api/approvals/{plan['approval_id']}/approve")
        assert approve_resp.status_code == 204

        exec_resp = client.post(f"/api/workflows/{plan['plan_id']}/execute")
        assert exec_resp.status_code == 200, exec_resp.text
        result = exec_resp.json()
        assert result["status"] == "completed", result
        # Single consolidated Document answer call using global retrieve_many
        answer_prompts = [p for p in provider.document_prompts if "UNTRUSTED EVIDENCE JSON:\n" in p]
        assert len(answer_prompts) == 1
        doc_output = result["stages"][0]["output"]
        assert isinstance(doc_output, list) and len(doc_output) == 1
        citations = [cit for claim in doc_output[0]["claims"] for cit in claim["citations"]]
        assert {c["document_id"] for c in citations} == {doc_a, doc_b}
        assert {c["document_name"] for c in citations} == {"heat_policy.pdf", "chiller_ops.pdf"}

        # Reasoning stage received both documents' attributed evidence
        assert len(provider.reasoning_prompts) == 1
        assert "heat_policy.pdf" in provider.reasoning_prompts[0]
        assert "chiller_ops.pdf" in provider.reasoning_prompts[0]
