"""Deterministic test helpers for local document workflows."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pymupdf

from core.document_ai.pdf import ParsedPDF, parse_pdf

TEST_TOKEN = "test-session-token-" + "x" * 32
TEST_ORIGIN = "http://127.0.0.1:5173"


class InProcessPDFParser:
    async def parse(self, content: bytes, max_pages: int) -> ParsedPDF:
        return parse_pdf(content, max_pages)


def make_pdf(pages: list[str]) -> bytes:
    document = pymupdf.open()
    for text in pages:
        page = document.new_page()
        if text:
            page.insert_text((72, 72), text)
    content = document.tobytes()
    document.close()
    return content


class FakeProvider:
    def __init__(
        self, claims: list[dict[str, Any]] | None = None, error: Exception | None = None
    ) -> None:
        self.claims = claims or []
        self.error = error
        self.calls = 0
        self.last_prompt = ""

    async def generate(self, prompt: str, response_schema: dict[str, object]) -> str:
        self.calls += 1
        self.last_prompt = prompt
        if self.error:
            raise self.error
        return json.dumps({"claims": self.claims})


class SyncASGITestClient:
    """Small synchronous wrapper around httpx ASGITransport for the API tests."""

    def __init__(self, app: Any, client: tuple[str, int] = ("127.0.0.1", 123)) -> None:
        self.app = app
        self.client = client

    def __enter__(self) -> "SyncASGITestClient":
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        omit_origin = kwargs.pop("_omit_origin", False)
        headers = kwargs.pop("headers", {})
        if isinstance(headers, dict):
            normalized_headers = list(headers.items())
        else:
            normalized_headers = list(headers)
        names = {name.lower() for name, _value in normalized_headers}
        if "authorization" not in names:
            normalized_headers.append(("Authorization", f"Bearer {TEST_TOKEN}"))
        if not omit_origin and "origin" not in names:
            normalized_headers.append(("Origin", TEST_ORIGIN))

        async def send() -> httpx.Response:
            transport = httpx.ASGITransport(app=self.app, client=self.client)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://127.0.0.1"
            ) as client:
                return await client.request(method, url, headers=normalized_headers, **kwargs)

        return asyncio.run(send())

    def get(self, url: str, **kwargs: Any) -> httpx.Response:
        return self.request("GET", url, **kwargs)

    def post(self, url: str, **kwargs: Any) -> httpx.Response:
        return self.request("POST", url, **kwargs)

    def put(self, url: str, **kwargs: Any) -> httpx.Response:
        return self.request("PUT", url, **kwargs)

    def delete(self, url: str, **kwargs: Any) -> httpx.Response:
        return self.request("DELETE", url, **kwargs)
