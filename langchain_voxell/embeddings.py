"""Forge embeddings for LangChain.

Forge is Voxell's hosted text-embedding API. This module provides
``ForgeEmbeddings``, a LangChain :class:`~langchain_core.embeddings.Embeddings`
implementation with sync and async support.

Voxell's Ingot-8B-R3 ranks #1 for English on the public MTEB leaderboard
(English v2), with a 75.98 mean task score across 41 tasks. It is the top
usable English embedding model.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import httpx
from langchain_core.embeddings import Embeddings

__version__ = "0.1.0"

DEFAULT_BASE_URL = "https://api.voxell.ai"
_USER_AGENT = f"langchain-voxell/{__version__}"


class ForgeError(RuntimeError):
    """Raised when the Forge API returns a non-success response."""

    def __init__(self, status_code: int, message: str) -> None:
        self.status_code = status_code
        super().__init__(f"Forge API error {status_code}: {message}")


class ForgeEmbeddings(Embeddings):
    """LangChain embeddings backed by the Forge API.

    Example::

        from langchain_voxell import ForgeEmbeddings

        emb = ForgeEmbeddings(model="turbo")            # FORGE_API_KEY from env
        vectors = emb.embed_documents(["hello", "world"])
        query = emb.embed_query("a search query")

    Args:
        model: Forge tier, one of ``"turbo"`` (1024d), ``"pro"`` (2560d), or
            ``"ultra"`` (4096d).
        api_key: Forge API key. Defaults to the ``FORGE_API_KEY`` env var.
        base_url: API base URL. Defaults to ``https://api.voxell.ai``.
        dimensions: Optional Matryoshka truncation (re-normalized), e.g. ``256``.
        timeout: Per-request timeout in seconds.
        headers: Extra HTTP headers to send.
    """

    def __init__(
        self,
        model: str = "turbo",
        *,
        api_key: Optional[str] = None,
        base_url: str = DEFAULT_BASE_URL,
        dimensions: Optional[int] = None,
        timeout: float = 30.0,
        headers: Optional[Dict[str, str]] = None,
    ) -> None:
        key = api_key or os.environ.get("FORGE_API_KEY")
        if not key:
            raise ValueError(
                "Forge API key missing: pass api_key=... or set FORGE_API_KEY. "
                "Create one at https://dash.voxell.ai."
            )
        self.model = model
        self.api_key = key
        self.base_url = base_url.rstrip("/")
        self.dimensions = dimensions
        self.timeout = timeout
        self._headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "User-Agent": _USER_AGENT,
            **(headers or {}),
        }

    @property
    def _url(self) -> str:
        return f"{self.base_url}/v1/embed"

    def _body(self, texts: List[str], input_type: str) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "texts": texts,
            "model": self.model,
            "input_type": input_type,
        }
        if self.dimensions is not None:
            body["dim"] = self.dimensions
        return body

    @staticmethod
    def _parse(resp: httpx.Response) -> List[List[float]]:
        if resp.status_code != 200:
            raise ForgeError(resp.status_code, resp.text[:200])
        data = resp.json()
        embeddings = data.get("embeddings")
        if not isinstance(embeddings, list):
            raise ForgeError(resp.status_code, f"unexpected response: {data}")
        return embeddings

    # --- sync ---
    def _embed(self, texts: List[str], input_type: str) -> List[List[float]]:
        if not texts:
            return []
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(
                self._url, headers=self._headers, json=self._body(texts, input_type)
            )
        return self._parse(resp)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of documents (uses Forge ``input_type="document"``)."""
        return self._embed(list(texts), "document")

    def embed_query(self, text: str) -> List[float]:
        """Embed a single query (uses Forge ``input_type="query"``)."""
        return self._embed([text], "query")[0]

    # --- async ---
    async def _aembed(self, texts: List[str], input_type: str) -> List[List[float]]:
        if not texts:
            return []
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(
                self._url, headers=self._headers, json=self._body(texts, input_type)
            )
        return self._parse(resp)

    async def aembed_documents(self, texts: List[str]) -> List[List[float]]:
        """Asynchronously embed a list of documents."""
        return await self._aembed(list(texts), "document")

    async def aembed_query(self, text: str) -> List[float]:
        """Asynchronously embed a single query."""
        return (await self._aembed([text], "query"))[0]
