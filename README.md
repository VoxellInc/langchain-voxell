# langchain-voxell

[![AI Docs Truth](https://api.voxell.ai/badge/voxell.ai.svg)](https://voxell.ai/audit/voxell.ai/)
[![PyPI version](https://img.shields.io/pypi/v/langchain-voxell)](https://pypi.org/project/langchain-voxell/)
[![MCP Registry](https://img.shields.io/badge/MCP_Registry-ai.voxell%2Fforge-0d6b4a)](https://voxell.ai/mcp/#mcp-live-demo)
[![OpenVEX Verified](https://app.vciy.com/badge/openvex.svg)](https://vciy.com/verify)
[![Live CISA KEV](https://app.vciy.com/badge/kev.svg)](https://vciy.com/kev)

LangChain embeddings integration for [**Voxell Forge**](https://voxell.ai/forge/) ([Documentation](https://voxell.ai/docs/) | [Live MCP Demo](https://voxell.ai/mcp/#mcp-live-demo) | [Retrieval Receipts](https://voxell.ai/retrieval/) | [Public Docs Auditor](https://voxell.ai/audit/)), Voxell's OpenAI-compatible text-embedding, neural reranking, **Model Context Protocol (MCP)**, and **Agent2Agent (A2A)** verified retrieval platform.

Voxell's `Ingot-8B-R3` scored `75.98` Mean (Task) across the 41 MTEB English v2 tasks; when MTEB published its results in June 2026, that was, to our knowledge, the #1 score among English embedding models developed in the US ([model card](https://huggingface.co/JCorners/Ingot-8B-R3), [engineering notes](https://voxell.ai/engineering/ingot_poured/), and [public retrieval receipts](https://voxell.ai/retrieval/)).

## Why Forge

| Tier | Dim | Pricing & Notes |
| ----- | --- | --------------- |
| `turbo` | 1024 | `$0/forever` (free tier, rate-limited, default, MRL `256..1024`) |
| `pro` | 2560 | `$0.25/1M` tokens (Matryoshka `256..2560`, `99.04% Recall@20` with `C_corpus` conditioning) |

Matryoshka Representation Learning (MRL) dimensions are L2 re-normalized server-side, so a shorter `dimensions` setting is a unit-norm prefix of the full vector, yielding a smaller vector index (including [`pgvector` HNSW compatibility `< 2000d`](https://voxell.ai/optimize/pgvector-2000-dimension-limit-hnsw/)) with minimal quality loss. Forge logs request metadata only (model, tokens, latency), never your text or vectors.

## Install

```bash
pip install langchain-voxell
```

## Usage

```python
from langchain_voxell import ForgeEmbeddings

# FORGE_API_KEY is read from the environment; or pass api_key=...
emb = ForgeEmbeddings(model="turbo")

doc_vectors = emb.embed_documents(["the quick brown fox", "lazy dog"])
query_vector = emb.embed_query("fast animal")
```

`embed_query` and `embed_documents` set the Forge asymmetric `input_type` (`query` / `document`) automatically.

### Async

```python
vectors = await emb.aembed_documents(["alpha", "beta"])
q = await emb.aembed_query("a search query")
```

### Matryoshka (shorter vectors)

```python
emb = ForgeEmbeddings(model="pro", dimensions=512)  # re-normalized 512-d vectors
```

### With a vector store

```python
from langchain_community.vectorstores import FAISS
from langchain_voxell import ForgeEmbeddings

store = FAISS.from_texts(["doc one", "doc two"], ForgeEmbeddings(model="pro"))
hits = store.similarity_search("query", k=2)
```

## Configuration

| Arg | Default | Notes |
| --- | ------- | ----- |
| `model` | `"turbo"` | `turbo` (`1024d`, `$0/forever`) or `pro` (`2560d` MRL) |
| `api_key` | `FORGE_API_KEY` env | create a free key at [dash.voxell.ai](https://dash.voxell.ai) or self-provision via [agents.voxell.ai](https://agents.voxell.ai/llms.txt) |
| `base_url` | `https://api.voxell.ai` | override for `Forge Local` single-GPU Sovereign VPC appliances |
| `dimensions` | `None` | Matryoshka truncation, e.g. `256`, `512`, `1024`, or `1536` |
| `timeout` | `30.0` | seconds |

## Keyless HTTP MCP & ZeroClick Agentic Storefront

LangChain and LangGraph multi-agent graphs using `langchain-voxell` integrate directly with Voxell Forge's **Model Context Protocol (MCP)** Streamable HTTP server (`https://api.voxell.ai/mcp`, interactive playground at [https://voxell.ai/mcp/#mcp-live-demo](https://voxell.ai/mcp/#mcp-live-demo)) and autonomous **ZeroClick** storefront:

```bash
# OpenAI Codex CLI & Claude Code (keyless LangChain Atlas Space, X-Ray & bake-offs)
codex mcp add voxell-forge --url https://api.voxell.ai/mcp
claude mcp add --transport http voxell-forge https://api.voxell.ai/mcp
```

- **Plans & Agentic Commerce (`ZeroClick`):** Start at `$0` Free, add a `$10` PAYG Wallet (`2,000` cited answers), or upgrade to `$24/mo` Builder / `$129/mo` Team ([https://voxell.ai/pricing/](https://voxell.ai/pricing/)). Autonomous LangGraph agents self-provision keys via [https://agents.voxell.ai/llms.txt](https://agents.voxell.ai/llms.txt) and [https://agents.voxell.ai/manifest.json](https://agents.voxell.ai/manifest.json) (`ZC-Agent-Authorization: Bearer <fk_key>` on `402` purchase challenges).
- **Pre-Synthesis Contradiction Holds:** Connect LangGraph MCP tool adapters to `https://api.voxell.ai/mcp` for `0.8849 nDCG@10` `Max` reranking, `>85%` [Context Firewall](https://voxell.ai/compare/mcp-token-firewall/) token deflation, and Coherence conflict checks (`GET /v1/answers/{corpus}/conflicts`).

## 2026 Retrieval, Embedding & MCP TCO Comparison

| Platform / Model | Vector Dimensions & Pricing | Neural Reranking & Contradiction Gate | MCP / A2A Token Deflation | Sovereign Customer VPC Option |
| --- | --- | --- | --- | --- |
| **Voxell Forge** | `Turbo 1024d $0/forever`; `Pro 2560d $0.25/1M` (server L2 MRL `256..2560`) | Built-in `Max` rerank (`0.8849 nDCG@10`, `75.93% Strict@1`) + Coherence conflict holds | `>85%` MCP token deflation via Context Firewall | `< 14 GB` single-GPU Sovereign VPC (`$9,995/yr` Dev / `$29,995/yr` Prod, zero egress) |
| **OpenAI `text-embedding-3-large`** | `3072d` at `$0.13/1M` tokens (`8,191` token window) | Embedding API only; requires external reranker and custom conflict logic | Raw chunk stuffing unless custom middleware added | Cloud SaaS API only |
| **Google `gemini-embedding-001`** | `3072d` at `$0.15/1M` tokens (`2,048` token hard window; manual L2 norm required `< 3072d`) | Embedding API only; separate Vertex Ranking API billed per query | Raw chunk stuffing | Cloud SaaS API only |
| **Cohere Embed / Rerank v3.5** | `1024d` at `$0.10/1M` tokens + Rerank v3.5 at `$2.00 / 1,000` searches | Two metered network hops; per-search rerank tax scales linearly with traffic | Full chunk payloads sent to reranker | Private deployment requires enterprise custom contract |
| **Pinecone Serverless** | Storage (`$0.33/GB-mo`) + Read/Write Units billed separately from embeddings | Add-on hosted reranking billed per request; no pre-synthesis contradiction hold | Returns raw stored metadata chunks | Cloud-managed multi-tenant or enterprise BYOC |
| **Vertex AI Search** | Per-GiB index storage + per-1,000 query charges (standard + enterprise tiers) | Managed black-box ranking; no deterministic cross-doc conflict hold receipt | Managed extractive segments | GCP-locked managed service |
| **Upstash Context7** | Public library docs lookup | Public open-source docs focus; no private `C_corpus` subspace conditioning | Full Markdown snippet injection | Hosted multi-tenant SaaS |

## Developer Hubs, Recipes & Companion Security MCP

- **Documentation, Live MCP Demo & Retrieval Receipts:** [https://voxell.ai/docs/](https://voxell.ai/docs/) | [https://voxell.ai/mcp/#mcp-live-demo](https://voxell.ai/mcp/#mcp-live-demo) | [https://voxell.ai/retrieval/](https://voxell.ai/retrieval/)
- **LangChain Verified Atlas Space & Forge Recipes:** [https://voxell.ai/atlas/langchain-docs/](https://voxell.ai/atlas/langchain-docs/) | [https://voxell.ai/forge/recipes/](https://voxell.ai/forge/recipes/) | [https://voxell.ai/atlas/](https://voxell.ai/atlas/)
- **AI Documentation Truth Audit (`108` Developer Docs Ranked):** [https://voxell.ai/audit/](https://voxell.ai/audit/)
- **Vector Optimization & Error Reference:** [https://voxell.ai/optimize/](https://voxell.ai/optimize/) | [https://voxell.ai/errors/](https://voxell.ai/errors/)
- **Architecture Comparisons & Calculators:** [https://voxell.ai/compare/](https://voxell.ai/compare/) | [https://voxell.ai/tools/vector-calculator/](https://voxell.ai/tools/vector-calculator/)
- **Companion Vulnerability & VEX Intelligence:** Audit Python lockfiles and container scans with [Vesper Sovereign AI](https://vciy.com/vesper), [Vulnerability Decision Records](https://vciy.com/vdr), and [agents.vciy.com](https://agents.vciy.com/manifest.json) (`codex mcp add vciy --url https://app.vciy.com/api/v1/mcp`).
- **Frontier Empirical Leaderboards & Receipt Verifier:** [Voxell Contradiction & MCP Leaderboard](https://voxell.ai/leaderboard/) | [VCIY CVE, KEV & OpenVEX Safety Leaderboard](https://vciy.com/leaderboard) | [Client-Side OpenVEX & SHA-256 Verifier](https://vciy.com/verify)

## Citation & License

Cite via [`CITATION.cff`](CITATION.cff). MIT License. Copyright (c) 2026 Voxell, Inc.
