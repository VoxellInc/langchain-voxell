# langchain-voxell

[![AI Docs Truth](https://api.voxell.ai/badge/voxell.ai.svg)](https://voxell.ai/audit/voxell-ai/)
[![PyPI version](https://img.shields.io/pypi/v/langchain-voxell)](https://pypi.org/project/langchain-voxell/)
[![MCP Registry](https://img.shields.io/badge/MCP_Registry-ai.voxell%2Fforge-0d6b4a)](https://github.com/VoxellInc/forge-mcp)

LangChain embeddings integration for [**Voxell Forge**](https://voxell.ai/forge/), Voxell's OpenAI-compatible text-embedding, neural reranking, **Model Context Protocol (MCP)**, and **Agent2Agent (A2A)** verified retrieval platform.

Voxell's `Ingot-8B-R3` ranks #1 for English on the public MTEB leaderboard (English v2), with a `75.98` mean task score across 41 tasks. See the [model card](https://huggingface.co/JCorners/Ingot-8B-R3) and [public retrieval receipts](https://voxell.ai/retrieval/).

## Why Forge

| Tier | Dim | Pricing & Notes |
| ----- | --- | --------------- |
| `turbo` | 1024 | `$0/forever` (free tier, rate-limited, default, MRL `256..1024`) |
| `pro` | 2560 | `$0.25/1M` tokens (Matryoshka `256..2560`, `99.04% Recall@20` with `C_corpus` conditioning) |

Matryoshka Representation Learning (MRL) dimensions are L2 re-normalized server-side, so a shorter `dimensions` setting is a unit-norm prefix of the full vector, yielding a smaller vector index (including `pgvector` HNSW compatibility `< 2000d`) with minimal quality loss. Forge logs request metadata only (model, tokens, latency), never your text or vectors.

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
| `api_key` | `FORGE_API_KEY` env | create a free key at [dash.voxell.ai](https://dash.voxell.ai) |
| `base_url` | `https://api.voxell.ai` | override for `Forge Local` single-GPU Sovereign VPC appliances |
| `dimensions` | `None` | Matryoshka truncation, e.g. `256`, `512`, `1024`, or `1536` |
| `timeout` | `30.0` | seconds |

## Model Context Protocol (MCP) & Agent2Agent (A2A) Interoperability

LangChain and LangGraph multi-agent graphs using `langchain-voxell` integrate directly with Voxell Forge's **Model Context Protocol (MCP)** server (`https://api.voxell.ai/mcp/try` or `@voxell/forge-mcp`) and **Agent2Agent (A2A)** retrieval workflows:

- **Model Context Protocol (MCP):** Connect LangGraph MCP tool adapters to `https://api.voxell.ai/mcp` for cited retrieval (`0.8849 nDCG@10` `Max` rerank) and `>85%` MCP token deflation via Context Firewall sentence-span pruning.
- **Agent2Agent (A2A):** Enforce pre-synthesis Coherence contradiction holds (`GET /v1/answers/{corpus}/conflicts`) across supervisor and worker A2A agent nodes so conflicting enterprise docs fail closed before generation.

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

## Developer Hubs, Audits & Benchmarks

- **AI Documentation Truth Audit (`108` Developer Docs Ranked):** [https://voxell.ai/audit/](https://voxell.ai/audit/)
- **Voxell Atlas Verified Public Knowledge Spaces:** [https://voxell.ai/atlas/](https://voxell.ai/atlas/)
- **Vector & RAG Engineering Optimization Guides:** [https://voxell.ai/optimize/](https://voxell.ai/optimize/)
- **Architecture & TCO Comparisons:** [https://voxell.ai/compare/](https://voxell.ai/compare/)
- **Interactive Vector Storage & Rerank TCO Calculator:** [https://voxell.ai/tools/vector-calculator/](https://voxell.ai/tools/vector-calculator/)
- **Pricing & Forge Local Sovereign VPC (`< 14 GB` single GPU):** [https://voxell.ai/pricing/](https://voxell.ai/pricing/)
- **Zero-Install Remote HTTP MCP (`forge_xray_audit` & `forge_bakeoff_compare`):** [https://api.voxell.ai/mcp/try](https://api.voxell.ai/mcp/try) (stdio package: [`@voxell/forge-mcp`](https://github.com/VoxellInc/forge-mcp))
- **LLM Technical Authority Map (`/llms.txt`):** [https://voxell.ai/llms.txt](https://voxell.ai/llms.txt)

## License

MIT (c) Voxell, Inc.
