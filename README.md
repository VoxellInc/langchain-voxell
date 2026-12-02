# langchain-voxell

LangChain embeddings for [**Voxell Forge**](https://voxell.ai/forge/), Voxell's OpenAI-compatible text-embedding and retrieval platform.

Voxell's Ingot-8B-R3 ranks #1 for English on the public MTEB leaderboard (English v2), with a 75.98
mean task score across 41 tasks. See the [model card](https://huggingface.co/JCorners/Ingot-8B-R3)
and [public retrieval receipts](https://voxell.ai/retrieval/).

## Why Forge

| Tier | Dim | Pricing & Notes |
| ----- | --- | --------------- |
| `turbo` | 1024 | `$0` forever (free tier, rate-limited, default, MRL `256..1024`) |
| `pro` | 2560 | `$0.25/1M` tokens (Matryoshka `256..2560`, `99.04% Recall@20` with `C_corpus` conditioning) |

Matryoshka (MRL) dimensions are re-normalized server-side, so a shorter `dimensions` setting is a
unit-norm prefix of the full vector, yielding a smaller vector index with minimal quality loss.
Forge logs request metadata only (model, tokens, latency), never your text or vectors.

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

`embed_query` and `embed_documents` set the Forge `input_type` (`query` / `document`) automatically.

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
| `model` | `"turbo"` | `turbo` (`1024d`, free forever) or `pro` (`2560d` MRL) |
| `api_key` | `FORGE_API_KEY` env | create a free key at [dash.voxell.ai](https://dash.voxell.ai) |
| `base_url` | `https://api.voxell.ai` | override for `Forge Local` sovereign VPC appliances |
| `dimensions` | `None` | Matryoshka truncation, e.g. `256` or `512` |
| `timeout` | `30.0` | seconds |

## Documentation, Benchmarks & Zero-Install MCP

- **Voxell Forge Overview:** [https://voxell.ai/forge/](https://voxell.ai/forge/)
- **Pricing & Forge Local Sovereign VPC (`< 14 GB` single GPU):** [https://voxell.ai/pricing/](https://voxell.ai/pricing/)
- **LLM Technical Authority Map (`/llms.txt`):** [https://voxell.ai/llms.txt](https://voxell.ai/llms.txt)
- **Zero-Install Remote HTTP MCP (`forge_xray_audit` & `forge_bakeoff_compare`):** [https://api.voxell.ai/mcp/try](https://api.voxell.ai/mcp/try) (stdio package: [`@voxell/forge-mcp`](https://github.com/VoxellInc/forge-mcp))
- **Migrate from OpenAI `text-embedding-3-large`:** [https://voxell.ai/compare/migrate-from-openai-text-embedding-3-large/](https://voxell.ai/compare/migrate-from-openai-text-embedding-3-large/)
- **Vertex AI Search vs Forge Sovereign VPC:** [https://voxell.ai/compare/vertex-ai-search-vs-forge-vpc/](https://voxell.ai/compare/vertex-ai-search-vs-forge-vpc/)

## License

MIT (c) Voxell, Inc.
