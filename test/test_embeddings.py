"""Tests for langchain-forge.

Shape tests run with no network. Live tests run only when FORGE_API_KEY is set
(against api.voxell.ai). Run: python -m unittest discover -s test
"""
import os
import unittest

from langchain_voxell import ForgeEmbeddings

LIVE = os.environ.get("FORGE_API_KEY")

DIMS = {"turbo": 1024, "pro": 2560, "ultra": 4096}


class ShapeTests(unittest.TestCase):
    def test_missing_key_raises(self):
        # With no api_key arg and no env var, construction must fail closed.
        env_key = os.environ.pop("FORGE_API_KEY", None)
        try:
            with self.assertRaises(ValueError):
                ForgeEmbeddings(model="turbo")
        finally:
            if env_key is not None:
                os.environ["FORGE_API_KEY"] = env_key

    def test_body_and_headers(self):
        e = ForgeEmbeddings(model="pro", api_key="test-key", dimensions=256)
        body = e._body(["a", "b"], "document")
        self.assertEqual(body["texts"], ["a", "b"])
        self.assertEqual(body["model"], "pro")
        self.assertEqual(body["input_type"], "document")
        self.assertEqual(body["dim"], 256)
        self.assertEqual(e._url, "https://api.voxell.ai/v1/embed")
        self.assertEqual(e._headers["Authorization"], "Bearer test-key")
        self.assertTrue(e._headers["User-Agent"].startswith("langchain-voxell/"))

    def test_no_dim_omits_field(self):
        e = ForgeEmbeddings(model="turbo", api_key="test-key")
        self.assertNotIn("dim", e._body(["x"], "query"))

    def test_empty_input_short_circuits(self):
        e = ForgeEmbeddings(model="turbo", api_key="test-key")
        self.assertEqual(e.embed_documents([]), [])


@unittest.skipUnless(LIVE, "FORGE_API_KEY not set — skipping live tests")
class LiveTests(unittest.TestCase):
    def test_embed_documents_dims_per_tier(self):
        for tier, dim in DIMS.items():
            e = ForgeEmbeddings(model=tier)
            vecs = e.embed_documents(["hello", "world"])
            self.assertEqual(len(vecs), 2)
            self.assertEqual(len(vecs[0]), dim, f"{tier} doc dim")
            self.assertEqual(len(vecs[1]), dim)

    def test_embed_query_dim(self):
        e = ForgeEmbeddings(model="turbo")
        v = e.embed_query("a search query")
        self.assertEqual(len(v), DIMS["turbo"])

    def test_matryoshka_truncation(self):
        e = ForgeEmbeddings(model="turbo", dimensions=256)
        v = e.embed_query("truncate me")
        self.assertEqual(len(v), 256)


@unittest.skipUnless(LIVE, "FORGE_API_KEY not set — skipping live tests")
class LiveAsyncTests(unittest.IsolatedAsyncioTestCase):
    async def test_aembed_documents(self):
        e = ForgeEmbeddings(model="pro")
        vecs = await e.aembed_documents(["alpha", "beta"])
        self.assertEqual(len(vecs), 2)
        self.assertEqual(len(vecs[0]), DIMS["pro"])

    async def test_aembed_query(self):
        e = ForgeEmbeddings(model="turbo")
        v = await e.aembed_query("async query")
        self.assertEqual(len(v), DIMS["turbo"])


if __name__ == "__main__":
    unittest.main()
