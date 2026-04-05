from __future__ import annotations

import importlib.util
import unittest


HAS_DEPS = all(
    importlib.util.find_spec(module_name)
    for module_name in ["sklearn", "joblib", "pydantic"]
)


@unittest.skipUnless(HAS_DEPS, "Requires portfolio dependencies from requirements.txt")
class PolicyRagAssistantTests(unittest.TestCase):
    def test_retrieval_returns_ranked_chunks(self) -> None:
        from policy_rag_assistant.retrieval import retrieve

        results = retrieve(
            "What attendance threshold triggers academic review?",
            top_k=3,
            force_rebuild=True,
            persist=False,
        )
        self.assertEqual(len(results), 3)
        self.assertGreaterEqual(results[0].score, results[-1].score)

    def test_rag_answer_returns_citations(self) -> None:
        from policy_rag_assistant.answering import answer_with_rag

        answer = answer_with_rag(
            "Can students use AI tools on take-home assignments?",
            force_rebuild=True,
            persist=False,
        )
        self.assertTrue(answer["answer"])
        self.assertTrue(answer["citations"])


if __name__ == "__main__":
    unittest.main()
