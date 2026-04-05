# Policy RAG Assistant + Evaluation

This project demonstrates a retrieval-augmented QA workflow over a university policy corpus. It focuses on the mechanics that matter in interviews:
- chunking and ingestion,
- sparse retrieval,
- citation grounding,
- baseline vs RAG comparison,
- artifact generation for evaluation.

## Commands

```powershell
python -m policy_rag_assistant.evaluation
uvicorn policy_rag_assistant.api:app --reload --port 8002
```

## API

### `POST /ask`

Sample request:

```json
{
  "question": "Can students use AI tools on take-home assignments, and what do they need to disclose?",
  "top_k": 4
}
```

### `GET /evaluation`
- Returns the latest offline evaluation report, rebuilding it if needed.

## Outputs

After evaluation, this project writes:
- `policy_rag_assistant/artifacts/rag_index.joblib`
- `policy_rag_assistant/artifacts/eval_report.json`

## What Makes This Portfolio-Ready
- Uses a transparent evaluation loop instead of relying on vibe checks.
- Returns citations and a grounding score to show trustworthiness thinking.
- Keeps the code structured so a hosted embedding model or LLM can be swapped in later.

