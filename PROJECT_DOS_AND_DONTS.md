# Project Do And Do Not Checklist

This file is the audit checklist for the Agentic RAG project. It is aligned with the original project specification and the implementation in this repository.

## Must Do

- Build the agentic RAG loop from scratch in project code.
- Use a clear ReAct-style loop: `Thought -> Action -> Observation -> ... -> Finish`.
- Implement action parsing yourself from raw model text.
- Implement a local tool registry yourself.
- Implement the retriever yourself using TF-IDF and cosine similarity.
- Build a separate retriever for each question over only that question's 10 candidate context documents.
- Expose retrieval through `Search(query)`.
- Return only the single top-ranked document from each `Search(query)` call.
- Let the agent generate each search query based on the original question and previous observations.
- Allow the agent to stop when it decides it has enough evidence.
- Enforce a maximum of 4 search calls per question.
- Add a loop guard so malformed outputs or repeated searches cannot run forever.
- If search budget is exhausted, force a best-effort `Finish(answer)` and mention insufficient information if evidence is incomplete.
- Log every raw model output, parsed thought, parsed action, observation, retrieved title, and retriever score.
- Save complete trajectories to a `.txt` file.
- Save a per-question results table to `.csv`.
- Compute normalized Exact Match against the `answer` column when gold answers are available.
- Compute retrieval recall using `supporting_facts` only during evaluation.
- Compute average number of search calls before finish.
- Split incorrect answers into cases with no retrieved gold document versus cases that retrieved a gold document.
- Keep hidden-test compatibility: the runner must still work when only `question` and `context` are available.
- Use raw LLM API calls only: Groq, OpenAI, OpenRouter/OpenAI-compatible APIs, or local Ollama are acceptable.
- Keep API keys in environment variables or command-line arguments, never inside source files.
- Use OpenRouter only as a raw OpenAI-compatible API/model option, not as a framework.
- Understand TF-IDF, cosine similarity, RAG, grounding, ReAct, and agent limits before changing the implementation.

## Must Not Do

- Do not use LangChain.
- Do not use LlamaIndex.
- Do not use LlamaHub.
- Do not use CrewAI.
- Do not use AutoGPT.
- Do not use Haystack.
- Do not use LangGraph or any other library that provides a pre-built agent loop, retriever, chain, graph, or RAG pipeline.
- Do not collapse the system into one normal RAG call that retrieves top-k once and answers.
- Do not retrieve top-3 or top-k for the agent; the required tool returns top-1 only.
- Do not feed all 10 context documents to the LLM.
- Do not expose `supporting_facts` to the agent.
- Do not expose the gold `answer` to the agent.
- Do not use the internet or an external corpus to answer dataset questions.
- Do not use the model's training knowledge as evidence.
- Do not hard-code the agent to always take exactly N search steps.
- Do not crash when the model output is malformed.
- Do not crash when the step budget is exhausted.
- Do not count sentence ids from `supporting_facts` as document titles.
- Do not report official answer-quality metrics from the offline heuristic provider.
- Do not commit API keys, provider secrets, or hidden-test answers.

## Current Implementation Status

- The code in `agentic_rag/` follows the scratch-built requirement.
- `val_data.csv` parses into 20 examples with 10 context documents each.
- The evaluator extracts supporting titles from the provided `supporting_facts` title arrays.
- OpenRouter is supported through a raw OpenAI-compatible HTTP client.
- The offline `heuristic` provider is only a diagnostic smoke-test tool. It verifies the loop and file outputs but should not be used for final ranking.

## Recommended Official Run Shape

Use a real model provider for official results. For OpenRouter:

```powershell
$env:OPENROUTER_API_KEY = "your_key"
$env:OPENROUTER_MODEL = "openai/gpt-oss-120b:free"
python -m agentic_rag --dataset val_data.csv --output runs\openrouter_eval --provider openrouter
```

Useful OpenRouter free-tier model examples at the time this project was prepared:

- `nvidia/nemotron-3-ultra-550b-a55b:free`
- `nvidia/nemotron-3-super-120b-a12b:free`
- `openai/gpt-oss-120b:free`
- `poolside/laguna-m.1:free`

Model availability can change over time, so check OpenRouter before the final run.
