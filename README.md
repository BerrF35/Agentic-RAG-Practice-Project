# Agentic RAG From Scratch

This project is a from-scratch implementation of the Agentic RAG practice assignment for multi-hop question answering. It answers each question by searching only inside that question's provided context documents, then reasoning over the retrieved observations in a manual ReAct loop.

The implementation intentionally avoids LangChain, LangGraph, LlamaIndex, LlamaHub, CrewAI, Haystack, AutoGPT, and any prebuilt agent, retriever, chain, graph, or RAG framework.

## Assignment Objective

Build an agentic RAG system that can answer multi-hop questions over a small per-question document pool. The system must show, in code, how retrieval, tool use, action parsing, and the Thought -> Action -> Observation -> Finish loop work.

The key assignment requirements are:

- Build the retriever yourself.
- Build the tool registry yourself.
- Build the ReAct loop yourself.
- Parse model actions yourself.
- Use only the 10 context documents supplied for the current question.
- Do not show the full 10-document context to the model.
- Do not show `supporting_facts` or `answer` to the model.
- Use `Search(query)` as a top-1 tool only.
- Limit each question to at most 4 search calls.
- Log full trajectories and compute the required metrics.

## Architecture Overview

The system has two layers.

1. Retriever layer

   For each question, the code builds a fresh TF-IDF index over that question's context documents only. A query is vectorized with the same vocabulary and ranked by cosine similarity. `Search(query)` returns only the single highest-ranked document.

2. Agent layer

   The agent asks the LLM for exactly one next action at a time:

   ```text
   Thought: <reasoning>
   Action: Search("query")
   ```

   or:

   ```text
   Thought: <reasoning>
   Action: Finish("answer")
   ```

   Python code parses the action. If the action is `Search`, Python calls the retriever and inserts the returned document as an observation. If the action is `Finish`, the run stops and the answer is saved.

## Folder Structure

```text
agentic_rag/
  __init__.py
  __main__.py
  agent.py
  data.py
  env.py
  evaluate.py
  llm.py
  retriever.py
  schema.py
  text.py
  tools.py
examples/
  sample_eval.jsonl
runs/
  .gitkeep
Project1 Details.pdf
val_data.csv
README.md
RUN_FIRST.md
IMPLEMENTATION_EXPLAINED.md
PROJECT_DOS_AND_DONTS.md
FINAL_AUDIT.md
requirements.txt
.env.example
.gitignore
```

## Python Version

Use Python 3.10 or newer. Python 3.11 is recommended.

## Installation

From the project root:

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On macOS/Linux:

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The project uses only the Python standard library for the included CSV/JSON/JSONL/TSV workflows. `requirements.txt` is intentionally minimal.

## GitHub Publishing Target

This project is prepared for publication at:

```text
https://github.com/BerrF35/Agentic-RAG-Practice-Project
```

If the folder is not already a Git repository, initialize and push it with:

```powershell
git init
git branch -M main
git add .
git commit -m "Initial release: From-scratch Agentic RAG Practice Project"
git remote add origin https://github.com/BerrF35/Agentic-RAG-Practice-Project.git
git push -u origin main
```

If the remote already exists locally, check it first with `git remote -v` and update it only if needed.

## Setting API Keys

Copy `.env.example` to `.env` and fill only the provider you plan to use.

```powershell
Copy-Item .env.example .env
```

The program automatically reads `.env` if it exists. Real keys must stay in `.env`; do not put them in source files.

Supported variables:

```text
GROQ_API_KEY=
GROQ_MODEL=
OPENAI_API_KEY=
OPENAI_MODEL=
OPENAI_COMPAT_BASE_URL=
OPENAI_COMPAT_API_KEY=
OPENAI_COMPAT_MODEL=
OPENROUTER_API_KEY=
OPENROUTER_MODEL=
OLLAMA_HOST=
OLLAMA_MODEL=
```

## Running The Smoke Test

The smoke test uses a tiny local example and the offline diagnostic provider. It verifies the loop, parser, retriever, evaluator, and output files without needing an API key.

```powershell
python -m agentic_rag --dataset examples\sample_eval.jsonl --output runs\smoke --provider heuristic
```

Expected result: the command finishes and writes output files under `runs/smoke`.

## Running Validation

Use a real LLM provider for official answer quality. The offline `heuristic` provider is only for debugging.

```powershell
python -m agentic_rag --dataset val_data.csv --output runs\validation --provider openrouter
```

If you do not have an API key yet, this diagnostic command will still exercise the full pipeline, but its answer quality should not be reported as official:

```powershell
python -m agentic_rag --dataset val_data.csv --output runs\validation_debug --provider heuristic
```

## Running With Groq

Set `.env`:

```text
GROQ_API_KEY=
GROQ_MODEL=llama-3.1-8b-instant
```

Run:

```powershell
python -m agentic_rag --dataset val_data.csv --output runs\groq_validation --provider groq
```

## Running With OpenRouter

Set `.env`:

```text
OPENROUTER_API_KEY=
OPENROUTER_MODEL=openai/gpt-oss-120b:free
```

Run:

```powershell
python -m agentic_rag --dataset val_data.csv --output runs\openrouter_validation --provider openrouter
```

OpenRouter model availability can change. If a model is unavailable, choose another chat model from OpenRouter and update `OPENROUTER_MODEL`.

## Running With Ollama

Install and start Ollama separately, then pull a chat model. Example:

```powershell
ollama pull llama3.1
```

Set `.env`:

```text
OLLAMA_HOST=http://localhost:11434
OLLAMA_MODEL=llama3.1
```

Run:

```powershell
python -m agentic_rag --dataset val_data.csv --output runs\ollama_validation --provider ollama
```

## Output Files

Every run writes these files to the selected output folder:

- `trajectories.txt`: full per-question log with raw model output, parsed thought, parsed action, observation, retrieved title, and retriever score.
- `results.csv`: per-question results with expected answer, predicted answer, exact-match flag, retrieved titles, gold titles, retrieval-recall flag, search calls, and guard flags.
- `metrics.txt`: required aggregate metrics.
- `predictions.jsonl`: compact prediction file with id, question, answer, and search-call count.

## Required Metrics

The evaluator computes:

- Exact Match: normalized predicted answer equals normalized gold answer.
- Retrieval recall: at least one gold supporting document title was retrieved at any time in the trajectory.
- Average steps-to-answer: mean number of `Search` calls before `Finish`.
- Premature-stop split: among incorrect answers, the fraction with no retrieved gold document versus the fraction that retrieved a gold document.

If a hidden test set has no `answer` or `supporting_facts`, gold-dependent metrics are shown as `N/A`, but predictions and trajectories are still produced.

## Expected Dataset Format

The required columns are:

- `question`
- `context`

Optional evaluation columns are:

- `supporting_facts`
- `answer`
- `id`, `_id`, `qid`, or `question_id`

The included `val_data.csv` stores context in a pandas/numpy-like string format:

```text
{'title': array([...], dtype=object), 'sentences': array([...], dtype=object)}
```

The loader supports that format and standard HotpotQA-style JSON-like context values such as:

```json
[["Title A", ["Sentence one.", "Sentence two."]], ["Title B", ["Sentence."]]]
```

Supported dataset file types are `.csv`, `.tsv`, `.json`, `.jsonl`, and `.ndjson`.

## Troubleshooting

### `No examples found`

Check that the dataset path is correct and that the file contains rows.

### `Row 0 is missing a question column`

The dataset must have a `question` column or one of the accepted alternatives such as `query`.

### `Row 0 is missing a context/documents column`

The dataset must have a `context` column or one of the accepted alternatives such as `documents`.

### `--max-searches must be between 0 and 4`

The assignment allows at most 4 search calls per question. Use the default or pass a value from 0 to 4.

### API authentication error

Check that `.env` exists, the key name is correct, and the provider selected in `--provider` matches the key you configured.

### OpenRouter model error

The chosen model may not be available. Update `OPENROUTER_MODEL` to a valid chat model from OpenRouter.

### Ollama connection error

Make sure Ollama is running and `OLLAMA_HOST` points to the correct local server, usually `http://localhost:11434`.

## FAQ

### Does the model see all 10 documents?

No. The model sees only the question and observations returned by `Search`. `Search` returns one document per call.

### Does the model see `supporting_facts`?

No. `supporting_facts` is used only by evaluation to compute retrieval recall.

### Does the model see `answer`?

No. `answer` is used only by evaluation to compute Exact Match.

### Why not return top-3 documents?

The assignment explicitly requires top-1 search. Multi-hop behavior should come from repeated agent-generated searches, not from dumping several documents into one prompt.

### Can I use LangChain or LangGraph just for convenience?

No. The assignment forbids prebuilt agent loops, retrievers, chains, and RAG frameworks.

### Is the `heuristic` provider official?

No. It is only a local diagnostic mode to verify that the code runs without an API key. Use a real LLM provider for official results.