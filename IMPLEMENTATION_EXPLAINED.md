# Implementation Explained

This document teaches how the project works and why each design choice exists. It is written for a reader who did not build the project.

## 1. Assignment Boundary

The assignment is not to build normal RAG. Normal RAG often retrieves several documents once and then asks the model to answer. This project requires agentic RAG: the model must repeatedly decide whether to search again or finish.

The required loop is:

```text
Thought -> Action -> Observation -> ... -> Finish
```

The code must be built from scratch. The implementation therefore does not use LangChain, LangGraph, LlamaIndex, LlamaHub, CrewAI, Haystack, AutoGPT, or any prebuilt agent, retriever, chain, graph, or RAG framework.

Only raw LLM API calls and hand-written Python are used for the included workflow.

## 2. Module Map

### `agentic_rag/schema.py`

This file defines the shared data objects:

- `Document`: one candidate context document for one question.
- `QuestionExample`: one dataset row with question, documents, optional answer, and optional supporting titles.
- `SearchHit`: one ranked retriever result.
- `ParsedAction`: the structured version of a model action.
- `AgentStep`: one step in a trajectory.
- `Trajectory`: the complete result for one question.

These classes keep the rest of the code explicit. The agent does not receive the whole raw row; it receives only the question and a search tool built from the row's documents.

### `agentic_rag/text.py`

This file contains small text utilities:

- tokenization for TF-IDF
- answer normalization for Exact Match
- title normalization for retrieval recall
- flattening nested sentence lists from the dataset

The tokenizer is intentionally simple and local so retrieval behavior is easy to inspect.

### `agentic_rag/data.py`

This file loads `.csv`, `.tsv`, `.json`, `.jsonl`, and `.ndjson` datasets. It converts every row into a `QuestionExample`.

It supports the included `val_data.csv`, where the context and supporting facts are stored as strings that look like pandas/numpy output:

```text
{'title': array([...], dtype=object), 'sentences': array([...], dtype=object)}
```

The parser extracts titles and sentence groups from that shape without importing pandas or numpy.

Important privacy rule: `supporting_facts` and `answer` are stored for evaluation only. They are never passed to the model prompt.

### `agentic_rag/retriever.py`

This file implements TF-IDF and cosine similarity from scratch.

For each question, the retriever receives only that question's documents. It does not build one global index across the whole dataset. This follows the assignment rule that each question has its own closed search universe.

### `agentic_rag/tools.py`

This file implements a minimal manual tool registry. The registry maps a tool name to a Python function.

For this assignment, the only registered tool is:

```text
Search(query)
```

`Search` calls the current question's TF-IDF retriever and returns a `ToolResult` containing only the top-1 document.

### `agentic_rag/agent.py`

This file implements the manual ReAct loop. It builds prompts, calls the LLM, parses actions, executes Search, appends observations, enforces the search budget, and stops on Finish.

The loop is not delegated to any framework.

### `agentic_rag/llm.py`

This file contains raw HTTP clients for LLM providers:

- Groq through an OpenAI-compatible endpoint
- OpenAI through an OpenAI-compatible endpoint
- OpenRouter through an OpenAI-compatible endpoint
- any custom OpenAI-compatible endpoint
- local Ollama

It also contains `HeuristicClient`, an offline diagnostic client used only for smoke tests. It is not meant for official results.

### `agentic_rag/env.py`

This file loads `.env` files without adding a dependency. Existing system environment variables take priority over `.env` values.

### `agentic_rag/evaluate.py`

This file runs the agent over examples and writes:

- `trajectories.txt`
- `results.csv`
- `metrics.txt`
- `predictions.jsonl`

It also computes the required aggregate metrics.

### `agentic_rag/__main__.py`

This file is the command-line entry point used by:

```text
python -m agentic_rag
```

It parses arguments, loads the dataset, creates the selected LLM client, creates the agent, runs evaluation, and prints a short summary.

## 3. How TF-IDF Works Here

TF-IDF means term frequency multiplied by inverse document frequency.

Term frequency measures how often a word appears in a document. In this project, counts are normalized by the total number of tokens in that document.

Inverse document frequency makes common words less important and rare words more important. The formula used is:

```text
idf(term) = log((1 + number_of_documents) / (1 + document_frequency(term))) + 1
```

The `+1` smoothing prevents division-by-zero problems and keeps every seen term usable.

For each document:

1. Combine title and paragraph text.
2. Tokenize into lowercase word-like tokens.
3. Count tokens.
4. Compute TF-IDF weights.
5. Store the sparse vector and its L2 norm.

For each query:

1. Tokenize the query the same way.
2. Use the current question's IDF values.
3. Build a sparse query vector.
4. Compare the query vector with every document vector by cosine similarity.
5. Sort by score.

Cosine similarity is:

```text
dot(query, document) / (norm(query) * norm(document))
```

The highest score is the most similar document under the TF-IDF representation.

## 4. Why TF-IDF Is Built Separately Per Question

The assignment says each question's `context` field is the entire searchable universe for that question. Therefore, the retriever must not search over other questions or an outside corpus.

`ReActAgent.answer()` calls `build_search_registry(example.documents)`, which creates a new `TfidfRetriever` for only that example. This keeps retrieval isolated per question.

## 5. Why Search Is Top-1

The assignment explicitly requires:

```text
Search(query) -> returns the single top-ranked document
```

Returning top-3 would turn the system closer to standard RAG and would give the model too much context in one step. Top-1 forces the agent to perform multi-hop behavior by issuing another query when it needs another fact.

The code exposes `TfidfRetriever.rank()` for debugging, but the actual `Search` tool calls `retriever.search(query)`, which returns only one `SearchHit`.

## 6. Why ReAct Is Required

The assignment requires a loop where the model alternates between reasoning and actions. This is why the prompt asks for:

```text
Thought: <brief reasoning>
Action: Search("query")
```

or:

```text
Thought: <brief reasoning>
Action: Finish("answer")
```

The model decides the next query from the original question and the observations seen so far. The code does not hard-code exactly two searches or exactly three searches. The model can finish early if it has enough evidence, or search again if it needs another hop.

## 7. Why Supporting Facts Are Hidden

`supporting_facts` identifies which documents are gold evidence. If the model saw this field, retrieval would no longer be tested. The model could simply use the labels instead of searching.

The code keeps `supporting_facts` inside `QuestionExample.supporting_titles` and uses it only in `evaluate.py` after the trajectory is complete. It is never included in `agent.py` prompts.

## 8. Why Answers Are Hidden

The `answer` column is the gold answer used to score Exact Match. If the model saw it, the task would be invalid.

The code stores `answer` in `QuestionExample.answer`, but `ReActAgent.answer()` passes only `example.question` and `example.documents` into the tool registry and prompt construction. The answer is used only after prediction to compute metrics.

## 9. How The Parser Works

The parser is in `agentic_rag/agent.py`.

It searches raw model text for an `Action:` line. The action name must be `Search` or `Finish`. The parser then reads the parenthesized argument:

```text
Action: Search("query")
Action: Finish("answer")
```

The parenthesis reader handles quotes and nested parentheses. After the argument is extracted, `_clean_argument` removes surrounding quotes and returns a plain string.

Malformed outputs do not crash the run. They are logged as parser errors, and the agent receives a parser-error observation so it can try to produce a valid action next.

## 10. How The Tool Registry Works

`ToolRegistry` is a small dictionary-like class that maps names to callables.

For each question:

1. Build a TF-IDF retriever over that question's documents.
2. Create a new `ToolRegistry`.
3. Register `Search`.
4. When the parser returns `Search(query)`, call the registered Python function.

This is intentionally simple because the assignment asks for a hand-built registry, not a framework abstraction.

## 11. How The Loop Guard Works

There are two guards.

Search budget guard:

- `max_searches` defaults to 4.
- The agent constructor rejects any value above 4.
- The CLI also rejects `--max-searches` above 4.
- If the budget is exhausted, the next model call is forced to produce `Finish(answer)`.
- If evidence is incomplete, the answer must mention insufficient information.

Turn guard:

- `max_turns` defaults to 10.
- This prevents infinite loops caused by malformed outputs or repeated non-finishing behavior.
- If the turn guard is reached, the agent returns a safe insufficient-information answer.

## 12. What The Model Receives

The model receives:

- system instructions
- the question
- remaining Search budget
- previous parsed thoughts/actions
- observations returned by code
- parser-error observations if needed

The model does not receive:

- the full 10-document context
- `supporting_facts`
- `answer`
- documents from other questions
- web results or external corpora

## 13. How Retrieval Recall Is Computed

For each question:

1. Collect every title retrieved by Search during the trajectory.
2. Normalize those titles by lowercasing and collapsing whitespace.
3. Parse and normalize gold titles from `supporting_facts`.
4. Mark the question as successful if any retrieved title appears in the gold title set.

The final retrieval recall is:

```text
questions_with_at_least_one_gold_retrieved / total_questions_with_gold_supporting_facts
```

## 14. How Exact Match Is Computed

Exact Match compares the predicted answer with the gold answer after normalization.

Normalization:

1. Lowercase.
2. Remove punctuation.
3. Remove articles: `a`, `an`, `the`.
4. Collapse whitespace.

If the normalized strings are equal, EM for that question is 1. Otherwise it is 0.

## 15. How Premature Stops Are Computed

This metric considers only incorrect answers.

For each incorrect answer:

- If no gold supporting document was retrieved, the error is counted as a premature stop or retrieval failure.
- If a gold supporting document was retrieved, the error is counted as a reasoning failure.

The two fractions are reported over the incorrect-answer count.

## 16. Output Design

`trajectories.txt` is detailed because the assignment requires every Thought, Action, and Observation to be logged. It also logs raw model output and parser errors so failures can be diagnosed.

`results.csv` is tabular so it is easy to inspect per-question behavior.

`metrics.txt` gives the four required aggregate metrics.

`predictions.jsonl` is useful for hidden-test submission-style outputs because hidden tests may not include gold labels.

## 17. Design Decisions Linked To Requirements

- Manual TF-IDF was chosen to make retrieval transparent and avoid prebuilt retrievers.
- Top-1 Search was used because the assignment explicitly forbids top-k context dumping.
- A per-question retriever was used because each row has its own closed document pool.
- Raw HTTP LLM calls were used to avoid hidden framework wrappers.
- `.env` loading was implemented manually to avoid adding configuration dependencies.
- The agent accepts provider/model settings, but the architecture stays the same for every provider.
- The offline heuristic provider exists only to prove the code path works without a key; it is not the official evaluation model.

## 18. What To Improve With More Time

The optional stretch goals would be reasonable only after the core system is working:

1. Add a self-verification step before `Finish`, while still respecting the 4-search-call budget.
2. Add an embedding retriever comparison as a separate experiment, not a replacement for required TF-IDF.
3. Add more tests for malformed model outputs and unusual dataset formatting.
4. Tune prompts with examples from the provided validation set, without exposing gold answers or supporting facts to the model.