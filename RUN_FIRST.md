# Run First Guide

This guide assumes you have never run this project before.

## 1. Install Python

Install Python 3.10 or newer from:

```text
https://www.python.org/downloads/
```

During installation on Windows, enable the option that adds Python to PATH.

Check the version:

```powershell
python --version
```

If that does not work on macOS/Linux, try:

```bash
python3 --version
```

## 2. Open A Terminal

Windows:

```text
Open PowerShell in the project folder.
```

macOS/Linux:

```text
Open Terminal in the project folder.
```

## 3. Navigate To The Folder

If your terminal is not already in the project folder, run a command like this with your own path:

```powershell
cd path\to\agentic-rag-project
```

macOS/Linux:

```bash
cd path/to/agentic-rag-project
```

You are in the right place if this command shows `README.md` and the `agentic_rag` folder:

```powershell
Get-ChildItem
```

macOS/Linux:

```bash
ls
```

## 4. Create A Virtual Environment

Windows PowerShell:

```powershell
python -m venv .venv
```

macOS/Linux:

```bash
python3 -m venv .venv
```

## 5. Activate The Virtual Environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run this once in the same terminal, then try activation again:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

macOS/Linux:

```bash
source .venv/bin/activate
```

When activation works, your prompt usually starts with `(.venv)`.

## 6. Install Requirements

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The included workflow uses only the Python standard library, so this should complete quickly.

## 7. Configure An API Key

Copy the example environment file:

Windows:

```powershell
Copy-Item .env.example .env
```

macOS/Linux:

```bash
cp .env.example .env
```

Open `.env` in a text editor and fill in one provider.

For OpenRouter:

```text
OPENROUTER_API_KEY=
OPENROUTER_MODEL=openai/gpt-oss-120b:free
```

For Groq:

```text
GROQ_API_KEY=
GROQ_MODEL=llama-3.1-8b-instant
```

For Ollama:

```text
OLLAMA_HOST=http://localhost:11434
OLLAMA_MODEL=llama3.1
```

Do not put real API keys in source code.

## 8. Run The Smoke Test

This uses the offline diagnostic provider and does not need an API key:

```powershell
python -m agentic_rag --dataset examples\sample_eval.jsonl --output runs\smoke --provider heuristic
```

macOS/Linux:

```bash
python -m agentic_rag --dataset examples/sample_eval.jsonl --output runs/smoke --provider heuristic
```

You should see a message saying that questions were processed and outputs were written.

## 9. Run Validation

For official-quality answers, use a real provider. Example with OpenRouter:

Windows:

```powershell
python -m agentic_rag --dataset val_data.csv --output runs\openrouter_validation --provider openrouter
```

macOS/Linux:

```bash
python -m agentic_rag --dataset val_data.csv --output runs/openrouter_validation --provider openrouter
```

For a no-key diagnostic validation run:

```powershell
python -m agentic_rag --dataset val_data.csv --output runs\validation_debug --provider heuristic
```

Do not report heuristic answer quality as official model performance.

## 10. Run With OpenRouter

1. Create an OpenRouter API key.
2. Put it in `.env`.
3. Set an OpenRouter chat model.
4. Run:

```powershell
python -m agentic_rag --dataset val_data.csv --output runs\openrouter_validation --provider openrouter
```

If the model fails, choose a currently available OpenRouter model and update `OPENROUTER_MODEL`.

## 11. Understand Generated Outputs

Open the output folder you passed to `--output`.

You will see:

```text
trajectories.txt
results.csv
metrics.txt
predictions.jsonl
```

`trajectories.txt` shows every Thought, Action, and Observation.

`results.csv` shows per-question predictions, gold answers, retrieved documents, and metric flags.

`metrics.txt` shows Exact Match, retrieval recall, average search steps, and incorrect-answer error split.

`predictions.jsonl` is a compact answer file that can be useful for hidden-test style outputs.

## GitHub Target

This folder is ready to publish to:

`	ext
https://github.com/BerrF35/Agentic-RAG-Practice-Project
` 

## Most Common Command

After setup, the most common official run is:

```powershell
python -m agentic_rag --dataset val_data.csv --output runs\openrouter_validation --provider openrouter
```