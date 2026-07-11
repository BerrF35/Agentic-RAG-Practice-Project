from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Protocol

from .env import load_env_files


Message = dict[str, str]


class LLMClient(Protocol):
    def chat(self, messages: list[Message]) -> str:
        ...


class OpenAICompatibleClient:
    """Raw HTTP client for OpenAI-compatible chat completion APIs."""

    def __init__(
        self,
        base_url: str,
        api_key: str | None,
        model: str,
        temperature: float = 0.0,
        timeout: int = 60,
    ) -> None:
        if not base_url:
            raise ValueError("base_url is required")
        if not model:
            raise ValueError("model is required")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.timeout = timeout

    def chat(self, messages: list[Message]) -> str:
        endpoint = self.base_url
        if not endpoint.endswith("/chat/completions"):
            endpoint = f"{endpoint}/chat/completions"
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"LLM API HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Could not reach LLM API: {exc}") from exc
        return str(data["choices"][0]["message"]["content"])


class OllamaClient:
    """Raw HTTP client for a local Ollama chat endpoint."""

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434",
        temperature: float = 0.0,
        timeout: int = 120,
    ) -> None:
        if not model:
            raise ValueError("model is required")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.timeout = timeout

    def chat(self, messages: list[Message]) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": self.temperature},
        }
        request = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Ollama HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Could not reach Ollama: {exc}") from exc
        return str(data["message"]["content"])


class HeuristicClient:
    """Offline diagnostic client used only for smoke tests.

    It follows the same Thought/Action text protocol as a real model, but it is
    not intended to produce competitive answers on the real evaluation set.
    """

    def chat(self, messages: list[Message]) -> str:
        prompt = messages[-1]["content"]
        question = _extract_question(prompt)
        observations = _extract_observations(prompt)

        if "You must now finish" in prompt:
            return _finish_from_observations(question, observations, forced=True)

        if not observations:
            return (
                "Thought: I need to find the first relevant document for the question.\n"
                f"Action: Search({json.dumps(question)})"
            )

        latest = observations[-1]
        next_query = _next_query_from_observation(question, latest, observations)
        if next_query and len(observations) < 2:
            return (
                "Thought: The latest observation names another entity that should "
                "be checked for the second hop.\n"
                f"Action: Search({json.dumps(next_query)})"
            )

        return _finish_from_observations(question, observations, forced=False)


def build_client(
    provider: str,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    temperature: float = 0.0,
) -> LLMClient:
    load_env_files()
    provider = provider.lower()
    if provider == "heuristic":
        return HeuristicClient()
    if provider == "groq":
        return OpenAICompatibleClient(
            base_url=base_url or "https://api.groq.com/openai/v1",
            api_key=api_key or os.getenv("GROQ_API_KEY"),
            model=model or os.getenv("GROQ_MODEL") or "llama-3.1-8b-instant",
            temperature=temperature,
        )
    if provider == "openai":
        selected_model = model or os.getenv("OPENAI_MODEL")
        if not selected_model:
            raise ValueError("Set --model or OPENAI_MODEL when using --provider openai")
        return OpenAICompatibleClient(
            base_url=base_url or "https://api.openai.com/v1",
            api_key=api_key or os.getenv("OPENAI_API_KEY"),
            model=selected_model,
            temperature=temperature,
        )
    if provider == "openai-compatible":
        selected_base_url = base_url or os.getenv("OPENAI_COMPAT_BASE_URL")
        selected_model = model or os.getenv("OPENAI_COMPAT_MODEL")
        if not selected_base_url:
            raise ValueError(
                "Set --base-url or OPENAI_COMPAT_BASE_URL for openai-compatible"
            )
        if not selected_model:
            raise ValueError("Set --model or OPENAI_COMPAT_MODEL")
        return OpenAICompatibleClient(
            base_url=selected_base_url,
            api_key=api_key or os.getenv("OPENAI_COMPAT_API_KEY"),
            model=selected_model,
            temperature=temperature,
        )
    if provider == "openrouter":
        selected_model = model or os.getenv("OPENROUTER_MODEL")
        if not selected_model:
            raise ValueError("Set --model or OPENROUTER_MODEL when using openrouter")
        return OpenAICompatibleClient(
            base_url=base_url or "https://openrouter.ai/api/v1",
            api_key=api_key or os.getenv("OPENROUTER_API_KEY"),
            model=selected_model,
            temperature=temperature,
        )
    if provider == "ollama":
        selected_model = model or os.getenv("OLLAMA_MODEL") or "llama3.1"
        return OllamaClient(
            model=selected_model,
            base_url=base_url
            or os.getenv("OLLAMA_BASE_URL")
            or os.getenv("OLLAMA_HOST")
            or "http://localhost:11434",
            temperature=temperature,
        )
    raise ValueError(f"Unknown provider: {provider}")


def _extract_question(prompt: str) -> str:
    match = re.search(r"Question:\s*(.*?)(?:\n\n|$)", prompt, re.DOTALL)
    return match.group(1).strip() if match else ""


def _extract_observations(prompt: str) -> list[str]:
    return [
        match.group(1).strip()
        for match in re.finditer(
            r"Observation:\n(.*?)(?=\n\nThought:|\n\nThe search budget|\Z)",
            prompt,
            re.DOTALL,
        )
    ]


def _next_query_from_observation(
    question: str, observation: str, observations: list[str]
) -> str | None:
    born_match = re.search(
        r"born in ([A-Z][A-Za-z .'-]+?)(?:\.|,|;|\n|$)",
        observation,
    )
    if born_match:
        return born_match.group(1).strip(" .")
    protagonist_of_match = re.search(
        r"protagonist of ([A-Z][A-Za-z0-9 :'-]+?)(?:\.|,|;|\n|$)",
        observation,
    )
    if protagonist_of_match:
        return f"{protagonist_of_match.group(1).strip()} writer"
    protagonist_match = re.search(
        r"([A-Z][A-Za-z0-9 :'-]+?) (?:features|has).*?protagonist",
        observation,
    )
    if protagonist_match:
        return f"{protagonist_match.group(1).strip()} writer"
    title_match = re.search(r"Title:\s*(.+)", observation)
    if title_match and title_match.group(1).lower() not in question.lower():
        return title_match.group(1).strip()
    return None


def _finish_from_observations(
    question: str, observations: list[str], forced: bool = False
) -> str:
    combined = "\n".join(observations)
    answer = _extract_simple_answer(question, combined)
    if not answer:
        answer = "I was not able to find enough information to answer confidently."
    elif forced:
        answer = (
            f"{answer}. I was not able to find enough information within the "
            "search budget to verify further."
        )
    return f"Thought: I should finish with the best answer supported by the observations.\nAction: Finish({json.dumps(answer)})"


def _extract_simple_answer(question: str, text: str) -> str:
    patterns = [
        r"(?:city|place) in (?:the )?([A-Z][A-Za-z '-]+?)(?:\.|,|;|\n|$)",
        r"(?:country is|nation is) (?:the )?([A-Z][A-Za-z '-]+?)(?:\.|,|;|\n|$)",
        r"(?:written by|wrote|author is) ([A-Z][A-Za-z '-]+?)(?:\.|,|;|\n|$)",
        r"(?:created by|founded by) ([A-Z][A-Za-z '-]+?)(?:\.|,|;|\n|$)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(1).strip(" .")
    title_matches = re.findall(r"Title:\s*(.+)", text)
    if "who" in question.lower() and title_matches:
        return title_matches[-1].strip()
    return ""
