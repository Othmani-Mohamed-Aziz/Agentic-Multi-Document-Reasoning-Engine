"""LLM construction and output parsing shared by every pipeline."""
from __future__ import annotations

import json
from typing import Any


def build_llm(cfg: dict, *, json_mode: bool = False, max_tokens: int | None = None):
    """Create the chat model described by ``cfg["llm"]``.

    ``json_mode`` constrains Ollama to emit valid JSON. Other providers rely on
    the prompt plus :func:`parse_json_object`.
    """
    llm_cfg = cfg.get("llm", {})
    provider = llm_cfg.get("provider", "ollama")
    model = llm_cfg.get("model", "mistral")
    temperature = llm_cfg.get("temperature", 0.0)
    max_tokens = max_tokens or llm_cfg.get("max_tokens", 1024)

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=model,
            base_url=llm_cfg.get("base_url", "http://localhost:11434"),
            temperature=temperature,
            num_predict=max_tokens,
            num_ctx=llm_cfg.get("num_ctx", 8192),
            format="json" if json_mode else None,
        )
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model, temperature=temperature, max_tokens=max_tokens)
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=model, temperature=temperature, max_tokens=max_tokens)
    raise ValueError(f"Unknown LLM provider: {provider}")


def parse_json_object(text: str) -> dict[str, Any]:
    """Return the first JSON object in ``text``, ignoring prose or code fences."""
    decoder = json.JSONDecoder()
    pos = text.find("{")
    while pos != -1:
        try:
            value, _ = decoder.raw_decode(text, pos)
        except json.JSONDecodeError:
            pos = text.find("{", pos + 1)
            continue
        return value
    raise ValueError(f"No JSON object in model output: {text[:120]!r}")
