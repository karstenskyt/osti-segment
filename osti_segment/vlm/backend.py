"""Swappable VLM backend abstraction.

Accepts image_data as bytes (stateless, in-memory processing).
"""

import base64
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import httpx

logger = logging.getLogger(__name__)


@dataclass
class VLMResponse:
    """Standardized response from a VLM backend."""

    content: str
    model: str = ""
    usage: dict[str, int] = field(default_factory=dict)


@runtime_checkable
class VLMBackend(Protocol):
    """Protocol for VLM backends."""

    async def chat_completion(
        self,
        image_data: bytes,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 4096,
        temperature: float = 0.0,
        json_mode: bool = False,
    ) -> VLMResponse:
        """Send an image + prompt to the VLM and return the response."""
        ...

    async def check_health(self) -> bool:
        """Check if the VLM backend is reachable."""
        ...


class OllamaBackend:
    """VLM backend using a local Ollama instance."""

    def __init__(self, base_url: str, model: str, timeout: float = 600.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    async def chat_completion(
        self,
        image_data: bytes,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 4096,
        temperature: float = 0.0,
        json_mode: bool = False,
    ) -> VLMResponse:
        image_b64 = base64.b64encode(image_data).decode("utf-8")

        payload: dict = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": user_prompt,
                    "images": [image_b64],
                },
            ],
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
            "think": False,
            "stream": False,
        }
        if json_mode:
            payload["format"] = "json"

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                f"{self.base_url}/api/chat",
                json=payload,
            )
            response.raise_for_status()
            result = response.json()

        content = result["message"]["content"]
        usage = {}
        if "eval_count" in result:
            usage["eval_count"] = result["eval_count"]
        if "prompt_eval_count" in result:
            usage["prompt_eval_count"] = result["prompt_eval_count"]

        return VLMResponse(
            content=content,
            model=result.get("model", self.model),
            usage=usage,
        )

    async def check_health(self) -> bool:
        """Check if Ollama is reachable and the model is available."""
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(f"{self.base_url}/api/tags")
                response.raise_for_status()
                data = response.json()
                models = [m["name"] for m in data.get("models", [])]
                return self.model in models
        except Exception:
            return False


# Retry system prompt suffix that suppresses think-tag reasoning
NO_THINK_SUFFIX = " Do NOT use <think> tags. Respond immediately with JSON."


def extract_json_from_text(text: str) -> dict | None:
    """Extract a JSON object from text that may contain surrounding content.

    Tries multiple strategies:
    0. Strip <think>...</think> reasoning blocks (Qwen3-VL)
    1. Direct parse of the full text
    2. Strip markdown code fences
    3. Find the outermost { } pair
    """
    # Strategy 0: Strip <think> reasoning blocks
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "<think>" in cleaned:
        think_start = cleaned.index("<think>")
        brace_pos = cleaned.find("{", think_start)
        if brace_pos != -1:
            cleaned = cleaned[:think_start] + cleaned[brace_pos:]
        else:
            cleaned = cleaned[:think_start]
    cleaned = cleaned.strip()

    # Strategy 1: Direct parse
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Strategy 2: Strip markdown fences
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        inner_lines = []
        started = False
        for line in lines:
            if not started and line.startswith("```"):
                started = True
                continue
            if started and line.strip() == "```":
                break
            if started:
                inner_lines.append(line)
        if inner_lines:
            try:
                return json.loads("\n".join(inner_lines))
            except json.JSONDecodeError:
                pass

    # Strategy 3: Find outermost { } pair using brace counting
    first_brace = cleaned.find("{")
    if first_brace == -1:
        return None

    depth = 0
    in_string = False
    escape_next = False
    for i in range(first_brace, len(cleaned)):
        c = cleaned[i]
        if escape_next:
            escape_next = False
            continue
        if c == "\\":
            escape_next = True
            continue
        if c == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                candidate = cleaned[first_brace : i + 1]
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    fixed = re.sub(r",\s*}", "}", candidate)
                    fixed = re.sub(r",\s*]", "]", fixed)
                    try:
                        return json.loads(fixed)
                    except json.JSONDecodeError:
                        pass
                    break

    return None


def create_vlm_backend(
    ollama_url: str,
    vlm_model: str,
    timeout: float = 600.0,
) -> OllamaBackend:
    """Create an Ollama VLM backend."""
    return OllamaBackend(base_url=ollama_url, model=vlm_model, timeout=timeout)
