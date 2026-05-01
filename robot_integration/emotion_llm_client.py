from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import requests


@dataclass
class EmotionLLMClient:
    base_url: str = "http://127.0.0.1:8000"
    timeout: float = 120.0

    def chat(
        self,
        text: str,
        *,
        history: list[dict[str, str]] | None = None,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
    ) -> str:
        messages = list(history or [])
        messages.append({"role": "user", "content": text})
        payload: dict[str, Any] = {
            "messages": messages,
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "enable_thinking": False,
        }
        response = requests.post(
            f"{self.base_url.rstrip('/')}/chat",
            json=payload,
            timeout=self.timeout,
        )
        response.raise_for_status()
        return str(response.json()["reply"])


def reply_for_voice_text(text: str) -> str:
    """Simple entrypoint for robot voice modules: ASR text in, reply text out."""
    return EmotionLLMClient().chat(text)
