"""
LLM client — handles all Claude API calls with streaming, retries, and logging.
"""

import time
import logging
from anthropic import Anthropic

import config

logger = logging.getLogger(__name__)


class LLMClient:
    """Wrapper around the Anthropic API with streaming and retry logic."""

    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or config.API_KEY
        if not self.api_key:
            raise ValueError(
                "No API key. Set ANTHROPIC_API_KEY env var or pass api_key=."
            )
        self.client = Anthropic(api_key=self.api_key)

    def call(
        self,
        system_prompt: str,
        user_message: str,
        model: str = config.MODEL,
        max_tokens: int = config.MAX_TOKENS,
        temperature: float = config.TEMPERATURE,
        stream: bool = True,
        retries: int = 3,
    ) -> str:
        if retries < 1:
            retries = 1
        for attempt in range(1, retries + 1):
            try:
                if stream:
                    return self._stream(system_prompt, user_message, model, max_tokens, temperature)
                else:
                    return self._sync(system_prompt, user_message, model, max_tokens, temperature)
            except Exception as e:
                logger.warning(f"API attempt {attempt}/{retries} failed: {e}")
                if attempt == retries:
                    raise
                time.sleep(2 ** attempt)

    def _stream(self, system_prompt, user_message, model, max_tokens, temperature) -> str:
        full = ""
        with self.client.messages.stream(
            model=model, max_tokens=max_tokens, temperature=temperature,
            system=system_prompt,
            messages=[{"role": "user", "content": user_message}],
        ) as stream:
            for text in stream.text_stream:
                print(text, end="", flush=True)
                full += text
        print()
        return full

    def _sync(self, system_prompt, user_message, model, max_tokens, temperature) -> str:
        resp = self.client.messages.create(
            model=model, max_tokens=max_tokens, temperature=temperature,
            system=system_prompt,
            messages=[{"role": "user", "content": user_message}],
        )
        return resp.content[0].text
