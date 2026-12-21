"""Small LLM interface so agents stay testable without network access.

`OpenAILLM` wraps LangChain's ChatOpenAI. `ScriptedLLM` replays canned answers in tests.
"""
from __future__ import annotations

import os
from typing import Protocol, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLM(Protocol):
    def complete(self, system: str, user: str) -> str: ...
    def structured(self, system: str, user: str, schema: type[T]) -> T: ...


class OpenAILLM:
    def __init__(self, model: str = "gpt-4o-mini", temperature: float = 0.0):
        from langchain_openai import ChatOpenAI

        kwargs = {"model": model, "temperature": temperature}
        if os.getenv("OPENAI_BASE_URL"):
            kwargs["base_url"] = os.environ["OPENAI_BASE_URL"]
        self._chat = ChatOpenAI(**kwargs)

    def complete(self, system: str, user: str) -> str:
        return self._chat.invoke([("system", system), ("user", user)]).content

    def structured(self, system: str, user: str, schema: type[T]) -> T:
        return self._chat.with_structured_output(schema).invoke([("system", system), ("user", user)])


class ScriptedLLM:
    """Returns queued responses in order; records every prompt for assertions."""

    def __init__(self, texts: list[str] | None = None, objects: list[BaseModel] | None = None):
        self.texts = list(texts or [])
        self.objects = list(objects or [])
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return self.texts.pop(0)

    def structured(self, system: str, user: str, schema: type[T]) -> T:
        self.calls.append((system, user))
        obj = self.objects.pop(0)
        assert isinstance(obj, schema), f"expected {schema.__name__}, got {type(obj).__name__}"
        return obj
