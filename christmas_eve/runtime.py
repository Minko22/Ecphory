from collections.abc import AsyncIterator
from typing import Literal, Protocol

from pydantic import BaseModel, Field, model_validator


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=16000)


class Chat(BaseModel):
    model: str = Field(min_length=1, max_length=200)
    messages: list[Turn] = Field(min_length=1, max_length=13)

    @model_validator(mode="after")
    def check_history(self):
        if len(self.messages) % 2 == 0 or any(
            m.role != ("user", "assistant")[i % 2] or not m.content.strip()
            for i, m in enumerate(self.messages)
        ):
            raise ValueError("Expected alternating turns ending in user")
        return self


class ModelInfo(BaseModel):
    id: str
    label: str
    provider: Literal["ollama", "mock", "cloud"]
    trust_zone: Literal["local", "mock", "cloud"]
    execution_location: str
    capabilities: list[str] = Field(default_factory=lambda: ["completion"])
    size_bytes: int | None = None
    note: str = ""


class Model(Protocol):
    async def models(self) -> list[str]: ...
    def stream(self, model: str, messages: list[dict], **kwargs) -> AsyncIterator[dict]: ...


def respond(provider: Model, chat: Chat, instruction: str):
    context = [{"role": "system", "content": instruction}]
    context.extend(m.model_dump() for m in chat.messages)
    return provider.stream(chat.model, context)
