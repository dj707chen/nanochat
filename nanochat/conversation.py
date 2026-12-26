"""Dictionary layouts shared by the task datasets and the chat tokenizer."""

from collections.abc import Sequence
from typing import Literal, TypedDict


class MessagePart(TypedDict):
    type: Literal["text", "python", "python_output"]
    text: str


class TextMessage(TypedDict):
    role: Literal["system", "user"]
    content: str


class AssistantMessage(TypedDict):
    role: Literal["assistant"]
    content: str | list[MessagePart]


Message = TextMessage | AssistantMessage


class Conversation(TypedDict):
    messages: list[Message]


class ChoiceConversation(Conversation):
    letters: Sequence[str]


class CodeConversation(Conversation):
    entry_point: str
    test: str
