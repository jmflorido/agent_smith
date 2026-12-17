from abc import ABC, abstractmethod

from openai.types.chat import ChatCompletionMessageParam

from agent_smith.models.llm_response import LLMResponse


class LLMProvider(ABC):

    @abstractmethod
    def generate(
        self,
        input_prompt: list[ChatCompletionMessageParam],
        max_tokens: int = 500,
        stop: list[str] | None = None,
    ) -> LLMResponse:
        pass
