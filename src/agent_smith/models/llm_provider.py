from abc import ABC, abstractmethod

from openai.types.chat import ChatCompletionMessageParam

from agent_smith.models.llm_response import LLMResponse


class LLMProvider(ABC):
    """Common interface for any LLM backend used by the agent."""

    @abstractmethod
    def generate(
        self,
        input_prompt: list[ChatCompletionMessageParam],
        max_tokens: int = 300,
        stop: list[str] | None = None,
    ) -> LLMResponse:
        """Send a chat prompt and return the model's answer.

        Args:
            input_prompt (list[ChatCompletionMessageParam]): Chat messages
                to send.
            max_tokens (int, optional): Output token limit. Defaults to
                300.
            stop (list[str] | None, optional): Stop sequences. Defaults
                to None.

        Returns:
            LLMResponse: Answer text and usage metrics.

        Raises:
            LLMError: If no valid response can be obtained.
        """
