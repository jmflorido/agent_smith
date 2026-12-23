from abc import ABC, abstractmethod
from typing import Literal, TypedDict

from agent_smith.models.llm_response import LLMResponse


class ChatMessage(TypedDict):
    """One chat message, independent of the LLM SDK.

    Attributes:
        role (Literal["system", "user", "assistant"]): Author of the
            message.
        content (str): Text of the message.
    """

    role: Literal["system", "user", "assistant"]
    content: str


class LLMProvider(ABC):
    """Common interface for any LLM backend used by the agent."""

    @abstractmethod
    def generate(
        self,
        input_prompt: list[ChatMessage],
        res_max_tokens: int = 300,
        stop: list[str] | None = None,
        max_proc_time: float = 120.0,
        max_proc_retries: int = 6,
    ) -> LLMResponse:
        """Send a chat prompt and return the model's answer.

        Args:
            input_prompt (list[ChatMessage]): Chat messages to send.
            res_max_tokens (int, optional): Output token limit. Defaults
                to 300.
            stop (list[str] | None, optional): Stop sequences. Defaults
                to None.
            max_proc_time (float, optional): Time budget of the call in
                seconds. Defaults to 120.0.
            max_proc_retries (int, optional): Maximum number of retries.
                Defaults to 6.

        Returns:
            LLMResponse: Answer text and usage metrics.

        Raises:
            RateLimitError: If all usable keys are rate-limited.
            QuotaExceededError: If the keys ran out of quota or credits.
            ProviderError: If the call fails for any other reason.
            LLMError: Base class of all of them; also used for
                configuration errors.
        """
