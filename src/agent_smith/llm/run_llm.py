import os
from datetime import datetime
from pathlib import Path
from typing import Any
# from dotenv import load_dotenv
from icecream import ic
from openai import APIStatusError, OpenAI, RateLimitError
from pydantic import BaseModel

from utils.constants import MODELS_PATH

ic.configureOutput(includeContext=True, contextAbsPath=False)

"""
    Error Code 402 --> Credit limits
    Error Code 403 --> Budget limits
    Error Code 429 --ª Rate limits (free requests)

    Models OpenRouter
    Inkling (Thinking Machines)
    Nemotron 3 Ultra (NVIDIA)
    Gemma 4 (Google)

    ----------------------------------------------------------------------

    Models Groq (Openai format):
    Modelo  Peticiones/min	Peticiones/día	Tokens/min	Tokens/día
    openai/gpt-oss-120b	30	1.000	8.000	200.000
    openai/gpt-oss-20b	30	1.000	8.000	200.000
    qwen/qwen3.8-27b	30	1.000	8.000	200.000

    [] OpenAI SDK
    [] Excepciones RateLimitError y APIStatusError
"""
# load_dotenv()


class LLMProvider(BaseModel):
    sdk: str
    provider: str
    base_url: str
    api_key_env: str
    model: str
    extra_body: dict[str, Any]


class Config(BaseModel):
    providers: list[LLMProvider]


class LLMRespose(BaseModel):
    output_text: str
    input_tokens: int
    output_tokens: int
    total_tokens: int


PROVIDERS = Config.model_validate_json(Path(MODELS_PATH).read_text()).providers


def generate(input_msg: str, max_tokens: int = 500) -> Any:
    for llm in PROVIDERS:
        api_key = os.getenv(llm.api_key_env)
        if not api_key:
            continue
        try:
            print(f"Using model: {llm.model} from {llm.provider} provider.")
            start_time = datetime.now()
            client = OpenAI(
                api_key=api_key,
                base_url=llm.base_url,
                timeout=30,
            )
            response = client.chat.completions.create(
                model=llm.model,
                messages=[
                    {
                        "role": "developer",
                        "content": "You are the best python programmer.",
                    },
                    {"role": "user", "content": input_msg},
                ],
                max_tokens=max_tokens,
                extra_body=llm.extra_body,
            )
            stop_time = datetime.now()
            total_time = (stop_time - start_time).microseconds / 1000
            print(f"Total time: {total_time}")
            if response:
                return response
        except (RateLimitError, APIStatusError) as e:
            print(
                f"[{llm.provider}] {e.status_code}: "
                f"{e.message}. Trying next provider..."
            )
            continue
    return ""


# def get_openrouter_spent() -> None:
#     response = requests.get(
#         url="https://openrouter.ai/api/v1/key",
#         headers={
#             "Authorization": f"Bearer {OPENROUTER_API_KEY}"
#         }
#     )

#     print(json.dumps(response.json(), indent=2))


response = generate(input_msg="Escribe una función simple de suma en python")
ic(type(response))
print(response.model_dump_json(indent=2))
# ic(response_dict)
# ic(response.choices[0].message.content)
ic(response.usage.prompt_tokens)  # Tokens de input
ic(response.usage.completion_tokens)  # Tokens de respuesta
ic(response.usage.total_tokens)
