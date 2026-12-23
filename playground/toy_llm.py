import os
from pydantic import BaseModel, Field
from typing import Any
from dotenv import load_dotenv
from pathlib import Path
from openai import OpenAI, APIStatusError, RateLimitError
from utils.constants import MODELS_PATH

from icecream import ic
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

PROVIDERS =  Config.model_validate_json(Path(MODELS_PATH).read_text()).providers
ic(Path("configs/models.json").read_text())
ic(PROVIDERS)

# def get_answer(input_msg: str) -> None:
#     response = requests.post(
#         url="https://openrouter.ai/api/v1/responses",
#         headers={
#             "Authorization": f"Bearer {OPENROUTER_API_KEY}",
#             # "HTTP-Referer": "<YOUR_SITE_URL>", # Optional. Site URL for rankings on openrouter.ai.
#             # "X-OpenRouter-Title": "<YOUR_SITE_NAME>", # Optional. Site title for rankings on openrouter.ai.
#         },
#         json={
#             # "model": "~openai/gpt-sol-latest",
#             "model": "nvidia/nemotron-3.5-super-vl:free",
#             # "input": "What is the meaning of life?",
#             "input": input_msg,
#             "reasoning": {"enabled": False}
#             }
#         )

#     print(json.dumps(response.json(), indent=2))

def get_answer(input_msg: str) -> None:
    for llm in PROVIDERS:
        api_key = os.getenv(llm.api_key_env)
        if not api_key:
            continue
        try:
            print(f"Using model: {llm.model} from {llm.provider} provider.")
            client = OpenAI(
                api_key=api_key,
                base_url=llm.base_url,
                timeout=30,
            )
            response = client.chat.completions.create(
                model=llm.model,
                messages=[
                    {"role": "developer", "content": "Talk like a pirate."},
                    {"role": "user", "content": input_msg}],
                # max_tokens=250,
                extra_body=llm.extra_body,
            )
            if response:
                return response
        except (RateLimitError, APIStatusError) as e:
            print(f"[{llm.provider}] {e.status_code}: {e.message}. Trying next provider...")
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

    
response = get_answer(input_msg="What is a RAG?")
# ic(response)
ic(response.choices[0].message.content)
# print("\n\n")
# print("===" * 30)
# print("\n\n")
# get_openrouter_spent()

