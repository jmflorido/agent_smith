# agent_smith
42 Urduliz Agent _Smith project

## API keys

The agent reads the API key of each LLM provider from an environment
variable. The name of that variable is set by the `api_key_env` field of
each provider in [`configs/models.json`](configs/models.json).

### Expected variables

| Variable | Provider | Model | Key format (usual prefix) |
|---|---|---|---|
| `GROQ_API_KEY` | Groq | `openai/gpt-oss-120b` | `gsk_...` |
| `GROQ_API_KEY_2` | Groq (second account) | `openai/gpt-oss-20b` | `gsk_...` |
| `GEMINI_API_KEY` | Google AI Studio | `gemini-3.5-flash-lite` | `AIza...` |
| `OPENROUTER_API_KEY` | OpenRouter | `nvidia/nemotron-3.5-super-vl:free` | `sk-or-v1-...` |
| `OPENROUTER_API_KEY_2` | OpenRouter (second account) | `baidu/ernie-5.5-flash-preview:free` | `sk-or-v1-...` |

The prefixes are only a guide to recognise each provider's keys; they are
not validated by the agent.

### Format

One variable per line, as `NAME=value`, with no spaces around `=` and no
quotes:

```bash
GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxxxxxx
GEMINI_API_KEY=AIzaxxxxxxxxxxxxxxxxxxxxxxx
OPENROUTER_API_KEY=sk-or-v1-xxxxxxxxxxxxxxxxxxxxxxxx
```

### How to provide them

The keys are not loaded from a `.env` file automatically. Use one of these
options:

- Export them in your shell before running the agent:

  ```bash
  export GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxxxxxx
  ```

- Or store them in a `.env` file in the project root and pass it to `uv`:

  ```bash
  uv run --env-file .env main.py
  ```

### How they are used

- Providers are tried in the order they appear in
  `configs/models.json`.
- Providers whose variable is not set are skipped, so you only need the
  keys of the providers you want to use. At least one is required.
- If a provider returns a rate limit error (HTTP 429), it is add to the
  .cache/llm_cooldowns.json file. Its cooling time is calculated from
  information received from response (retry-after value) with an exponetial
  backoff.

### Security

- Never commit your keys. `.env` is already listed in `.gitignore`.
- Other names, such as `.env.bak`, are not ignored: do not store keys in
  them, or add them to `.gitignore`.
- Never paste keys in issues, pull requests or logs.
