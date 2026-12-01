# RSIAgent model transports

The default transport is OpenRouter. It reads `OPENROUTER_API_KEY` from the
environment or the RSIAgent `.env` file and always uses
`https://openrouter.ai/api/v1`. A local `OPENAI_BASE_URL` does not change this
default.

Select an OpenAI-compatible gateway explicitly with `--backend api` (or
`RSIAGENT_LLM_BACKEND=api`). The previous `direct_api` name remains an alias.
The API backend reads `OPENAI_API_KEY` and `OPENAI_BASE_URL` from the process
environment or the OSWorld-V2 `.env` file. Set `RSIAGENT_API_ENV_FILE` to use
another local credential file. `RSIAGENT_API_KEY_ENV` selects a different key
variable; `RSIAGENT_API_BASE_URL` overrides the URL without changing OpenRouter.
Never put the key on the command line.

Example for one task:

```bash
python -m benchmarks.osworld.task task_001 --backend api \
  --api-model gpt-6-sol --api-reasoning-effort high \
  --api-base-url https://gateway.example/v1
```

The API transport reuses the normal conversation and exact image attachments.
It resends that role's current history on each request; Actor and Verifier pass
their own histories. `RSIAGENT_API_TOKEN_PARAMETER` can be `auto` (the default),
`max_tokens`, or `max_completion_tokens`. `auto` uses `max_completion_tokens`
for `gpt-6*` models. Set `RSIAGENT_API_JSON_MODE=response_format` if the gateway
supports JSON response format; the default adds a JSON instruction to the current
user turn. Set `RSIAGENT_API_TIMEOUT` for a per-request timeout in seconds.

The client retries transient API failures and empty replies at most three times
after the first attempt. It reports invalid requests and exhausted output budgets
as errors. Optional timing and token metadata goes to
`RSIAGENT_API_WORKSPACE/api/metrics.jsonl` (or `direct_api/metrics.jsonl` for the
alias). No prompt, image, or key is written there.

`--backend codex_relay` remains a separate transport through the local Codex
app-server.
