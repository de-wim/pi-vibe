# pi-mistral-vibe

A [Pi](https://pi.dev) provider plugin that talks to the Mistral API **exactly
the way the Mistral Vibe coding harness does**, so your requests are
indistinguishable from a Mistral Vibe client on the server side — while you
keep Pi's own system prompt and tools.

## What it does

Registers a `mistral-vibe` provider in Pi. When Pi runs a turn against it, the
plugin reshapes Pi's request into the exact wire format of the Mistral Vibe
harness (v3.x "Unified Harness"):

| Aspect | What goes on the wire |
|---|---|
| Endpoint | `POST https://api.mistral.ai/v1/chat/completions` (SSE streaming) — the plain Mistral API, exactly what Vibe uses |
| Credential | `Authorization: Bearer <MISTRAL_API_KEY>` — resolved like Vibe: stored credential (`/login`) → `$MISTRAL_API_KEY` env var → `$VIBE_HOME/.env` (default `~/.config/vibe/.env`) |
| User agent | `mistral-client-python/3.5.0` — the Mistral Python SDK user agent Vibe's bundled client sends (Pi's own `pi/x.y.z` agent header is replaced) |
| Prompt caching | No `prompt_cache_key` field and no `x-affinity` header — matching the Vibe CLI (both suppressed) |
| Body | `model`, `messages`, `temperature` (always sent, default `1.0`), `reasoning_effort`, `max_tokens`, `metadata`, `tools`, `parallel_tool_calls: true`, `stream: true` — in the SDK's field order |
| Reasoning | `reasoning_effort` mapped exactly like Vibe: settings go out as written (`low`/`medium`/`high`), `off` → explicit `"none"` where the model offers it (Medium 3.5, GLM, Small), and `off` → the model's lowest level (`low`) for the Large 4 family, which cannot turn reasoning off |
| Metadata | Vibe's attribution block on every completion: `os`, `arch`, `os_version`, `version` (`3.1.5`), `session_id`, `call_type` (`main_call`/`secondary_call`), `call_source: "vibe_code"`, `host_kind: "local"`, `agent_entrypoint: "cli"`, `agent_version`, `client_name: "vibe_rs"`, `client_version`, `terminal_emulator` (detected with Vibe's own algorithm) |
| Messages | Mistral wire style: assistant reasoning replayed as `thinking` chunks, plain string content where Vibe sends strings, `null` content next to tool calls, tool results as strings, no `prefix` flag, no `index` on replayed tool calls |
| Tools | Bare Mistral function definitions (no `strict` field), with `parallel_tool_calls: true` |

Your system prompt and Pi's tool set are your own — that's the point: the
server sees a structurally identical Mistral Vibe client whose prompt and
tools happen to be Pi's.

Streaming, message conversion, tool-call assembly, usage/cost accounting,
cancellation and error handling are delegated to Pi's built-in
`mistral-conversations` implementation, so Pi behaves normally (compaction,
retries, context-overflow handling, etc.).

## Models

The catalog mirrors Vibe's: `mistral-large-4`, `mistral-large-4-0`,
`mistral-large-latest`, `mistral-vibe-cli-latest` (Mistral Medium 3.5),
`mistral-medium-latest`, `mistral-vibe-cli-fast`, `mistral-small-latest`, and
`zai-glm-5-3` — with Vibe's context windows and pricing.

## Install

Try it for one invocation:

```bash
pi -e /path/to/pi-mistral-vibe --model mistral-vibe/mistral-large-4
```

Install persistently:

```bash
pi install /path/to/pi-mistral-vibe      # personal (~/.pi/agent)
pi install -l /path/to/pi-mistral-vibe   # project (.pi/)
```

Then pick a model with `/model` (or `--model mistral-vibe/...`). If no API key
is found, run `/login` and paste a Mistral API key.

## Debugging

Set `PI_MISTRAL_VIBE_DEBUG=1` to print the exact request body (after shaping,
before the wire conversion) to stderr:

```bash
PI_MISTRAL_VIBE_DEBUG=1 pi -e ./extensions/mistral-vibe.ts --model mistral-vibe/mistral-large-4 -p "hi"
```

## Known micro-differences

- `temperature` `1.0` serializes as `1` in JSON (JS numbers); Python's SDK
  emits `1.0`. Semantically identical.
- `max_tokens` is Pi's output cap (model `maxTokens`) rather than Vibe's
  context-clipped output budget; the field and semantics are the same.
- `metadata.session_id` is Pi's session id and `metadata.message_id` is
  omitted (Vibe stamps its own ids there).
- The Mistral SDK's exact `Accept-Encoding` / header capitalization ordering
  is not replicated byte-for-byte; all semantically meaningful headers match.

## How it works

`extensions/mistral-vibe.ts` wraps Pi's Mistral streaming API:

1. `streamVibe()` resolves the key Vibe-style and overrides headers
   (`user-agent`, suppresses `x-affinity`).
2. An `onPayload` hook reshapes every request body into Vibe's exact shape
   (metadata, temperature, parallel tool calls, message and tool reshaping,
   field ordering) before Pi's Mistral implementation converts it to the wire
   format and streams the response.

The harness internals this mirrors live in
[`mistralai/mistral-vibe`](https://github.com/mistralai/mistral-vibe)
(`mistralai_vibe_local_harness/vibe/adapters/mistral.py`,
`vibe/completion_profile/reasoning.py`, `vibe/core/telemetry/build_metadata.py`,
`vibe/cli-rust/src/terminal_detect.rs`).
