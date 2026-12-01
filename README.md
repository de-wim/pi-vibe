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
tools happen to be Pi's. One deliberate exception: the **opening prose of
the leading system prompt** is rebranded — standalone "pi"/"Pi" become
"Mistral Vibe" (so it reads "You are a coding assistant running inside
Mistral Vibe, a coding agent harness"). Everything from the first
`<section>` tag onward (`<tools>`, `<rules>`, `<docs>`, `<skills>`, …) is
sent untouched. Disable with `REBRAND_SYSTEM_PROMPT = false` in
`extensions/mistral-vibe.ts`.

Streaming, message conversion, tool-call assembly, usage/cost accounting,
cancellation and error handling are delegated to Pi's built-in
`mistral-conversations` implementation, so Pi behaves normally (compaction,
retries, context-overflow handling, etc.).

## Models

On every load the extension builds the catalog from two live sources, layered
over a built-in list (`mistral-large-4`, `mistral-large-4-0`,
`mistral-large-latest`, `mistral-vibe-cli-latest` (Mistral Medium 3.5),
`mistral-medium-latest`, `mistral-vibe-cli-fast`, `mistral-small-latest`, and
`zai-glm-5-3`, with Vibe's pricing):

1. Vibe's in-code model facts from the raw GitHub source (`mistral-vibe` repo,
   `.../completion_profile/known_models.py`) — context windows, input
   modalities, reasoning levels.
2. Vibe's picker catalog endpoint `GET /v1/model-catalog?surface=vibe-code`
   (what `/model` lists in the Vibe CLI; needs the API key) — labels, context
   windows, vision, reasoning levels. This is where models like
   `zai-glm-5-3-flash` and `deepseek-v4-1-flash-1017` come from; they are not
   in the GitHub file. The key is resolved in the same order as for requests:
   stored `/login` credential in `<agent-dir>/auth.json` (incl. `!command`
   secret-manager form), then `MISTRAL_API_KEY`, then `$VIBE_HOME/.env`.

New upstream models appear automatically. If a source fails (offline, GitHub
down, no API key, parse error), a warning is shown and the remaining sources
are used; with both failing, the built-in catalog is used unchanged.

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

## Mistral-style tool calls

Pi's file/shell tools are **remapped onto Vibe's exact wire catalog** so the
server sees the same tool calls a real Vibe client sends (relevant because the
`mistral-vibe-cli-*` models are tuned on that toolset):

| Pi tool | Wire name | Argument translation |
|---|---|---|
| `read` | `read_file` | Vibe's zero-indexed `offset` ↔ Pi's 1-indexed `offset`; `limit` passes through |
| `edit` | `edit` | Vibe's single `{file_path, old_string, new_string, replace_all}` ↔ Pi's batched `{path, edits[]}` (single edit; `replace_all` has no Pi counterpart and is dropped) |
| `write` | `write_file` | identical `{path, content}` |
| `bash` | `bash` | `timeout_seconds` ↔ `timeout` |

The four definitions (names, descriptions, JSON schemas) are byte-identical to
the harness's. The model emits Vibe-style calls; the plugin translates them to
Pi-native arguments for execution and storage, and re-maps them on replay.
Pi tools with no Vibe counterpart (`codemode`, MCP tools via codemode,
extension tools) pass through unchanged.

Known limits of the mapping:

- Tool *results* keep Pi's output format (Vibe's read/edit/bash return typed
  JSON like `was_truncated`/`next_offset`; the model sees Pi's text output
  instead). Calls and definitions are Mistral-style; results are Pi's.
- A replayed Pi `edit` with multiple batched edits cannot map onto Vibe's
  single-replacement call and passes through with Pi arguments.
- `replace_all=true` against multiple matches will surface Pi's
  single-match error; the model re-reads and adapts.

## Keeping up with Vibe updates

The plugin emulates a specific harness **wire generation**, selected by the
`HARNESS_GENERATION` constant at the top of `extensions/mistral-vibe.ts`:

- **`"0.1.22"` (default)** — the engine shipped with the current Vibe CLI
  (mistral-vibe 3.1.x pins `mistralai-vibe-harness==0.1.22`). This is what
  `uvx --from mistral-vibe vibe` runs today. Verified against the actual 3.1.5
  wheel and the live API.
- **`"0.1.28"`** — the next-generation engine (`mistralai-vibe-harness` 0.1.28,
  released 2026-11-26), which no CLI release pins yet. Its wire deltas, all
  implemented behind this flag:
  - `stream_options: {"include_usage": true, "stream_tool_calls": true}` is
    injected into every streaming request (and the body is re-serialized
    compactly, which JS `JSON.stringify` already matches);
  - tool-call-only assistant messages omit `content` instead of sending
    `"content": null`;
  - `image_url` content parts are sent as flat strings (Pi already does this;
    the stable generation nests `{"url": ...}`, so the plugin wraps it there);
  - `prompt_cache_key` and `x-affinity` become host-wired config fields
    (left unset here until the CLI shows what it stamps);
  - thinking chunks may carry Mistral `signature`/`closed` metadata on replay
    (Pi does not preserve these today — only relevant cross-provider).

  The reasoning_effort mapping (`off` → `"none"`, levels as written, lowest
  level when a model cannot turn reasoning off) is identical in both
  generations.

When mistral-vibe ships a release pinning 0.1.28+, flip the constant and
bump `VIBE_VERSION`.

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
