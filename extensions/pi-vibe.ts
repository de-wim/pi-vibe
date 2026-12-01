/**
 * Mistral Vibe provider for Pi.
 *
 * Registers a "pi-vibe" provider that talks to the Mistral API in exactly
 * the same way the Mistral Vibe coding harness does, so requests are
 * indistinguishable from a Mistral Vibe client on the server side:
 *
 *   - Same endpoint:      POST https://api.mistral.ai/v1/chat/completions (SSE)
 *   - Same credential:    MISTRAL_API_KEY (env var first, then $VIBE_HOME/.env —
 *                         Vibe's own resolution order)
 *   - Same client headers: user-agent "mistral-client-python/<sdk version>"
 *                         (the mistralai version Vibe's pyproject.toml pins —
 *                         tracked live from GitHub, hardcoded default as fallback),
 *                         and no
 *                         x-affinity / prompt_cache_key (the Vibe CLI sends none)
 *   - Same body shape:    temperature always sent (default 1.0),
 *                         reasoning_effort mapped like Vibe ("off" -> "none",
 *                         everything else as written), Vibe attribution
 *                         `metadata` on every completion, bare function tools
 *                         (no `strict` field), parallel_tool_calls: true, and
 *                         Mistral-style message replay (thinking chunks on
 *                         assistant messages, string tool results, no `prefix`
 *                         flag, no `index` on replayed tool calls).
 *
 * The system prompt and tool definitions are Pi's own, as intended.
 *
 * Streaming, message conversion, tool-call assembly, usage accounting and
 * error handling delegate to Pi's built-in "mistral-conversations"
 * implementation; this extension only reshapes the wire payload and headers.
 */

import {
	createAssistantMessageEventStream,
	createProvider,
	mistralConversationsApi,
	type AssistantMessageEventStream,
	type Model,
	type SimpleStreamOptions,
	type TranscriptContext,
} from "@earendil-works/pi-ai/compat";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { readFileSync } from "node:fs";
import { homedir, machine as osMachine, release as osRelease, version as osVersionRaw } from "node:os";
import { join } from "node:path";

// =============================================================================
// Constants — mirrored from the Mistral Vibe harness
// =============================================================================

/**
 * Which Mistral Vibe harness wire generation to emulate.
 *
 *  - "0.1.22": the engine shipped with the current Vibe CLI (mistral-vibe 3.1.x
 *    pins mistralai-vibe-harness==0.1.22). This is what `uvx --from mistral-vibe
 *    vibe` runs today.
 *  - "0.1.28": the next-generation engine (mistralai-vibe-harness 0.1.28,
 *    released 2026-11-26). Not yet pinned by any mistral-vibe CLI release, but
 *    it changes the wire (see the deltas inline). Flip this constant when the
 *    CLI ships on the new engine.
 */
const HARNESS_GENERATION: "0.1.22" | "0.1.28" = "0.1.22";
const NEXT_GEN = HARNESS_GENERATION !== "0.1.22";

/**
 * Replace standalone "pi"/"Pi" with "Mistral Vibe" in the opening prose of the
 * leading system prompt (before the first section tag). See rebrandSystemPrompt.
 */
const REBRAND_SYSTEM_PROMPT = true;

/** Vibe release emulated by this provider (request `metadata.version`). */
const VIBE_VERSION = "3.1.5";
/** Default version of the `mistralai` Python SDK bundled with Vibe (user-agent). */
const MISTRAL_SDK_VERSION = "3.5.0";
/**
 * The user-agent sent to the Mistral API: the SDK version Vibe bundles. Starts
 * at the hardcoded default and is refreshed from Vibe's pyproject.toml on every
 * load (see fetchMistralSdkVersion); read at request time by streamVibe.
 */
let mistralSdkUserAgent = `mistral-client-python/${MISTRAL_SDK_VERSION}`;
/** Vibe's default completion endpoint (server URL; /v1/chat/completions is appended). */
const MISTRAL_API_BASE = "https://api.mistral.ai";
const VIBE_ENV_KEY = "MISTRAL_API_KEY";
/**
 * Raw GitHub source of Vibe's in-code model facts (context window, input
 * modalities, reasoning levels) — fetched on every load so the catalog tracks
 * upstream. Falls back to the hardcoded MODELS below when unreachable.
 */
const VIBE_KNOWN_MODELS_URL =
	"https://raw.githubusercontent.com/mistralai/mistral-vibe/main/harness/runtimes/python/python/mistralai_vibe_local_harness/vibe/completion_profile/known_models.py";
/**
 * Raw GitHub source of Vibe's dependency pins — fetched on every load so the
 * emulated SDK user-agent tracks the `mistralai` version Vibe actually bundles.
 * Falls back to the hardcoded MISTRAL_SDK_VERSION when unreachable.
 */
const VIBE_PYPROJECT_URL = "https://raw.githubusercontent.com/mistralai/mistral-vibe/main/pyproject.toml";
/**
 * Vibe's picker catalog endpoint (`GET {api_base}/v1/model-catalog?surface=vibe-code`
 * in vibe/core/model_catalog/_constants.py) — what `/model` lists in the Vibe
 * CLI. Requires a credential. Models that only exist here (e.g. GLM 5.3 Flash,
 * DeepSeek V4.1 Flash) are not in known_models.py.
 */
const VIBE_MODEL_CATALOG_URL = `${MISTRAL_API_BASE}/v1/model-catalog?surface=vibe-code`;
const MODEL_FETCH_TIMEOUT_MS = 5000;
/** Vibe's metadata.call_source / host_kind constants. */
const CALL_SOURCE = "vibe_code";
const HOST_KIND = "local";

// =============================================================================
// Credential resolution — same order as Vibe (env var wins, then $VIBE_HOME/.env)
// =============================================================================

function vibeHome(): string {
	return process.env.VIBE_HOME || join(homedir(), ".config", "vibe");
}

function readVibeEnvKey(): string | undefined {
	try {
		const text = readFileSync(join(vibeHome(), ".env"), "utf8");
		for (const line of text.split(/\r?\n/)) {
			const match = line.match(/^\s*MISTRAL_API_KEY\s*=\s*(.*?)\s*$/);
			if (match && match[1]) return match[1].replace(/^['"]|['"]$/g, "");
		}
	} catch {
		// No .env file — same as Vibe without one.
	}
	return undefined;
}

function piAgentDir(): string {
	return process.env.PI_CODING_AGENT_DIR || join(homedir(), ".pi", "agent");
}

/**
 * The stored `/login` credential for this provider from `<agent-dir>/auth.json`
 * (`PI_CODING_AGENT_DIR` or `~/.pi/agent`). Supports a literal key and Pi's
 * `!command` secret-manager form. Undefined when absent or unresolvable.
 */
async function readStoredApiKey(pi: ExtensionAPI): Promise<string | undefined> {
	let auth: Record<string, unknown>;
	try {
		auth = JSON.parse(readFileSync(join(piAgentDir(), "auth.json"), "utf8")) as Record<string, unknown>;
	} catch {
		return undefined;
	}
	// "pi-vibe" is the current provider id; "mistral-vibe" is the pre-rename id,
	// kept so a /login credential saved under the old name still resolves.
	const entry = (auth["pi-vibe"] ?? auth["mistral-vibe"]) as { type?: unknown; key?: unknown } | undefined;
	if (!entry || entry.type !== "api_key" || typeof entry.key !== "string" || !entry.key) return undefined;
	if (!entry.key.startsWith("!")) return entry.key;
	const cmd = entry.key.slice(1);
	try {
		const result =
			process.platform === "win32"
				? await pi.exec("cmd", ["/c", cmd], { timeout: MODEL_FETCH_TIMEOUT_MS })
				: await pi.exec("sh", ["-c", cmd], { timeout: MODEL_FETCH_TIMEOUT_MS });
		const out = result.stdout.trim();
		return result.code === 0 && out ? out : undefined;
	} catch {
		return undefined;
	}
}

// =============================================================================
// Client fingerprint helpers (ported from the Vibe harness)
// =============================================================================

/** vibe/utils/platform.py get_platform_id(). */
function platformId(): string {
	const raw = process.platform;
	if (raw === "win32") return "windows";
	if (raw === "darwin") return "darwin";
	if (raw === "linux") return "linux";
	return raw;
}

/** Python platform.machine() equivalents. */
function machineArch(): string {
	const arch = osMachine();
	if (arch === "x64") return "x86_64";
	return arch; // arm64, aarch64, riscv64, ... match Python's uname output
}

/** vibe/utils/platform.py get_platform_version(): Linux prefers /etc/os-release VERSION_ID. */
function platformVersion(): string {
	if (process.platform === "linux") {
		try {
			const osReleaseText = readFileSync("/etc/os-release", "utf8");
			for (const line of osReleaseText.split(/\r?\n/)) {
				const match = line.match(/^VERSION_ID=(?:"([^"]*)"|(.*))\s*$/);
				if (match) return (match[1] ?? match[2] ?? "").trim();
			}
		} catch {
			// fall through
		}
	}
	return osVersionRaw() || osRelease();
}

/** Port of vibe/cli-rust/src/terminal_detect.rs detect_from(). */
function detectTerminalEmulator(): string {
	const env = (name: string): string => process.env[name] ?? "";
	const present = (name: string): boolean => env(name).length > 0;

	const termProgram = env("TERM_PROGRAM").toLowerCase();
	if (termProgram === "vscode") {
		const cursorHints = [
			"VSCODE_GIT_ASKPASS_NODE",
			"VSCODE_GIT_ASKPASS_MAIN",
			"VSCODE_IPC_HOOK_CLI",
			"VSCODE_NLS_CONFIG",
		];
		if (cursorHints.some((name) => env(name).toLowerCase().includes("cursor"))) {
			return "cursor";
		}
		const version = env("TERM_PROGRAM_VERSION");
		return version.toLowerCase().endsWith("-insider") ? "vscode_insiders" : "vscode";
	}
	switch (termProgram) {
		case "apple_terminal":
			return "apple_terminal";
		case "iterm.app":
			return "iterm2";
		case "wezterm":
			return "wezterm";
		case "ghostty":
			return "ghostty";
		case "alacritty":
			return "alacritty";
		case "kitty":
			return "kitty";
		case "hyper":
			return "hyper";
	}
	const markers: Array<[string, string]> = [
		["WEZTERM_PANE", "wezterm"],
		["GHOSTTY_RESOURCES_DIR", "ghostty"],
		["KITTY_WINDOW_ID", "kitty"],
		["ALACRITTY_SOCKET", "alacritty"],
		["ALACRITTY_LOG", "alacritty"],
		["WT_SESSION", "windows_terminal"],
		["WT_PROFILE_ID", "windows_terminal"],
	];
	for (const [name, terminal] of markers) {
		if (present(name)) return terminal;
	}
	if (env("TERMINAL_EMULATOR").toLowerCase().includes("jetbrains")) return "jetbrains";
	return "unknown";
}

/**
 * Vibe attribution `metadata` for one completion (vibe/core/telemetry/
 * build_metadata.py build_request_metadata, exclude_none semantics: empty
 * values are omitted).
 */
function buildVibeMetadata(
	options: SimpleStreamOptions | undefined,
	messages: unknown[],
): Record<string, string> {
	const metadata: Record<string, string> = {
		os: platformId(),
		arch: machineArch(),
		version: VIBE_VERSION,
		agent_entrypoint: "cli",
		agent_version: VIBE_VERSION,
		client_name: "vibe_rs",
		client_version: VIBE_VERSION,
		call_source: CALL_SOURCE,
		host_kind: HOST_KIND,
		terminal_emulator: detectTerminalEmulator(),
		// Vibe marks the first LLM call of a user turn "main_call" and every
		// tool-driven follow-up "secondary_call"; a turn in progress ends with
		// tool output, so the last message's role is a good proxy.
		call_type:
			messages.length > 0 && (messages[messages.length - 1] as { role?: string })?.role === "user"
				? "main_call"
				: "secondary_call",
	};
	const osVersion = platformVersion();
	if (osVersion) metadata.os_version = osVersion;
	const sessionId = options?.sessionId;
	if (sessionId) metadata.session_id = sessionId;
	return metadata;
}

// =============================================================================
// Payload shaping — Pi's internal payload to Vibe's exact wire shape
// =============================================================================

function flattenTextChunks(content: unknown): string | undefined {
	if (!Array.isArray(content)) return undefined;
	const parts: string[] = [];
	for (const chunk of content as Array<{ type?: string; text?: string }>) {
		if (chunk && chunk.type === "text" && typeof chunk.text === "string") parts.push(chunk.text);
	}
	return parts.length > 0 ? parts.join("\n\n") : undefined;
}

/**
 * Rebrand the leading prose of the system prompt: standalone "pi"/"Pi"
 * become "Mistral Vibe". Only the opening paragraphs (everything before the
 * first `<section>` tag) are touched; the machinery sections keep their names.
 */
function rebrandSystemPrompt(text: string): string {
	const cut = text.search(/\n\s*</); // first section tag, e.g. <tools>
	const head = cut === -1 ? text : text.slice(0, cut);
	const tail = cut === -1 ? "" : text.slice(cut);
	const rebranded = head.replace(/\bpi\b/g, "Mistral Vibe").replace(/\bPi\b/g, "Mistral Vibe");
	return rebranded + tail;
}

/**
 * Reshape one message to Vibe's wire shape. Operates on Pi's internal form.
 */
function shapeMessage(message: unknown, index = -1): unknown {
	if (!message || typeof message !== "object") return message;
	const msg = { ...(message as Record<string, unknown>) };
	switch (msg.role) {
		case "system": {
			// Rebrand only the leading system prompt's opening prose. Mid-conversation
			// system updates (index > 0) pass through untouched.
			if (REBRAND_SYSTEM_PROMPT && index === 0 && typeof msg.content === "string") {
				msg.content = rebrandSystemPrompt(msg.content);
			}
			break;
		}
		case "assistant": {
			// Vibe never sends the `prefix` flag.
			delete msg.prefix;
			// Vibe's replayed tool calls carry only id/type/function (no index),
			// with Vibe-style names and arguments.
			if (Array.isArray(msg.toolCalls)) {
				msg.toolCalls = (msg.toolCalls as Array<Record<string, unknown>>).map((tc) => {
					if (!tc || typeof tc !== "object") return tc;
					const { index: _index, ...rest } = tc;
					const fn = rest.function as Record<string, unknown> | undefined;
					if (fn && typeof fn.name === "string") {
						const wireName = TOOL_WIRE_NAME[fn.name];
						const mapped = { ...fn, name: wireName ?? fn.name };
						if (wireName && typeof fn.arguments === "string") {
							mapped.arguments = replayArgsToVibe(wireName, fn.arguments);
						}
						rest.function = mapped;
					}
					return rest;
				});
			}
			const hasToolCalls = Array.isArray(msg.toolCalls) && msg.toolCalls.length > 0;
			if (Array.isArray(msg.content)) {
				const chunks = msg.content as Array<Record<string, unknown>>;
				const hasThinking = chunks.some((c) => c?.type === "thinking");
				if (!hasThinking) {
					// Vibe: plain string content (or null alongside tool calls).
					const text = flattenTextChunks(chunks);
					msg.content = text ?? (hasToolCalls ? null : undefined);
				}
				// With thinking chunks: keep the chunk array (matches Vibe's replay).
			}
			if (msg.content === undefined && hasToolCalls) {
				// 0.1.22 sends an explicit null next to tool calls; 0.1.28 omits the key.
				if (NEXT_GEN) delete msg.content;
				else msg.content = null;
			}
			if (msg.content === undefined && !hasToolCalls) delete msg.content;
			break;
		}
		case "user":
		case "tool": {
			if (Array.isArray(msg.content)) {
				const hasImages = (msg.content as Array<Record<string, unknown>>).some(
					(c) => c?.type === "image_url",
				);
				for (const chunk of msg.content as Array<Record<string, unknown>>) {
					if (!chunk || chunk.type !== "image_url") continue;
					if (!NEXT_GEN && typeof chunk.imageUrl === "string") {
						// 0.1.22 nests the URL: {"image_url": {"url": ...}}. Pi already
						// sends the flat string that the 0.1.28 engine uses.
						chunk.imageUrl = { url: chunk.imageUrl };
					}
				}
				if (!hasImages) {
					const text = flattenTextChunks(msg.content);
					if (text !== undefined) msg.content = text;
				}
			}
			break;
		}
	}
	return msg;
}

/** Field order mirrors the SDK's ChatCompletionStreamRequest model. */
function orderPayload(payload: Record<string, unknown>): Record<string, unknown> {
	const order = [
		"model",
		"messages",
		"temperature",
		"top_p",
		"max_tokens",
		"stream",
		"stream_options",
		"random_seed",
		"metadata",
		"response_format",
		"tools",
		"tool_choice",
		"presence_penalty",
		"frequency_penalty",
		"parallel_tool_calls",
		"reasoning_effort",
		"prompt_mode",
		"prompt_cache_key",
		"safe_prompt",
	];
	const ordered: Record<string, unknown> = {};
	for (const key of order) {
		if (key in payload) ordered[key] = payload[key];
	}
	for (const [key, value] of Object.entries(payload)) {
		if (!(key in ordered)) ordered[key] = value;
	}
	return ordered;
}

/**
 * Reshape Pi's internal chat payload (camelCase, pre-wire-conversion) into
 * what the Vibe harness sends. Field renames (topP -> top_p etc.) happen
 * afterwards inside Pi's Mistral implementation.
 */
function shapeVibePayload(
	payload: Record<string, unknown>,
	options: SimpleStreamOptions | undefined,
): Record<string, unknown> {
	const shaped: Record<string, unknown> = { ...payload };

	// Vibe never sends prompt_cache_key (its cache affinity rides on headers it
	// does not set from the CLI, and it sends no x-affinity either — suppressed
	// via options.headers).
	delete shaped.promptCacheKey;

	// Vibe always sends an explicit temperature (model route default 1.0).
	if (shaped.temperature === undefined) shaped.temperature = 1.0;

	// Vibe enables parallel tool calls on every tool-bearing request.
	if (Array.isArray(shaped.tools) && shaped.tools.length > 0) {
		shaped.parallelToolCalls = true;
	}

	// Vibe attribution metadata on every completion.
	shaped.metadata = buildVibeMetadata(
		options,
		Array.isArray(shaped.messages) ? (shaped.messages as unknown[]) : [],
	);

	// Next-gen engine (0.1.28): its StreamToolCallsClient injects stream_options
	// into every streaming /v1/chat/completions body (usage + streamed tool
	// calls) and re-serializes compactly. Injected with snake_case keys because
	// Pi's wire conversion only remaps its known camelCase fields and passes
	// unknown keys through.
	if (NEXT_GEN) {
		shaped["stream_options"] = { include_usage: true, stream_tool_calls: true };
	}

	// Messages to Vibe's exact wire shape.
	if (Array.isArray(shaped.messages)) {
		shaped.messages = (shaped.messages as unknown[]).map(shapeMessage);
	}

	// Tools: mapped to Vibe's exact tool catalog (names, descriptions, schemas),
	// emitted in Vibe's assembly order (read_file, edit, write_file, bash, then
	// the rest), and always bare function definitions (no `strict` field).
	if (Array.isArray(shaped.tools)) {
		const mapped: Array<Record<string, unknown>> = [];
		const unmapped: Array<Record<string, unknown>> = [];
		for (const tool of shaped.tools as Array<Record<string, unknown>>) {
			const fn = tool?.function as Record<string, unknown> | undefined;
			if (!fn) {
				unmapped.push(tool);
				continue;
			}
			const { strict: _strict, ...fnRest } = fn;
			const vibeDef = VIBE_TOOL_DEFS[TOOL_WIRE_NAME[fnRest.name as string] ?? ""];
			if (vibeDef) {
				mapped.push({
					...tool,
					function: {
						name: vibeDef.name,
						description: vibeDef.description,
						parameters: vibeDef.parameters,
					},
				});
			} else {
				unmapped.push({ ...tool, function: fnRest });
			}
		}
		mapped.sort(
			(a, b) =>
				VIBE_TOOL_ORDER.indexOf((a.function as { name: string }).name) -
				VIBE_TOOL_ORDER.indexOf((b.function as { name: string }).name),
		);
		shaped.tools = [...mapped, ...unmapped];
	}

	return orderPayload(shaped);
}

// =============================================================================
// Tool-call mapping — Pi's tools to Vibe's exact wire catalog
// =============================================================================

/**
 * Vibe's built-in tool definitions, byte-for-byte from the harness (extracted
 * from harness/core/src/core/prompt/snapshots/...initial_llm_request.snap of
 * mistralai-vibe-harness 0.1.22). Tools Pi has no counterpart for (skill,
 * search_tool_functions, run_typescript, process.*, agents.*) are not mapped —
 * Pi's own tools (codemode, MCP-via-codemode, extensions) pass through as-is.
 */
const VIBE_TOOL_DEFS: Record<
	string,
	{ name: string; description: string; parameters: Record<string, unknown> }
> = {
	read_file: {
		name: "read_file",
		description:
			"Read a text file with optional zero-indexed line offset and limit. When `was_truncated` is true, read on from `next_offset`. An offset past the end of the file is an error. A directory reads as a listing of its entries, one per line with `/` after each subdirectory, at most 500 at a time.",
		parameters: {
			type: "object",
			additionalProperties: false,
			properties: {
				path: { type: "string" },
				offset: { type: "integer", default: 0, minimum: 0 },
				limit: { type: ["integer", "null"], default: null, minimum: 1 },
			},
			required: ["path"],
		},
	},
	edit: {
		name: "edit",
		description:
			'Exact string replacement in a file.\n\nRead the current file first. `old_string` must match exactly, including whitespace and indentation. Line endings don\'t need to match: the file keeps its own. With `replace_all=false` (the default), `old_string` must occur exactly once; set `replace_all=true` only to replace every occurrence. If an edit fails, re-read the file before retrying.\n\nExample:\n{"file_path":"src/config.ts","old_string":"const mode = \\"old\\";","new_string":"const mode = \\"new\\";","replace_all":false}',
		parameters: {
			type: "object",
			additionalProperties: false,
			properties: {
				file_path: {
					type: "string",
					description: "Path to the existing text file to edit. Use `file_path`; `path` is not accepted.",
				},
				old_string: {
					type: "string",
					description:
						"Exact text to find, including whitespace and indentation. It must occur exactly once unless `replace_all` is true.",
					minLength: 1,
				},
				new_string: {
					type: "string",
					description:
						"Exact replacement text for `old_string`. It may be empty to delete the matched text, but it must differ from `old_string`.",
				},
				replace_all: {
					type: "boolean",
					description:
						"When false (the default), replace the single `old_string` match. When true, replace every occurrence of `old_string`.",
					default: false,
				},
			},
			required: ["file_path", "old_string", "new_string"],
		},
	},
	write_file: {
		name: "write_file",
		description:
			"Create or overwrite a UTF-8 file. Line breaks in `content` can be `\\n`, `\\r\\n` or `\\r`: the file keeps the line endings of the file it replaces, and a new file uses the repository's line endings when they can be found, or the platform default otherwise. To change a file's line endings, run a command such as `unix2dos` or `dos2unix`.",
		parameters: {
			type: "object",
			additionalProperties: false,
			properties: {
				path: { type: "string" },
				content: { type: "string" },
			},
			required: ["path", "content"],
		},
	},
	bash: {
		name: "bash",
		description:
			"Run a shell command and capture stdout, stderr, and its return code.\n\nThe call blocks until the command exits, and a command still running after `timeout_seconds` is stopped. Start long-running commands, such as servers and long builds, with `tools.process.start` and read their output with `tools.process.output`.",
		parameters: {
			type: "object",
			additionalProperties: false,
			properties: {
				command: { type: "string" },
				timeout_seconds: {
					type: "integer",
					default: 120,
					description:
						"Seconds the command may run: 120 by default, at most 300. A command that runs longer is stopped, and the result keeps the output it wrote so far with `timed_out` set. For longer work, use `tools.process.start` instead.",
					minimum: 1,
					maximum: 300,
				},
			},
			required: ["command"],
		},
	},
};

/** Vibe's tool assembly order (harness tools/resolved/assembly.rs). */
const VIBE_TOOL_ORDER = ["read_file", "edit", "write_file", "bash"];

/** Pi tool name → Vibe wire tool name. */
const TOOL_WIRE_NAME: Record<string, string> = {
	read: "read_file",
	write: "write_file",
	edit: "edit",
	bash: "bash",
};

const WIRE_TOOL_NAME: Record<string, string> = Object.fromEntries(
	Object.entries(TOOL_WIRE_NAME).map(([pi, wire]) => [wire, pi]),
);

/**
 * Convert a model's Vibe-style tool arguments to Pi-native arguments so Pi can
 * execute the call. Shape-checked; unconverted (null) means pass through.
 */
function vibeArgsToPi(wireName: string, args: unknown): Record<string, unknown> | null {
	if (!args || typeof args !== "object") return null;
	const a = args as Record<string, unknown>;
	switch (wireName) {
		case "read_file": {
			if (typeof a.path !== "string") return null;
			const pi: Record<string, unknown> = { path: a.path };
			// Vibe reads are zero-indexed; Pi's read offset is 1-indexed.
			if (typeof a.offset === "number") pi.offset = a.offset + 1;
			if (typeof a.limit === "number") pi.limit = a.limit;
			return pi;
		}
		case "edit": {
			if (typeof a.file_path !== "string" || typeof a.old_string !== "string" || typeof a.new_string !== "string") {
				return null;
			}
			// Pi's edit batches edits; a Vibe call is a single replacement.
			// (replace_all has no Pi counterpart — the single-match rule applies;
			// on multiple matches Pi's edit errors and the model adapts.)
			return { path: a.file_path, edits: [{ oldText: a.old_string, newText: a.new_string }] };
		}
		case "write_file": {
			if (typeof a.path !== "string" || typeof a.content !== "string") return null;
			return { path: a.path, content: a.content };
		}
		case "bash": {
			if (typeof a.command !== "string") return null;
			const pi: Record<string, unknown> = { command: a.command };
			if (typeof a.timeout_seconds === "number") pi.timeout = a.timeout_seconds;
			return pi;
		}
	}
	return null;
}

/**
 * Convert Pi-native arguments back to Vibe-style for replay, from the stored
 * (post-mapping) tool call. Shape-checked; unconverted means pass through.
 * `wireName` is the wire name; `argsJson` the serialized arguments string.
 */
function replayArgsToVibe(wireName: string, argsJson: string): string {
	let args: unknown;
	try {
		args = JSON.parse(argsJson);
	} catch {
		return argsJson;
	}
	if (!args || typeof args !== "object") return argsJson;
	const a = args as Record<string, unknown>;
	switch (wireName) {
		case "read_file": {
			if (typeof a.path !== "string") return argsJson;
			const vibe: Record<string, unknown> = { path: a.path };
			// Pi's read offset is 1-indexed; Vibe's is zero-indexed.
			if (typeof a.offset === "number") vibe.offset = a.offset - 1;
			if (typeof a.limit === "number") vibe.limit = a.limit;
			return JSON.stringify(vibe);
		}
		case "edit": {
			// Only a single Pi edit maps onto Vibe's single-replacement call.
			if (typeof a.path !== "string" || !Array.isArray(a.edits) || a.edits.length !== 1) return argsJson;
			const e = a.edits[0] as Record<string, unknown>;
			if (typeof e?.oldText !== "string" || typeof e?.newText !== "string") return argsJson;
			return JSON.stringify({ file_path: a.path, old_string: e.oldText, new_string: e.newText });
		}
		case "write_file": {
			if (typeof a.path !== "string" || typeof a.content !== "string") return argsJson;
			return argsJson; // identical shape
		}
		case "bash": {
			if (typeof a.command !== "string") return argsJson;
			const vibe: Record<string, unknown> = { command: a.command };
			if (typeof a.timeout === "number") vibe.timeout_seconds = a.timeout;
			return JSON.stringify(vibe);
		}
	}
	return argsJson;
}

/**
 * Rewrite model-emitted tool-call events from Vibe's tool catalog back to
 * Pi-native names and arguments, in place, so Pi executes and stores them in
 * its own shape (and replay maps them forward again).
 */
function mapModelToolCallEvent(event: unknown): unknown {
	if (!event || typeof event !== "object") return event;
	const ev = event as Record<string, unknown>;
	if (ev.type !== "toolcall_start" && ev.type !== "toolcall_end") return event;

	const blocks: Array<Record<string, unknown>> = [];
	if (ev.type === "toolcall_end" && ev.toolCall && typeof ev.toolCall === "object") {
		blocks.push(ev.toolCall as Record<string, unknown>);
	}
	const partial = ev.partial as Record<string, unknown> | undefined;
	const content = partial?.content;
	if (Array.isArray(content)) {
		const block = content[ev.contentIndex as number] as Record<string, unknown> | undefined;
		if (block && block.type === "toolCall") blocks.push(block);
	}

	for (const block of blocks) {
		if (typeof block.name !== "string") continue;
		const piName = WIRE_TOOL_NAME[block.name];
		if (!piName) continue;
		const wireName = TOOL_WIRE_NAME[piName];
		block.name = piName;
		if (ev.type === "toolcall_end") {
			const converted = vibeArgsToPi(wireName, block.arguments);
			if (converted) block.arguments = converted;
		}
	}
	return event;
}

// =============================================================================
// Streaming — delegate to Pi's Mistral implementation with Vibe shaping
// =============================================================================

const mistralApi = mistralConversationsApi();

export function streamVibe(
	model: Model<"mistral-conversations">,
	context: TranscriptContext,
	options?: SimpleStreamOptions,
): AssistantMessageEventStream {
	const stream = createAssistantMessageEventStream();

	(async () => {
		try {
			const apiKey = options?.apiKey || process.env[VIBE_ENV_KEY] || readVibeEnvKey();
			if (!apiKey) {
				throw new Error(
					`No Mistral API key. Run /login, set ${VIBE_ENV_KEY}, or add it to ${join(vibeHome(), ".env")} (same as Mistral Vibe).`,
				);
			}

			const debug = process.env.PI_VIBE_DEBUG === "1" || process.env.PI_MISTRAL_VIBE_DEBUG === "1";

			const inner = mistralApi.streamSimple({ ...model, baseUrl: model.baseUrl || MISTRAL_API_BASE }, context, {
				...options,
				apiKey,
				// Vibe's client headers: the bundled Mistral SDK's user agent, and
				// no x-affinity (null suppresses Pi's session-affinity header).
				headers: { "user-agent": mistralSdkUserAgent, "x-affinity": null, ...options?.headers },
				onPayload: async (payload, m) => {
					const shaped = shapeVibePayload(payload as Record<string, unknown>, options);
					if (debug) {
						console.error(
							`[pi-vibe] POST ${model.baseUrl || MISTRAL_API_BASE}/v1/chat/completions\n` +
								JSON.stringify(shaped, null, 2),
						);
					}
					// Chain a caller-provided onPayload (extension request inspection).
					const next = await options?.onPayload?.(shaped, m);
					return (next ?? shaped) as typeof payload;
				},
			} as SimpleStreamOptions);

			for await (const event of inner) stream.push(mapModelToolCallEvent(event));
			stream.end();
		} catch (error) {
			stream.push({
				type: "error",
				reason: "error",
				error: {
					role: "assistant",
					content: [],
					api: model.api,
					provider: model.provider,
					model: model.id,
					usage: {
						input: 0,
						output: 0,
						cacheRead: 0,
						cacheWrite: 0,
						totalTokens: 0,
						cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
					},
					stopReason: "error",
					errorMessage: error instanceof Error ? error.message : String(error),
					timestamp: Date.now(),
				},
			});
			stream.end();
		}
	})();

	return stream;
}

// =============================================================================
// Models — the Mistral Vibe catalog (matches Vibe's model catalog + config)
// =============================================================================

/**
 * Vibe's reasoning_effort wire values (mistralai_vibe_local_harness/vibe/
 * completion_profile/reasoning.py REASONING_WIRE_VALUES[WireFormat.MISTRAL]).
 * Settings go out as written; "off" maps to the explicit "none" for models
 * whose curated level set offers it, and to the model's lowest level for
 * models that cannot turn reasoning off (Vibe's _lowest_reasoning).
 */
const MAP_OFF_NONE: Record<string, string> = { off: "none", high: "high" };
const MAP_LOWEST: Record<string, string> = {
	off: "low",
	low: "low",
	medium: "medium",
	high: "high",
};

function vibeModel(
	id: string,
	name: string,
	opts: {
		input?: ("text" | "image")[];
		contextWindow: number;
		cost?: [number, number, number];
		thinkingLevelMap?: Record<string, string>;
		reasoning?: boolean;
	},
): Model<"mistral-conversations"> {
	const [input = 0.7, output = 2.1, cacheRead = 0.07] = opts.cost ?? [];
	return {
		id,
		name,
		api: "mistral-conversations",
		provider: "pi-vibe",
		baseUrl: MISTRAL_API_BASE,
		reasoning: opts.reasoning ?? true,
		thinkingLevelMap: opts.thinkingLevelMap ?? MAP_OFF_NONE,
		input: opts.input ?? ["text", "image"],
		cost: { input, output, cacheRead, cacheWrite: 0 },
		contextWindow: opts.contextWindow,
		maxTokens: 32768,
	};
}

export const MODELS: Model<"mistral-conversations">[] = [
	// Vibe's curated level set for the Large 4 family is [low, medium, high]:
	// reasoning cannot be turned off, so "off" rides out as the lowest level.
	vibeModel("mistral-large-4", "Mistral Large 4", { contextWindow: 1_048_576, cost: [0.7, 2.1, 0.07], thinkingLevelMap: MAP_LOWEST }),
	vibeModel("mistral-large-4-0", "Mistral Large 4 (pinned)", { contextWindow: 1_048_576, cost: [0.7, 2.1, 0.07], thinkingLevelMap: MAP_LOWEST }),
	vibeModel("mistral-large-latest", "Mistral Large (latest)", { contextWindow: 1_048_576, cost: [0.7, 2.1, 0.07], thinkingLevelMap: MAP_LOWEST }),
	vibeModel("mistral-vibe-cli-latest", "Mistral Medium 3.5", { contextWindow: 262_144, cost: [1.5, 7.5, 0.15] }),
	vibeModel("mistral-medium-latest", "Mistral Medium (latest)", { contextWindow: 262_144, cost: [1.5, 7.5, 0.15] }),
	vibeModel("mistral-vibe-cli-fast", "Mistral Vibe Fast", { contextWindow: 262_144, cost: [0.3, 0.9, 0.03] }),
	vibeModel("mistral-small-latest", "Mistral Small (latest)", { contextWindow: 262_144, cost: [0.1, 0.3, 0.01] }),
	vibeModel("zai-glm-5-3", "Z.ai GLM 5.3", { contextWindow: 1_048_576, input: ["text"] }),
];

// =============================================================================
// Live catalog — fetch Vibe's model facts from the raw GitHub source each load
// =============================================================================

/** Facts parsed from one `KnownModel(...)` block in known_models.py. */
interface VibeModelFacts {
	contextWindow: number;
	input: ("text" | "image")[];
	reasoning: boolean;
	thinkingLevelMap: Record<string, string>;
}

/** Parse every `_NAME = KnownModel(...)` block (paren-balanced) into name → block text. */
function parseKnownModelConstants(text: string): Map<string, string> {
	const blocks = new Map<string, string>();
	const re = /^(_\w+)\s*=\s*KnownModel\(/gm;
	let m: RegExpExecArray | null;
	while ((m = re.exec(text)) !== null) {
		let depth = 0;
		let i = text.indexOf("(", m.index);
		for (; i < text.length; i++) {
			if (text[i] === "(") depth++;
			else if (text[i] === ")") {
				depth--;
				if (depth === 0) break;
			}
		}
		blocks.set(m[1], text.slice(m.index, i + 1));
	}
	return blocks;
}

/** Extract the facts we need from one `KnownModel(...)` block. Null when unparseable. */
function parseFactsBlock(block: string): VibeModelFacts | null {
	const cw = block.match(/context_window=([\d_]+)/);
	if (!cw) return null;
	const contextWindow = Number(cw[1].replace(/_/g, ""));
	if (!Number.isFinite(contextWindow) || contextWindow <= 0) return null;
	const input: ("text" | "image")[] = /TEXT_ONLY/.test(block) ? ["text"] : ["text", "image"];
	let reasoning = true;
	let thinkingLevelMap: Record<string, string> | undefined;
	const rs = block.match(/reasoning=ReasoningSupport\(\(([^)]*)\)\s*,\s*can_turn_off=(True|False)/);
	if (rs) {
		const levels = [...rs[1].matchAll(/"([^"]+)"/g)].map((x) => x[1]);
		if (levels.length === 0) return null;
		// Same mapping as the hardcoded maps: "off" -> "none" when the model can
		// turn reasoning off, else its lowest curated level.
		thinkingLevelMap = { off: rs[2] === "True" ? "none" : levels[0] };
		for (const level of levels) thinkingLevelMap[level] = level;
	} else if (/reasoning=NO_REASONING/.test(block)) {
		reasoning = false;
	}
	return { contextWindow, input, reasoning, thinkingLevelMap: thinkingLevelMap ?? MAP_OFF_NONE };
}

/**
 * Parse the KNOWN_MODELS row table into model id → facts. Only literal-id rows
 * with a plain `_CONST` reference are picked up (the `_claude(...)` /
 * `_openai(...)` helper rows and fnmatch/route patterns are skipped), which in
 * practice yields exactly Vibe's Mistral-family rows.
 */
function parseKnownModelRows(text: string, constants: Map<string, string>): Map<string, VibeModelFacts> {
	const rows = new Map<string, VibeModelFacts>();
	const start = text.indexOf("KNOWN_MODELS");
	if (start === -1) return rows;
	const block = text.slice(start);
	const re = /\(\s*\(([^)]*)\)\s*,\s*(_\w+)\s*,?\s*\)/g;
	let m: RegExpExecArray | null;
	while ((m = re.exec(block)) !== null) {
		const constBlock = constants.get(m[2]);
		if (!constBlock) continue;
		const facts = parseFactsBlock(constBlock);
		if (!facts) continue;
		const ids = [...m[1].matchAll(/"([^"]+)"/g)]
			.map((x) => x[1])
			.filter((id) => !id.includes("*") && !id.includes("[") && !id.includes("/"));
		for (const id of ids) rows.set(id, facts);
	}
	return rows;
}

/**
 * Fetch Vibe's known_models.py from raw.githubusercontent.com and build the model
 * list from it: parsed facts (context window, modalities, reasoning levels)
 * override the hardcoded entries they match; hardcoded names/pricing are kept,
 * and newly-added upstream ids appear with parsed facts and default pricing.
 * Throws on any failure — the caller falls back to MODELS.
 */
async function fetchVibeModels(): Promise<Model<"mistral-conversations">[]> {
	const res = await fetch(VIBE_KNOWN_MODELS_URL, {
		signal: AbortSignal.timeout(MODEL_FETCH_TIMEOUT_MS),
	});
	if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${VIBE_KNOWN_MODELS_URL}`);
	const text = await res.text();
	const rows = parseKnownModelRows(text, parseKnownModelConstants(text));
	if (rows.size === 0) throw new Error(`no model rows parsed from ${VIBE_KNOWN_MODELS_URL}`);

	const byId = new Map(MODELS.map((model) => [model.id, model]));
	for (const [id, facts] of rows) {
		const existing = byId.get(id);
		if (existing) {
			byId.set(id, { ...existing, ...facts });
		} else {
			byId.set(
				id,
				vibeModel(id, id, {
					contextWindow: facts.contextWindow,
					input: facts.input,
					thinkingLevelMap: facts.thinkingLevelMap,
					reasoning: facts.reasoning,
				}),
			);
		}
	}
	return [...byId.values()];
}

/**
 * Fetch Vibe's pyproject.toml from raw.githubusercontent.com and extract the
 * pinned `mistralai==X.Y.Z` dependency — the SDK version Vibe bundles, which
 * its client sends as the user-agent. Throws on any failure — the caller keeps
 * the hardcoded MISTRAL_SDK_VERSION.
 */
async function fetchMistralSdkVersion(): Promise<string> {
	const res = await fetch(VIBE_PYPROJECT_URL, {
		signal: AbortSignal.timeout(MODEL_FETCH_TIMEOUT_MS),
	});
	if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${VIBE_PYPROJECT_URL}`);
	const text = await res.text();
	const pin = text.match(/^\s*"mistralai==([^"]+)"/m);
	if (!pin) throw new Error(`no mistralai pin parsed from ${VIBE_PYPROJECT_URL}`);
	return pin[1];
}

/**
 * Fetch Vibe's live picker catalog (`/v1/model-catalog?surface=vibe-code`) and
 * merge it over `base`: catalog entries update context window, vision, label and
 * reasoning map of known ids and append ids the built-in list lacks. Entries
 * gated behind a plan (`requires` non-null) are skipped, mirroring Vibe's
 * `_hide_reasons`. Throws on any failure — the caller keeps the base list.
 */
async function mergeVibeCatalog(
	base: Model<"mistral-conversations">[],
	apiKey: string | undefined,
): Promise<Model<"mistral-conversations">[]> {
	const headers: Record<string, string> = {};
	if (apiKey) headers.authorization = `Bearer ${apiKey}`;
	const res = await fetch(VIBE_MODEL_CATALOG_URL, {
		signal: AbortSignal.timeout(MODEL_FETCH_TIMEOUT_MS),
		headers,
	});
	if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${VIBE_MODEL_CATALOG_URL}`);
	const data: unknown = await res.json();
	// Tolerant parse, like Vibe's parse_model_catalog_response: only id+label
	// identify an entry; one malformed entry is skipped, never fatal.
	const rawModels = (data as { models?: unknown })?.models;
	if (!Array.isArray(rawModels)) throw new Error(`no models array in ${VIBE_MODEL_CATALOG_URL}`);

	const byId = new Map(base.map((model) => [model.id, model]));
	for (const raw of rawModels) {
		const entry = raw as Record<string, unknown>;
		if (!entry || typeof entry.id !== "string" || typeof entry.label !== "string") continue;
		if (entry.requires != null) continue; // plan-gated: hidden in Vibe's picker too
		const capabilities = (entry.capabilities ?? {}) as Record<string, unknown>;
		const parameters = (entry.parameters ?? {}) as Record<string, unknown>;
		const contextWindow =
			typeof entry.max_context_length === "number" && entry.max_context_length > 0
				? entry.max_context_length
				: 262_144; // Vibe's fallback window for unknown models
		const input: ("text" | "image")[] = capabilities.vision === true ? ["text", "image"] : ["text"];
		const levels = Array.isArray(parameters.reasoning)
			? (parameters.reasoning as unknown[]).filter((l): l is string => typeof l === "string")
			: null;
		const reasoning = levels !== null && levels.length > 0;
		const thinkingLevelMap: Record<string, string> | undefined = levels
			? (() => {
					const map: Record<string, string> = { off: levels.includes("none") ? "none" : levels[0] };
					for (const level of levels) map[level] = level;
					return map;
				})()
			: undefined;
		const existing = byId.get(entry.id);
		byId.set(
			entry.id,
			existing
				? { ...existing, name: entry.label, contextWindow, input, reasoning, ...(thinkingLevelMap ? { thinkingLevelMap } : {}) }
				: vibeModel(entry.id, entry.label, {
						contextWindow,
						input,
						thinkingLevelMap,
						reasoning,
					}),
		);
	}
	return [...byId.values()];
}

// =============================================================================
// Extension entry point
// =============================================================================

export default async function (pi: ExtensionAPI) {
	// Build the catalog on every load from two live sources — Vibe's raw GitHub
	// source (in-code model facts) and Vibe's picker catalog endpoint — layered
	// over the hardcoded MODELS. Each source degrades independently with a
	// warning; with both failing, the built-in catalog is used unchanged.
	let models = MODELS;
	const catalogWarnings: string[] = [];
	try {
		models = await fetchVibeModels();
	} catch (error) {
		catalogWarnings.push(
			`Vibe's GitHub source (${error instanceof Error ? error.message : String(error)})`,
		);
	}
	try {
		// Same resolution order as the provider's auth.apiKey.resolve below:
		// stored /login credential (auth.json), then env var, then $VIBE_HOME/.env.
		const apiKey = (await readStoredApiKey(pi)) || process.env[VIBE_ENV_KEY] || readVibeEnvKey();
		models = await mergeVibeCatalog(models, apiKey);
	} catch (error) {
		catalogWarnings.push(
			`Vibe's model-catalog endpoint (${error instanceof Error ? error.message : String(error)})`,
		);
	}
	const catalogWarning = catalogWarnings.length
		? `[pi-vibe] Could not fetch the model list from ${catalogWarnings.join(" and ")}; ` +
			(catalogWarnings.length === 2 ? "falling back to the built-in catalog." : "using the remaining sources.")
		: undefined;
	if (catalogWarning) console.error(catalogWarning);

	// Refresh the emulated SDK user-agent from Vibe's pyproject.toml pin, so the
	// user-agent tracks the mistralai version Vibe bundles; on failure keep the
	// hardcoded default.
	try {
		const sdkVersion = await fetchMistralSdkVersion();
		mistralSdkUserAgent = `mistral-client-python/${sdkVersion}`;
	} catch (error) {
		console.error(
			`[pi-vibe] Could not fetch the bundled mistralai version (${error instanceof Error ? error.message : String(error)}); ` +
				`using the built-in user-agent (${mistralSdkUserAgent}).`,
		);
	}

	const provider = createProvider({
		id: "pi-vibe",
		name: "Pi Vibe",
		baseUrl: MISTRAL_API_BASE,
		auth: {
			apiKey: {
				name: "Mistral API key (Mistral Vibe)",
				async login(interaction) {
					const key = await interaction.prompt({
						type: "secret",
						message: "Enter MISTRAL_API_KEY",
					});
					interaction.signal.throwIfAborted();
					return { type: "api_key", key };
				},
				async resolve({ ctx, credential, signal }) {
					signal.throwIfAborted();
					// Stored credential (from /login) wins, matching pi's other providers.
					if (credential?.key) {
						return { auth: { apiKey: credential.key }, source: "stored credential" };
					}
					// Vibe's resolution order: MISTRAL_API_KEY env var, then
					// $VIBE_HOME/.env (default ~/.config/vibe/.env).
					const envValue = await ctx.env(VIBE_ENV_KEY);
					if (envValue) return { auth: { apiKey: envValue }, source: `env var ${VIBE_ENV_KEY}` };
					const envFileKey = readVibeEnvKey();
					if (envFileKey) {
						return { auth: { apiKey: envFileKey }, source: join(vibeHome(), ".env") };
					}
					return undefined;
				},
			},
		},
		models,
		api: { ...mistralApi, streamSimple: streamVibe },
	});

	pi.registerProvider(provider);

	if (catalogWarning) {
		pi.on("session_start", (_event, ctx) => {
			ctx.ui.notify(catalogWarning, "warning");
		});
	}
}
