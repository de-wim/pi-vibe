/**
 * Mistral Vibe provider for Pi.
 *
 * Registers a "mistral-vibe" provider that talks to the Mistral API in exactly
 * the same way the Mistral Vibe coding harness does, so requests are
 * indistinguishable from a Mistral Vibe client on the server side:
 *
 *   - Same endpoint:      POST https://api.mistral.ai/v1/chat/completions (SSE)
 *   - Same credential:    MISTRAL_API_KEY (env var first, then $VIBE_HOME/.env —
 *                         Vibe's own resolution order)
 *   - Same client headers: user-agent "mistral-client-python/<sdk version>"
 *                         (what Vibe's bundled Mistral SDK sends), and no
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

/** Vibe release emulated by this provider (request `metadata.version`). */
const VIBE_VERSION = "3.1.5";
/** Version of the `mistralai` Python SDK bundled with Vibe (user-agent). */
const MISTRAL_SDK_VERSION = "3.5.0";
const MISTRAL_SDK_USER_AGENT = `mistral-client-python/${MISTRAL_SDK_VERSION}`;
/** Vibe's default completion endpoint (server URL; /v1/chat/completions is appended). */
const MISTRAL_API_BASE = "https://api.mistral.ai";
const VIBE_ENV_KEY = "MISTRAL_API_KEY";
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

/** Reshape one message to Vibe's wire shape. Operates on Pi's internal form. */
function shapeMessage(message: unknown): unknown {
	if (!message || typeof message !== "object") return message;
	const msg = { ...(message as Record<string, unknown>) };
	switch (msg.role) {
		case "assistant": {
			// Vibe never sends the `prefix` flag.
			delete msg.prefix;
			// Vibe's replayed tool calls carry only id/type/function (no index).
			if (Array.isArray(msg.toolCalls)) {
				msg.toolCalls = (msg.toolCalls as Array<Record<string, unknown>>).map((tc) => {
					if (!tc || typeof tc !== "object") return tc;
					const { index: _index, ...rest } = tc;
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
			if (msg.content === undefined && hasToolCalls) msg.content = null; // Vibe: explicit null next to tool calls
			if (msg.content === undefined && !hasToolCalls) delete msg.content;
			break;
		}
		case "user":
		case "tool": {
			if (Array.isArray(msg.content)) {
				const hasImages = (msg.content as Array<Record<string, unknown>>).some(
					(c) => c?.type === "image_url",
				);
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

	// Messages to Vibe's exact wire shape.
	if (Array.isArray(shaped.messages)) {
		shaped.messages = (shaped.messages as unknown[]).map(shapeMessage);
	}

	// Tools: bare function definitions, no `strict` field.
	if (Array.isArray(shaped.tools)) {
		shaped.tools = (shaped.tools as Array<Record<string, unknown>>).map((tool) => {
			const fn = tool?.function as Record<string, unknown> | undefined;
			if (fn && "strict" in fn) {
				const { strict: _strict, ...rest } = fn;
				return { ...tool, function: rest };
			}
			return tool;
		});
	}

	return orderPayload(shaped);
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

			const debug = process.env.PI_MISTRAL_VIBE_DEBUG === "1";

			const inner = mistralApi.streamSimple({ ...model, baseUrl: model.baseUrl || MISTRAL_API_BASE }, context, {
				...options,
				apiKey,
				// Vibe's client headers: the bundled Mistral SDK's user agent, and
				// no x-affinity (null suppresses Pi's session-affinity header).
				headers: { "user-agent": MISTRAL_SDK_USER_AGENT, "x-affinity": null, ...options?.headers },
				onPayload: async (payload, m) => {
					const shaped = shapeVibePayload(payload as Record<string, unknown>, options);
					if (debug) {
						console.error(
							`[mistral-vibe] POST ${model.baseUrl || MISTRAL_API_BASE}/v1/chat/completions\n` +
								JSON.stringify(shaped, null, 2),
						);
					}
					// Chain a caller-provided onPayload (extension request inspection).
					const next = await options?.onPayload?.(shaped, m);
					return (next ?? shaped) as typeof payload;
				},
			} as SimpleStreamOptions);

			for await (const event of inner) stream.push(event);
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
	},
): Model<"mistral-conversations"> {
	const [input = 0.7, output = 2.1, cacheRead = 0.07] = opts.cost ?? [];
	return {
		id,
		name,
		api: "mistral-conversations",
		provider: "mistral-vibe",
		baseUrl: MISTRAL_API_BASE,
		reasoning: true,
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
// Extension entry point
// =============================================================================

export default function (pi: ExtensionAPI) {
	const provider = createProvider({
		id: "mistral-vibe",
		name: "Mistral Vibe",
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
		models: MODELS,
		api: { ...mistralApi, streamSimple: streamVibe },
	});

	pi.registerProvider(provider);
}
