// Run real Pi coding sessions and retain their OpenAI requests for paired serving benchmarks.
import { cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { execFileSync } from "node:child_process";
import { gzipSync } from "node:zlib";
import {
  createAgentSession, DefaultResourceLoader, ModelRuntime, SessionManager, SettingsManager,
} from "@earendil-works/pi-coding-agent";

const [manifestPath, trees, baseUrl, destination, concurrencyArg = "4"] = process.argv.slice(2);
const concurrency = Number(concurrencyArg);
if (!destination || !Number.isInteger(concurrency) || concurrency < 1) {
  throw Error("Usage: node capture.mjs MANIFEST TREES BASE_URL OUTPUT_DIR [CONCURRENCY]");
}
if (existsSync(destination)) throw Error("OUTPUT_DIR must be new");
mkdirSync(destination, { recursive: true });
const root = mkdtempSync(join(tmpdir(), "pi-coding-"));
const agentDir = join(root, "settings");
mkdirSync(agentDir);
const runtime = await ModelRuntime.create({
  authPath: join(agentDir, "auth.json"), modelsPath: null, allowModelNetwork: false,
});
runtime.registerProvider("local-bench", {
  baseUrl, api: "openai-completions", apiKey: "local",
  models: [{
    id: "qwen35", name: "Qwen3.5-35B-A3B", reasoning: false, input: ["text"],
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    contextWindow: 32768, maxTokens: 768,
    compat: { supportsDeveloperRole: false, supportsStore: false, supportsStrictMode: false },
  }],
});
const model = runtime.getModel("local-bench", "qwen35");
if (!model) throw Error("Pi failed to register the local model");
const tasks = JSON.parse(readFileSync(manifestPath)).tasks;

async function runTask(task) {
  const cwd = join(root, task.id);
  cpSync(resolve(trees, task.id), cwd, { recursive: true });
  execFileSync("git", ["init", "-q"], { cwd });
  execFileSync("git", ["add", "."], { cwd });
  execFileSync("git", ["-c", "user.name=Pi", "-c", "user.email=pi@localhost",
    "commit", "-qm", "Task starting tree"], { cwd });
  const settings = SettingsManager.inMemory({
    compaction: { enabled: false }, retry: { enabled: false, provider: { maxRetries: 0 } },
  });
  const loader = new DefaultResourceLoader({
    cwd, agentDir, settingsManager: settings, noExtensions: true, noSkills: true,
    noPromptTemplates: true, noThemes: true, noContextFiles: true,
  });
  await loader.reload();
  const { session } = await createAgentSession({
    cwd, agentDir, model, modelRuntime: runtime, resourceLoader: loader,
    sessionManager: SessionManager.inMemory(cwd), settingsManager: settings,
    thinkingLevel: "off", tools: ["read", "bash", "edit", "write"],
  });
  const requests = [];
  const turns = [];
  const actions = [];
  const limit = 12;
  let atLimit = false;
  session.agent.onPayload = raw => {
    if (requests.length >= limit) throw Error("Pi capture turn limit reached");
    const body = {
      model: raw.model, tools: raw.tools, messages: raw.messages, temperature: 0,
      max_tokens: 768, stream: true, stream_options: { include_usage: true },
      chat_template_kwargs: { enable_thinking: false },
    };
    requests.push(body);
    return body;
  };
  session.subscribe(e => {
    if (e.type === "turn_end" && requests.length >= limit && e.toolResults.length) {
      atLimit = true;
      session.agent.abort();
    }
    if (e.type === "tool_execution_end") actions.push({ name: e.toolName, error: e.isError });
    if (e.type === "message_end" && e.message.role === "assistant") {
      const m = e.message;
      if (turns.length < requests.length) {
        turns.push({ usage: m.usage, stop: m.stopReason, error: m.errorMessage });
      }
    }
  });
  const started = performance.now();
  const timeout = setTimeout(() => session.agent.abort(), 300_000);
  try {
    await session.prompt(task.issue + "\n\nFix the issue in this working tree. Keep test files unchanged.");
  } finally {
    clearTimeout(timeout);
    session.dispose();
  }
  const seconds = (performance.now() - started) / 1000;
  const summary = { id: task.id, seconds, atLimit, turns, actions, requests: requests.length };
  writeFileSync(join(destination, task.id + ".json.gz"), gzipSync(JSON.stringify({ ...summary, payloads: requests })));
  console.log(JSON.stringify({ id: task.id, seconds, turns: turns.length, calls: actions.length, stop: turns.at(-1)?.stop }));
  return summary;
}

const summaries = [];
let cursor = 0;
await Promise.all(Array.from({ length: Math.min(concurrency, tasks.length) }, async () => {
  while (cursor < tasks.length) summaries.push(await runTask(tasks[cursor++]));
}));
writeFileSync(join(destination, "sessions.json"), JSON.stringify(summaries, null, 2) + "\n");
if (summaries.some(s => !s.requests || s.turns.some(t => t.stop === "error" || t.stop === "aborted"))) {
  process.exitCode = 1;
}
