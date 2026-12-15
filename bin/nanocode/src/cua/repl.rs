use std::{process::Stdio, sync::Arc, time::Instant};

use nanocode_computer::stream::{ControlGate, repl_should_abort, settle_budget_for_action};
use nanocode_executor::process::{Child, ChildStdin, ChildStdout, Command};
use nanocode_io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use serde_json::{Value, json};

use crate::host::Result;

const NODE_REPL_WORKER: &str = r#"
const vm = require("node:vm");
const readline = require("node:readline");

let nextCallId = 1;
const pendingCalls = new Map();
let activeLogs = [];
let doneSummary = null;
let pendingSyntaxPrefix = "";

function send(msg) {
  process.stdout.write(JSON.stringify(msg) + "\n");
}

function callHost(tool, args) {
  const id = nextCallId++;
  return new Promise((resolve, reject) => {
    pendingCalls.set(id, { resolve, reject });
    send({ type: "call", id, tool, args: args || {} });
  });
}

function formatArg(a) {
  if (typeof a === "string") return a;
  try { return JSON.stringify(a); } catch (_) { return String(a); }
}

function parseKeySpec(key, optsOrMods, durationMs) {
  if (typeof key === "object" && key !== null) {
    return key;
  }
  const raw = String(key || "").trim();
  const parts = raw.split("+").map((p) => p.trim()).filter(Boolean);
  const modifiers = [];
  let mainKey = raw;
  if (parts.length > 1) {
    mainKey = parts[parts.length - 1];
    for (let i = 0; i < parts.length - 1; i++) {
      const m = parts[i].toLowerCase();
      if (m === "super" || m === "meta" || m === "command" || m === "cmd") modifiers.push("cmd");
      else if (m === "control" || m === "ctrl") modifiers.push("ctrl");
      else if (m === "option" || m === "alt") modifiers.push("alt");
      else if (m === "shift") modifiers.push("shift");
    }
  }
  if (Array.isArray(optsOrMods)) {
    for (const m of optsOrMods) modifiers.push(String(m));
  }
  const normalizedKey = mainKey.toLowerCase() === "return" ? "return"
    : mainKey.toLowerCase() === "enter" ? "return"
    : mainKey.toLowerCase() === "escape" ? "escape"
    : mainKey.toLowerCase() === "esc" ? "escape"
    : mainKey.toLowerCase() === "backspace" ? "backspace"
    : mainKey.toLowerCase() === "tab" ? "tab"
    : mainKey.toLowerCase() === "space" ? "space"
    : mainKey;
  const args = { key: normalizedKey };
  if (modifiers.length) args.modifiers = modifiers;
  const dur = typeof durationMs === "number"
    ? durationMs
    : (optsOrMods && typeof optsOrMods === "object" && typeof optsOrMods.durationMs === "number")
      ? optsOrMods.durationMs
      : undefined;
  if (typeof dur === "number") args.duration_ms = dur;
  return args;
}

function parseClickArgs(target, yOrOpts, maybeOpts) {
  if (typeof target === "number" && typeof yOrOpts === "number") {
    return Object.assign({ x: target, y: yOrOpts }, maybeOpts || {});
  }
  if (typeof target === "number") {
    const out = { element_index: target };
    const opts = (typeof yOrOpts === "object" && yOrOpts !== null) ? yOrOpts : {};
    if (opts.mouseButton || opts.button) {
      const b = String(opts.mouseButton || opts.button).toLowerCase();
      out.button = b === "r" || b === "right" ? "right" : b === "m" || b === "middle" ? "middle" : "left";
    }
    if (typeof opts.clickCount === "number" || typeof opts.count === "number") {
      out.count = opts.clickCount || opts.count;
    }
    if (typeof opts.durationMs === "number" || typeof opts.duration_ms === "number") {
      out.duration_ms = opts.durationMs || opts.duration_ms;
    }
    if (Array.isArray(opts.modifiers)) out.modifiers = opts.modifiers;
    return out;
  }
  if (Array.isArray(target) && target.length >= 2) {
    const out = { x: Number(target[0]), y: Number(target[1]) };
    const opts = (typeof yOrOpts === "object" && yOrOpts !== null) ? yOrOpts : {};
    if (opts.mouseButton || opts.button) {
      const b = String(opts.mouseButton || opts.button).toLowerCase();
      out.button = b === "r" || b === "right" ? "right" : b === "m" || b === "middle" ? "middle" : "left";
    }
    if (typeof opts.clickCount === "number" || typeof opts.count === "number") {
      out.count = opts.clickCount || opts.count;
    }
    if (typeof opts.durationMs === "number" || typeof opts.duration_ms === "number") {
      out.duration_ms = opts.durationMs || opts.duration_ms;
    }
    if (Array.isArray(opts.modifiers)) out.modifiers = opts.modifiers;
    return out;
  }
  if (typeof target === "object" && target !== null) {
    return target;
  }
  return {};
}

function parseDirection(d) {
  const s = String(d || "down").toLowerCase();
  if (s === "u" || s === "up") return "up";
  if (s === "l" || s === "left") return "left";
  if (s === "r" || s === "right") return "right";
  return "down";
}

const sky = {
  click(target, yOrOpts, opts) {
    return callHost("click", parseClickArgs(target, yOrOpts, opts));
  },
  drag(fromOrOpts, toOrFromY, toX, toY) {
    if (Array.isArray(fromOrOpts) && Array.isArray(toOrFromY)) {
      return callHost("drag", {
        from_x: Number(fromOrOpts[0]),
        from_y: Number(fromOrOpts[1]),
        to_x: Number(toOrFromY[0]),
        to_y: Number(toOrFromY[1]),
      });
    }
    if (typeof fromOrOpts === "object" && fromOrOpts !== null) {
      return callHost("drag", fromOrOpts);
    }
    return callHost("drag", { from_x: fromOrOpts, from_y: toOrFromY, to_x: toX, to_y: toY });
  },
  typeText(text) { return callHost("type_text", { text: String(text) }); },
  type_text(text) { return callHost("type_text", { text: String(text) }); },
  paste(text) { return callHost("paste", { text: String(text) }); },
  pressKey(key, optsOrMods, durationMs) {
    return callHost("press_key", parseKeySpec(key, optsOrMods, durationMs));
  },
  press_key(key, optsOrMods, durationMs) { return sky.pressKey(key, optsOrMods, durationMs); },
  scroll(targetOrOpts, dirOrY, pagesOrDx, dy) {
    if (Array.isArray(targetOrOpts)) {
      const pages = typeof pagesOrDx === "number" ? pagesOrDx : (pagesOrDx && pagesOrDx.pixels ? pagesOrDx.pixels / 240 : 1);
      return callHost("scroll", {
        x: Number(targetOrOpts[0]),
        y: Number(targetOrOpts[1]),
        direction: parseDirection(dirOrY),
        pages,
      });
    }
    if (typeof targetOrOpts === "number" && typeof dirOrY === "string") {
      const pages = typeof pagesOrDx === "number" ? pagesOrDx : 1;
      return callHost("scroll", {
        element_index: targetOrOpts,
        direction: parseDirection(dirOrY),
        pages,
      });
    }
    if (typeof targetOrOpts === "object" && targetOrOpts !== null) {
      return callHost("scroll", targetOrOpts);
    }
    return callHost("scroll", { x: targetOrOpts, y: dirOrY, dx: pagesOrDx || 0, dy: dy || 0 });
  },
  setValue(element_index, value) {
    if (typeof element_index === "object" && element_index !== null) {
      return callHost("set_value", element_index);
    }
    return callHost("set_value", { element_index, value: String(value) });
  },
  set_value(element_index, value) { return sky.setValue(element_index, value); },
  selectText(element_index, text) {
    if (typeof element_index === "object" && element_index !== null) {
      return callHost("select_text", element_index);
    }
    return callHost("select_text", { element_index, text: String(text) });
  },
  select_text(element_index, text) { return sky.selectText(element_index, text); },
  performSecondaryAction(element_index, action) {
    if (typeof element_index === "object" && element_index !== null) {
      return callHost("perform_secondary_action", element_index);
    }
    return callHost("perform_secondary_action", { element_index, action: String(action) });
  },
  perform_secondary_action(element_index, action) { return sky.performSecondaryAction(element_index, action); },
  async getAXState(opts) {
    const o = opts || {};
    const res = await callHost("observe", {
      include_ax: true,
      include_screenshot: false,
      disable_diff: Boolean(o.disableDiffing || o.disable_diff),
    });
    const text = (res && typeof res === "object" && typeof res.ax_summary === "string")
      ? res.ax_summary
      : formatArg(res);
    if (o.emit !== false) activeLogs.push(text);
    return text;
  },
  async getScreenshot(opts) {
    const res = await callHost("observe", {
      include_ax: false,
      include_screenshot: true,
    });
    return res;
  },
  async getAXStateAndScreenshot(opts) {
    const o = opts || {};
    const res = await callHost("observe", {
      include_ax: true,
      include_screenshot: true,
      disable_diff: Boolean(o.disableDiffing || o.disable_diff),
    });
    const state = (res && typeof res === "object" && typeof res.ax_summary === "string")
      ? res.ax_summary
      : formatArg(res);
    if (o.emit !== false) activeLogs.push(state);
    return { state, screenshot: res };
  },
  observe(opts) {
    const o = opts || {};
    return callHost("observe", Object.assign({
      include_ax: true,
      include_screenshot: false,
      disable_diff: Boolean(o.disableDiffing || o.disable_diff),
    }, o));
  },
  axTree(opts) { return sky.getAXState(opts); },
  annotate(opts) { return callHost("screen_annotate", opts || {}); },
  screen_annotate(opts) { return callHost("screen_annotate", opts || {}); },
  ink(commands) {
    const script = Array.isArray(commands) ? commands.join("\n") : String(commands || "");
    return callHost("screen_annotate", { op: "ink", commands: script });
  },
  clearAnnotations() { return callHost("screen_annotate", { op: "clear" }); },
  waitForChange(timeout_ms) {
    return callHost("observe", {
      include_ax: false,
      include_screenshot: true,
      wait_for_change_ms: Math.min(Math.max(10, Number(timeout_ms) || 220), 2000),
    });
  },
  listApps(best_effort) { return callHost("list_apps", { best_effort: Boolean(best_effort) }); },
  listWindows() { return callHost("list_windows", {}); },
  clipboardRead() { return callHost("clipboard_read", {}); },
  clipboardWrite(text) { return callHost("clipboard_write", { text: String(text) }); },
  sleep(ms) {
    const clamped = Math.min(Math.max(0, Number(ms) || 0), 5000);
    return new Promise((r) => setTimeout(r, clamped));
  },
  write(...args) { activeLogs.push(args.map(formatArg).join(" ")); },
};

const nodeRepl = {
  write(...args) { activeLogs.push(args.map(formatArg).join(" ")); },
  async emitImage() { return undefined; },
};

const cua = {
  computer: { target: "mac" },
  async getApp() { return sky; },
  async getFrontmostApp() { return sky; },
  async getState() {
    const apps = await sky.listApps(false);
    const ax = await sky.getAXState({ emit: true });
    return { apps, ax };
  },
  listApps: sky.listApps,
  listWindows: sky.listWindows,
  sleep: sky.sleep,
  write: sky.write,
};

function done(summary) {
  doneSummary = String(summary || "completed");
  return doneSummary;
}

const sandbox = {
  app: sky,
  sky,
  cua,
  nodeRepl,
  done,
  sleep: sky.sleep,
  write: sky.write,
  setTimeout,
  clearTimeout,
  console: {
    log: (...args) => activeLogs.push(args.map(formatArg).join(" ")),
    warn: (...args) => activeLogs.push("WARN: " + args.map(formatArg).join(" ")),
    error: (...args) => activeLogs.push("ERR: " + args.map(formatArg).join(" ")),
  },
};
sandbox.globalThis = sandbox;
const ctx = vm.createContext(sandbox);

function hoistSimpleTopDecl(code) {
  const m = code.match(/^\s*(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=(.+)$/s);
  if (m) return "globalThis." + m[1] + " =" + m[2];
  return code;
}

async function handleEval(msg) {
  activeLogs = [];
  doneSummary = null;
  const candidate = pendingSyntaxPrefix ? (pendingSyntaxPrefix + "\n" + msg.code) : msg.code;
  const source = msg.streaming ? hoistSimpleTopDecl(candidate) : candidate;
  try {
    const wrapped = "(async () => {\n" + source + "\n})()";
    const result = await vm.runInContext(wrapped, ctx, { filename: "cua_repl.js" });
    pendingSyntaxPrefix = "";
    send({
      type: "eval_done",
      id: msg.id,
      logs: activeLogs,
      value: result === undefined ? null : result,
      done_summary: doneSummary,
      deferred: false,
      error: null,
    });
  } catch (err) {
    if (msg.streaming && err && err.name === "SyntaxError") {
      pendingSyntaxPrefix = candidate;
      send({
        type: "eval_done",
        id: msg.id,
        logs: [],
        value: null,
        done_summary: null,
        deferred: true,
        error: null,
      });
      return;
    }
    pendingSyntaxPrefix = "";
    send({
      type: "eval_done",
      id: msg.id,
      logs: activeLogs,
      value: null,
      done_summary: doneSummary,
      deferred: false,
      error: err && err.stack ? String(err.stack) : String(err),
    });
  }
}

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on("line", (line) => {
  if (!line.trim()) return;
  let msg;
  try { msg = JSON.parse(line); } catch (_) { return; }
  if (msg.type === "eval") {
    void handleEval(msg);
  } else if (msg.type === "flush_pending") {
    if (pendingSyntaxPrefix) {
      const code = pendingSyntaxPrefix;
      pendingSyntaxPrefix = "";
      void handleEval({ id: msg.id, code, streaming: false });
    } else {
      send({ type: "eval_done", id: msg.id, logs: [], value: null, done_summary: null, deferred: false, error: null });
    }
  } else if (msg.type === "call_result") {
    const entry = pendingCalls.get(msg.id);
    if (!entry) return;
    pendingCalls.delete(msg.id);
    if (msg.error) entry.reject(new Error(msg.error));
    else entry.resolve(msg.result);
  }
});
"#;

pub(super) trait ReplHost {
    async fn dispatch(&mut self, tool: &str, args: Value) -> Result<Value>;
}

pub(super) struct ReplStepReport {
    pub elapsed_ms: u64,
    pub ok: bool,
}

pub(super) struct ReplEvalOutcome {
    pub output_text: String,
    pub steps: Vec<ReplStepReport>,
    pub final_frame_result: Option<Value>,
    pub done_summary: Option<String>,
}

pub(super) struct CuaJsRepl {
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    lines: Option<nanocode_io::Lines<BufReader<ChildStdout>>>,
    next_eval_id: u64,
}

impl CuaJsRepl {
    pub(super) fn new() -> Self {
        Self {
            child: None,
            stdin: None,
            lines: None,
            next_eval_id: 1,
        }
    }

    pub(super) fn prewarm(&mut self) {
        let _ = self.ensure_started();
    }

    pub(super) fn reset(&mut self) {
        self.stdin = None;
        self.lines = None;
        if let Some(mut child) = self.child.take() {
            let _ = child.start_kill();
        }
    }

    fn ensure_started(&mut self) -> Result<()> {
        if self.child.is_some() {
            return Ok(());
        }
        let mut child = Command::new("node")
            .arg("-e")
            .arg(NODE_REPL_WORKER)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("failed to spawn node for persistent JS REPL: {e}"))?;
        let stdin = child.stdin.take().ok_or("node REPL stdin unavailable")?;
        let stdout = child.stdout.take().ok_or("node REPL stdout unavailable")?;
        self.child = Some(child);
        self.stdin = Some(stdin);
        self.lines = Some(BufReader::new(stdout).lines());
        Ok(())
    }

    pub(super) async fn eval<H: ReplHost>(
        &mut self,
        code: &str,
        pid: i64,
        gate: &Arc<ControlGate>,
        host: &mut H,
    ) -> Result<ReplEvalOutcome> {
        self.eval_inner(code, pid, gate, host, false, true).await
    }

    pub(super) async fn eval_streamed_statement<H: ReplHost>(
        &mut self,
        statement: &str,
        pid: i64,
        gate: &Arc<ControlGate>,
        host: &mut H,
    ) -> Result<ReplEvalOutcome> {
        self.eval_inner(statement, pid, gate, host, true, false).await
    }

    pub(super) async fn flush_streamed<H: ReplHost>(
        &mut self,
        pid: i64,
        gate: &Arc<ControlGate>,
        host: &mut H,
    ) -> Result<ReplEvalOutcome> {
        self.ensure_started()?;
        let eval_id = self.next_eval_id;
        self.next_eval_id += 1;
        let mut req = serde_json::to_string(&json!({
            "type": "flush_pending",
            "id": eval_id,
        }))?;
        req.push('\n');
        let stdin = self.stdin.as_mut().ok_or("node REPL stdin closed")?;
        stdin.write_all(req.as_bytes()).await?;
        stdin.flush().await?;
        self.pump_until_done(pid, gate, host, false).await
    }

    async fn eval_inner<H: ReplHost>(
        &mut self,
        code: &str,
        pid: i64,
        gate: &Arc<ControlGate>,
        host: &mut H,
        streaming: bool,
        capture_final_frame: bool,
    ) -> Result<ReplEvalOutcome> {
        self.ensure_started()?;
        let eval_id = self.next_eval_id;
        self.next_eval_id += 1;

        let mut req = serde_json::to_string(&json!({
            "type": "eval",
            "id": eval_id,
            "code": code,
            "streaming": streaming,
        }))?;
        req.push('\n');
        let stdin = self.stdin.as_mut().ok_or("node REPL stdin closed")?;
        stdin.write_all(req.as_bytes()).await?;
        stdin.flush().await?;
        self.pump_until_done(pid, gate, host, capture_final_frame)
            .await
    }

    async fn pump_until_done<H: ReplHost>(
        &mut self,
        pid: i64,
        gate: &Arc<ControlGate>,
        host: &mut H,
        capture_final_frame: bool,
    ) -> Result<ReplEvalOutcome> {
        let mut steps = Vec::new();
        let mut latest_frame_result: Option<Value> = None;
        let mut saw_ui_action = false;

        loop {
            let line = self
                .lines
                .as_mut()
                .ok_or("node REPL stdout closed")?
                .next_line()
                .await?
                .ok_or("node REPL exited unexpectedly")?;
            let msg: Value = serde_json::from_str(&line)?;
            match msg["type"].as_str().unwrap_or_default() {
                "call" => {
                    let call_id = msg["id"].as_u64().unwrap_or(0);
                    let tool = msg["tool"].as_str().unwrap_or_default().to_owned();
                    let mut args = msg["args"].clone();
                    if let Some(reason) = repl_should_abort(gate) {
                        let mut reply = serde_json::to_string(&json!({
                            "type": "call_result",
                            "id": call_id,
                            "error": format!("interrupted:{}", reason.name()),
                        }))?;
                        reply.push('\n');
                        if let Some(stdin) = self.stdin.as_mut() {
                            let _ = stdin.write_all(reply.as_bytes()).await;
                            let _ = stdin.flush().await;
                        }
                        continue;
                    }
                    if let Some(map) = args.as_object_mut() {
                        map.entry("pid".to_owned()).or_insert_with(|| pid.into());
                        if tool != "screen_annotate" && tool != "observe" {
                            saw_ui_action = true;
                            map.entry("auto_focus".to_owned())
                                .or_insert_with(|| true.into());
                            map.entry("include_screenshot".to_owned())
                                .or_insert_with(|| false.into());
                            let wait_ms = settle_wait_ms(&tool);
                            map.entry("wait_for_change_ms".to_owned())
                                .or_insert_with(|| wait_ms.into());
                        }
                    }
                    let t0 = Instant::now();
                    let result = host.dispatch(&tool, args).await;
                    let elapsed_ms = t0.elapsed().as_millis() as u64;
                    let reply_json = match result {
                        Ok(res) if res["isError"] == true => {
                            let err_text = extract_text(&res);
                            steps.push(ReplStepReport {
                                elapsed_ms,
                                ok: false,
                            });
                            json!({
                                "type": "call_result",
                                "id": call_id,
                                "error": err_text,
                            })
                        }
                        Ok(res) => {
                            let has_img = res["content"]
                                .as_array()
                                .is_some_and(|arr| arr.iter().any(|it| it["type"] == "image"));
                            if has_img {
                                latest_frame_result = Some(res.clone());
                            }
                            steps.push(ReplStepReport {
                                elapsed_ms,
                                ok: true,
                            });
                            let payload = if !res["structuredContent"].is_null() {
                                res["structuredContent"].clone()
                            } else {
                                Value::String(extract_text(&res))
                            };
                            json!({
                                "type": "call_result",
                                "id": call_id,
                                "result": payload,
                            })
                        }
                        Err(err) => {
                            steps.push(ReplStepReport {
                                elapsed_ms,
                                ok: false,
                            });
                            json!({
                                "type": "call_result",
                                "id": call_id,
                                "error": err.to_string(),
                            })
                        }
                    };
                    let mut reply = serde_json::to_string(&reply_json)?;
                    reply.push('\n');
                    let stdin = self.stdin.as_mut().ok_or("node REPL stdin closed")?;
                    stdin.write_all(reply.as_bytes()).await?;
                    stdin.flush().await?;
                }
                "eval_done" => {
                    if capture_final_frame
                        && saw_ui_action
                        && latest_frame_result.is_none()
                        && gate.interrupted().is_none()
                    {
                        if let Ok(obs) = host
                            .dispatch(
                                "observe",
                                json!({"pid": pid, "include_screenshot": true, "include_ax": false}),
                            )
                            .await
                        {
                            latest_frame_result = Some(obs);
                        }
                    }
                    let logs: Vec<String> = msg["logs"]
                        .as_array()
                        .map(|arr| {
                            arr.iter()
                                .filter_map(|v| v.as_str().map(str::to_owned))
                                .collect()
                        })
                        .unwrap_or_default();
                    let err_opt = msg["error"].as_str().map(str::to_owned);
                    let done_summary = msg["done_summary"].as_str().map(str::to_owned);
                    let mut lines_out = Vec::new();
                    if !logs.is_empty() {
                        lines_out.push(logs.join("\n"));
                    }
                    if !msg["value"].is_null() && done_summary.is_none() {
                        lines_out.push(format!("=> {}", msg["value"]));
                    }
                    if let Some(err) = &err_opt {
                        lines_out.push(format!("ERROR: {err}"));
                    }
                    if !steps.is_empty() || err_opt.is_some() {
                        lines_out.push(format!(
                            "[cua_repl ok={} calls={} driver_ms={}]",
                            err_opt.is_none(),
                            steps.len(),
                            steps.iter().map(|s| s.elapsed_ms).sum::<u64>()
                        ));
                    }
                    return Ok(ReplEvalOutcome {
                        output_text: lines_out.join("\n"),
                        steps,
                        final_frame_result: latest_frame_result,
                        done_summary,
                    });
                }
                _ => {}
            }
        }
    }
}

impl Drop for CuaJsRepl {
    fn drop(&mut self) {
        self.reset();
    }
}

pub(super) fn settle_wait_ms(tool: &str) -> u64 {
    settle_budget_for_action(tool)
}

fn extract_text(result: &Value) -> String {
    result["content"]
        .as_array()
        .map(|items| {
            items
                .iter()
                .filter(|item| item["type"] == "text")
                .filter_map(|item| item["text"].as_str())
                .collect::<Vec<_>>()
                .join("\n")
        })
        .unwrap_or_default()
}
