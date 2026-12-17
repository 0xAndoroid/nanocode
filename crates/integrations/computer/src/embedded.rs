use crate::{
    App, AppIdentity, Button, Chord, Direction, Leases, Modifiers, Policy,
    macos::{
        self,
        capture::{CaptureHub, CaptureRequest},
    },
    session::{
        ChecklistItem, InkAction, LiveHud, LiveSnapshot, LiveStep, ScreenAnnotation,
        TURBO_CAPTURE_FPS, TURBO_WAIT_BUDGET_MS, parse_ink_commands,
    },
    stream::{
        ActionFence, BATCH_STEPS_MAX, CachedWindow, ControlGate, DesktopMode, FocusTarget,
        Freshness, InterruptReason, TargetCache, check_deadline, step_line,
        validate_hold_duration_ms, validate_wait_budget_ms,
    },
    worker::{STOPPED, Worker},
};
use nanocode_io::{AsyncBufReadExt, AsyncRead, AsyncWrite, AsyncWriteExt, BufReader};
use nanocode_mcp::RpcError;
use nanocode_sync::Atom;
use nanocode_sys::base64::STANDARD;
use serde_json::{Map, Value, json};
use std::{collections::HashMap, sync::Arc, time::Duration};

const PROTOCOL_VERSION: &str = "2025-06-18";
const PARSE_ERROR: i64 = -32700;
const INVALID_REQUEST: i64 = -32600;
const METHOD_NOT_FOUND: i64 = -32601;
const INTERNAL_ERROR: i64 = -32603;
const SHIM_THREAD: &str = "nanocode-cua-driver";
const MAX_SCREENSHOT_B64: usize = 2_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Permissions {
    pub accessibility: bool,
    pub screen_recording: bool,
}

pub fn permissions() -> Permissions {
    Permissions {
        accessibility: macos::trusted(),
        screen_recording: macos::screen_recording(),
    }
}

pub fn request_permissions() -> Permissions {
    Permissions {
        accessibility: macos::request_trust(),
        screen_recording: macos::request_screen_recording(),
    }
}

pub async fn app_permissions(app: &std::path::Path, request: bool) -> Result<Permissions, String> {
    let stream = crate::bundle::launch(app).await?;
    let (reader, mut writer) = stream.into_split();
    let payload = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "nanocode/permissions",
        "params": {"request": request},
    });
    let mut line = serde_json::to_string(&payload).map_err(|error| error.to_string())?;
    line.push('\n');
    writer
        .write_all(line.as_bytes())
        .await
        .map_err(|error| format!("write to {} failed: {error}", app.display()))?;
    writer
        .flush()
        .await
        .map_err(|error| format!("flush to {} failed: {error}", app.display()))?;
    let mut lines = BufReader::new(reader).lines();
    let reply = lines
        .next_line()
        .await
        .map_err(|error| format!("read from {} failed: {error}", app.display()))?
        .ok_or_else(|| format!("{} closed before answering permissions", app.display()))?;
    let parsed: Value = serde_json::from_str(&reply)
        .map_err(|error| format!("bad JSON from {}: {error}", app.display()))?;
    let granted = &parsed["result"];
    let flag = |name: &str| {
        granted[name]
            .as_bool()
            .ok_or_else(|| format!("{} answered no {name} permission: {granted}", app.display()))
    };
    Ok(Permissions {
        accessibility: flag("accessibility")?,
        screen_recording: flag("screen_recording")?,
    })
}

pub async fn relay(app: &std::path::Path) -> Result<(), String> {
    let (mut reader, mut writer) = crate::bundle::launch(app).await?.into_split();
    let mut stdin = nanocode_executor::fs::stdin();
    let mut stdout = nanocode_executor::fs::stdout();
    let (sent, received) = nanocode_sync::join!(
        async {
            let sent = nanocode_io::copy(&mut stdin, &mut writer).await;
            let _ = writer.shutdown().await;
            sent
        },
        nanocode_io::copy(&mut reader, &mut stdout)
    );
    sent.and(received)
        .map(|_| ())
        .map_err(|error| format!("relay to {} stopped: {error}", app.display()))
}

#[derive(Clone)]
pub struct SessionConfig {
    pub mode: DesktopMode,
    pub policy: Option<Policy>,
    pub lease_idle: Duration,
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self {
            mode: DesktopMode::Interactive,
            policy: None,
            lease_idle: Duration::from_secs(180),
        }
    }
}

pub struct DesktopSession {
    capture: CaptureHub,
    gate: Arc<ControlGate>,
    hud: Arc<LiveHud>,
    leases: Arc<Atom<Leases>>,
    mode: Arc<Atom<DesktopMode>>,
    policy: Option<Policy>,
    cache: TargetCache,
    ax_diff: crate::ax_diff::AxDiffEngine,
    fences: HashMap<i64, ActionFence>,
    next_fence: u64,
}

impl Drop for DesktopSession {
    fn drop(&mut self) {
        self.capture.evict_all();
        macos::flush_pending_clipboard_restore();
    }
}

impl DesktopSession {
    #[must_use]
    pub fn new(gate: Arc<ControlGate>) -> Self {
        Self::with_config(
            gate,
            Arc::new(LiveHud::new()),
            Arc::new(Atom::new(Leases::new(Duration::from_secs(180)))),
            SessionConfig::default(),
        )
    }

    #[must_use]
    pub fn with_config(
        gate: Arc<ControlGate>,
        hud: Arc<LiveHud>,
        leases: Arc<Atom<Leases>>,
        config: SessionConfig,
    ) -> Self {
        Self::with_shared_mode(
            gate,
            hud,
            leases,
            Arc::new(Atom::new(config.mode)),
            config.policy,
        )
    }

    #[must_use]
    pub fn with_shared_mode(
        gate: Arc<ControlGate>,
        hud: Arc<LiveHud>,
        leases: Arc<Atom<Leases>>,
        mode: Arc<Atom<DesktopMode>>,
        policy: Option<Policy>,
    ) -> Self {
        Self {
            capture: CaptureHub::new(),
            gate,
            hud,
            leases,
            mode,
            policy,
            cache: TargetCache::new(),
            ax_diff: crate::ax_diff::AxDiffEngine::new(),
            fences: HashMap::new(),
            next_fence: 0,
        }
    }

    pub fn call(&mut self, name: &str, args: &Value) -> Result<Value, String> {
        let mode = self.mode.read(|m| *m);
        if !mode.permits(name) {
            return Err(format!(
                "Action {name} is blocked in {} mode, so nothing ran.",
                mode.as_str()
            ));
        }
        self.capture.evict_idle(Duration::from_secs(10));
        let now_ms = self.capture.now_ms();
        check_deadline(now_ms, args["deadline_ms"].as_u64())?;
        if matches!(
            name,
            "click"
                | "drag"
                | "press_key"
                | "type_text"
                | "paste"
                | "scroll"
                | "set_value"
                | "select_text"
                | "perform_secondary_action"
                | "run_steps"
        ) && macos::escape_pressed()
        {
            self.capture.evict_all();
            self.gate.interrupt(InterruptReason::UserEscape);
            self.hud
                .record_interrupt(InterruptReason::UserEscape, now_ms);
            return Err(
                "Execution was interrupted (user_escape); call resume before continuing.".into(),
            );
        }
        match name {
            "list_apps" => Ok(self.list_apps(args)),
            "launch_app" => self.launch(args),
            "list_windows" => self.windows(args),
            "observe" => self.observe(args),
            "click" => self.click(args),
            "drag" => self.drag(args),
            "press_key" => self.press_key(args),
            "type_text" => self.type_text(args),
            "paste" => self.paste(args),
            "scroll" => self.scroll(args),
            "set_value" => self.set_value(args),
            "select_text" => self.select_text(args),
            "perform_secondary_action" => self.perform_secondary_action(args),
            "run_steps" => self.run_steps(args),
            "screen_annotate" => self.screen_annotate(args, now_ms),
            "stream_status" => self.stream_status(args),
            "interrupt" => {
                let reason = parse_interrupt(args["reason"].as_str());
                self.capture.evict_all();
                self.gate.interrupt(reason);
                self.hud.record_interrupt(reason, now_ms);
                Ok(done(
                    format!("Interrupted ({}).", reason.name()),
                    json!({"interrupted": true, "reason": reason.name()}),
                ))
            }
            "resume" => {
                self.gate.clear_interrupt();
                self.hud.clear_interrupt(now_ms);
                Ok(done("Resumed.", json!({"interrupted": false})))
            }
            "turn_ended" => {
                let session_id = args["session_id"].as_str().unwrap_or_default();
                let turn_id = args["turn_id"].as_str().unwrap_or_default();
                self.capture.evict_all();
                self.leases.update(|leases| leases.end(session_id, turn_id));
                self.hud.end_turn(session_id, now_ms);
                Ok(done(
                    "Released desktop lease.",
                    json!({"released": true, "session_id": session_id, "turn_id": turn_id}),
                ))
            }
            "clipboard_read" => clipboard_read(args),
            "clipboard_write" => clipboard_write(args),
            other => Err(format!("Unknown desktop action {other:?}, so nothing ran.")),
        }
    }

    fn check_not_interrupted(&self) -> Result<(), String> {
        if let Some(reason) = self.gate.interrupted() {
            return Err(format!(
                "Execution was interrupted ({}); call resume before continuing.",
                reason.name()
            ));
        }
        Ok(())
    }

    fn check_app_access(&self, app: &App, args: &Value) -> Result<(), String> {
        self.gate.check_policy(&app.name, &app.id)?;
        if let Some(policy) = &self.policy {
            policy(AppIdentity {
                name: &app.name,
                id: &app.id,
            })?;
        }
        if let Some(session_id) = args["session_id"].as_str().filter(|s| !s.is_empty()) {
            let turn_id = args["turn_id"].as_str().unwrap_or("default");
            let key = if app.id.is_empty() {
                &app.name
            } else {
                &app.id
            };
            let leased = self
                .leases
                .update(|leases| leases.take(key, session_id, turn_id, std::time::Instant::now()));
            if !leased {
                return Err(format!(
                    "Another thread currently owns {}, so nothing ran.",
                    app.name
                ));
            }
        }
        Ok(())
    }

    fn app(&mut self, args: &Value) -> Result<App, String> {
        let pid = args["pid"]
            .as_i64()
            .ok_or("pid is required, so nothing ran.")?;
        self.cache
            .resolve_app(pid, macos::pid_alive, macos::running_app)
    }

    fn resolve_live_window(
        &mut self,
        app: &App,
        require_focus: bool,
        args: &Value,
    ) -> Result<Option<CachedWindow>, String> {
        self.check_not_interrupted()?;
        self.check_app_access(app, args)?;
        let mut snapshot = macos::window_snapshot(app.pid);
        if require_focus
            && args["auto_focus"] == true
            && snapshot.frontmost.is_none_or(|(pid, _)| pid != app.pid)
        {
            macos::focus_app(app.pid);
            for _ in 0..6 {
                std::thread::sleep(Duration::from_millis(10));
                snapshot = macos::window_snapshot(app.pid);
                if snapshot.frontmost.is_some_and(|(pid, _)| pid == app.pid) {
                    break;
                }
            }
        }
        let focus_epoch = self.gate.set_focus(
            snapshot
                .frontmost
                .map(|(pid, window_id)| FocusTarget { pid, window_id }),
        );
        let prev_id = self.fences.get(&app.pid).map(|fence| fence.window_id);
        let update = self
            .cache
            .resolve_window(app.pid, snapshot.target, focus_epoch);
        let Some(update) = update else {
            if let Some(id) = prev_id {
                self.capture.evict(id);
            }
            if require_focus {
                return Err(format!(
                    "{} has no visible window on screen, so nothing ran.",
                    app.name
                ));
            }
            return Ok(None);
        };
        if update.window_changed
            && let Some(id) = prev_id
            && id != update.window.window_id
        {
            self.capture.evict(id);
        }
        if require_focus {
            self.gate.check_focus(FocusTarget {
                pid: app.pid,
                window_id: update.window.window_id,
            })?;
        }
        Ok(Some(update.window))
    }

    fn record_fence(&mut self, pid: i64, cached: CachedWindow) {
        self.next_fence += 1;
        let fence = self.capture.fence(
            cached.window_id,
            Some((cached.width_px, cached.height_px)),
            self.next_fence,
            MAX_SCREENSHOT_B64,
        );
        self.fences.insert(pid, fence);
    }

    fn finish_action(
        &mut self,
        action: &str,
        message: String,
        app: &App,
        cached: CachedWindow,
        cursor: Option<(f64, f64)>,
        args: &Value,
    ) -> Result<Value, String> {
        let now_ms = self.capture.now_ms();
        let session_id = args["session_id"].as_str().unwrap_or_default();
        let summary = step_line(action, &app.name, args);
        self.hud.record_step(&LiveStep {
            session_id,
            pid: Some(app.pid),
            window_id: Some(cached.window_id),
            app_name: &app.name,
            bundle_id: &app.id,
            step_summary: &summary,
            cursor,
            updated_ms: now_ms,
        });
        if args["include_screenshot"] != true {
            return Ok(done(message, json!({})));
        }
        let wait_ms = match args["wait_for_change_ms"].as_u64() {
            Some(ms) => validate_wait_budget_ms(ms)?,
            None => crate::stream::settle_budget_for_action(action),
        };
        let fence = self.fences.remove(&app.pid);
        let mut structured = Map::new();
        let mut text = vec![message];
        let mut content = Vec::new();
        match self.capture.capture_fresh(
            CaptureRequest {
                window_id: cached.window_id,
                size: Some((cached.width_px, cached.height_px)),
                fence,
                wait_ms,
                max_bytes: MAX_SCREENSHOT_B64,
            },
            &self.gate,
        ) {
            Ok(freshness) => {
                attach_freshness(
                    freshness,
                    &self.hud,
                    &mut structured,
                    &mut text,
                    &mut content,
                );
            }
            Err(why) => text.push(format!("(no screenshot: {why})")),
        }
        content.insert(0, json!({"type": "text", "text": text.join("\n")}));
        Ok(json!({"content": content, "structuredContent": Value::Object(structured)}))
    }

    fn list_apps(&mut self, args: &Value) -> Value {
        let best_effort = args["best_effort"] == true;
        let running = macos::apps();
        self.cache.seed_apps(&running);
        let mut apps: Vec<Value> = running
            .iter()
            .filter(|app| app.windows || best_effort)
            .map(|app| record(app, true))
            .collect();
        if best_effort {
            let paths: Vec<&str> = running.iter().map(|app| app.path.as_str()).collect();
            for app in macos::catalog() {
                if !app.background && !paths.contains(&app.path.as_str()) {
                    apps.push(record(&app, false));
                }
            }
        }
        let text = apps
            .iter()
            .map(|app| {
                format!(
                    "{}{}",
                    app["name"].as_str().unwrap_or_default(),
                    if app["running"] == true {
                        " (running)"
                    } else {
                        ""
                    }
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
        done(text, json!({"apps": apps}))
    }

    fn launch(&mut self, args: &Value) -> Result<Value, String> {
        let wanted = ["bundle_id", "launch_path", "name"]
            .into_iter()
            .find_map(|key| args[key].as_str().filter(|value| !value.trim().is_empty()))
            .ok_or("launch_app needs bundle_id, launch_path or name, so nothing ran.")?;
        let app = macos::launch_app(wanted)?;
        self.cache.record_app(app.clone());
        Ok(done(
            format!("{} runs with pid {}.", app.name, app.pid),
            json!({"pid": app.pid, "name": app.name, "bundle_id": app.id}),
        ))
    }

    fn windows(&mut self, args: &Value) -> Result<Value, String> {
        macos::ready()?;
        let wanted = args["pid"].as_i64();
        let list = macos::list_windows(wanted);
        let windows: Vec<Value> = list
            .iter()
            .map(|w| {
                json!({
                    "window_id": w.window_id,
                    "pid": w.pid,
                    "app_name": w.owner_name,
                    "title": w.title,
                    "frame": {"x": w.frame.0, "y": w.frame.1, "width": w.frame.2, "height": w.frame.3},
                    "is_on_screen": true,
                })
            })
            .collect();
        let text = list
            .iter()
            .map(|w| {
                format!(
                    "{} {} (pid {}) {} ({:.0}x{:.0})",
                    w.window_id, w.owner_name, w.pid, w.title, w.frame.2, w.frame.3
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
        Ok(done(text, json!({"windows": windows})))
    }

    fn observe(&mut self, args: &Value) -> Result<Value, String> {
        macos::ready()?;
        let app = self.app(args)?;
        let cached = self
            .resolve_live_window(&app, false, args)?
            .ok_or_else(|| format!("{} has no visible window on screen", app.name))?;
        let summary = step_line("observe", &app.name, args);
        self.hud.record_step(&LiveStep {
            session_id: args["session_id"].as_str().unwrap_or_default(),
            pid: Some(app.pid),
            window_id: Some(cached.window_id),
            app_name: &app.name,
            bundle_id: &app.id,
            step_summary: &summary,
            cursor: None,
            updated_ms: self.capture.now_ms(),
        });
        let wait_ms = match args["wait_for_change_ms"].as_u64() {
            Some(ms) => validate_wait_budget_ms(ms)?,
            None => 0,
        };
        let stored_fence = self.fences.remove(&app.pid);
        let explicit_seq = args["after_frame_seq"].as_u64();
        let explicit_hash = args["after_frame_hash"].as_u64().or_else(|| {
            args["after_frame_hash"]
                .as_str()
                .and_then(|hex| u64::from_str_radix(hex, 16).ok())
        });
        let fence = stored_fence.or_else(|| {
            (explicit_seq.is_some() || explicit_hash.is_some()).then(|| ActionFence {
                id: 0,
                window_id: cached.window_id,
                dispatched_at_ms: self.capture.now_ms(),
                baseline_seq: explicit_seq.unwrap_or(0),
                baseline_hash: explicit_hash.unwrap_or(0),
                ax_epoch: 0,
            })
        });
        let mut structured = Map::new();
        structured.insert("pid".into(), app.pid.into());
        structured.insert("window_id".into(), cached.window_id.into());
        structured.insert("width".into(), cached.width_px.into());
        structured.insert("height".into(), cached.height_px.into());
        let mut text = Vec::new();
        let mut content = Vec::new();
        if args["include_screenshot"] != false {
            match self.capture.capture_fresh(
                CaptureRequest {
                    window_id: cached.window_id,
                    size: Some((cached.width_px, cached.height_px)),
                    fence,
                    wait_ms,
                    max_bytes: MAX_SCREENSHOT_B64,
                },
                &self.gate,
            ) {
                Ok(freshness) => {
                    attach_freshness(
                        freshness,
                        &self.hud,
                        &mut structured,
                        &mut text,
                        &mut content,
                    );
                }
                Err(why) => text.push(format!("(no screenshot: {why})")),
            }
        }
        if args["include_ax"] == true || args["include_accessibility_tree"] == true {
            let disable_diff = args["disable_diff"] == true || args["disableDiff"] == true;
            let nodes: Vec<crate::ax_diff::AxNode> = macos::capture_ax_nodes(app.pid)
                .into_iter()
                .map(|(node, _)| node)
                .collect();
            let diff = self.ax_diff.update(app.pid, nodes, disable_diff);
            structured.insert("ax_summary".into(), diff.text.clone().into());
            structured.insert("ax_is_diff".into(), diff.is_diff.into());
            structured.insert("ax_changed".into(), diff.changed.into());
            structured.insert("ax_node_count".into(), diff.node_count.into());
            text.push(diff.text);
        }
        content.insert(0, json!({"type": "text", "text": text.join("\n")}));
        Ok(json!({"content": content, "structuredContent": Value::Object(structured)}))
    }

    fn click(&mut self, args: &Value) -> Result<Value, String> {
        macos::ready()?;
        let app = self.app(args)?;
        let button = match args["button"].as_str().unwrap_or("left") {
            "right" => Button::Right,
            "middle" => Button::Middle,
            _ => Button::Left,
        };
        let count = u32::try_from(args["count"].as_u64().unwrap_or(1))
            .map_err(|_| "invalid click count, so nothing ran.")?;
        let modifiers = parse_modifiers(args)?;
        let duration = parse_duration_ms(args)?;
        let cached = self
            .resolve_live_window(&app, true, args)?
            .ok_or("window has no place on screen, so nothing ran.")?;
        if let Some(idx) = args["element_index"]
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
        {
            self.record_fence(app.pid, cached);
            let (msg, cursor) =
                macos::click_ax_element(app.pid, &cached, idx, button, count, modifiers, duration)?;
            return self.finish_action("click", msg, &app, cached, cursor, args);
        }
        let (Some(x), Some(y)) = (args["x"].as_f64(), args["y"].as_f64()) else {
            return Err("click needs element_index or x and y coordinates, so nothing ran.".into());
        };
        self.record_fence(app.pid, cached);
        let msg =
            macos::click_at_frame(app.pid, &cached, (x, y), button, count, modifiers, duration);
        self.finish_action("click", msg, &app, cached, Some((x, y)), args)
    }

    fn set_value(&mut self, args: &Value) -> Result<Value, String> {
        macos::ready()?;
        let app = self.app(args)?;
        let index = args["element_index"]
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .ok_or("set_value needs element_index, so nothing ran.")?;
        let value = args["value"]
            .as_str()
            .ok_or("set_value needs value, so nothing ran.")?;
        let cached = self
            .resolve_live_window(&app, true, args)?
            .ok_or("window has no place on screen, so nothing ran.")?;
        self.record_fence(app.pid, cached);
        let msg = macos::set_value_by_index(app.pid, index, value)?;
        self.finish_action("set_value", msg, &app, cached, None, args)
    }

    fn select_text(&mut self, args: &Value) -> Result<Value, String> {
        macos::ready()?;
        let app = self.app(args)?;
        let index = args["element_index"]
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .ok_or("select_text needs element_index, so nothing ran.")?;
        let text = args["text"]
            .as_str()
            .ok_or("select_text needs text, so nothing ran.")?;
        let cached = self
            .resolve_live_window(&app, true, args)?
            .ok_or("window has no place on screen, so nothing ran.")?;
        self.record_fence(app.pid, cached);
        let msg = macos::select_text_by_index(app.pid, index, text)?;
        self.finish_action("select_text", msg, &app, cached, None, args)
    }

    fn perform_secondary_action(&mut self, args: &Value) -> Result<Value, String> {
        macos::ready()?;
        let app = self.app(args)?;
        let index = args["element_index"]
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .ok_or("perform_secondary_action needs element_index, so nothing ran.")?;
        let action = args["action"]
            .as_str()
            .filter(|a| !a.trim().is_empty())
            .ok_or("perform_secondary_action needs action, so nothing ran.")?;
        let cached = self
            .resolve_live_window(&app, true, args)?
            .ok_or("window has no place on screen, so nothing ran.")?;
        self.record_fence(app.pid, cached);
        let msg = macos::perform_secondary_action_by_index(app.pid, index, action)?;
        self.finish_action("perform_secondary_action", msg, &app, cached, None, args)
    }

    fn drag(&mut self, args: &Value) -> Result<Value, String> {
        macos::ready()?;
        let app = self.app(args)?;
        let (Some(fx), Some(fy), Some(tx), Some(ty)) = (
            args["from_x"].as_f64(),
            args["from_y"].as_f64(),
            args["to_x"].as_f64(),
            args["to_y"].as_f64(),
        ) else {
            return Err("drag needs from_x, from_y, to_x, to_y, so nothing ran.".into());
        };
        let cached = self
            .resolve_live_window(&app, true, args)?
            .ok_or("window has no place on screen, so nothing ran.")?;
        self.record_fence(app.pid, cached);
        let msg = macos::drag_at_frame(app.pid, &cached, (fx, fy), (tx, ty));
        self.finish_action("drag", msg, &app, cached, Some((tx, ty)), args)
    }

    fn scroll(&mut self, args: &Value) -> Result<Value, String> {
        macos::ready()?;
        let app = self.app(args)?;
        let direction = args["direction"]
            .as_str()
            .and_then(Direction::parse)
            .ok_or("scroll needs direction up|down|left|right, so nothing ran.")?;
        let cached = self
            .resolve_live_window(
                &app,
                self.mode.read(|m| *m) == DesktopMode::Interactive,
                args,
            )?
            .ok_or("window has no place on screen, so nothing ran.")?;
        let x = args["x"].as_f64().unwrap_or(cached.frame.2 / 2.0);
        let y = args["y"].as_f64().unwrap_or(cached.frame.3 / 2.0);
        let amount = args["amount"].as_f64().unwrap_or(240.0);
        let pixels = if args["by"] == "page" {
            let span = match direction {
                Direction::Up | Direction::Down => cached.frame.3,
                Direction::Left | Direction::Right => cached.frame.2,
            };
            (amount * span * 0.8).max(1.0)
        } else {
            amount
        };
        self.record_fence(app.pid, cached);
        let msg = macos::scroll_at_frame(app.pid, &cached, (x, y), direction, pixels);
        self.finish_action("scroll", msg, &app, cached, Some((x, y)), args)
    }

    fn press_key(&mut self, args: &Value) -> Result<Value, String> {
        macos::ready()?;
        let app = self.app(args)?;
        let key = args["key"]
            .as_str()
            .filter(|k| !k.trim().is_empty())
            .ok_or("press_key needs key, so nothing ran.")?;
        let duration = parse_duration_ms(args)?;
        let mut parts: Vec<&str> = args["modifiers"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect();
        parts.push(key);
        let chord = Chord::parse(&parts.join("+"))?;
        let cached = self
            .resolve_live_window(&app, true, args)?
            .ok_or("window has no place on screen, so nothing ran.")?;
        self.record_fence(app.pid, cached);
        let msg = macos::press_key(app.pid, &chord, duration)?;
        self.finish_action("press_key", msg, &app, cached, None, args)
    }

    fn type_text(&mut self, args: &Value) -> Result<Value, String> {
        macos::ready()?;
        let app = self.app(args)?;
        let text = args["text"]
            .as_str()
            .ok_or("type_text needs text, so nothing ran.")?;
        let cached = self
            .resolve_live_window(&app, true, args)?
            .ok_or("window has no place on screen, so nothing ran.")?;
        self.record_fence(app.pid, cached);
        let msg = macos::type_keys(app.pid, text);
        self.finish_action("type_text", msg, &app, cached, None, args)
    }

    fn paste(&mut self, args: &Value) -> Result<Value, String> {
        macos::ready()?;
        let app = self.app(args)?;
        let text = args["text"]
            .as_str()
            .ok_or("paste needs text, so nothing ran.")?;
        let cached = self
            .resolve_live_window(&app, true, args)?
            .ok_or("window has no place on screen, so nothing ran.")?;
        self.record_fence(app.pid, cached);
        let msg = macos::paste(app.pid, text)?;
        self.finish_action("paste", msg, &app, cached, None, args)
    }

    fn run_steps(&mut self, args: &Value) -> Result<Value, String> {
        self.check_not_interrupted()?;
        let steps = args["steps"]
            .as_array()
            .ok_or("run_steps needs a steps array, so nothing ran.")?;
        if steps.is_empty() {
            return Ok(done(
                "No steps to run.",
                json!({"completed": 0, "skipped": 0, "results": []}),
            ));
        }
        if steps.len() > BATCH_STEPS_MAX {
            return Err(format!(
                "run_steps accepts at most {BATCH_STEPS_MAX} steps per batch, so nothing ran."
            ));
        }
        let pid = args["pid"].as_i64();
        let deadline_ms = args["deadline_ms"].as_u64();
        let session_id = args["session_id"].as_str().map(str::to_owned);
        let turn_id = args["turn_id"].as_str().map(str::to_owned);
        let mut completed = 0usize;
        let mut interrupted = None;
        let mut results = Vec::with_capacity(steps.len());
        let mut last_result: Option<Value> = None;
        let total = steps.len();
        for (index, step) in steps.iter().enumerate() {
            if macos::escape_pressed() {
                self.gate.interrupt(InterruptReason::UserEscape);
                self.hud
                    .record_interrupt(InterruptReason::UserEscape, self.capture.now_ms());
            }
            if let Some(reason) = self.gate.interrupted() {
                interrupted = Some(reason.name().to_owned());
                break;
            }
            let tool = step["tool"]
                .as_str()
                .ok_or_else(|| format!("step {index} missing tool, so batch stopped."))?;
            let mut step_args = step["args"].as_object().cloned().unwrap_or_default();
            if let Some(pid) = pid
                && !step_args.contains_key("pid")
            {
                step_args.insert("pid".into(), pid.into());
            }
            if let Some(deadline) = deadline_ms
                && !step_args.contains_key("deadline_ms")
            {
                step_args.insert("deadline_ms".into(), deadline.into());
            }
            if let Some(sid) = &session_id
                && !step_args.contains_key("session_id")
            {
                step_args.insert("session_id".into(), sid.clone().into());
            }
            if let Some(tid) = &turn_id
                && !step_args.contains_key("turn_id")
            {
                step_args.insert("turn_id".into(), tid.clone().into());
            }
            if args["auto_focus"] == true && !step_args.contains_key("auto_focus") {
                step_args.insert("auto_focus".into(), true.into());
            }
            let is_last = index + 1 == total;
            step_args
                .entry("include_screenshot".to_owned())
                .or_insert_with(|| (is_last && args["include_screenshot"] != false).into());
            match self.call(tool, &Value::Object(step_args)) {
                Ok(res) => {
                    completed += 1;
                    results.push(json!({"index": index, "tool": tool, "status": "ok"}));
                    last_result = Some(res);
                }
                Err(error) => {
                    return Err(format!(
                        "Batch stopped at step {index} ({tool}) after {completed} completed: {error}"
                    ));
                }
            }
        }
        let skipped = total.saturating_sub(completed);
        let mut structured = Map::new();
        structured.insert("completed".into(), completed.into());
        structured.insert("skipped".into(), skipped.into());
        structured.insert("interrupted".into(), json!(interrupted));
        structured.insert("results".into(), Value::Array(results));
        let mut content = vec![json!({
            "type": "text",
            "text": format!("Completed {completed} of {total} steps.")
        })];
        if let Some(last) = last_result {
            if let Some(sc) = last["structuredContent"].as_object() {
                for key in [
                    "capture_source",
                    "frame_seq",
                    "frame_at_ms",
                    "frame_hash",
                    "frame_fresh",
                    "frame_changed",
                    "action_to_frame_ms",
                    "width",
                    "height",
                ] {
                    if let Some(val) = sc.get(key) {
                        structured.insert(key.into(), val.clone());
                    }
                }
            }
            if let Some(parts) = last["content"].as_array() {
                for part in parts {
                    if part["type"] == "image" {
                        content.push(part.clone());
                    }
                }
            }
        }
        Ok(json!({
            "content": content,
            "structuredContent": Value::Object(structured),
            "isError": false,
        }))
    }

    fn screen_annotate(&mut self, args: &Value, now_ms: u64) -> Result<Value, String> {
        let op = args["op"].as_str().unwrap_or("upsert");
        if let Some(label) = args["pill_label"].as_str().filter(|s| !s.trim().is_empty()) {
            self.hud.set_pill_label(label, now_ms);
        }
        match op {
            "set_status" => {
                let label = args["text"]
                    .as_str()
                    .or_else(|| args["pill_label"].as_str())
                    .unwrap_or("Working");
                self.hud.set_pill_label(label, now_ms);
                Ok(done(
                    format!("Updated HUD pill to {label}."),
                    json!({"op": "set_status", "pill_label": label}),
                ))
            }
            "clear" => {
                self.hud.clear_annotations(now_ms);
                Ok(done(
                    "Cleared on-screen annotations.",
                    json!({"op": "clear"}),
                ))
            }
            "remove" => {
                let id = args["id"]
                    .as_str()
                    .filter(|s| !s.trim().is_empty())
                    .ok_or("screen_annotate remove needs id, so nothing ran.")?;
                self.hud.remove_annotation(id, now_ms);
                Ok(done(
                    format!("Removed annotation {id}."),
                    json!({"op": "remove", "id": id}),
                ))
            }
            "ink" => {
                let script = if let Some(s) = args["commands"].as_str() {
                    s.to_owned()
                } else if let Some(arr) = args["commands"].as_array() {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .collect::<Vec<_>>()
                        .join("\n")
                } else {
                    return Err("screen_annotate ink needs commands, so nothing ran.".into());
                };
                let actions = parse_ink_commands(&script);
                let applied = actions.len();
                for action in actions {
                    match action {
                        InkAction::Upsert(ann) => self.hud.upsert_annotation(ann, now_ms),
                        InkAction::Erase(id) => self.hud.remove_annotation(&id, now_ms),
                        InkAction::Clear => self.hud.clear_annotations(now_ms),
                    }
                }
                Ok(done(
                    format!("Applied {applied} ink commands."),
                    json!({"op": "ink", "applied": applied}),
                ))
            }
            "upsert" => {
                let id = args["id"]
                    .as_str()
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or("primary")
                    .to_owned();
                let kind = args["kind"].as_str().unwrap_or("text").to_owned();
                let x = args["x"]
                    .as_f64()
                    .filter(|v| v.is_finite())
                    .unwrap_or(0.08)
                    .clamp(0.0, 1.0);
                let y = args["y"]
                    .as_f64()
                    .filter(|v| v.is_finite())
                    .unwrap_or(0.22)
                    .clamp(0.0, 1.0);
                let width = args["width"]
                    .as_f64()
                    .filter(|v| v.is_finite())
                    .map(|v| v.clamp(0.01, 1.0));
                let height = args["height"]
                    .as_f64()
                    .filter(|v| v.is_finite())
                    .map(|v| v.clamp(0.01, 1.0));
                let text = args["text"].as_str().map(str::to_owned);
                let items = args["items"]
                    .as_array()
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|item| {
                                let label = item["text"].as_str()?.trim();
                                if label.is_empty() {
                                    return None;
                                }
                                Some(ChecklistItem {
                                    text: label.to_owned(),
                                    done: item["done"].as_bool().unwrap_or(false),
                                })
                            })
                            .collect::<Vec<_>>()
                    })
                    .unwrap_or_default();
                let tone = args["tone"].as_str().map(str::to_owned);
                let size = args["size"].as_str().map(str::to_owned);
                let x2 = args["x2"]
                    .as_f64()
                    .filter(|v| v.is_finite())
                    .map(|v| v.clamp(0.0, 1.0));
                let y2 = args["y2"]
                    .as_f64()
                    .filter(|v| v.is_finite())
                    .map(|v| v.clamp(0.0, 1.0));
                let radius = args["radius"]
                    .as_f64()
                    .filter(|v| v.is_finite())
                    .map(|v| v.clamp(0.0, 512.0));
                let stroke_width = args["stroke_width"]
                    .as_f64()
                    .filter(|v| v.is_finite())
                    .map(|v| v.clamp(0.5, 64.0));
                let fill = args["fill"].as_str().map(str::to_owned);
                let color = args["color"].as_str().map(str::to_owned);
                let symbol = args["symbol"].as_str().map(str::to_owned);
                let points = args["points"]
                    .as_array()
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|pt| {
                                let pair = pt.as_array()?;
                                let px = pair.first()?.as_f64().filter(|v| v.is_finite())?;
                                let py = pair.get(1)?.as_f64().filter(|v| v.is_finite())?;
                                Some((px.clamp(0.0, 1.0), py.clamp(0.0, 1.0)))
                            })
                            .collect::<Vec<_>>()
                    })
                    .unwrap_or_default();
                let annotation = ScreenAnnotation {
                    id: id.clone(),
                    kind,
                    x,
                    y,
                    width,
                    height,
                    text,
                    items,
                    tone,
                    size,
                    x2,
                    y2,
                    radius,
                    stroke_width,
                    fill,
                    color,
                    symbol,
                    points,
                };
                self.hud.upsert_annotation(annotation, now_ms);
                Ok(done(
                    format!("Updated on-screen annotation {id}."),
                    json!({"op": "upsert", "id": id}),
                ))
            }
            other => Err(format!(
                "Unsupported screen_annotate op {other:?}, so nothing ran."
            )),
        }
    }

    fn stream_status(&mut self, args: &Value) -> Result<Value, String> {
        let profile =
            json!({"target_fps": TURBO_CAPTURE_FPS, "wait_budget_ms": TURBO_WAIT_BUDGET_MS});
        let cache = self.cache.stats();
        let cache_json = json!({
            "app_hits": cache.app_hits,
            "app_misses": cache.app_misses,
            "dead_pid_evictions": cache.dead_pid_evictions,
            "window_hits": cache.window_hits,
            "window_changes": cache.window_changes,
            "window_resizes": cache.window_resizes,
            "window_evictions": cache.window_evictions,
        });
        let window_id = args["window_id"]
            .as_u64()
            .and_then(|v| u32::try_from(v).ok())
            .or_else(|| {
                let pid = args["pid"].as_i64()?;
                macos::window_snapshot(pid).target.map(|(id, _)| id)
            });
        let hud = self.hud.snapshot().meta_json();
        let mode = self.mode.read(|m| m.as_str());
        let Some(window_id) = window_id else {
            return Ok(done(
                "No active capture stream.",
                json!({"active": false, "mode": mode, "interrupted": self.gate.interrupted().map(InterruptReason::name), "hud": hud, "cache": cache_json, "profile": profile}),
            ));
        };
        match self.capture.status(window_id) {
            Some((source, stats, live)) => Ok(done(
                format!(
                    "Stream {} ({}, {} frames).",
                    window_id,
                    source.name(),
                    stats.accepted
                ),
                json!({
                    "active": true,
                    "mode": mode,
                    "window_id": window_id,
                    "capture_source": source.name(),
                    "live": live,
                    "received": stats.received,
                    "accepted": stats.accepted,
                    "stale_rejected": stats.stale_rejected,
                    "reordered_rejected": stats.reordered_rejected,
                    "dropped": stats.dropped,
                    "interrupted": self.gate.interrupted().map(InterruptReason::name),
                    "hud": hud,
                    "cache": cache_json,
                    "profile": profile,
                }),
            )),
            None => Ok(done(
                format!("No stream started for window {window_id}."),
                json!({"active": false, "mode": mode, "window_id": window_id, "interrupted": self.gate.interrupted().map(InterruptReason::name), "hud": hud, "cache": cache_json, "profile": profile}),
            )),
        }
    }
}

pub struct Server {
    session: Arc<Worker<DesktopSession>>,
    gate: Arc<ControlGate>,
    hud: Arc<LiveHud>,
    leases: Arc<Atom<Leases>>,
    mode: Arc<Atom<DesktopMode>>,
    tools: Value,
}

impl Server {
    pub async fn start(label: &str) -> Result<Self, String> {
        Self::start_with(label, SessionConfig::default()).await
    }

    pub async fn start_with(_label: &str, config: SessionConfig) -> Result<Self, String> {
        let gate = Arc::new(ControlGate::new());
        let hud = Arc::new(LiveHud::new());
        let leases = Arc::new(Atom::new(Leases::new(config.lease_idle)));
        let mode = Arc::new(Atom::new(config.mode));
        let session = DesktopSession::with_shared_mode(
            Arc::clone(&gate),
            Arc::clone(&hud),
            Arc::clone(&leases),
            Arc::clone(&mode),
            config.policy,
        );
        Ok(Self {
            session: Arc::new(
                Worker::spawn(SHIM_THREAD, session).map_err(|error| error.to_string())?,
            ),
            gate,
            hud,
            leases,
            mode,
            tools: tools(),
        })
    }

    #[must_use]
    pub fn mode(&self) -> DesktopMode {
        self.mode.read(|m| *m)
    }

    pub fn set_mode(&self, mode: DesktopMode) {
        self.mode.update(|current| *current = mode);
    }

    pub async fn shutdown(&self) {
        if let Ok(finished) = self
            .session
            .run(Some(Duration::from_secs(2)), |_| {
                macos::flush_pending_clipboard_restore();
            })
            .await
        {
            let _ = finished.await;
        }
    }

    pub const fn tools(&self) -> &Value {
        &self.tools
    }

    #[must_use]
    pub fn live_snapshot(&self) -> LiveSnapshot {
        self.hud.snapshot()
    }

    pub fn end_turn(&self, session_id: &str, turn_id: &str) {
        let empty = self.leases.update(|leases| {
            leases.end(session_id, turn_id);
            leases.is_empty()
        });
        if empty {
            self.hud.end_turn(session_id, 0);
        }
    }

    pub fn interrupt_now(&self, reason: InterruptReason) {
        self.gate.interrupt(reason);
        self.hud.record_interrupt(reason, 0);
    }

    pub async fn request(&self, message: Value) -> Option<Value> {
        let method = message["method"].as_str();
        let id = message.get("id").cloned();
        let result = match (method, &id) {
            (Some(_), None) => return None,
            (None, _) => Err((INVALID_REQUEST, "Invalid Request: no method".to_owned())),
            (Some("initialize"), Some(_)) => Ok(json!({
                "protocolVersion": message["params"]["protocolVersion"].as_str().unwrap_or(PROTOCOL_VERSION),
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "nanocode-cua-driver", "version": env!("CARGO_PKG_VERSION")},
            })),
            (Some("ping"), Some(_)) => Ok(json!({})),
            (Some("nanocode/permissions"), Some(_)) => {
                let granted = if message["params"]["request"] == true {
                    request_permissions()
                } else {
                    permissions()
                };
                Ok(
                    json!({"accessibility": granted.accessibility, "screen_recording": granted.screen_recording}),
                )
            }
            (Some("tools/list"), Some(_)) => Ok(self.tools.clone()),
            (Some("tools/call"), Some(_)) => self
                .call_tool(
                    message["params"]["name"].as_str().unwrap_or_default(),
                    message["params"]["arguments"].clone(),
                )
                .await
                .map_err(|error| (error.code, error.message)),
            (Some(other), Some(_)) => Err((METHOD_NOT_FOUND, format!("Method not found: {other}"))),
        };
        let id = id.unwrap_or(Value::Null);
        Some(match result {
            Ok(result) => json!({"jsonrpc": "2.0", "id": id, "result": result}),
            Err((code, message)) => {
                json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}})
            }
        })
    }

    pub async fn call_tool(&self, name: &str, arguments: Value) -> Result<Value, RpcError> {
        if name == "interrupt" {
            let reason = parse_interrupt(arguments["reason"].as_str());
            self.gate.interrupt(reason);
            return Ok(done(
                format!("Interrupted ({}).", reason.name()),
                json!({"interrupted": true, "reason": reason.name()}),
            ));
        }
        if name == "resume" {
            self.gate.clear_interrupt();
            return Ok(done("Resumed.", json!({"interrupted": false})));
        }
        let name = name.to_owned();
        let Ok(called) = self
            .session
            .run(None, move |session| session.call(&name, &arguments))
            .await
        else {
            return Err(RpcError::new(INTERNAL_ERROR, STOPPED));
        };
        match called.await {
            Ok(Ok(Ok(result))) => Ok(result),
            Ok(Ok(Err(message))) => Ok(json!({
                "content": [{"type": "text", "text": message}],
                "isError": true,
            })),
            Ok(Err(_)) | Err(_) => Err(RpcError::new(INTERNAL_ERROR, STOPPED)),
        }
    }
}

pub async fn serve_stdio() -> Result<(), String> {
    let server = Server::start("stdio").await?;
    serve(
        &server,
        nanocode_executor::fs::stdin(),
        nanocode_executor::fs::stdout(),
    )
    .await
}

pub async fn serve_socket(socket: &std::path::Path) -> Result<(), String> {
    let _ = std::fs::remove_file(socket);
    let listener = nanocode_executor::net::UnixListener::bind(socket)
        .map_err(|error| format!("bind {} failed: {error}", socket.display()))?;
    let server = Server::start("socket").await?;
    let (stream, _) = listener
        .accept()
        .await
        .map_err(|error| format!("accept {} failed: {error}", socket.display()))?;
    let (reader, writer) = stream.into_split();
    serve(&server, reader, writer).await
}

async fn serve<R: AsyncRead + Unpin, W: AsyncWrite + Unpin>(
    server: &Server,
    reader: R,
    mut writer: W,
) -> Result<(), String> {
    let mut lines = BufReader::new(reader).lines();
    while let Some(line) = lines
        .next_line()
        .await
        .map_err(|error| format!("read error: {error}"))?
    {
        if line.trim().is_empty() {
            continue;
        }
        let reply = match serde_json::from_str::<Value>(&line) {
            Ok(message) => server.request(message).await,
            Err(error) => Some(json!({
                "jsonrpc": "2.0",
                "id": Value::Null,
                "error": {"code": PARSE_ERROR, "message": format!("Parse error: {error}")},
            })),
        };
        if let Some(reply) = reply {
            let mut out = serde_json::to_string(&reply).map_err(|error| error.to_string())?;
            out.push('\n');
            writer
                .write_all(out.as_bytes())
                .await
                .map_err(|error| format!("write error: {error}"))?;
            writer
                .flush()
                .await
                .map_err(|error| format!("flush error: {error}"))?;
        }
    }
    Ok(())
}

fn attach_freshness(
    freshness: Freshness,
    hud: &LiveHud,
    structured: &mut Map<String, Value>,
    text: &mut Vec<String>,
    content: &mut Vec<Value>,
) {
    match freshness {
        Freshness::Changed {
            frame,
            via_ax,
            latency_ms,
        } => {
            hud.record_frame(
                frame.seq,
                frame.width,
                frame.height,
                Arc::clone(&frame.jpeg),
                frame.captured_at_ms,
            );
            structured.insert("capture_source".into(), frame.source.name().into());
            structured.insert("frame_seq".into(), frame.seq.into());
            structured.insert("frame_at_ms".into(), frame.captured_at_ms.into());
            structured.insert(
                "frame_hash".into(),
                format!("{:016x}", frame.content_hash).into(),
            );
            structured.insert("frame_fresh".into(), true.into());
            structured.insert("frame_changed".into(), true.into());
            structured.insert("action_to_frame_ms".into(), latency_ms.into());
            if via_ax {
                structured.insert("fresh_via_ax".into(), true.into());
            }
            content.push(json!({
                "type": "image",
                "mimeType": "image/jpeg",
                "data": STANDARD.encode(&frame.jpeg),
            }));
        }
        Freshness::Unchanged { frame, waited_ms } => {
            hud.record_frame(
                frame.seq,
                frame.width,
                frame.height,
                Arc::clone(&frame.jpeg),
                frame.captured_at_ms,
            );
            structured.insert("capture_source".into(), frame.source.name().into());
            structured.insert("frame_seq".into(), frame.seq.into());
            structured.insert("frame_at_ms".into(), frame.captured_at_ms.into());
            structured.insert(
                "frame_hash".into(),
                format!("{:016x}", frame.content_hash).into(),
            );
            structured.insert("frame_fresh".into(), true.into());
            structured.insert("frame_changed".into(), false.into());
            structured.insert("action_to_frame_ms".into(), waited_ms.into());
            content.push(json!({
                "type": "image",
                "mimeType": "image/jpeg",
                "data": STANDARD.encode(&frame.jpeg),
            }));
        }
        Freshness::StaleTimeout { latest, waited_ms } => {
            structured.insert("frame_fresh".into(), false.into());
            structured.insert("frame_changed".into(), false.into());
            structured.insert("action_to_frame_ms".into(), waited_ms.into());
            if let Some(frame) = latest {
                hud.record_frame(
                    frame.seq,
                    frame.width,
                    frame.height,
                    Arc::clone(&frame.jpeg),
                    frame.captured_at_ms,
                );
                structured.insert("capture_source".into(), frame.source.name().into());
                structured.insert("frame_seq".into(), frame.seq.into());
                structured.insert("frame_at_ms".into(), frame.captured_at_ms.into());
                structured.insert(
                    "frame_hash".into(),
                    format!("{:016x}", frame.content_hash).into(),
                );
                content.push(json!({
                    "type": "image",
                    "mimeType": "image/jpeg",
                    "data": STANDARD.encode(&frame.jpeg),
                }));
            }
        }
        Freshness::Interrupted(reason) => {
            structured.insert("frame_fresh".into(), false.into());
            structured.insert("interrupted".into(), reason.name().into());
            text.push(format!("(capture interrupted: {})", reason.name()));
        }
    }
}

fn done(text: impl Into<String>, structured: Value) -> Value {
    json!({
        "content": [{"type": "text", "text": text.into()}],
        "structuredContent": structured,
    })
}

fn record(app: &App, running: bool) -> Value {
    let mut record = json!({"name": app.name, "launch_path": app.path, "running": running});
    if !app.id.is_empty() {
        record["bundle_id"] = app.id.clone().into();
    }
    if running {
        record["pid"] = app.pid.into();
    }
    record
}

fn parse_interrupt(reason: Option<&str>) -> InterruptReason {
    match reason {
        Some("user_pointer_move") => InterruptReason::UserPointerMove,
        Some("user_escape") => InterruptReason::UserEscape,
        Some("user_voice_barge_in") => InterruptReason::UserVoiceBargeIn,
        Some("focus_lost") => InterruptReason::FocusLost,
        Some("window_closed") => InterruptReason::WindowClosed,
        _ => InterruptReason::CallerCancelled,
    }
}

fn parse_modifiers(args: &Value) -> Result<Modifiers, String> {
    let mut modifiers = Modifiers::default();
    if let Some(items) = args["modifiers"].as_array() {
        for item in items {
            let name = item
                .as_str()
                .ok_or("modifiers must be strings, so nothing ran.")?;
            match name.trim().to_ascii_lowercase().as_str() {
                "cmd" | "command" | "meta" | "super" | "win" => modifiers.command = true,
                "ctrl" | "control" => modifiers.control = true,
                "alt" | "option" | "opt" => modifiers.alt = true,
                "shift" => modifiers.shift = true,
                other => {
                    return Err(format!(
                        "{other} is not a modifier; use cmd, ctrl, alt or shift"
                    ));
                }
            }
        }
    }
    Ok(modifiers)
}

fn parse_duration_ms(args: &Value) -> Result<Option<Duration>, String> {
    let raw = args.get("duration_ms").or_else(|| args.get("duration"));
    let Some(value) = raw else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let ms = value
        .as_u64()
        .or_else(|| {
            value
                .as_f64()
                .filter(|number| number.is_finite() && *number >= 0.0)
                .map(|number| number.round() as u64)
        })
        .ok_or("duration_ms must be a non-negative number, so nothing ran.")?;
    validate_hold_duration_ms(ms).map(Some)
}

fn clipboard_read(_args: &Value) -> Result<Value, String> {
    let text = macos::clipboard_read()?;
    Ok(done(text.clone(), json!({"text": text})))
}

fn clipboard_write(args: &Value) -> Result<Value, String> {
    let text = args["text"]
        .as_str()
        .ok_or("clipboard_write needs text, so nothing ran.")?;
    macos::clipboard_write_text(text)?;
    Ok(done("Updated clipboard.", json!({})))
}

fn tools() -> Value {
    let obj = |properties: Value, required: &[&str]| json!({"type": "object", "properties": properties, "required": required});
    let fused = |mut properties: Value, required: &[&str]| {
        properties["include_screenshot"] = json!({"type": "boolean"});
        properties["wait_for_change_ms"] = json!({"type": "integer"});
        obj(properties, required)
    };
    let integer = json!({"type": "integer"});
    let number = json!({"type": "number"});
    let boolean = json!({"type": "boolean"});
    let string = json!({"type": "string"});
    let modifiers = json!({"type": "array", "items": {"type": "string", "enum": ["cmd", "ctrl", "alt", "shift"]}});
    let direction = json!({"type": "string", "enum": ["up", "down", "left", "right"]});
    let tool = |name: &str, description: &str, input_schema: Value| json!({"name": name, "description": description, "inputSchema": input_schema});
    json!({"tools": [
        tool("list_apps", "List running apps with windows on screen (or installed catalog with best_effort).", obj(json!({"best_effort": boolean}), &[])),
        tool("launch_app", "Launch an app by bundle_id, launch_path, or name.", obj(json!({"bundle_id": string, "launch_path": string, "name": string}), &[])),
        tool("list_windows", "List visible on-screen windows via CoreGraphics.", obj(json!({"pid": integer}), &[])),
        tool("observe", "Capture a fresh 60fps ScreenCaptureKit JPEG frame and optional stateful AX diff.", obj(json!({"pid": integer, "include_screenshot": boolean, "include_ax": boolean, "disable_diff": boolean, "wait_for_change_ms": integer, "after_frame_seq": integer, "after_frame_hash": string}), &["pid"])),
        tool("click", "Click an AX element_index or screenshot coordinates with optional modifiers, hold duration, and fused fresh frame capture.", fused(json!({"pid": integer, "element_index": integer, "x": number, "y": number, "button": {"type": "string", "enum": ["left", "right", "middle"]}, "count": integer, "modifiers": modifiers, "duration_ms": number}), &["pid"])),
        tool("set_value", "Replace the value of an indexed editable AX element directly.", fused(json!({"pid": integer, "element_index": integer, "value": string}), &["pid", "element_index", "value"])),
        tool("select_text", "Select text within an indexed AX element.", fused(json!({"pid": integer, "element_index": integer, "text": string}), &["pid", "element_index", "text"])),
        tool("perform_secondary_action", "Invoke a named accessibility action on an indexed AX element.", fused(json!({"pid": integer, "element_index": integer, "action": string}), &["pid", "element_index", "action"])),
        tool("drag", "Drag between two screenshot coordinates with fused fresh frame capture.", fused(json!({"pid": integer, "from_x": number, "from_y": number, "to_x": number, "to_y": number}), &["pid", "from_x", "from_y", "to_x", "to_y"])),
        tool("press_key", "Press a key chord with optional hold duration and fused fresh frame capture.", fused(json!({"pid": integer, "key": string, "modifiers": modifiers, "duration_ms": number}), &["pid", "key"])),
        tool("type_text", "Type text into the focused window with fused fresh frame capture.", fused(json!({"pid": integer, "text": string}), &["pid", "text"])),
        tool("paste", "Write text to clipboard and paste via Cmd+V with fused fresh frame capture.", fused(json!({"pid": integer, "text": string}), &["pid", "text"])),
        tool("scroll", "Scroll window coordinates by pixels or pages with fused fresh frame capture.", fused(json!({"pid": integer, "x": number, "y": number, "direction": direction, "by": {"type": "string", "enum": ["page", "pixel"]}, "amount": number}), &["pid", "direction"])),
        tool("run_steps", "Execute a bounded local batch of desktop actions with per-step interrupt checks and no replay.", obj(json!({"pid": integer, "steps": {"type": "array", "items": {"type": "object", "properties": {"tool": string, "args": {"type": "object"}}, "required": ["tool"]}}}), &["steps"])),
        tool("screen_annotate", "Draw or update transparent click-through text, checklists, highlights, vector ink primitives, or status text directly on screen.", obj(json!({"op": {"type": "string", "enum": ["upsert", "remove", "clear", "set_status", "ink"]}, "commands": string, "id": string, "kind": {"type": "string", "enum": ["text", "checklist", "highlight", "badge", "platter", "line", "arrow", "polyline", "pen", "circle", "rect"]}, "x": number, "y": number, "x2": number, "y2": number, "width": number, "height": number, "radius": number, "stroke_width": number, "fill": string, "color": string, "symbol": string, "points": {"type": "array", "items": {"type": "array", "items": number}}, "text": string, "pill_label": string, "tone": {"type": "string", "enum": ["neutral", "accent", "success", "warning", "danger"]}, "size": {"type": "string", "enum": ["sm", "md", "lg"]}, "items": {"type": "array", "items": {"type": "object", "properties": {"text": string, "done": boolean}, "required": ["text"]}}}), &[])),
        tool("interrupt", "Interrupt active and queued desktop actions immediately (zero replay).", obj(json!({"reason": string}), &[])),
        tool("resume", "Clear interrupt state so desktop actions can continue.", obj(json!({}), &[])),
        tool("turn_ended", "Release per-thread desktop leases and clear active HUD overlay state.", obj(json!({"session_id": string, "turn_id": string}), &[])),
        tool("stream_status", "Inspect active capture stream and TargetCache metrics.", obj(json!({"pid": integer, "window_id": integer}), &[])),
        tool("clipboard_read", "Read clipboard text.", obj(json!({}), &[])),
        tool("clipboard_write", "Write clipboard text.", obj(json!({"text": string}), &["text"])),
    ]})
}
