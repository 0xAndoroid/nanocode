use super::{
    AnswerPayload, ClientEvent, CloseReason, CommandOp, CommandUpdate, EncodedFrame,
    InkStrokeRequest, Outcome, ScreenGeometry, ServerEvent, SessionEffect, SessionLifecycle,
    SessionState, SkydiveCommand, TransceiverError, TransceiverSession, parse_ink_stroke,
    process_command_batch, sim,
};
use crate::Button;
use std::collections::BTreeSet;

type Point = (f64, f64);
const DOUBLE_TAP_LIMIT_MS: u64 = 220;

#[derive(Clone, Debug, PartialEq)]
pub enum DesktopAction<'a> {
    ActivateMedia,
    Move {
        point: Point,
        drag: Option<Button>,
    },
    Click {
        point: Point,
        button: Button,
        count: u8,
        second_tap: bool,
    },
    DragStart {
        point: Point,
        button: Button,
    },
    Release {
        key: Option<&'a str>,
        button: Option<Button>,
    },
    Scroll {
        point: Point,
        dx: i32,
        dy: i32,
    },
    Hold(&'a str),
    PressKey(&'a str),
    PressCharacter(&'a str),
    Hotkey(&'a str),
    Text(&'a str),
    Sleep {
        ms: u64,
    },
    Ink {
        points: Vec<Point>,
        color: String,
        size: f64,
        text: Option<String>,
    },
    ClearAnnotations,
    Label(&'a str),
    ReleaseAllHolds,
    TurnReset,
    Closed(CloseReason),
}

pub trait DesktopActuator {
    fn perform(&mut self, action: DesktopAction<'_>) -> Result<(), TransceiverError>;
}

pub struct SkydiveDriver<A: DesktopActuator> {
    session: TransceiverSession,
    actuator: A,
    geometry: ScreenGeometry,
    cursor: Option<Point>,
    gestures: Gestures,
}

impl<A: DesktopActuator> SkydiveDriver<A> {
    pub fn new(actuator: A, geometry: ScreenGeometry) -> Self {
        Self {
            session: TransceiverSession::new(),
            actuator,
            geometry,
            cursor: None,
            gestures: Gestures::default(),
        }
    }

    pub const fn actuator(&self) -> &A {
        &self.actuator
    }

    pub fn lifecycle(&self) -> SessionLifecycle {
        self.session.lifecycle()
    }

    pub fn begin_handshake(
        &mut self,
        answer: &AnswerPayload,
        now_ms: u64,
    ) -> Result<(), TransceiverError> {
        if self.lifecycle() == SessionLifecycle::Active {
            self.actuator.perform(DesktopAction::ReleaseAllHolds)?;
        }
        self.cursor = None;
        self.gestures = Gestures::default();
        self.session.begin_handshake(answer, now_ms);
        Ok(())
    }

    pub fn resize(&mut self, geometry: ScreenGeometry) -> Result<(), TransceiverError> {
        if self.geometry != geometry {
            self.invalidate_context()?;
            self.geometry = geometry;
        }
        Ok(())
    }

    pub fn invalidate_context(&mut self) -> Result<(), TransceiverError> {
        self.session.advance_input_window();
        self.cursor = None;
        self.gestures = Gestures::default();
        self.actuator.perform(DesktopAction::ReleaseAllHolds)?;
        self.session.state.update(SessionState::release_holds);
        Ok(())
    }

    pub fn record_frame(&mut self, capture_ntp_ms: u64) {
        let (width, height) = self.geometry.frame_size();
        self.session.record_encoded_frame(EncodedFrame {
            input_window: self.session.current_input_window(),
            capture_ntp_ms,
            width,
            height,
        });
    }

    pub fn tick_watchdogs(&mut self, now_ms: u64) -> Result<Vec<ClientEvent>, TransceiverError> {
        self.effects(self.session.tick_watchdogs(now_ms))
    }

    pub fn on_server_event(
        &mut self,
        event: ServerEvent,
        now_ms: u64,
    ) -> Result<Vec<ClientEvent>, TransceiverError> {
        if let ServerEvent::Commands { batch_seq, updates } = event {
            self.gestures = Gestures::default();
            return self.run_batch(batch_seq, updates, now_ms);
        }
        match self.session.on_server_event(event, now_ms) {
            Ok(effects) => self.effects(effects),
            Err(error) => {
                if self.lifecycle() == SessionLifecycle::Closed {
                    self.actuator.perform(DesktopAction::ReleaseAllHolds)?;
                    self.actuator
                        .perform(DesktopAction::Closed(CloseReason::ProtocolError))?;
                }
                Err(error)
            }
        }
    }

    fn run_batch(
        &mut self,
        seq: u64,
        updates: Vec<CommandUpdate>,
        now_ms: u64,
    ) -> Result<Vec<ClientEvent>, TransceiverError> {
        let mut state = (*self.session.state.get()).clone();
        state.admit_batch(seq, &updates)?;
        let mut batch = Batch::default();
        process_command_batch(&mut state, updates, now_ms, |state, effect| {
            batch.apply(self, state, effect, Some(now_ms))
        });
        self.session.state.set(state);
        batch.finish()
    }

    fn effects(
        &mut self,
        effects: Vec<SessionEffect>,
    ) -> Result<Vec<ClientEvent>, TransceiverError> {
        let state = self.session.state.get();
        let mut batch = Batch::default();
        for effect in effects {
            batch.apply(self, &state, effect, None);
        }
        batch.finish()
    }

    pub fn dispatch(
        &mut self,
        command: SkydiveCommand,
        capture_ntp_ms: Option<u64>,
        now_ms: u64,
    ) -> Result<Vec<ClientEvent>, TransceiverError> {
        let batch_seq = self
            .session
            .state
            .read(|s| s.last_batch_seq.unwrap_or(0))
            .checked_add(1)
            .ok_or_else(|| TransceiverError::SequenceError("Batch overflow".into()))?;
        let update = CommandUpdate {
            op: CommandOp::Ready,
            command_id: format!("cmd_{batch_seq}"),
            command_type: None,
            field: None,
            append_text: None,
            append_points: None,
            capture_ntp_ms,
            command: Some(command),
        };
        self.run_batch(batch_seq, vec![update], now_ms)
    }
}

#[derive(Default)]
struct Gestures {
    scrolls: BTreeSet<u64>,
    tap: Option<(u64, Point)>,
    tapped_at_ms: u64,
}

#[derive(Default)]
struct Batch {
    events: Vec<ClientEvent>,
    error: Option<TransceiverError>,
}

impl Batch {
    fn finish(self) -> Result<Vec<ClientEvent>, TransceiverError> {
        match self.error {
            Some(error) => Err(error),
            None => Ok(self.events),
        }
    }

    fn apply<A: DesktopActuator>(
        &mut self,
        driver: &mut SkydiveDriver<A>,
        state: &SessionState,
        effect: SessionEffect,
        command_time: Option<u64>,
    ) -> Outcome {
        let control = command_time.is_none() || matches!(effect, SessionEffect::Closed(_));
        let action = match effect {
            SessionEffect::SendClientEvent(event) => {
                self.events.push(event);
                return Outcome::Succeeded;
            }
            SessionEffect::ExecuteCommand {
                command,
                capture_ntp_ms,
                ..
            } => {
                let Some(now_ms) = command_time else {
                    return Outcome::Invalid;
                };
                let previous = driver.gestures.tap.take().filter(|_| {
                    now_ms
                        .checked_sub(driver.gestures.tapped_at_ms)
                        .is_some_and(|age| age <= DOUBLE_TAP_LIMIT_MS)
                });
                return driver.gesture(state, &command, capture_ntp_ms, previous, now_ms);
            }
            SessionEffect::ShowLabel(ref text) => DesktopAction::Label(text),
            SessionEffect::ClearAnnotations => DesktopAction::ClearAnnotations,
            SessionEffect::ActivateMedia => DesktopAction::ActivateMedia,
            SessionEffect::ReleaseAllHolds => DesktopAction::ReleaseAllHolds,
            SessionEffect::TurnReset => DesktopAction::TurnReset,
            SessionEffect::Closed(reason) => DesktopAction::Closed(reason),
        };
        driver.gestures.tap = None;
        let result = driver.actuator.perform(action);
        if control && let Err(error) = result {
            self.error = Some(error);
            return Outcome::Failed;
        }
        outcome(result)
    }
}

fn outcome(result: Result<(), TransceiverError>) -> Outcome {
    match result {
        Ok(()) => Outcome::Succeeded,
        Err(_) if sim::mutated(sim::Mutation::AssumeDispatchSuccess) => Outcome::Succeeded,
        Err(TransceiverError::InvalidCommand(_)) => Outcome::Invalid,
        Err(_) => Outcome::Failed,
    }
}

fn invalid() -> TransceiverError {
    TransceiverError::InvalidCommand("Invalid desktop action".into())
}

fn button(raw: &str) -> Result<Button, TransceiverError> {
    match raw {
        "left" => Ok(Button::Left),
        "right" => Ok(Button::Right),
        "middle" => Ok(Button::Middle),
        _ => Err(invalid()),
    }
}

fn modifier(key: &str) -> bool {
    matches!(
        key,
        "shift" | "ctrl" | "control" | "cmd" | "command" | "alt" | "option" | "meta" | "super"
    )
}

impl<A: DesktopActuator> SkydiveDriver<A> {
    fn gesture(
        &mut self,
        state: &SessionState,
        command: &SkydiveCommand,
        stamp: Option<u64>,
        previous: Option<(u64, Point)>,
        now_ms: u64,
    ) -> Outcome {
        let scroll = matches!(command, SkydiveCommand::Scroll { .. });
        if scroll
            && stamp.is_some_and(|s| self.gestures.scrolls.contains(&s))
            && !sim::mutated(sim::Mutation::ReplayScroll)
        {
            return Outcome::Stale;
        }
        let result = self.execute(state, command, stamp, previous);
        if result.is_ok()
            && let Some(stamp) = stamp
        {
            if scroll {
                self.gestures.scrolls.retain(|stamp| state.fresh(*stamp));
                self.gestures.scrolls.insert(stamp);
            }
            if let SkydiveCommand::Click {
                button,
                click_count: 1,
                ..
            } = command
                && button == "left"
                && let Some(point) = self.cursor
                && previous != Some((stamp, point))
            {
                self.gestures.tap = Some((stamp, point));
                self.gestures.tapped_at_ms = now_ms;
            }
        }
        outcome(result)
    }

    fn pointer(&self) -> Result<Point, TransceiverError> {
        let (x, y) = self.cursor.ok_or_else(invalid)?;
        self.geometry.map_frame_point(x, y)
    }

    fn click(
        &mut self,
        at: Point,
        button: Button,
        count: u8,
        stamp: Option<u64>,
        previous: Option<(u64, Point)>,
    ) -> Result<(), TransceiverError> {
        let point = self.geometry.map_frame_point(at.0, at.1)?;
        if count == 0 {
            return Err(invalid());
        }
        let second_tap = count == 1
            && button == Button::Left
            && stamp.is_some_and(|s| previous == Some((s, at)));
        self.actuator.perform(DesktopAction::Click {
            point,
            button,
            count,
            second_tap,
        })?;
        self.cursor = Some(at);
        Ok(())
    }

    fn execute(
        &mut self,
        state: &SessionState,
        command: &SkydiveCommand,
        stamp: Option<u64>,
        previous: Option<(u64, Point)>,
    ) -> Result<(), TransceiverError> {
        let drag = state.active_drag.as_deref().map(button).transpose()?;
        let action = match command {
            SkydiveCommand::Move { x, y } => {
                let x = f64::from(x.resolve(self.cursor.map(|p| p.0.round() as i32))?);
                let y = f64::from(y.resolve(self.cursor.map(|p| p.1.round() as i32))?);
                let point = self.geometry.map_frame_point(x, y)?;
                self.actuator.perform(DesktopAction::Move { point, drag })?;
                self.cursor = Some((x, y));
                return Ok(());
            }
            SkydiveCommand::Click {
                button: raw,
                x,
                y,
                click_count,
            } if drag.is_none() => {
                let at = match (x, y) {
                    (Some(x), Some(y)) => (*x, *y),
                    (None, None) => self.cursor.ok_or_else(invalid)?,
                    _ => return Err(invalid()),
                };
                return self.click(at, button(raw)?, *click_count, stamp, previous);
            }
            SkydiveCommand::DragStart { button: raw } if drag.is_none() => {
                DesktopAction::DragStart {
                    point: self.pointer()?,
                    button: button(raw)?,
                }
            }
            SkydiveCommand::Scroll { dx, dy } if drag.is_none() => DesktopAction::Scroll {
                point: self.pointer()?,
                dx: *dx,
                dy: *dy,
            },
            SkydiveCommand::Release { key, button: raw } => {
                let release = raw.as_deref().map(button).transpose()?;
                if release.is_some() && release != drag
                    || key
                        .as_ref()
                        .is_some_and(|k| !state.held_modifiers.contains(k))
                {
                    return Err(invalid());
                }
                DesktopAction::Release {
                    key: key.as_deref(),
                    button: release,
                }
            }
            SkydiveCommand::Hold { key }
                if modifier(key) && !state.held_modifiers.contains(key) =>
            {
                DesktopAction::Hold(key)
            }
            _ => self.other_action(command)?,
        };
        self.actuator.perform(action)
    }

    fn other_action<'a>(
        &self,
        command: &'a SkydiveCommand,
    ) -> Result<DesktopAction<'a>, TransceiverError> {
        Ok(match command {
            SkydiveCommand::Press {
                key: Some(key),
                character: None,
            } if !key.is_empty() => DesktopAction::PressKey(key),
            SkydiveCommand::Press {
                key: None,
                character: Some(c),
            } if c.chars().count() == 1 => DesktopAction::PressCharacter(c),
            SkydiveCommand::Hotkey { name } if !name.is_empty() => DesktopAction::Hotkey(name),
            SkydiveCommand::Text(text)
                if !text.is_empty() && text.len() <= super::INPUT_TEXT_MAX_BYTES =>
            {
                DesktopAction::Text(text)
            }
            SkydiveCommand::Sleep { ms } => DesktopAction::Sleep { ms: *ms },
            SkydiveCommand::Ink {
                tool,
                points,
                text,
                color,
                gesture,
                size,
            } => {
                let (frame_width, frame_height) = self.geometry.frame_size();
                let stroke = parse_ink_stroke(&InkStrokeRequest {
                    tool,
                    points,
                    text: text.as_deref(),
                    color: color.as_deref(),
                    gesture: gesture.as_deref(),
                    size: *size,
                    frame_width,
                    frame_height,
                })?;
                let points = stroke
                    .points
                    .into_iter()
                    .map(|(x, y)| self.geometry.map_frame_point(f64::from(x), f64::from(y)))
                    .collect::<Result<_, _>>()?;
                DesktopAction::Ink {
                    points,
                    color: stroke.color,
                    size: stroke.size,
                    text: stroke.text,
                }
            }
            _ => return Err(invalid()),
        })
    }
}
