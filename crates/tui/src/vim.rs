use crate::composer::{Composer, ComposerAction};
use crate::input::{KeyCode, KeyEvent, KeyModifiers};
use crate::terminal::CursorStyle;
use crate::unicode;

const COUNT_MAX: u32 = 10_000;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum EditorMode {
    #[default]
    Emacs,
    Vim,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VimMode {
    Insert,
    Normal,
    Visual,
    VisualLine,
    OperatorPending,
}

impl VimMode {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Insert => "INSERT",
            Self::Normal | Self::OperatorPending => "NORMAL",
            Self::Visual => "VISUAL",
            Self::VisualLine => "V-LINE",
        }
    }

    #[must_use]
    pub const fn cursor_style(self) -> CursorStyle {
        match self {
            Self::Insert => CursorStyle::Bar,
            Self::Normal | Self::Visual | Self::VisualLine => CursorStyle::Block,
            Self::OperatorPending => CursorStyle::Underline,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Operator {
    Delete,
    Change,
    Yank,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Scope {
    Inner,
    Around,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum FindKind {
    Forward,
    Backward,
    TillForward,
    TillBackward,
}

impl FindKind {
    const fn reversed(self) -> Self {
        match self {
            Self::Forward => Self::Backward,
            Self::Backward => Self::Forward,
            Self::TillForward => Self::TillBackward,
            Self::TillBackward => Self::TillForward,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum NormalPending {
    #[default]
    None,
    G,
    Replace,
    Find(FindKind),
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum MotionPending {
    #[default]
    None,
    G,
    TextObject(Scope),
    Find(FindKind),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum State {
    Insert,
    Normal {
        count: Option<u32>,
        pending: NormalPending,
    },
    Operator {
        count: Option<u32>,
        operator: Operator,
        inner_count: Option<u32>,
        pending: MotionPending,
    },
    Visual {
        linewise: bool,
        count: Option<u32>,
        pending: MotionPending,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum RepeatAction {
    DeleteChar {
        forward: bool,
        count: u32,
    },
    DeleteToLineEnd,
    DeleteLines {
        count: u32,
    },
    ReplaceChar {
        ch: char,
        count: u32,
    },
    ToggleCase {
        count: u32,
    },
    JoinLines {
        count: u32,
    },
    Put {
        after: bool,
    },
    OperatorMotion {
        operator: Operator,
        motion: Motion,
        count: u32,
    },
    OperatorTextObject {
        operator: Operator,
        scope: Scope,
        object: char,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Motion {
    Left,
    Right,
    Up,
    Down,
    LineStart,
    FirstNonBlank,
    LineEnd,
    WordForward { big: bool },
    WordBackward { big: bool },
    WordEnd { big: bool },
    DocTop,
    DocBottom,
    ParagraphUp,
    ParagraphDown,
    MatchBracket,
    Find { kind: FindKind, ch: char },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Span {
    start: usize,
    end: usize,
    linewise: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct VimEngine {
    enabled: bool,
    state: State,
    last_find: Option<(FindKind, char)>,
    last_repeat: Option<RepeatAction>,
    register_linewise: bool,
}

impl Default for VimEngine {
    fn default() -> Self {
        Self {
            enabled: false,
            state: State::Insert,
            last_find: None,
            last_repeat: None,
            register_linewise: false,
        }
    }
}

impl VimEngine {
    pub(crate) const fn editor_mode(&self) -> EditorMode {
        if self.enabled {
            EditorMode::Vim
        } else {
            EditorMode::Emacs
        }
    }

    pub(crate) const fn set_editor_mode(&mut self, mode: EditorMode) {
        self.enabled = matches!(mode, EditorMode::Vim);
        self.state = State::Insert;
    }

    pub(crate) const fn mode(&self) -> Option<VimMode> {
        if !self.enabled {
            return None;
        }
        Some(match self.state {
            State::Insert => VimMode::Insert,
            State::Normal { .. } => VimMode::Normal,
            State::Operator { .. } => VimMode::OperatorPending,
            State::Visual {
                linewise: false, ..
            } => VimMode::Visual,
            State::Visual { linewise: true, .. } => VimMode::VisualLine,
        })
    }

    pub(crate) const fn cursor_style(&self) -> CursorStyle {
        match self.mode() {
            Some(mode) => mode.cursor_style(),
            None => CursorStyle::Default,
        }
    }

    pub(crate) const fn reset_to_insert(&mut self) {
        self.state = State::Insert;
    }

    pub(crate) const fn is_normal(&self) -> bool {
        self.enabled && matches!(self.state, State::Normal { .. } | State::Operator { .. })
    }

    pub(crate) const fn is_visual_linewise(&self) -> bool {
        self.enabled && matches!(self.state, State::Visual { linewise: true, .. })
    }

    pub(crate) const fn is_visual_charwise(&self) -> bool {
        self.enabled
            && matches!(
                self.state,
                State::Visual {
                    linewise: false,
                    ..
                }
            )
    }

    pub(crate) const fn captures_escape(&self) -> bool {
        if !self.enabled {
            return false;
        }
        !matches!(
            self.state,
            State::Normal {
                count: None,
                pending: NormalPending::None,
            }
        )
    }
}

pub(crate) fn handle_key(composer: &mut Composer, key: KeyEvent) -> Option<ComposerAction> {
    if composer.vim().editor_mode() != EditorMode::Vim {
        return None;
    }
    let state = composer.vim().state;
    match state {
        State::Insert => handle_insert(composer, key),
        State::Normal { count, pending } => Some(handle_normal(composer, key, count, pending)),
        State::Operator {
            count,
            operator,
            inner_count,
            pending,
        } => Some(handle_operator(
            composer,
            key,
            count,
            operator,
            inner_count,
            pending,
        )),
        State::Visual {
            linewise,
            count,
            pending,
        } => Some(handle_visual(composer, key, linewise, count, pending)),
    }
}

fn is_escape(key: KeyEvent) -> bool {
    key.code == KeyCode::Esc
        || (key.code == KeyCode::Char('[') && key.modifiers.contains(KeyModifiers::CONTROL))
}

fn handle_insert(composer: &mut Composer, key: KeyEvent) -> Option<ComposerAction> {
    if is_escape(key) {
        enter_normal(composer, true);
        return Some(ComposerAction::Moved);
    }
    None
}

fn enter_normal(composer: &mut Composer, back_step: bool) {
    composer.clear_selection();
    composer.end_typing_group();
    if back_step {
        let start = composer.line_start_at_cursor();
        if composer.cursor() > start {
            let prev = composer.previous_grapheme(composer.cursor());
            composer.set_cursor(prev);
        }
    }
    clamp_normal_cursor(composer);
    composer.vim_mut().state = State::Normal {
        count: None,
        pending: NormalPending::None,
    };
}

fn enter_insert(composer: &mut Composer) {
    composer.clear_selection();
    composer.end_typing_group();
    composer.vim_mut().state = State::Insert;
}

fn clamp_normal_cursor(composer: &mut Composer) {
    let start = composer.line_start_at_cursor();
    let end = composer.line_end_at_cursor();
    assert!(start <= end);
    if end > start && composer.cursor() >= end {
        let prev = composer.previous_grapheme(end);
        composer.set_cursor(prev);
    }
}

fn push_digit(current: Option<u32>, digit: char) -> Option<u32> {
    let value = digit.to_digit(10)?;
    if current.is_none() && value == 0 {
        return None;
    }
    let next = current
        .unwrap_or(0)
        .saturating_mul(10)
        .saturating_add(value)
        .min(COUNT_MAX);
    Some(next)
}

fn handle_normal(
    composer: &mut Composer,
    key: KeyEvent,
    count: Option<u32>,
    pending: NormalPending,
) -> ComposerAction {
    if is_escape(key) {
        if count.is_some() || pending != NormalPending::None {
            composer.vim_mut().state = State::Normal {
                count: None,
                pending: NormalPending::None,
            };
            return ComposerAction::Moved;
        }
        return ComposerAction::Ignored;
    }
    let control = key.modifiers.contains(KeyModifiers::CONTROL);
    let alt = key.modifiers.contains(KeyModifiers::ALT);
    let shift = key.modifiers.contains(KeyModifiers::SHIFT);
    if control {
        return handle_normal_control(composer, key.code);
    }
    if alt {
        return match key.code {
            KeyCode::Enter => {
                enter_insert(composer);
                composer.insert_str("\n");
                ComposerAction::Edited
            }
            _ => ComposerAction::Ignored,
        };
    }
    match pending {
        NormalPending::Replace => return handle_replace_char(composer, key.code, count),
        NormalPending::Find(kind) => return handle_normal_find(composer, key.code, kind, count),
        NormalPending::G => return handle_normal_g(composer, key.code, count),
        NormalPending::None => {}
    }
    match key.code {
        KeyCode::Enter if shift => {
            enter_insert(composer);
            composer.insert_str("\n");
            ComposerAction::Edited
        }
        KeyCode::Enter => composer.submit_draft(),
        KeyCode::Char(digit @ '0'..='9') => {
            if let Some(next) = push_digit(count, digit) {
                composer.vim_mut().state = State::Normal {
                    count: Some(next),
                    pending: NormalPending::None,
                };
                return ComposerAction::Moved;
            }
            apply_normal_motion(composer, Motion::LineStart, None)
        }
        code => handle_normal_command(composer, code, count),
    }
}

fn handle_normal_control(composer: &mut Composer, code: KeyCode) -> ComposerAction {
    composer.vim_mut().state = State::Normal {
        count: None,
        pending: NormalPending::None,
    };
    match code {
        KeyCode::Char('r') => {
            let action = composer.redo();
            clamp_normal_cursor(composer);
            action
        }
        _ => ComposerAction::Ignored,
    }
}

fn handle_replace_char(
    composer: &mut Composer,
    code: KeyCode,
    count: Option<u32>,
) -> ComposerAction {
    composer.vim_mut().state = State::Normal {
        count: None,
        pending: NormalPending::None,
    };
    let KeyCode::Char(ch) = code else {
        return ComposerAction::Ignored;
    };
    let repeats = count.unwrap_or(1);
    composer.vim_mut().last_repeat = Some(RepeatAction::ReplaceChar { ch, count: repeats });
    replace_chars(composer, ch, repeats)
}

fn handle_normal_find(
    composer: &mut Composer,
    code: KeyCode,
    kind: FindKind,
    count: Option<u32>,
) -> ComposerAction {
    composer.vim_mut().state = State::Normal {
        count: None,
        pending: NormalPending::None,
    };
    let KeyCode::Char(ch) = code else {
        return ComposerAction::Ignored;
    };
    composer.vim_mut().last_find = Some((kind, ch));
    apply_normal_motion(composer, Motion::Find { kind, ch }, count)
}

fn handle_normal_g(composer: &mut Composer, code: KeyCode, count: Option<u32>) -> ComposerAction {
    composer.vim_mut().state = State::Normal {
        count: None,
        pending: NormalPending::None,
    };
    match code {
        KeyCode::Char('g') => apply_normal_motion(composer, Motion::DocTop, count),
        _ => ComposerAction::Ignored,
    }
}

fn handle_normal_command(
    composer: &mut Composer,
    code: KeyCode,
    count: Option<u32>,
) -> ComposerAction {
    let repeats = count.unwrap_or(1);
    match code {
        KeyCode::Char('i') => {
            enter_insert(composer);
            ComposerAction::Moved
        }
        KeyCode::Char('I') => {
            let target = first_non_blank(composer.text(), composer.line_start_at_cursor());
            composer.set_cursor(target);
            enter_insert(composer);
            ComposerAction::Moved
        }
        KeyCode::Char('a') => {
            let end = composer.line_end_at_cursor();
            if composer.cursor() < end {
                let next = composer.next_grapheme(composer.cursor());
                composer.set_cursor(next);
            }
            enter_insert(composer);
            ComposerAction::Moved
        }
        KeyCode::Char('A') => {
            let end = composer.line_end_at_cursor();
            composer.set_cursor(end);
            enter_insert(composer);
            ComposerAction::Moved
        }
        KeyCode::Char('o') => {
            let end = composer.line_end_at_cursor();
            composer.set_cursor(end);
            composer.insert_str("\n");
            enter_insert(composer);
            ComposerAction::Edited
        }
        KeyCode::Char('O') => {
            let start = composer.line_start_at_cursor();
            composer.set_cursor(start);
            composer.insert_str("\n");
            composer.set_cursor(start);
            enter_insert(composer);
            ComposerAction::Edited
        }
        KeyCode::Char('v') => enter_visual(composer, false),
        KeyCode::Char('V') => enter_visual(composer, true),
        KeyCode::Char('g') => {
            composer.vim_mut().state = State::Normal {
                count,
                pending: NormalPending::G,
            };
            ComposerAction::Moved
        }
        KeyCode::Char('r') => {
            composer.vim_mut().state = State::Normal {
                count,
                pending: NormalPending::Replace,
            };
            ComposerAction::Moved
        }
        KeyCode::Char(ch @ ('f' | 'F' | 't' | 'T')) => {
            composer.vim_mut().state = State::Normal {
                count,
                pending: NormalPending::Find(find_kind(ch)),
            };
            ComposerAction::Moved
        }
        KeyCode::Char(ch @ ('d' | 'c' | 'y')) => {
            composer.vim_mut().state = State::Operator {
                count,
                operator: operator_of(ch),
                inner_count: None,
                pending: MotionPending::None,
            };
            ComposerAction::Moved
        }
        _ => handle_normal_edit_or_motion(composer, code, count, repeats),
    }
}

fn handle_normal_edit_or_motion(
    composer: &mut Composer,
    code: KeyCode,
    count: Option<u32>,
    repeats: u32,
) -> ComposerAction {
    composer.vim_mut().state = State::Normal {
        count: None,
        pending: NormalPending::None,
    };
    match code {
        KeyCode::Char('x') => {
            composer.vim_mut().last_repeat = Some(RepeatAction::DeleteChar {
                forward: true,
                count: repeats,
            });
            delete_chars(composer, true, repeats)
        }
        KeyCode::Char('X') => {
            composer.vim_mut().last_repeat = Some(RepeatAction::DeleteChar {
                forward: false,
                count: repeats,
            });
            delete_chars(composer, false, repeats)
        }
        KeyCode::Char('s') => {
            let action = delete_chars(composer, true, repeats);
            enter_insert(composer);
            action
        }
        KeyCode::Char('S') => {
            let span = line_span(composer.text(), composer.cursor(), repeats);
            apply_operator_span(composer, Operator::Change, span)
        }
        KeyCode::Char('D') => {
            composer.vim_mut().last_repeat = Some(RepeatAction::DeleteToLineEnd);
            delete_to_line_end(composer, Operator::Delete)
        }
        KeyCode::Char('C') => delete_to_line_end(composer, Operator::Change),
        KeyCode::Char('Y') => delete_to_line_end(composer, Operator::Yank),
        KeyCode::Char('~') => {
            composer.vim_mut().last_repeat = Some(RepeatAction::ToggleCase { count: repeats });
            toggle_case(composer, repeats)
        }
        KeyCode::Char('J') => {
            composer.vim_mut().last_repeat = Some(RepeatAction::JoinLines { count: repeats });
            join_lines(composer, repeats)
        }
        KeyCode::Char('p') => {
            composer.vim_mut().last_repeat = Some(RepeatAction::Put { after: true });
            put_register(composer, true)
        }
        KeyCode::Char('P') => {
            composer.vim_mut().last_repeat = Some(RepeatAction::Put { after: false });
            put_register(composer, false)
        }
        KeyCode::Char('u') => {
            let action = composer.undo();
            clamp_normal_cursor(composer);
            action
        }
        KeyCode::Char('.') => repeat_last(composer),
        KeyCode::Char(';') => repeat_find(composer, false, count),
        KeyCode::Char(',') => repeat_find(composer, true, count),
        _ => match simple_motion(code) {
            Some(motion) => apply_normal_motion(composer, motion, count),
            None => ComposerAction::Ignored,
        },
    }
}

fn handle_operator(
    composer: &mut Composer,
    key: KeyEvent,
    count: Option<u32>,
    operator: Operator,
    inner_count: Option<u32>,
    pending: MotionPending,
) -> ComposerAction {
    if is_escape(key) || key.modifiers.contains(KeyModifiers::CONTROL) {
        composer.vim_mut().state = State::Normal {
            count: None,
            pending: NormalPending::None,
        };
        return ComposerAction::Moved;
    }
    let total = combine_counts(count, inner_count);
    match pending {
        MotionPending::TextObject(scope) => {
            composer.vim_mut().state = State::Normal {
                count: None,
                pending: NormalPending::None,
            };
            let KeyCode::Char(object) = key.code else {
                return ComposerAction::Ignored;
            };
            return apply_text_object_operator(composer, operator, scope, object);
        }
        MotionPending::Find(kind) => {
            composer.vim_mut().state = State::Normal {
                count: None,
                pending: NormalPending::None,
            };
            let KeyCode::Char(ch) = key.code else {
                return ComposerAction::Ignored;
            };
            composer.vim_mut().last_find = Some((kind, ch));
            let motion = Motion::Find { kind, ch };
            return apply_motion_operator(composer, operator, motion, total);
        }
        MotionPending::G => {
            composer.vim_mut().state = State::Normal {
                count: None,
                pending: NormalPending::None,
            };
            return match key.code {
                KeyCode::Char('g') => {
                    apply_motion_operator(composer, operator, Motion::DocTop, total)
                }
                _ => ComposerAction::Ignored,
            };
        }
        MotionPending::None => {}
    }
    match key.code {
        KeyCode::Char(digit @ '0'..='9') => {
            if let Some(next) = push_digit(inner_count, digit) {
                composer.vim_mut().state = State::Operator {
                    count,
                    operator,
                    inner_count: Some(next),
                    pending: MotionPending::None,
                };
                return ComposerAction::Moved;
            }
            apply_motion_operator(composer, operator, Motion::LineStart, total)
        }
        KeyCode::Char('i') => {
            composer.vim_mut().state = State::Operator {
                count,
                operator,
                inner_count,
                pending: MotionPending::TextObject(Scope::Inner),
            };
            ComposerAction::Moved
        }
        KeyCode::Char('a') => {
            composer.vim_mut().state = State::Operator {
                count,
                operator,
                inner_count,
                pending: MotionPending::TextObject(Scope::Around),
            };
            ComposerAction::Moved
        }
        KeyCode::Char('g') => {
            composer.vim_mut().state = State::Operator {
                count,
                operator,
                inner_count,
                pending: MotionPending::G,
            };
            ComposerAction::Moved
        }
        KeyCode::Char(ch @ ('f' | 'F' | 't' | 'T')) => {
            composer.vim_mut().state = State::Operator {
                count,
                operator,
                inner_count,
                pending: MotionPending::Find(find_kind(ch)),
            };
            ComposerAction::Moved
        }
        KeyCode::Char(ch) if matches_operator(operator, ch) => {
            let lines = total.unwrap_or(1);
            if operator == Operator::Delete {
                composer.vim_mut().last_repeat = Some(RepeatAction::DeleteLines { count: lines });
            }
            let span = line_span(composer.text(), composer.cursor(), lines);
            apply_operator_span(composer, operator, span)
        }
        KeyCode::Char(';') => apply_find_operator(composer, operator, false, total),
        KeyCode::Char(',') => apply_find_operator(composer, operator, true, total),
        code => match simple_motion(code) {
            Some(motion) => apply_motion_operator(composer, operator, motion, total),
            None => {
                composer.vim_mut().state = State::Normal {
                    count: None,
                    pending: NormalPending::None,
                };
                ComposerAction::Ignored
            }
        },
    }
}

fn enter_visual(composer: &mut Composer, linewise: bool) -> ComposerAction {
    let cursor = composer.cursor();
    composer.set_anchor(Some(cursor));
    composer.vim_mut().state = State::Visual {
        linewise,
        count: None,
        pending: MotionPending::None,
    };
    ComposerAction::Moved
}

fn handle_visual(
    composer: &mut Composer,
    key: KeyEvent,
    linewise: bool,
    count: Option<u32>,
    pending: MotionPending,
) -> ComposerAction {
    if is_escape(key) {
        enter_normal(composer, false);
        return ComposerAction::Moved;
    }
    if key.modifiers.contains(KeyModifiers::CONTROL) {
        return ComposerAction::Ignored;
    }
    match pending {
        MotionPending::TextObject(scope) => {
            composer.vim_mut().state = State::Visual {
                linewise,
                count: None,
                pending: MotionPending::None,
            };
            let KeyCode::Char(object) = key.code else {
                return ComposerAction::Ignored;
            };
            return select_text_object(composer, scope, object);
        }
        MotionPending::Find(kind) => {
            composer.vim_mut().state = State::Visual {
                linewise,
                count: None,
                pending: MotionPending::None,
            };
            let KeyCode::Char(ch) = key.code else {
                return ComposerAction::Ignored;
            };
            composer.vim_mut().last_find = Some((kind, ch));
            return apply_visual_motion(composer, Motion::Find { kind, ch }, linewise, count);
        }
        MotionPending::G => {
            composer.vim_mut().state = State::Visual {
                linewise,
                count: None,
                pending: MotionPending::None,
            };
            return match key.code {
                KeyCode::Char('g') => {
                    apply_visual_motion(composer, Motion::DocTop, linewise, count)
                }
                _ => ComposerAction::Ignored,
            };
        }
        MotionPending::None => {}
    }
    match key.code {
        KeyCode::Char('v') if !linewise => {
            enter_normal(composer, false);
            ComposerAction::Moved
        }
        KeyCode::Char('v') => {
            composer.vim_mut().state = State::Visual {
                linewise: false,
                count: None,
                pending: MotionPending::None,
            };
            ComposerAction::Moved
        }
        KeyCode::Char('V') if linewise => {
            enter_normal(composer, false);
            ComposerAction::Moved
        }
        KeyCode::Char('V') => {
            composer.vim_mut().state = State::Visual {
                linewise: true,
                count: None,
                pending: MotionPending::None,
            };
            ComposerAction::Moved
        }
        KeyCode::Char('o') => {
            if let Some(anchor) = composer.anchor() {
                let cursor = composer.cursor();
                composer.set_anchor(Some(cursor));
                composer.set_cursor(anchor);
            }
            ComposerAction::Moved
        }
        KeyCode::Char(digit @ '0'..='9') => {
            if let Some(next) = push_digit(count, digit) {
                composer.vim_mut().state = State::Visual {
                    linewise,
                    count: Some(next),
                    pending: MotionPending::None,
                };
                return ComposerAction::Moved;
            }
            apply_visual_motion(composer, Motion::LineStart, linewise, None)
        }
        KeyCode::Char('i') => {
            composer.vim_mut().state = State::Visual {
                linewise,
                count,
                pending: MotionPending::TextObject(Scope::Inner),
            };
            ComposerAction::Moved
        }
        KeyCode::Char('a') => {
            composer.vim_mut().state = State::Visual {
                linewise,
                count,
                pending: MotionPending::TextObject(Scope::Around),
            };
            ComposerAction::Moved
        }
        KeyCode::Char('g') => {
            composer.vim_mut().state = State::Visual {
                linewise,
                count,
                pending: MotionPending::G,
            };
            ComposerAction::Moved
        }
        KeyCode::Char(ch @ ('f' | 'F' | 't' | 'T')) => {
            composer.vim_mut().state = State::Visual {
                linewise,
                count,
                pending: MotionPending::Find(find_kind(ch)),
            };
            ComposerAction::Moved
        }
        KeyCode::Char('d' | 'x') => apply_visual_operator(composer, Operator::Delete, linewise),
        KeyCode::Char('c' | 's') => apply_visual_operator(composer, Operator::Change, linewise),
        KeyCode::Char('y') => apply_visual_operator(composer, Operator::Yank, linewise),
        KeyCode::Char(';') => repeat_visual_find(composer, false, linewise, count),
        KeyCode::Char(',') => repeat_visual_find(composer, true, linewise, count),
        code => match simple_motion(code) {
            Some(motion) => apply_visual_motion(composer, motion, linewise, count),
            None => ComposerAction::Ignored,
        },
    }
}

fn find_kind(ch: char) -> FindKind {
    match ch {
        'f' => FindKind::Forward,
        'F' => FindKind::Backward,
        't' => FindKind::TillForward,
        'T' => FindKind::TillBackward,
        _ => unreachable!(),
    }
}

fn operator_of(ch: char) -> Operator {
    match ch {
        'd' => Operator::Delete,
        'c' => Operator::Change,
        'y' => Operator::Yank,
        _ => unreachable!(),
    }
}

const fn matches_operator(operator: Operator, ch: char) -> bool {
    matches!(
        (operator, ch),
        (Operator::Delete, 'd') | (Operator::Change, 'c') | (Operator::Yank, 'y')
    )
}

fn combine_counts(first: Option<u32>, second: Option<u32>) -> Option<u32> {
    match (first, second) {
        (Some(a), Some(b)) => Some(a.saturating_mul(b).min(COUNT_MAX)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

const fn simple_motion(code: KeyCode) -> Option<Motion> {
    match code {
        KeyCode::Char('h') | KeyCode::Left => Some(Motion::Left),
        KeyCode::Char('l') | KeyCode::Right => Some(Motion::Right),
        KeyCode::Char('k') | KeyCode::Up => Some(Motion::Up),
        KeyCode::Char('j') | KeyCode::Down => Some(Motion::Down),
        KeyCode::Char('^') => Some(Motion::FirstNonBlank),
        KeyCode::Char('$') | KeyCode::End => Some(Motion::LineEnd),
        KeyCode::Home => Some(Motion::LineStart),
        KeyCode::Char('w') => Some(Motion::WordForward { big: false }),
        KeyCode::Char('W') => Some(Motion::WordForward { big: true }),
        KeyCode::Char('b') => Some(Motion::WordBackward { big: false }),
        KeyCode::Char('B') => Some(Motion::WordBackward { big: true }),
        KeyCode::Char('e') => Some(Motion::WordEnd { big: false }),
        KeyCode::Char('E') => Some(Motion::WordEnd { big: true }),
        KeyCode::Char('G') => Some(Motion::DocBottom),
        KeyCode::Char('{') => Some(Motion::ParagraphUp),
        KeyCode::Char('}') => Some(Motion::ParagraphDown),
        KeyCode::Char('%') => Some(Motion::MatchBracket),
        _ => None,
    }
}

fn repeat_find(composer: &mut Composer, reverse: bool, count: Option<u32>) -> ComposerAction {
    let Some((kind, ch)) = composer.vim().last_find else {
        return ComposerAction::Ignored;
    };
    let kind = if reverse { kind.reversed() } else { kind };
    apply_normal_motion(composer, Motion::Find { kind, ch }, count)
}

fn repeat_visual_find(
    composer: &mut Composer,
    reverse: bool,
    linewise: bool,
    count: Option<u32>,
) -> ComposerAction {
    let Some((kind, ch)) = composer.vim().last_find else {
        return ComposerAction::Ignored;
    };
    let kind = if reverse { kind.reversed() } else { kind };
    apply_visual_motion(composer, Motion::Find { kind, ch }, linewise, count)
}

fn apply_find_operator(
    composer: &mut Composer,
    operator: Operator,
    reverse: bool,
    count: Option<u32>,
) -> ComposerAction {
    let Some((kind, ch)) = composer.vim().last_find else {
        composer.vim_mut().state = State::Normal {
            count: None,
            pending: NormalPending::None,
        };
        return ComposerAction::Ignored;
    };
    let kind = if reverse { kind.reversed() } else { kind };
    apply_motion_operator(composer, operator, Motion::Find { kind, ch }, count)
}

fn apply_normal_motion(
    composer: &mut Composer,
    motion: Motion,
    count: Option<u32>,
) -> ComposerAction {
    composer.vim_mut().state = State::Normal {
        count: None,
        pending: NormalPending::None,
    };
    if let Some(target) = resolve_motion(composer, motion, count, false) {
        composer.set_cursor(target);
        if !matches!(motion, Motion::Up | Motion::Down) {
            composer.clear_preferred_column();
        }
        clamp_normal_cursor(composer);
        ComposerAction::Moved
    } else {
        ComposerAction::Ignored
    }
}

fn apply_visual_motion(
    composer: &mut Composer,
    motion: Motion,
    linewise: bool,
    count: Option<u32>,
) -> ComposerAction {
    composer.vim_mut().state = State::Visual {
        linewise,
        count: None,
        pending: MotionPending::None,
    };
    if let Some(target) = resolve_motion(composer, motion, count, false) {
        composer.set_cursor(target);
        if !matches!(motion, Motion::Up | Motion::Down) {
            composer.clear_preferred_column();
        }
        clamp_normal_cursor(composer);
        ComposerAction::Moved
    } else {
        ComposerAction::Ignored
    }
}

fn apply_motion_operator(
    composer: &mut Composer,
    operator: Operator,
    motion: Motion,
    count: Option<u32>,
) -> ComposerAction {
    composer.vim_mut().state = State::Normal {
        count: None,
        pending: NormalPending::None,
    };
    let repeats = count.unwrap_or(1);
    let Some(span) = motion_span(composer, motion, count, operator == Operator::Change) else {
        return ComposerAction::Ignored;
    };
    if operator == Operator::Delete {
        composer.vim_mut().last_repeat = Some(RepeatAction::OperatorMotion {
            operator,
            motion,
            count: repeats,
        });
    }
    apply_operator_span(composer, operator, span)
}

fn apply_text_object_operator(
    composer: &mut Composer,
    operator: Operator,
    scope: Scope,
    object: char,
) -> ComposerAction {
    let Some((start, end)) = text_object_range(composer.text(), composer.cursor(), scope, object)
    else {
        return ComposerAction::Ignored;
    };
    if operator == Operator::Delete {
        composer.vim_mut().last_repeat = Some(RepeatAction::OperatorTextObject {
            operator,
            scope,
            object,
        });
    }
    apply_operator_span(
        composer,
        operator,
        Span {
            start,
            end,
            linewise: false,
        },
    )
}

fn select_text_object(composer: &mut Composer, scope: Scope, object: char) -> ComposerAction {
    let Some((start, end)) = text_object_range(composer.text(), composer.cursor(), scope, object)
    else {
        return ComposerAction::Ignored;
    };
    composer.set_anchor(Some(start));
    let cursor = if end > start {
        composer.previous_grapheme(end)
    } else {
        start
    };
    composer.set_cursor(cursor);
    ComposerAction::Moved
}

fn apply_visual_operator(
    composer: &mut Composer,
    operator: Operator,
    linewise: bool,
) -> ComposerAction {
    let Some((start, end)) = visual_span(composer, linewise) else {
        enter_normal(composer, false);
        return ComposerAction::Ignored;
    };
    composer.clear_selection();
    apply_operator_span(
        composer,
        operator,
        Span {
            start,
            end,
            linewise,
        },
    )
}

pub(crate) fn visual_span(composer: &Composer, linewise: bool) -> Option<(usize, usize)> {
    let anchor = composer.anchor()?;
    let cursor = composer.cursor();
    let (lo, hi) = if anchor <= cursor {
        (anchor, cursor)
    } else {
        (cursor, anchor)
    };
    let text = composer.text();
    if linewise {
        let start = line_start_at(text, lo);
        let end = line_end_at(text, hi);
        return Some((start, end));
    }
    if text.is_empty() {
        return None;
    }
    let end = if hi < text.len() && text.as_bytes()[hi] != b'\n' {
        composer.next_grapheme(hi)
    } else {
        hi
    };
    Some((lo, end))
}

fn apply_operator_span(composer: &mut Composer, operator: Operator, span: Span) -> ComposerAction {
    assert!(span.start <= span.end);
    assert!(span.end <= composer.text().len());
    match operator {
        Operator::Yank => {
            composer.set_killed(composer.text()[span.start..span.end].to_owned());
            composer.vim_mut().register_linewise = span.linewise;
            composer.set_cursor(span.start);
            enter_normal(composer, false);
            ComposerAction::Moved
        }
        Operator::Delete => {
            let (start, end) = expand_linewise_delete(composer.text(), span);
            composer.set_killed(composer.text()[span.start..span.end].to_owned());
            composer.vim_mut().register_linewise = span.linewise;
            if start < end {
                composer.replace_range_edit(start, end, "");
            }
            enter_normal(composer, false);
            ComposerAction::Edited
        }
        Operator::Change => {
            composer.set_killed(composer.text()[span.start..span.end].to_owned());
            composer.vim_mut().register_linewise = span.linewise;
            if span.start < span.end {
                composer.replace_range_edit(span.start, span.end, "");
            } else {
                composer.set_cursor(span.start);
            }
            enter_insert(composer);
            ComposerAction::Edited
        }
    }
}

const fn expand_linewise_delete(text: &str, span: Span) -> (usize, usize) {
    if !span.linewise {
        return (span.start, span.end);
    }
    if span.end < text.len() && text.as_bytes()[span.end] == b'\n' {
        (span.start, span.end + 1)
    } else if span.start > 0 && text.as_bytes()[span.start - 1] == b'\n' {
        (span.start - 1, span.end)
    } else {
        (span.start, span.end)
    }
}

fn delete_chars(composer: &mut Composer, forward: bool, count: u32) -> ComposerAction {
    let line_start = composer.line_start_at_cursor();
    let line_end = composer.line_end_at_cursor();
    let cursor = composer.cursor();
    let (start, end) = if forward {
        let mut end = cursor;
        for _ in 0..count {
            if end >= line_end {
                break;
            }
            end = composer.next_grapheme(end);
        }
        (cursor, end)
    } else {
        let mut start = cursor;
        for _ in 0..count {
            if start <= line_start {
                break;
            }
            start = composer.previous_grapheme(start);
        }
        (start, cursor)
    };
    if start == end {
        return ComposerAction::Ignored;
    }
    composer.set_killed(composer.text()[start..end].to_owned());
    composer.vim_mut().register_linewise = false;
    composer.replace_range_edit(start, end, "");
    clamp_normal_cursor(composer);
    ComposerAction::Edited
}

fn delete_to_line_end(composer: &mut Composer, operator: Operator) -> ComposerAction {
    let start = composer.cursor();
    let end = composer.line_end_at_cursor();
    apply_operator_span(
        composer,
        operator,
        Span {
            start,
            end,
            linewise: false,
        },
    )
}

fn replace_chars(composer: &mut Composer, ch: char, count: u32) -> ComposerAction {
    let line_end = composer.line_end_at_cursor();
    let start = composer.cursor();
    let mut end = start;
    let mut matched = 0;
    for _ in 0..count {
        if end >= line_end {
            break;
        }
        end = composer.next_grapheme(end);
        matched += 1;
    }
    if matched < count || start == end {
        return ComposerAction::Ignored;
    }
    let replacement: String = std::iter::repeat_n(ch, matched as usize).collect();
    composer.replace_range_edit(start, end, &replacement);
    let last = composer.previous_grapheme(composer.cursor());
    composer.set_cursor(last);
    clamp_normal_cursor(composer);
    ComposerAction::Edited
}

fn toggle_case(composer: &mut Composer, count: u32) -> ComposerAction {
    let line_end = composer.line_end_at_cursor();
    let start = composer.cursor();
    let mut end = start;
    for _ in 0..count {
        if end >= line_end {
            break;
        }
        end = composer.next_grapheme(end);
    }
    if start == end {
        return ComposerAction::Ignored;
    }
    let flipped: String = composer.text()[start..end]
        .chars()
        .flat_map(|ch| {
            if ch.is_lowercase() {
                ch.to_uppercase().collect::<Vec<_>>()
            } else if ch.is_uppercase() {
                ch.to_lowercase().collect::<Vec<_>>()
            } else {
                vec![ch]
            }
        })
        .collect();
    composer.replace_range_edit(start, end, &flipped);
    clamp_normal_cursor(composer);
    ComposerAction::Edited
}

fn join_lines(composer: &mut Composer, count: u32) -> ComposerAction {
    let joins = count.max(1);
    let mut changed = false;
    for _ in 0..joins {
        let end = composer.line_end_at_cursor();
        if end >= composer.text().len() {
            break;
        }
        let next_start = end + 1;
        let next_non_blank = first_non_blank(composer.text(), next_start);
        let separator = if end > composer.line_start_at_cursor()
            && !composer.text()[..end].ends_with(' ')
            && next_non_blank < composer.text().len()
            && composer.text().as_bytes()[next_non_blank] != b'\n'
        {
            " "
        } else {
            ""
        };
        composer.replace_range_edit(end, next_non_blank, separator);
        composer.set_cursor(end);
        changed = true;
    }
    if changed {
        clamp_normal_cursor(composer);
        ComposerAction::Edited
    } else {
        ComposerAction::Ignored
    }
}

fn put_register(composer: &mut Composer, after: bool) -> ComposerAction {
    let text = composer.killed().to_owned();
    if text.is_empty() {
        return ComposerAction::Ignored;
    }
    let linewise = composer.vim().register_linewise;
    if linewise {
        if after {
            let end = composer.line_end_at_cursor();
            let inserted = format!("\n{text}");
            composer.replace_range_edit(end, end, &inserted);
            composer.set_cursor(first_non_blank(composer.text(), end + 1));
        } else {
            let start = composer.line_start_at_cursor();
            let inserted = format!("{text}\n");
            composer.replace_range_edit(start, start, &inserted);
            composer.set_cursor(first_non_blank(composer.text(), start));
        }
        clamp_normal_cursor(composer);
        return ComposerAction::Edited;
    }
    let insert_at = if after && composer.cursor() < composer.line_end_at_cursor() {
        composer.next_grapheme(composer.cursor())
    } else {
        composer.cursor()
    };
    composer.replace_range_edit(insert_at, insert_at, &text);
    let end = composer.cursor();
    if end > insert_at {
        composer.set_cursor(composer.previous_grapheme(end));
    }
    clamp_normal_cursor(composer);
    ComposerAction::Edited
}

fn repeat_last(composer: &mut Composer) -> ComposerAction {
    let Some(action) = composer.vim().last_repeat else {
        return ComposerAction::Ignored;
    };
    match action {
        RepeatAction::DeleteChar { forward, count } => delete_chars(composer, forward, count),
        RepeatAction::DeleteToLineEnd => delete_to_line_end(composer, Operator::Delete),
        RepeatAction::DeleteLines { count } => {
            let span = line_span(composer.text(), composer.cursor(), count);
            apply_operator_span(composer, Operator::Delete, span)
        }
        RepeatAction::ReplaceChar { ch, count } => replace_chars(composer, ch, count),
        RepeatAction::ToggleCase { count } => toggle_case(composer, count),
        RepeatAction::JoinLines { count } => join_lines(composer, count),
        RepeatAction::Put { after } => put_register(composer, after),
        RepeatAction::OperatorMotion {
            operator,
            motion,
            count,
        } => apply_motion_operator(composer, operator, motion, Some(count)),
        RepeatAction::OperatorTextObject {
            operator,
            scope,
            object,
        } => apply_text_object_operator(composer, operator, scope, object),
    }
}

fn motion_span(
    composer: &mut Composer,
    motion: Motion,
    count: Option<u32>,
    for_change: bool,
) -> Option<Span> {
    let start = composer.cursor();
    let target = resolve_motion(composer, motion, count, for_change)?;
    let linewise = matches!(
        motion,
        Motion::Up
            | Motion::Down
            | Motion::DocTop
            | Motion::DocBottom
            | Motion::ParagraphUp
            | Motion::ParagraphDown
    );
    let inclusive = matches!(
        motion,
        Motion::LineEnd
            | Motion::WordEnd { .. }
            | Motion::MatchBracket
            | Motion::Find {
                kind: FindKind::Forward | FindKind::TillForward,
                ..
            }
    );
    let (lo, mut hi) = if start <= target {
        (start, target)
    } else {
        (target, start)
    };
    if linewise {
        let text = composer.text();
        return Some(Span {
            start: line_start_at(text, lo),
            end: line_end_at(text, hi),
            linewise: true,
        });
    }
    if inclusive && hi < composer.text().len() && composer.text().as_bytes()[hi] != b'\n' {
        hi = composer.next_grapheme(hi);
    }
    Some(Span {
        start: lo,
        end: hi,
        linewise: false,
    })
}

fn resolve_motion(
    composer: &mut Composer,
    motion: Motion,
    count: Option<u32>,
    for_change: bool,
) -> Option<usize> {
    let repeats = count.unwrap_or(1) as usize;
    let text = composer.text();
    let cursor = composer.cursor();
    match motion {
        Motion::Left => {
            let line_start = line_start_at(text, cursor);
            let mut pos = cursor;
            for _ in 0..repeats {
                if pos <= line_start {
                    break;
                }
                pos = previous_grapheme_in(text, pos);
            }
            Some(pos)
        }
        Motion::Right => {
            let line_end = line_end_at(text, cursor);
            let mut pos = cursor;
            for _ in 0..repeats {
                if pos >= line_end {
                    break;
                }
                pos = next_grapheme_in(text, pos);
            }
            Some(pos)
        }
        Motion::Up => move_logical_lines(composer, true, repeats),
        Motion::Down => move_logical_lines(composer, false, repeats),
        Motion::LineStart => Some(line_start_at(text, cursor)),
        Motion::FirstNonBlank => Some(first_non_blank(text, line_start_at(text, cursor))),
        Motion::LineEnd => {
            let end = line_end_at(text, cursor);
            let start = line_start_at(text, cursor);
            Some(if end > start {
                previous_grapheme_in(text, end)
            } else {
                start
            })
        }
        Motion::WordForward { big } => Some(word_forward(text, cursor, repeats, big, for_change)),
        Motion::WordBackward { big } => Some(word_backward(text, cursor, repeats, big)),
        Motion::WordEnd { big } => Some(word_end(text, cursor, repeats, big)),
        Motion::DocTop => Some(goto_line(text, count.unwrap_or(1) as usize)),
        Motion::DocBottom => Some(match count {
            Some(line) => goto_line(text, line as usize),
            None => first_non_blank(text, line_start_at(text, text.len())),
        }),
        Motion::ParagraphUp => {
            let mut pos = cursor;
            for _ in 0..repeats {
                pos = composer.previous_paragraph_from(pos);
            }
            Some(pos)
        }
        Motion::ParagraphDown => {
            let mut pos = cursor;
            for _ in 0..repeats {
                pos = composer.next_paragraph_from(pos);
            }
            Some(pos)
        }
        Motion::MatchBracket => match_bracket(text, cursor),
        Motion::Find { kind, ch } => find_on_line(text, cursor, kind, ch, repeats),
    }
}

fn move_logical_lines(composer: &mut Composer, up: bool, count: usize) -> Option<usize> {
    let text = composer.text();
    let cursor = composer.cursor();
    let current_start = line_start_at(text, cursor);
    let column = composer
        .preferred_column()
        .unwrap_or_else(|| unicode::width(&text[current_start..cursor]));
    let mut target_start = current_start;
    for _ in 0..count {
        if up {
            let Some(prev_end) = target_start.checked_sub(1) else {
                break;
            };
            target_start = line_start_at(text, prev_end);
        } else {
            let end = line_end_at(text, target_start);
            if end >= text.len() {
                break;
            }
            target_start = end + 1;
        }
    }
    if target_start == current_start {
        return None;
    }
    let target_end = line_end_at(text, target_start);
    let offset = column_offset(&text[target_start..target_end], column);
    composer.set_preferred_column(Some(column));
    Some(target_start + offset)
}

fn column_offset(line: &str, target: usize) -> usize {
    let mut width = 0;
    let mut last = 0;
    for (index, grapheme) in unicode::grapheme_indices(line) {
        if width >= target {
            return index;
        }
        width += unicode::width(grapheme);
        last = index;
    }
    last
}

fn goto_line(text: &str, one_based: usize) -> usize {
    let target = one_based.saturating_sub(1);
    let mut line_start = 0;
    for (index, line) in text.split('\n').enumerate() {
        if index == target {
            return first_non_blank(text, line_start);
        }
        line_start += line.len() + 1;
    }
    first_non_blank(text, line_start_at(text, text.len()))
}

fn line_span(text: &str, cursor: usize, count: u32) -> Span {
    let start = line_start_at(text, cursor);
    let mut end = line_end_at(text, cursor);
    for _ in 1..count {
        if end >= text.len() {
            break;
        }
        end = line_end_at(text, end + 1);
    }
    Span {
        start,
        end,
        linewise: true,
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum CharClass {
    Space,
    Word,
    Punct,
}

fn classify(ch: char, big: bool) -> CharClass {
    if ch.is_whitespace() {
        CharClass::Space
    } else if big || ch.is_alphanumeric() || ch == '_' {
        CharClass::Word
    } else {
        CharClass::Punct
    }
}

fn word_forward(text: &str, mut pos: usize, count: usize, big: bool, for_change: bool) -> usize {
    let len = text.len();
    for step in 0..count {
        if pos >= len {
            return len;
        }
        let Some(first) = text[pos..].chars().next() else {
            return len;
        };
        let start_class = classify(first, big);
        if start_class != CharClass::Space {
            while let Some(ch) = text[pos..].chars().next() {
                if classify(ch, big) != start_class {
                    break;
                }
                pos += ch.len_utf8();
            }
            if for_change && step + 1 == count {
                return pos;
            }
        }
        while let Some(ch) = text[pos..].chars().next() {
            if classify(ch, big) != CharClass::Space {
                break;
            }
            pos += ch.len_utf8();
        }
    }
    pos
}

fn word_backward(text: &str, mut pos: usize, count: usize, big: bool) -> usize {
    for _ in 0..count {
        if pos == 0 {
            return 0;
        }
        while pos > 0 {
            let prev = previous_char(text, pos);
            let ch = text[prev..pos].chars().next().unwrap_or(' ');
            if classify(ch, big) != CharClass::Space {
                break;
            }
            pos = prev;
        }
        if pos == 0 {
            return 0;
        }
        let prev = previous_char(text, pos);
        let target_class = classify(text[prev..pos].chars().next().unwrap_or(' '), big);
        while pos > 0 {
            let next = previous_char(text, pos);
            let ch = text[next..pos].chars().next().unwrap_or(' ');
            if classify(ch, big) != target_class {
                break;
            }
            pos = next;
        }
    }
    pos
}

fn word_end(text: &str, mut pos: usize, count: usize, big: bool) -> usize {
    let len = text.len();
    for _ in 0..count {
        if pos >= len {
            return len;
        }
        let next = next_grapheme_in(text, pos);
        pos = next;
        while let Some(ch) = text[pos..].chars().next() {
            if classify(ch, big) != CharClass::Space {
                break;
            }
            pos += ch.len_utf8();
        }
        let Some(first) = text[pos..].chars().next() else {
            return previous_grapheme_in(text, len);
        };
        let class = classify(first, big);
        let mut last = pos;
        while let Some(ch) = text[pos..].chars().next() {
            if classify(ch, big) != class {
                break;
            }
            last = pos;
            pos += ch.len_utf8();
        }
        pos = last;
    }
    pos
}

fn find_on_line(
    text: &str,
    cursor: usize,
    kind: FindKind,
    target: char,
    count: usize,
) -> Option<usize> {
    let line_start = line_start_at(text, cursor);
    let line_end = line_end_at(text, cursor);
    let mut found = None;
    match kind {
        FindKind::Forward | FindKind::TillForward => {
            let start = if cursor < line_end {
                next_grapheme_in(text, cursor)
            } else {
                return None;
            };
            let mut seen = 0;
            for (offset, ch) in text[start..line_end].char_indices() {
                if ch == target {
                    seen += 1;
                    if seen == count {
                        found = Some(start + offset);
                        break;
                    }
                }
            }
            let pos = found?;
            if kind == FindKind::TillForward {
                Some(previous_grapheme_in(text, pos))
            } else {
                Some(pos)
            }
        }
        FindKind::Backward | FindKind::TillBackward => {
            let mut seen = 0;
            for (offset, ch) in text[line_start..cursor].char_indices().rev() {
                if ch == target {
                    seen += 1;
                    if seen == count {
                        found = Some(line_start + offset);
                        break;
                    }
                }
            }
            let pos = found?;
            if kind == FindKind::TillBackward {
                Some(next_grapheme_in(text, pos))
            } else {
                Some(pos)
            }
        }
    }
}

fn match_bracket(text: &str, cursor: usize) -> Option<usize> {
    let line_end = line_end_at(text, cursor);
    let (start, ch) = text[cursor..line_end]
        .char_indices()
        .find(|(_, ch)| matches!(ch, '(' | ')' | '[' | ']' | '{' | '}'))
        .map(|(offset, ch)| (cursor + offset, ch))?;
    let (open, close, forward) = match ch {
        '(' => ('(', ')', true),
        ')' => ('(', ')', false),
        '[' => ('[', ']', true),
        ']' => ('[', ']', false),
        '{' => ('{', '}', true),
        '}' => ('{', '}', false),
        _ => return None,
    };
    let mut depth = 0_usize;
    if forward {
        for (offset, current) in text[start..].char_indices() {
            if current == open {
                depth += 1;
            } else if current == close {
                depth -= 1;
                if depth == 0 {
                    return Some(start + offset);
                }
            }
        }
    } else {
        for (offset, current) in text[..=start].char_indices().rev() {
            if current == close {
                depth += 1;
            } else if current == open {
                depth -= 1;
                if depth == 0 {
                    return Some(offset);
                }
            }
        }
    }
    None
}

fn text_object_range(
    text: &str,
    cursor: usize,
    scope: Scope,
    object: char,
) -> Option<(usize, usize)> {
    match object {
        'w' => word_object(text, cursor, scope, false),
        'W' => word_object(text, cursor, scope, true),
        '"' | '\'' | '`' => quote_object(text, cursor, scope, object),
        '(' | ')' | 'b' => pair_object(text, cursor, scope, '(', ')'),
        '[' | ']' => pair_object(text, cursor, scope, '[', ']'),
        '{' | '}' | 'B' => pair_object(text, cursor, scope, '{', '}'),
        '<' | '>' => pair_object(text, cursor, scope, '<', '>'),
        _ => None,
    }
}

fn word_object(text: &str, cursor: usize, scope: Scope, big: bool) -> Option<(usize, usize)> {
    if text.is_empty() || cursor >= text.len() {
        return None;
    }
    let ch = text[cursor..].chars().next()?;
    let class = classify(ch, big);
    let mut start = cursor;
    while start > 0 {
        let prev = previous_char(text, start);
        let prev_ch = text[prev..start].chars().next()?;
        if classify(prev_ch, big) != class {
            break;
        }
        start = prev;
    }
    let mut end = cursor;
    while let Some(next_ch) = text[end..].chars().next() {
        if classify(next_ch, big) != class {
            break;
        }
        end += next_ch.len_utf8();
    }
    if scope == Scope::Around && class != CharClass::Space {
        let after = end;
        while let Some(next_ch) = text[end..].chars().next() {
            if next_ch == '\n' || !next_ch.is_whitespace() {
                break;
            }
            end += next_ch.len_utf8();
        }
        if end == after {
            while start > 0 {
                let prev = previous_char(text, start);
                let prev_ch = text[prev..start].chars().next()?;
                if prev_ch == '\n' || !prev_ch.is_whitespace() {
                    break;
                }
                start = prev;
            }
        }
    }
    Some((start, end))
}

fn quote_object(text: &str, cursor: usize, scope: Scope, quote: char) -> Option<(usize, usize)> {
    let line_start = line_start_at(text, cursor);
    let line_end = line_end_at(text, cursor);
    let positions: Vec<usize> = text[line_start..line_end]
        .char_indices()
        .filter_map(|(offset, ch)| (ch == quote).then_some(line_start + offset))
        .collect();
    for pair in positions.as_chunks::<2>().0 {
        let (open, close) = (pair[0], pair[1]);
        if cursor <= close {
            return Some(match scope {
                Scope::Inner => (open + quote.len_utf8(), close),
                Scope::Around => (open, close + quote.len_utf8()),
            });
        }
    }
    None
}

fn pair_object(
    text: &str,
    cursor: usize,
    scope: Scope,
    open: char,
    close: char,
) -> Option<(usize, usize)> {
    let mut depth = 0_usize;
    let mut open_pos = None;
    let end = next_grapheme_in(text, cursor);
    for (offset, ch) in text[..end].char_indices().rev() {
        if ch == close && offset != cursor {
            depth += 1;
        } else if ch == open {
            if depth == 0 {
                open_pos = Some(offset);
                break;
            }
            depth -= 1;
        }
    }
    let start = open_pos?;
    let mut depth = 0_usize;
    let mut close_pos = None;
    for (offset, ch) in text[start..].char_indices() {
        if ch == open {
            depth += 1;
        } else if ch == close {
            depth -= 1;
            if depth == 0 {
                close_pos = Some(start + offset);
                break;
            }
        }
    }
    let end = close_pos?;
    Some(match scope {
        Scope::Inner => (start + open.len_utf8(), end),
        Scope::Around => (start, end + close.len_utf8()),
    })
}

fn line_start_at(text: &str, offset: usize) -> usize {
    text[..offset].rfind('\n').map_or(0, |index| index + 1)
}

fn line_end_at(text: &str, offset: usize) -> usize {
    text[offset..]
        .find('\n')
        .map_or(text.len(), |index| offset + index)
}

fn first_non_blank(text: &str, line_start: usize) -> usize {
    let end = line_end_at(text, line_start);
    text[line_start..end]
        .char_indices()
        .find(|(_, ch)| !matches!(ch, ' ' | '\t'))
        .map_or(line_start, |(offset, _)| line_start + offset)
}

fn previous_char(text: &str, offset: usize) -> usize {
    text[..offset]
        .char_indices()
        .next_back()
        .map_or(0, |(index, _)| index)
}

fn previous_grapheme_in(text: &str, offset: usize) -> usize {
    unicode::grapheme_indices(&text[..offset])
        .next_back()
        .map_or(0, |(index, _)| index)
}

fn next_grapheme_in(text: &str, offset: usize) -> usize {
    unicode::graphemes(&text[offset..])
        .next()
        .map_or(text.len(), |grapheme| offset + grapheme.len())
}
