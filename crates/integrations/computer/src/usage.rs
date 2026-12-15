use crate::stream::sim;
use nanocode_sync::Atom;
use serde_json::Value;

pub const DEFAULT_WARNING_THRESHOLD_PERCENT: u8 = 80;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlanType {
    Free,
    Go,
    Plus,
    ProLite,
    Pro,
    Business,
    Enterprise,
    Edu,
    Team,
    Unknown(String),
}

impl PlanType {
    #[must_use]
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "free" => Self::Free,
            "go" => Self::Go,
            "plus" => Self::Plus,
            "prolite" | "pro_lite" => Self::ProLite,
            "pro" => Self::Pro,
            "business" => Self::Business,
            "enterprise" => Self::Enterprise,
            "edu" => Self::Edu,
            "team" => Self::Team,
            other => Self::Unknown(other.to_owned()),
        }
    }

    #[must_use]
    pub const fn as_str(&self) -> &str {
        match self {
            Self::Free => "free",
            Self::Go => "go",
            Self::Plus => "plus",
            Self::ProLite => "prolite",
            Self::Pro => "pro",
            Self::Business => "business",
            Self::Enterprise => "enterprise",
            Self::Edu => "edu",
            Self::Team => "team",
            Self::Unknown(s) => s.as_str(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RateLimitReachedType {
    FreeOrGo,
    FreeTrial,
    GoTrial,
    Plus,
    ProLite,
    Pro,
    Business,
    Cbp,
    Legacy,
    WorkspaceOwnerCreditsDepleted,
    WorkspaceOwnerUsageLimitReached,
    WorkspaceMemberCreditsDepleted,
    WorkspaceMemberUsageLimitReached,
    Other(String),
}

impl RateLimitReachedType {
    #[must_use]
    pub fn parse(raw: &str) -> Self {
        match raw.trim() {
            "free_or_go_rate_limit_reached" => Self::FreeOrGo,
            "free_trial_rate_limit_reached" => Self::FreeTrial,
            "go_trial_rate_limit_reached" => Self::GoTrial,
            "plus_rate_limit_reached" => Self::Plus,
            "prolite_rate_limit_reached" => Self::ProLite,
            "pro_rate_limit_reached" => Self::Pro,
            "business_rate_limit_reached" => Self::Business,
            "cbp_rate_limit_reached" => Self::Cbp,
            "legacy_rate_limit_reached" => Self::Legacy,
            "workspace_owner_credits_depleted" => Self::WorkspaceOwnerCreditsDepleted,
            "workspace_owner_usage_limit_reached" => Self::WorkspaceOwnerUsageLimitReached,
            "workspace_member_credits_depleted" => Self::WorkspaceMemberCreditsDepleted,
            "workspace_member_usage_limit_reached" => Self::WorkspaceMemberUsageLimitReached,
            other => Self::Other(other.to_owned()),
        }
    }

    #[must_use]
    pub const fn as_str(&self) -> &str {
        match self {
            Self::FreeOrGo => "free_or_go_rate_limit_reached",
            Self::FreeTrial => "free_trial_rate_limit_reached",
            Self::GoTrial => "go_trial_rate_limit_reached",
            Self::Plus => "plus_rate_limit_reached",
            Self::ProLite => "prolite_rate_limit_reached",
            Self::Pro => "pro_rate_limit_reached",
            Self::Business => "business_rate_limit_reached",
            Self::Cbp => "cbp_rate_limit_reached",
            Self::Legacy => "legacy_rate_limit_reached",
            Self::WorkspaceOwnerCreditsDepleted => "workspace_owner_credits_depleted",
            Self::WorkspaceOwnerUsageLimitReached => "workspace_owner_usage_limit_reached",
            Self::WorkspaceMemberCreditsDepleted => "workspace_member_credits_depleted",
            Self::WorkspaceMemberUsageLimitReached => "workspace_member_usage_limit_reached",
            Self::Other(s) => s.as_str(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RateLimitWindow {
    pub used_percent: f64,
    pub limit_window_seconds: u64,
    pub reset_after_seconds: u64,
}

impl RateLimitWindow {
    fn parse(val: &Value) -> Option<Self> {
        let obj = val.as_object()?;
        let used_percent = obj
            .get("used_percent")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite())?;
        let limit_window_seconds = obj
            .get("limit_window_seconds")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let reset_after_seconds = obj
            .get("reset_after_seconds")
            .or_else(|| obj.get("reset_after"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        Some(Self {
            used_percent: used_percent.clamp(0.0, 100.0),
            limit_window_seconds,
            reset_after_seconds,
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CreditState {
    pub has_credits: bool,
    pub unlimited: bool,
    pub balance: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct UsageSnapshot {
    pub plan_type: PlanType,
    pub primary_window: Option<RateLimitWindow>,
    pub secondary_window: Option<RateLimitWindow>,
    pub credits: CreditState,
    pub rate_limit_reached: bool,
    pub rate_limit_reached_type: Option<RateLimitReachedType>,
    pub blocked_model_slug: Option<String>,
    pub spend_control_reached: bool,
}

impl UsageSnapshot {
    pub fn parse_wham_json(val: &Value) -> Result<Self, String> {
        let obj = val
            .as_object()
            .ok_or_else(|| "usage payload must be a JSON object".to_owned())?;
        let plan_type = obj
            .get("plan_type")
            .or_else(|| obj.get("chatgpt_plan_type"))
            .and_then(Value::as_str)
            .map_or(PlanType::Unknown(String::new()), PlanType::parse);
        let rl = obj.get("rate_limit").unwrap_or(val);
        let primary_window = rl
            .get("primary_window")
            .or_else(|| obj.get("primary_window"))
            .and_then(RateLimitWindow::parse);
        let secondary_window = rl
            .get("secondary_window")
            .or_else(|| obj.get("secondary_window"))
            .and_then(RateLimitWindow::parse);
        let rate_limit_reached = rl
            .get("limit_reached")
            .or_else(|| obj.get("rate_limit_reached"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let rate_limit_reached_type = obj
            .get("rate_limit_reached_type")
            .or_else(|| rl.get("rate_limit_reached_type"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(RateLimitReachedType::parse);
        let blocked_model_slug = obj
            .get("blocked_model_slug")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let spend_control_reached = obj
            .get("spend_control")
            .and_then(|s| s.get("spend_control_reached"))
            .or_else(|| obj.get("spend_control_reached"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let credits_val = obj.get("credits");
        let credits = CreditState {
            has_credits: credits_val
                .and_then(|c| c.get("has_credits"))
                .and_then(Value::as_bool)
                .unwrap_or(false),
            unlimited: credits_val
                .and_then(|c| c.get("unlimited"))
                .and_then(Value::as_bool)
                .unwrap_or(false),
            balance: credits_val.and_then(|c| c.get("balance")).and_then(|b| {
                b.as_str()
                    .map(str::to_owned)
                    .or_else(|| b.as_f64().map(|n| format!("{n:.2}")))
            }),
        };
        Ok(Self {
            plan_type,
            primary_window,
            secondary_window,
            credits,
            rate_limit_reached,
            rate_limit_reached_type,
            blocked_model_slug,
            spend_control_reached,
        })
    }

    #[must_use]
    pub fn peak_used_percent(&self) -> f64 {
        let p = self.primary_window.map_or(0.0, |w| w.used_percent);
        let s = self.secondary_window.map_or(0.0, |w| w.used_percent);
        p.max(s)
    }

    #[must_use]
    pub fn max_reset_after_seconds(&self) -> u64 {
        let p = self.primary_window.map_or(0, |w| w.reset_after_seconds);
        let s = self.secondary_window.map_or(0, |w| w.reset_after_seconds);
        p.max(s)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UsageHudState {
    Healthy,
    Warning {
        used_percent: u8,
        reset_after_seconds: u64,
    },
    UsingCredits {
        balance: Option<String>,
    },
    Paused {
        reset_after_seconds: u64,
        reason: String,
    },
    Denied {
        reached_type: RateLimitReachedType,
        blocked_model_slug: Option<String>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UsageMilestone {
    NoticeShown,
    CreditsNoticeShown,
    Paused,
    Continued,
    Interrupted,
    Denied,
    UpsellClicked,
}

#[derive(Clone, Debug)]
struct UsageInner {
    warning_threshold_percent: u8,
    hud_state: UsageHudState,
    milestones: Vec<UsageMilestone>,
}

pub struct UsageMonitor {
    inner: Atom<UsageInner>,
}

impl Default for UsageMonitor {
    fn default() -> Self {
        Self::new(DEFAULT_WARNING_THRESHOLD_PERCENT)
    }
}

impl UsageMonitor {
    #[must_use]
    pub fn new(warning_threshold_percent: u8) -> Self {
        Self {
            inner: Atom::new(UsageInner {
                warning_threshold_percent: warning_threshold_percent.clamp(1, 99),
                hud_state: UsageHudState::Healthy,
                milestones: Vec::new(),
            }),
        }
    }

    #[must_use]
    pub fn hud_state(&self) -> UsageHudState {
        self.inner.read(|s| s.hud_state.clone())
    }

    #[must_use]
    pub fn milestones(&self) -> Vec<UsageMilestone> {
        self.inner.read(|s| s.milestones.clone())
    }

    pub fn record_milestone(&self, milestone: UsageMilestone) {
        self.inner.update(|s| s.milestones.push(milestone));
    }

    pub fn update(&self, snapshot: &UsageSnapshot) -> (UsageHudState, Option<UsageMilestone>) {
        if sim::mutated(sim::Mutation::IgnoreUsageLimits) {
            return (UsageHudState::Healthy, None);
        }
        self.inner.update(|s| {
            let next = if snapshot.spend_control_reached {
                UsageHudState::Denied {
                    reached_type: snapshot
                        .rate_limit_reached_type
                        .clone()
                        .unwrap_or(RateLimitReachedType::WorkspaceMemberUsageLimitReached),
                    blocked_model_slug: snapshot.blocked_model_slug.clone(),
                }
            } else if snapshot.rate_limit_reached {
                if snapshot.credits.has_credits || snapshot.credits.unlimited {
                    UsageHudState::UsingCredits {
                        balance: snapshot.credits.balance.clone(),
                    }
                } else if let Some(reached) = &snapshot.rate_limit_reached_type {
                    UsageHudState::Denied {
                        reached_type: reached.clone(),
                        blocked_model_slug: snapshot.blocked_model_slug.clone(),
                    }
                } else {
                    UsageHudState::Paused {
                        reset_after_seconds: snapshot.max_reset_after_seconds(),
                        reason: "rate_limit_reached".into(),
                    }
                }
            } else {
                let peak = snapshot.peak_used_percent().round().clamp(0.0, 100.0) as u8;
                if peak >= s.warning_threshold_percent {
                    UsageHudState::Warning {
                        used_percent: peak,
                        reset_after_seconds: snapshot.max_reset_after_seconds(),
                    }
                } else {
                    UsageHudState::Healthy
                }
            };

            let milestone = if next == s.hud_state {
                None
            } else {
                match &next {
                    UsageHudState::Warning { .. } => Some(UsageMilestone::NoticeShown),
                    UsageHudState::UsingCredits { .. } => Some(UsageMilestone::CreditsNoticeShown),
                    UsageHudState::Paused { .. } => Some(UsageMilestone::Paused),
                    UsageHudState::Denied { .. } => Some(UsageMilestone::Denied),
                    UsageHudState::Healthy
                        if matches!(s.hud_state, UsageHudState::Paused { .. }) =>
                    {
                        Some(UsageMilestone::Continued)
                    }
                    UsageHudState::Healthy => None,
                }
            };
            s.hud_state = next.clone();
            if let Some(m) = milestone {
                s.milestones.push(m);
            }
            (next, milestone)
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReadinessBlocker {
    OsVersionUnsupported { current: u32, minimum: u32 },
    AccessibilityMissing,
    ScreenRecordingMissing,
    MicrophoneMissing,
    NetworkRestricted,
    CredentialsUnavailable,
    AccountChanged,
    FeatureDisabled,
    UsageDenied(RateLimitReachedType),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadinessInput {
    pub os_major_version: Option<u32>,
    pub min_os_major: Option<u32>,
    pub accessibility_granted: bool,
    pub screen_recording_granted: bool,
    pub microphone_granted: bool,
    pub require_microphone: bool,
    pub network_unrestricted: bool,
    pub has_credentials: bool,
    pub account_matches: bool,
    pub feature_enabled: bool,
    pub usage_state: UsageHudState,
}

pub fn evaluate_readiness(input: &ReadinessInput) -> Result<(), Vec<ReadinessBlocker>> {
    let mut blockers = Vec::new();
    if let (Some(current), Some(minimum)) = (input.os_major_version, input.min_os_major)
        && current < minimum
    {
        blockers.push(ReadinessBlocker::OsVersionUnsupported { current, minimum });
    }
    if !input.feature_enabled {
        blockers.push(ReadinessBlocker::FeatureDisabled);
    }
    if !input.network_unrestricted {
        blockers.push(ReadinessBlocker::NetworkRestricted);
    }
    if !input.has_credentials {
        blockers.push(ReadinessBlocker::CredentialsUnavailable);
    }
    if !input.account_matches {
        blockers.push(ReadinessBlocker::AccountChanged);
    }
    if !input.accessibility_granted {
        blockers.push(ReadinessBlocker::AccessibilityMissing);
    }
    if !input.screen_recording_granted {
        blockers.push(ReadinessBlocker::ScreenRecordingMissing);
    }
    if input.require_microphone && !input.microphone_granted {
        blockers.push(ReadinessBlocker::MicrophoneMissing);
    }
    if let UsageHudState::Denied { reached_type, .. } = &input.usage_state {
        blockers.push(ReadinessBlocker::UsageDenied(reached_type.clone()));
    }
    if blockers.is_empty() {
        Ok(())
    } else {
        Err(blockers)
    }
}
