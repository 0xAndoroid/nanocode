use nanocode::{
    HarnessFamily, ModelSelection, ModelTransport, ServiceTier, Thinking,
    antigravity::{AntigravityHarness, DEFAULT_MODEL},
};
use nanocode_tui::{
    effort::{EffortDial, Level},
    picker::{Picker, PickerItem},
    theme::Theme,
};

use crate::{
    host::{HostConfig, ModelClients, Route},
    offline::OfflineModel,
    opencode_go::OpenCodeGo,
    openrouter::OpenRouter,
    tempo::Tempo,
};

pub(crate) enum Choice {
    Header,
    BrowseTempo,
    Select(Route, ModelSelection),
}

pub(crate) enum Menu<'a> {
    Main(&'a HostConfig),
    Tempo(&'a Tempo),
}

pub struct Group {
    pub title: String,
    pub note: Option<String>,
    pub models: Vec<(Route, ModelSelection, Option<String>)>,
}

const ANTIGRAVITY_MODELS: [&str; 13] = [
    DEFAULT_MODEL,
    "gemini-4-hydrogen",
    "gemini-4-carbon",
    "gemini-4-argon",
    "gemini-helium",
    "gemini-3.8-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-pro-preview",
    "gemini-3-flash-preview",
    "gemini-2.5-pro",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
];

pub fn catalog(clients: &ModelClients) -> Vec<Group> {
    let mut groups = Vec::new();
    for family in HarnessFamily::builtin() {
        groups.push(builtin_group(&family, clients));
        if family == HarnessFamily::Codex
            && let Some(listed) = codex_listed_group(clients)
        {
            groups.push(listed);
        }
    }
    let gemini = AntigravityHarness::selection(DEFAULT_MODEL);
    groups.push(Group {
        title: family_label(&gemini.family()).to_owned(),
        note: None,
        models: ANTIGRAVITY_MODELS
            .into_iter()
            .map(|model| (Route::Native, AntigravityHarness::selection(model), None))
            .collect(),
    });
    let grok = nanocode::grok::GrokHarness::selection(nanocode::grok::DEFAULT_MODEL);
    groups.push(Group {
        title: family_label(&grok.family()).to_owned(),
        note: None,
        models: nanocode::grok::KNOWN_MODELS
            .iter()
            .map(|spec| {
                (
                    Route::Native,
                    nanocode::grok::GrokHarness::selection(spec.id),
                    None,
                )
            })
            .collect(),
    });
    groups.push(Group {
        title: "Offline · local Metal inference".to_owned(),
        note: None,
        models: OfflineModel::ALL
            .into_iter()
            .map(|model| {
                let about = format!("{} local", model.title());
                (Route::Offline, model.selection(), Some(about))
            })
            .collect(),
    });
    if let Some(go) = clients.opencode_go_models() {
        let (models, note) = match go.group() {
            Ok(models) => (models, None),
            Err(note) => (Vec::new(), Some(note)),
        };
        groups.push(Group {
            title: format!("OpenCode Go · {}", OpenCodeGo::ABOUT),
            note,
            models: models
                .into_iter()
                .map(|(model, about)| (Route::OpenCodeGo, model, about))
                .collect(),
        });
    }
    if let Some(openrouter) = clients.openrouter_models() {
        let (models, note) = match openrouter.group() {
            Ok(models) => (models, None),
            Err(note) => (Vec::new(), Some(note)),
        };
        groups.push(Group {
            title: format!("OpenRouter · {}", OpenRouter::ABOUT),
            note,
            models: models
                .into_iter()
                .map(|(model, about)| (Route::OpenRouter, model, about))
                .collect(),
        });
    }
    groups
}

fn codex_listed_group(clients: &ModelClients) -> Option<Group> {
    if !clients.has_native_openai() {
        return None;
    }
    let url = clients.codex_listing_url()?;
    let (models, note) = match clients.codex_models() {
        Some(Ok(served)) => (served.iter().copied().collect::<Vec<_>>(), None),
        Some(Err(note)) => (Vec::new(), Some(note)),
        None => (Vec::new(), None),
    };
    Some(Group {
        title: format!("Codex · listed by {}", listing_host(url)),
        note,
        models: models
            .into_iter()
            .map(|model| (Route::Native, ModelSelection::Codex(model), None))
            .collect(),
    })
}

pub(crate) fn tempo_catalog(tempo: &Tempo) -> Vec<Group> {
    let (offered, note) = tempo.groups();
    let mut groups = Vec::new();
    if let Some(note) = note {
        groups.push(Group {
            title: "Tempo".to_owned(),
            note: Some(note),
            models: Vec::new(),
        });
    }
    for (provider, route, models) in offered {
        groups.push(Group {
            title: format!("Tempo · {provider} · $ per 1M input/output tokens"),
            note: None,
            models: models
                .into_iter()
                .map(|(model, about)| (route, model, about))
                .collect(),
        });
    }
    groups
}

pub(crate) fn completions(clients: &ModelClients, partial: &str) -> Vec<(String, String)> {
    let tempo = clients.tempo_models();
    let browsing = partial.starts_with(Tempo::PREFIX);
    let groups = match tempo {
        Some(tempo) if browsing => tempo_catalog(tempo),
        _ => catalog(clients),
    };
    let mut words = groups
        .into_iter()
        .flat_map(|group| group.models)
        .map(|(route, model, about)| {
            let name = model.display_name();
            let detail = if name == model.as_str() {
                about.unwrap_or_default()
            } else {
                name.to_owned()
            };
            (route.label(&model), detail)
        })
        .collect::<Vec<_>>();
    if tempo.is_some() && !browsing {
        words.push((
            Tempo::PREFIX.to_owned(),
            "Browse paid Tempo models".to_owned(),
        ));
    }
    words
}

fn builtin_group(family: &HarnessFamily, clients: &ModelClients) -> Group {
    let mut title = family_label(family).to_owned();
    let (models, note) = match family {
        family if *family == HarnessFamily::Codex && clients.has_native_openai() => {
            (family.models().collect(), None)
        }
        family if *family == HarnessFamily::Codex => match clients.codex_models() {
            Some(Ok(served)) => {
                if let Some(url) = clients.codex_listing_url() {
                    title = format!("{title} · listed by {}", listing_host(url));
                }
                (
                    served.iter().copied().map(ModelSelection::Codex).collect(),
                    None,
                )
            }
            Some(Err(note)) => (Vec::new(), Some(note)),
            None => (family.models().collect(), None),
        },
        family if *family == HarnessFamily::Claude && clients.has_custom_claude_endpoint() => {
            title.push_str(" · built-in catalogue");
            (
                family.models().collect(),
                Some("The configured Anthropic endpoint may serve other models.".to_owned()),
            )
        }
        _ => (family.models().collect(), None),
    };
    Group {
        title,
        note,
        models: models
            .into_iter()
            .map(|model| (Route::Native, model, None))
            .collect(),
    }
}

fn listing_host(url: &str) -> String {
    if let Ok(url) = nanocode_http::Url::parse(url)
        && let Some(host) = url.host_str()
    {
        return url
            .port()
            .map_or_else(|| host.to_owned(), |port| format!("{host}:{port}"));
    }
    "configured endpoint".to_owned()
}

pub(crate) fn family_label(family: &HarnessFamily) -> &'static str {
    if *family == HarnessFamily::Claude {
        "Claude"
    } else if family.as_str() == nanocode::antigravity::FAMILY {
        "Antigravity"
    } else if family.as_str() == nanocode::grok::FAMILY {
        "Grok"
    } else {
        "Codex"
    }
}

pub fn features(model: &ModelSelection) -> String {
    let capabilities = model.capabilities(ModelTransport::Native);
    let mut features = Vec::new();
    for tier in capabilities
        .service_tiers()
        .filter(|tier| *tier != ServiceTier::Standard)
    {
        features.push(tier.as_str());
    }
    features.join(" · ")
}

pub(crate) fn model_picker(
    current: &ModelSelection,
    route: Route,
    menu: Menu<'_>,
) -> (Picker, Vec<Choice>) {
    let mut items = Vec::new();
    let mut choices = Vec::new();
    let groups = match menu {
        Menu::Main(config) => {
            let mut groups = catalog(&config.clients);
            if let Some(gateway) = &config.gateway {
                for group in &mut groups {
                    group.models.retain(|(offered, model, _)| {
                        *offered != Route::Native || gateway.serves(model)
                    });
                }
            }
            groups
        }
        Menu::Tempo(tempo) => tempo_catalog(tempo),
    };
    let mut footer = Vec::new();
    for group in groups {
        footer.extend(group.note);
        if group.models.is_empty() {
            continue;
        }
        items.push(PickerItem::header(group.title));
        choices.push(Choice::Header);
        for (offered, model, about) in group.models {
            let item = model_item(offered, &model, about);
            items.push(item.current(model == *current && offered == route));
            choices.push(Choice::Select(offered, model));
        }
    }
    let (title, escape) = match menu {
        Menu::Main(config) => {
            if config.clients.tempo_models().is_some() {
                items.push(PickerItem::header("More models"));
                choices.push(Choice::Header);
                items.push(tempo_item(route, current));
                choices.push(Choice::BrowseTempo);
            }
            (
                format!("Model · {} harness", family_label(&current.family())),
                "cancel · /harness picks Codex or Claude",
            )
        }
        Menu::Tempo(_) => {
            if items.is_empty() {
                items.push(PickerItem::choice("Retry loading Tempo models"));
                choices.push(Choice::BrowseTempo);
            }
            ("Tempo models · paid with Tempo ID".to_owned(), "back")
        }
    };
    footer.push(format!(
        "type to filter · tab next group · enter select · esc {escape}"
    ));
    (
        Picker::new(title, items)
            .filterable()
            .footer(footer.join(" · ")),
        choices,
    )
}

fn tempo_item(route: Route, current: &ModelSelection) -> PickerItem {
    let item = PickerItem::choice("Browse Tempo models");
    if matches!(route, Route::Tempo | Route::Boundless) {
        item.detail(route.label(current)).current(true)
    } else {
        item.detail("Pay per token with Tempo ID")
    }
}

fn model_item(route: Route, model: &ModelSelection, about: Option<String>) -> PickerItem {
    let detail = match route {
        Route::Tempo | Route::Boundless => about.unwrap_or_else(|| "price unavailable".to_owned()),
        _ => model_detail(model, about),
    };
    let item = PickerItem::choice(model.to_string()).detail(detail);
    let features = features(model);
    if features.is_empty() {
        item
    } else {
        item.badge(features)
    }
}

fn model_detail(model: &ModelSelection, about: Option<String>) -> String {
    let capabilities = model.capabilities(ModelTransport::Native);
    let thinking = capabilities
        .thinking()
        .map(Thinking::as_str)
        .collect::<Vec<_>>()
        .join("/");
    let name = model.display_name();
    let antigravity = model.family().as_str() == nanocode::antigravity::FAMILY;
    let known = antigravity
        || model.as_codex().is_some_and(|model| !model.is_custom())
        || model.as_claude().is_some();
    [
        (!antigravity && name != model.as_str()).then(|| name.to_owned()),
        about,
        known.then(|| format!("thinking {thinking}")),
    ]
    .into_iter()
    .flatten()
    .collect::<Vec<_>>()
    .join(" · ")
}

pub fn harness_picker(
    current: &HarnessFamily,
    target: impl Fn(&HarnessFamily) -> String,
) -> Picker {
    let items = HarnessFamily::builtin()
        .into_iter()
        .map(|family| {
            let about = match family == HarnessFamily::Claude {
                true => "Claude Code's agent loop, prompts and tools",
                false => "Codex's agent loop, prompts and tools",
            };
            PickerItem::choice(family_label(&family))
                .detail(format!("{about} · runs {}", target(&family)))
                .current(family == *current)
        })
        .collect();
    Picker::new("Harness", items).footer("enter select · esc cancel")
}

pub fn harness_at(index: usize) -> Option<HarnessFamily> {
    HarnessFamily::builtin().into_iter().nth(index)
}

fn titled(model: &ModelSelection, route: Route) -> String {
    match route {
        Route::Native if model.family().as_str() == nanocode::antigravity::FAMILY => {
            model.to_string()
        }
        Route::Native => model.display_name().to_owned(),
        route => route.label(model),
    }
}

pub fn thinking_picker(model: &ModelSelection, route: Route, current: Thinking) -> Picker {
    let capabilities = model.capabilities(ModelTransport::Native);
    let items = capabilities
        .thinking()
        .map(|thinking| {
            let mut item = PickerItem::choice(thinking.as_str()).current(thinking == current);
            if thinking == capabilities.default_thinking() {
                item = item.detail("default");
            }
            item
        })
        .collect();
    Picker::new(format!("Thinking · {}", titled(model, route)), items)
        .footer("enter select · esc cancel")
}

pub fn thinking_at(model: &ModelSelection, picker: &Picker, index: usize) -> Option<Thinking> {
    let label = &picker.items().get(index)?.label;
    model
        .capabilities(ModelTransport::Native)
        .thinking()
        .find(|thinking| thinking.as_str() == label)
}

pub fn tier_options(model: &ModelSelection) -> Vec<ServiceTier> {
    model
        .capabilities(ModelTransport::Native)
        .service_tiers()
        .collect()
}

pub fn tier_picker(model: &ModelSelection, tiers: &[ServiceTier], current: ServiceTier) -> Picker {
    let items = tiers
        .iter()
        .map(|tier| {
            PickerItem::choice(tier.as_str())
                .detail(match tier {
                    ServiceTier::Standard => "default speed",
                    ServiceTier::Fast | ServiceTier::Priority => "priority processing",
                    ServiceTier::Ultrafast => "lowest latency",
                })
                .current(*tier == current)
        })
        .collect();
    Picker::new(format!("Speed · {model}"), items).footer("enter select · esc cancel")
}

pub const fn thinking_color(thinking: Thinking, theme: &Theme) -> nanocode_tui::ui::style::Color {
    match thinking {
        Thinking::None => theme.muted(),
        Thinking::Low => theme.thinking_low(),
        Thinking::Medium => theme.thinking_medium(),
        Thinking::High => theme.thinking_high(),
        Thinking::Xhigh => theme.thinking_xhigh(),
        Thinking::Max | Thinking::Ultra | Thinking::Persistent => theme.thinking_max(),
    }
}

pub fn thinking_dial(
    model: &ModelSelection,
    route: Route,
    current: Thinking,
    theme: &Theme,
) -> Option<(EffortDial, Vec<Thinking>)> {
    let levels = model
        .capabilities(ModelTransport::Native)
        .thinking()
        .collect::<Vec<_>>();
    let selected = levels
        .iter()
        .position(|level| *level == current)
        .unwrap_or(0);
    let dial = EffortDial::new(
        format!("Thinking · {}", titled(model, route)),
        levels
            .iter()
            .map(|level| Level {
                label: level.as_str().to_owned(),
                color: thinking_color(*level, theme),
            })
            .collect(),
        selected,
    )?;
    Some((dial, levels))
}
