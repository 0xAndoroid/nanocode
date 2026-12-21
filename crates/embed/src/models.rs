use nanocode::{
    HarnessFamily, ModelSelection, ModelTransport, ServiceTier,
    antigravity::{AntigravityHarness, DEFAULT_MODEL},
};

use crate::host::EmbedClients;

pub struct Group {
    pub title: String,
    pub note: Option<String>,
    pub models: Vec<(ModelSelection, Option<String>)>,
}

pub fn catalog(clients: &EmbedClients) -> Vec<Group> {
    let mut groups = HarnessFamily::builtin()
        .into_iter()
        .map(|family| builtin_group(&family, clients))
        .collect::<Vec<_>>();
    let gemini = AntigravityHarness::selection(DEFAULT_MODEL);
    groups.push(Group {
        title: family_label(&gemini.family()).to_owned(),
        note: None,
        models: vec![(gemini, None)],
    });
    groups
}

fn builtin_group(family: &HarnessFamily, clients: &EmbedClients) -> Group {
    let mut title = family_label(family).to_owned();
    let (models, note) = match family {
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
        models: models.into_iter().map(|model| (model, None)).collect(),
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

pub fn family_label(family: &HarnessFamily) -> &'static str {
    if *family == HarnessFamily::Claude {
        "Claude"
    } else if family.as_str() == nanocode::antigravity::FAMILY {
        "Antigravity"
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
