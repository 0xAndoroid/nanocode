use std::{cell::Cell, sync::Arc};

use nanocode_bytes::Bytes;
use nanocode_http::{
    Method, Request, Response, StatusCode, Url,
    header::{AUTHORIZATION, HeaderMap, HeaderValue},
};
use nanocode_mpp::{
    Listeners,
    events::Events,
    flow::{Exchange, Policy, send_with_exchange},
    identity::{Asker, Identity, Proved},
};
use nanocode_sync::{Atom, mpsc};
use nanocode_sys::base64::URL_SAFE_NO_PAD;
use serde_json::{Value, json};

use super::{
    Entry, METHOD, Offer, PAYMENT_REQUIRED, REALM, RECEIPT_HEADER, SCHEME, Settled, SimProvider,
    receipt,
};
use crate::{
    executor::{Clock, Ended, Executor},
    rng::Rng,
};

const URL: &str = "https://pay.sim/v1/responses";
const AUDIENCE: &str = "https://pay.sim";
const OWN_ISSUER: &str = "https://pay.sim/mpp/identity";
const DEFAULT_ISSUER: &str = "https://identity.mpp.tempo.xyz";
const FOREIGN_ISSUER: &str = "https://issuer.other.sim";
const LISTED_ISSUER: &str = "https://issuer.listed.sim";
const APPLY: &str = "https://apply.other.sim/access";
const ATTESTATION_HEADER: &str = "identity-attestation";
const REQUIRED_HEADER: &str = "identity-attestation-required";
const PASS_EXPIRES: i64 = 4_102_444_800;
const UNASKED: &str = "email pass for https://pay.sim: nanocode exec asks";
const EMAIL_STATUSES: [u16; 2] = [401, 403];

#[derive(Clone, Copy, Debug)]
enum Case {
    Held { header: bool },
    Asks { header: bool },
    Allowlist,
    Foreign,
}

struct Gate {
    status: u16,
    header: Option<String>,
    body: Vec<u8>,
    accepts: Option<String>,
    offers: u64,
    paid: Vec<Option<String>>,
}

fn pass() -> String {
    let part = |value: Value| URL_SAFE_NO_PAD.encode(value.to_string());
    format!(
        "{}.{}.{}",
        part(json!({"alg": "EdDSA", "typ": "JWT"})),
        part(
            json!({"aud": AUDIENCE, "iss": OWN_ISSUER, "type": "email", "iat": 0, "exp": PASS_EXPIRES})
        ),
        URL_SAFE_NO_PAD.encode("sim-signature"),
    )
}

fn email_refusal() -> Vec<u8> {
    json!({"error": {
        "message": format!("model sim/gated is restricted to approved wallets or verified work emails: send a verified email pass in Identity-Attestation (issuer {OWN_ISSUER} or {DEFAULT_ISSUER}), or apply at {APPLY}. You were not charged"),
        "type": "authentication_error",
        "code": "email_verification_required",
    }})
    .to_string()
    .into_bytes()
}

fn allowlist_refusal() -> Vec<u8> {
    json!({"error": {
        "message": format!("model sim/allowlisted is restricted to approved wallets: apply at {APPLY}. You were not charged"),
        "type": "permission_error",
        "code": "model_access_required",
    }})
    .to_string()
    .into_bytes()
}

fn reply(url: &Url, status: u16, headers: HeaderMap, body: Vec<u8>) -> Response {
    let status = StatusCode::from_u16(status).expect("the gate's statuses are valid");
    let chunks: Vec<nanocode_http::Result<Bytes>> = match body.is_empty() {
        true => Vec::new(),
        false => vec![Ok(Bytes::from(body))],
    };
    Response::from_stream(
        status,
        headers,
        url.clone(),
        nanocode_sync::stream::iter(chunks),
    )
}

impl Exchange for Gate {
    type Error = String;

    fn http_client(&self) -> Option<nanocode_http::Client> {
        None
    }

    async fn send(&mut self, request: Request) -> Result<Response, String> {
        let url = request.url().clone();
        let attestation = request
            .headers()
            .get(ATTESTATION_HEADER)
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        let Some(id) = request
            .headers()
            .get(AUTHORIZATION)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.strip_prefix(SCHEME))
            .and_then(|encoded| URL_SAFE_NO_PAD.decode(encoded).ok())
            .and_then(|json| serde_json::from_slice::<Value>(&json).ok())
            .and_then(|value| value["challenge"]["id"].as_str().map(str::to_owned))
        else {
            self.offers += 1;
            let offer = Offer {
                id: format!("gate{}", self.offers),
                method: METHOD,
                realm: REALM,
                amount: 100,
                expired: false,
            };
            let mut headers = HeaderMap::new();
            headers.insert(
                nanocode_http::header::WWW_AUTHENTICATE,
                HeaderValue::from_str(&offer.header()).map_err(|error| error.to_string())?,
            );
            return Ok(reply(&url, PAYMENT_REQUIRED, headers, Vec::new()));
        };
        self.paid.push(attestation.clone());
        let admitted = self.accepts.as_ref().is_some_and(|token| {
            attestation
                .as_deref()
                .is_some_and(|sent| sent.split(", ").any(|sent| sent == token))
        });
        let mut headers = HeaderMap::new();
        if admitted {
            headers.insert(
                RECEIPT_HEADER,
                HeaderValue::from_str(&receipt(&id)).map_err(|error| error.to_string())?,
            );
            return Ok(reply(&url, 200, headers, Vec::new()));
        }
        if let Some(required) = &self.header {
            headers.insert(
                REQUIRED_HEADER,
                HeaderValue::from_str(required).map_err(|error| error.to_string())?,
            );
        }
        Ok(reply(&url, self.status, headers, self.body.clone()))
    }
}

struct Seen {
    status: u16,
    body: Vec<u8>,
    ledger: Vec<Entry>,
    notices: Vec<String>,
    paid: Vec<Option<String>>,
}

fn run(seed: u64, clock: &Arc<Clock>, case: Case, status: u16) -> Result<Seen, String> {
    let token = pass();
    let (header, body, accepts, attestations) = match case {
        Case::Held { header } => (
            header.then(|| format!("email;issuer=\"{OWN_ISSUER}\"")),
            email_refusal(),
            Some(token.clone()),
            vec![token],
        ),
        Case::Asks { header } => (
            header.then(|| {
                format!("(email;issuer=\"{OWN_ISSUER}\" email;issuer=\"{DEFAULT_ISSUER}\")")
            }),
            email_refusal(),
            None,
            Vec::new(),
        ),
        Case::Allowlist => (None, allowlist_refusal(), None, Vec::new()),
        Case::Foreign => (
            Some(format!("email;issuer=\"{FOREIGN_ISSUER}\"")),
            email_refusal(),
            None,
            Vec::new(),
        ),
    };
    let (notify, mut notices) = mpsc::unbounded_channel();
    let listeners: Arc<Listeners> = Arc::new(Atom::new(vec![notify]));
    let identity = Identity::new(
        Arc::new(Atom::new(None)),
        Arc::clone(&listeners),
        &[LISTED_ISSUER.to_owned()],
        None,
        &attestations,
        Asker::Nobody,
    )?;
    let ledger = Arc::new(Atom::new(Vec::new()));
    let provider = SimProvider {
        ledger: Arc::clone(&ledger),
        pays: Arc::new(Atom::new(0)),
        pay_fails: None,
        drop_abandon: false,
        mutation: super::MppMutation::None,
    };
    let mut exchange = Proved {
        exchange: Gate {
            status,
            header,
            body,
            accepts,
            offers: 0,
            paid: Vec::new(),
        },
        identity: Some(&identity),
    };
    let url = Url::parse(URL).expect("the gate's URL parses");
    let events = Events::default();
    let outcome = Cell::new(None);
    let flow = async {
        let answered = match send_with_exchange(
            &mut exchange,
            Request::new(Method::POST, url),
            &provider,
            &Policy::Always,
            &events,
            2,
        )
        .await
        {
            Ok(response) => {
                let status = response.status().as_u16();
                match response.bytes().await {
                    Ok(body) => Ok((status, body.to_vec())),
                    Err(error) => Err(format!("reading the answer: {error}")),
                }
            }
            Err(error) => Err(format!("{error:?}")),
        };
        outcome.set(Some(answered));
    };
    if let Ended::Stuck = Executor::new(Arc::clone(clock), Rng::derive(seed, "identity"))
        .run(vec![Box::pin(flow)], None)
    {
        return Err(format!("stuck in identity {case:?}"));
    }
    let (status, body) = outcome
        .take()
        .ok_or_else(|| format!("identity {case:?} never finished"))??;
    let mut seen = Vec::new();
    while let Ok(notice) = notices.try_recv() {
        seen.push(notice);
    }
    Ok(Seen {
        status,
        body,
        ledger: ledger.get().as_ref().clone(),
        notices: seen,
        paid: exchange.exchange.paid,
    })
}

fn refused(seen: &Seen, case: Case, status: u16, body: &[u8]) -> Result<(), String> {
    if seen.status != status || seen.body != body {
        return Err(format!(
            "identity {case:?}: answered {} with {} body bytes, expected the server's {status} with {} bytes",
            seen.status,
            seen.body.len(),
            body.len()
        ));
    }
    let id = "gate1".to_owned();
    if seen.ledger
        != vec![
            Entry::Paid(id.clone()),
            Entry::Settled(id, Settled::Rollback),
        ]
    {
        return Err(format!(
            "identity {case:?}: a refused paid attempt settled as {:?}, expected a rollback",
            seen.ledger
        ));
    }
    Ok(())
}

pub(super) fn gates(seed: u64, clock: &Arc<Clock>) -> Result<(), String> {
    let mut rng = Rng::derive(seed, "identity-gates");
    let status = EMAIL_STATUSES[rng.pick(EMAIL_STATUSES.len())];
    for header in [false, true] {
        let case = Case::Held { header };
        let seen = run(seed, clock, case, status)?;
        let id = "gate1".to_owned();
        if seen.status != 200
            || seen.ledger != vec![Entry::Paid(id.clone()), Entry::Settled(id, Settled::Commit)]
        {
            return Err(format!(
                "identity {case:?}: a held pass answered {} with ledger {:?}, expected one committed payment",
                seen.status, seen.ledger
            ));
        }
        if seen.paid.first().cloned().flatten().as_deref() != Some(pass().as_str()) {
            return Err(format!(
                "identity {case:?}: the first paid attempt carried {:?}, not the held pass",
                seen.paid.first()
            ));
        }
        let case = Case::Asks { header };
        let seen = run(seed, clock, case, status)?;
        refused(&seen, case, status, &email_refusal())?;
        if !seen
            .notices
            .iter()
            .any(|notice| notice.starts_with(UNASKED))
        {
            return Err(format!(
                "identity {case:?}: a {status} naming the service's own issuer asked for no pass, notices {:?}",
                seen.notices
            ));
        }
    }
    let case = Case::Allowlist;
    let seen = run(seed, clock, case, 403)?;
    refused(&seen, case, 403, &allowlist_refusal())?;
    if !seen.notices.is_empty() {
        return Err(format!(
            "identity {case:?}: a wallet allowlist refusal asked for a pass, notices {:?}",
            seen.notices
        ));
    }
    let case = Case::Foreign;
    let seen = run(seed, clock, case, status)?;
    refused(&seen, case, status, &email_refusal())?;
    let wanted = format!("--identity-issuer {FOREIGN_ISSUER}");
    if !seen.notices.iter().any(|notice| notice.contains(&wanted)) {
        return Err(format!(
            "identity {case:?}: an untrusted issuer left no {wanted} notice, notices {:?}",
            seen.notices
        ));
    }
    Ok(())
}
