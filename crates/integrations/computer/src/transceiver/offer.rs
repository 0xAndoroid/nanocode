use super::{
    DEFAULT_SIGNALING_URL, INPUT_TEXT_MAX_BYTES, OfferConfig, Platform, ReasoningEffort,
    TransceiverError, build_offer_headers, encode_offer_payload,
};
use serde_json::json;
use std::collections::BTreeSet;

pub struct Offer {
    headers: Vec<(String, String)>,
    body: String,
}

impl Offer {
    pub const fn url(&self) -> &'static str {
        DEFAULT_SIGNALING_URL
    }

    pub fn headers(&self) -> &[(String, String)] {
        &self.headers
    }

    pub fn body(&self) -> &str {
        &self.body
    }
}

#[must_use]
pub struct OfferBuilder<'a> {
    token: &'a str,
    sdp: &'a str,
    config: OfferConfig,
    instruction: Option<&'a str>,
}

impl<'a> OfferBuilder<'a> {
    pub fn new(token: &'a str, sdp: &'a str) -> Self {
        Self {
            token,
            sdp,
            config: OfferConfig::default(),
            instruction: None,
        }
    }

    pub const fn platform(mut self, platform: Platform) -> Self {
        self.config.platform = platform;
        self
    }

    pub const fn reasoning_effort(mut self, effort: ReasoningEffort) -> Self {
        self.config.reasoning_effort = effort;
        self
    }

    pub const fn drawing_supported(mut self, supported: bool) -> Self {
        self.config.drawing_supported = supported;
        self
    }

    pub const fn instruction(mut self, text: &'a str) -> Self {
        self.instruction = Some(text);
        self
    }

    pub fn build(mut self) -> Result<Offer, TransceiverError> {
        let headers = build_offer_headers(self.token)?;
        if !super::sim::mutated(super::sim::Mutation::SkipOfferVideoCheck) {
            validate_h264_only_sdp(self.sdp)?;
        }
        if let Some(text) = self.instruction {
            if text.trim().is_empty() || text.len() > INPUT_TEXT_MAX_BYTES {
                return Err(TransceiverError::InvalidEvent(
                    "Invalid offer instruction".into(),
                ));
            }
            self.config.input.push(json!({
                "type":"message", "role":"user", "content":[{"type":"input_text", "text":text}]
            }));
        }
        Ok(Offer {
            headers,
            body: encode_offer_payload(self.sdp, &self.config)?,
        })
    }
}

fn invalid_video() -> TransceiverError {
    TransceiverError::InvalidBootstrap("Expected only H.264 video in offer SDP".into())
}

pub fn validate_h264_only_sdp(sdp: &str) -> Result<(), TransceiverError> {
    let mut lines = sdp.lines().peekable();
    if lines.next() != Some("v=0") {
        return Err(TransceiverError::InvalidBootstrap(
            "Expected SDP version 0".into(),
        ));
    }
    let mut video = false;
    while let Some(line) = lines.next() {
        let mut fields = line.split_ascii_whitespace();
        if fields.next() != Some("m=video") {
            continue;
        }
        let mut pending: BTreeSet<_> = fields.skip(2).collect();
        let mut h264 = false;
        while let Some(attr) = lines.next_if(|line| !line.starts_with("m=")) {
            let Some(mapping) = attr.strip_prefix("a=rtpmap:") else {
                continue;
            };
            let mut parts = mapping.split_ascii_whitespace();
            let id = parts.next().ok_or_else(invalid_video)?;
            let codec = parts.next().ok_or_else(invalid_video)?;
            if !pending.remove(id) || id.parse::<u8>().is_err() {
                return Err(invalid_video());
            }
            if codec.eq_ignore_ascii_case("H264/90000") {
                h264 = true;
            } else if !["rtx/90000", "red/90000", "ulpfec/90000", "flexfec-03/90000"]
                .iter()
                .any(|name| codec.eq_ignore_ascii_case(name))
            {
                return Err(invalid_video());
            }
        }
        if !h264 || !pending.is_empty() {
            return Err(invalid_video());
        }
        video = true;
    }
    if !video {
        return Err(invalid_video());
    }
    Ok(())
}
