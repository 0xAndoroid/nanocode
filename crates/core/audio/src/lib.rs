mod bytes;
mod matroska;
mod mp4;
mod mpeg;
mod ogg;
mod wav;

use nanocode_digest::Sha1;
use nanocode_sync::Swap;
use nanocode_types_core::InputAudioFormat;
use std::collections::VecDeque;
use std::fmt;
use std::path::Path;
use std::sync::LazyLock;

pub const MAX_AUDIO_DATA_URL_BYTES: usize = 50 * 1024 * 1024;
pub const MAX_AUDIO_DECODED_BYTES: u64 = 64 * 1024 * 1024;
pub const MIN_AUDIO_DURATION_SECONDS: f64 = 0.025;
pub const MAX_AUDIO_DURATION_SECONDS: f64 = 1200.0;
pub const MIN_PCM_SAMPLE_RATE: u32 = 8_000;
pub const MAX_PCM_SAMPLE_RATE: u32 = 48_000;
pub const MAX_AUDIO_RAW_BYTES: usize =
    (MAX_AUDIO_DATA_URL_BYTES - "data:audio/mpeg;base64,".len()) / 4 * 3;

const AUDIO_CACHE_SIZE: usize = 64;
const AUDIO_TOKENS_PER_SECOND: f64 = 10.0;
const APPROX_BYTES_PER_TOKEN: usize = 4;
const FALLBACK_SAMPLE_RATE: u32 = 48_000;
const FALLBACK_CHANNELS: u16 = 2;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AudioMediaType {
    Wav,
    Mpeg,
    Mp4,
    Webm,
    Ogg,
    Pcm,
}

impl AudioMediaType {
    #[must_use]
    pub const fn canonical_mime(self) -> &'static str {
        match self {
            Self::Wav => "audio/wav",
            Self::Mpeg => "audio/mpeg",
            Self::Mp4 => "audio/mp4",
            Self::Webm => "audio/webm",
            Self::Ogg => "audio/ogg",
            Self::Pcm => "audio/pcm",
        }
    }

    #[must_use]
    pub fn from_mime(mime: &str) -> Option<Self> {
        let mime = mime.trim();
        if mime.eq_ignore_ascii_case("audio/wav")
            || mime.eq_ignore_ascii_case("audio/x-wav")
            || mime.eq_ignore_ascii_case("audio/wave")
            || mime.eq_ignore_ascii_case("audio/vnd.wave")
        {
            Some(Self::Wav)
        } else if mime.eq_ignore_ascii_case("audio/mpeg") || mime.eq_ignore_ascii_case("audio/mp3")
        {
            Some(Self::Mpeg)
        } else if mime.eq_ignore_ascii_case("audio/mp4")
            || mime.eq_ignore_ascii_case("audio/m4a")
            || mime.eq_ignore_ascii_case("audio/x-m4a")
        {
            Some(Self::Mp4)
        } else if mime.eq_ignore_ascii_case("audio/webm") {
            Some(Self::Webm)
        } else if mime.eq_ignore_ascii_case("audio/ogg") {
            Some(Self::Ogg)
        } else if mime.eq_ignore_ascii_case("audio/pcm") {
            Some(Self::Pcm)
        } else {
            None
        }
    }

    #[must_use]
    pub const fn from_extension(extension: &str) -> Option<Self> {
        if extension.eq_ignore_ascii_case("wav") {
            Some(Self::Wav)
        } else if extension.eq_ignore_ascii_case("mp3") {
            Some(Self::Mpeg)
        } else if extension.eq_ignore_ascii_case("m4a") {
            Some(Self::Mp4)
        } else if extension.eq_ignore_ascii_case("webm") {
            Some(Self::Webm)
        } else if extension.eq_ignore_ascii_case("ogg") {
            Some(Self::Ogg)
        } else if extension.eq_ignore_ascii_case("pcm") {
            Some(Self::Pcm)
        } else {
            None
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct AudioMetadata {
    pub duration_seconds: f64,
    pub sample_rate: Option<u32>,
    pub channels: Option<u16>,
    pub wav_decoded_bytes: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AudioInfo {
    pub media_type: AudioMediaType,
    pub duration_seconds: f64,
    pub sample_rate: Option<u32>,
    pub channels: Option<u16>,
    pub raw_bytes: u64,
    pub decoded_bytes: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ValidatedAudio {
    pub audio_url: String,
    pub format: Option<InputAudioFormat>,
    pub info: AudioInfo,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AudioValidationError {
    InvalidDataUrl,
    InvalidBase64,
    UnsupportedFormat(String),
    MissingPcmSampleRate,
    SampleRateNotAllowed(AudioMediaType),
    InvalidPcmFormat,
    InvalidPcmSampleRate(u32),
    InvalidPcmByteLength(usize),
    UnparsableContainer(AudioMediaType),
    DataUrlTooLarge { bytes: usize, max_bytes: usize },
    DurationTooShort { duration_ms: u64 },
    DurationTooLong { duration_seconds: u64 },
    DecodedTooLarge { decoded_bytes: u64, max_bytes: u64 },
}

impl fmt::Display for AudioValidationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDataUrl => {
                formatter.write_str("audio input must be a base64-encoded data: URL")
            }
            Self::InvalidBase64 => formatter.write_str("audio data URL contains invalid base64"),
            Self::UnsupportedFormat(detail) => write!(
                formatter,
                "unsupported audio format ({detail}); supported formats are .wav (audio/wav), .mp3 (audio/mpeg), .m4a (audio/mp4), .webm (audio/webm), .ogg (audio/ogg), and mono s16le .pcm (audio/pcm)"
            ),
            Self::MissingPcmSampleRate => write!(
                formatter,
                "raw .pcm (audio/pcm) requires sample_rate in {MIN_PCM_SAMPLE_RATE}..={MAX_PCM_SAMPLE_RATE} Hz"
            ),
            Self::SampleRateNotAllowed(media_type) => write!(
                formatter,
                "sample_rate / format metadata is only allowed for raw .pcm (audio/pcm), not {}",
                media_type.canonical_mime()
            ),
            Self::InvalidPcmFormat => {
                formatter.write_str("PCM audio format must have type `audio/pcm`")
            }
            Self::InvalidPcmSampleRate(rate) => write!(
                formatter,
                "PCM sample_rate {rate} Hz is out of range; expected {MIN_PCM_SAMPLE_RATE}..={MAX_PCM_SAMPLE_RATE} Hz"
            ),
            Self::InvalidPcmByteLength(len) => write!(
                formatter,
                "raw mono s16le PCM payload must have an even non-zero byte length, got {len} bytes"
            ),
            Self::UnparsableContainer(media_type) => write!(
                formatter,
                "could not parse valid {} audio metadata or duration (fragmented or headerless streams without duration are unsupported)",
                media_type.canonical_mime()
            ),
            Self::DataUrlTooLarge { bytes, max_bytes } => write!(
                formatter,
                "inline audio data URL is {bytes} bytes, exceeding the {max_bytes}-byte (50 MiB) limit"
            ),
            Self::DurationTooShort { duration_ms } => write!(
                formatter,
                "audio clip is too short ({duration_ms} ms); minimum supported duration is 25 ms"
            ),
            Self::DurationTooLong { duration_seconds } => write!(
                formatter,
                "audio clip is too long ({duration_seconds} s); maximum supported duration is 1200 s"
            ),
            Self::DecodedTooLarge {
                decoded_bytes,
                max_bytes,
            } => write!(
                formatter,
                "estimated decoded PCM size is {decoded_bytes} bytes, exceeding the {max_bytes}-byte (64 MiB) limit"
            ),
        }
    }
}

impl std::error::Error for AudioValidationError {}

#[derive(Clone)]
struct CachedUrlAnalysis {
    duration_seconds: Option<f64>,
    validated: Result<AudioInfo, AudioValidationError>,
}

type AudioCache = VecDeque<([u8; 20], CachedUrlAnalysis)>;
static AUDIO_ANALYSIS_CACHE: LazyLock<Swap<AudioCache>> = LazyLock::new(Swap::default);

fn cache_key(audio_url: &str, format: Option<&InputAudioFormat>) -> [u8; 20] {
    let mut hasher = Sha1::new();
    hasher.update(audio_url.as_bytes());
    if let Some(format) = format {
        hasher.update(b"\0fmt:");
        hasher.update(format.media_type.as_bytes());
        hasher.update(b":");
        hasher.update(&format.sample_rate.to_le_bytes());
    }
    hasher.finalize()
}

fn analyze_data_url_cached(
    audio_url: &str,
    format: Option<&InputAudioFormat>,
) -> CachedUrlAnalysis {
    let key = cache_key(audio_url, format);
    if let Some(cached) = AUDIO_ANALYSIS_CACHE
        .load()
        .iter()
        .find(|(cached, _)| *cached == key)
        .map(|(_, entry)| entry.clone())
    {
        return cached;
    }
    let analysis = analyze_data_url_uncached(audio_url, format);
    AUDIO_ANALYSIS_CACHE.rcu(|cache| {
        let mut cache = VecDeque::clone(cache);
        cache.retain(|(cached, _)| *cached != key);
        if cache.len() >= AUDIO_CACHE_SIZE {
            cache.pop_front();
        }
        cache.push_back((key, analysis.clone()));
        cache
    });
    analysis
}

#[must_use]
pub fn estimate_audio_token_count(audio_url: &str, format: Option<&InputAudioFormat>) -> usize {
    let Some(duration_seconds) = audio_duration_seconds(audio_url, format) else {
        return approx_token_count(audio_url);
    };
    let token_count = (duration_seconds * AUDIO_TOKENS_PER_SECOND).ceil();
    if token_count >= usize::MAX as f64 {
        usize::MAX
    } else {
        token_count.max(0.0) as usize
    }
}

#[must_use]
pub fn audio_duration_seconds(audio_url: &str, format: Option<&InputAudioFormat>) -> Option<f64> {
    analyze_data_url_cached(audio_url, format).duration_seconds
}

pub fn validate_audio_data_url(
    audio_url: &str,
    format: Option<&InputAudioFormat>,
) -> Result<AudioInfo, AudioValidationError> {
    analyze_data_url_cached(audio_url, format).validated
}

#[must_use]
pub fn canonicalize_audio_data_url(audio_url: &str, media_type: AudioMediaType) -> Option<String> {
    let (_, payload) = split_base64_data_url(audio_url)?;
    let expected_prefix = format!("data:{};base64,", media_type.canonical_mime());
    if audio_url.starts_with(&expected_prefix)
        && audio_url.len() == expected_prefix.len() + payload.len()
    {
        None
    } else {
        Some(format!("{expected_prefix}{payload}"))
    }
}

pub fn validate_audio_bytes(
    bytes: &[u8],
    media_type_hint: Option<AudioMediaType>,
    sample_rate: Option<u32>,
) -> Result<AudioInfo, AudioValidationError> {
    if media_type_hint == Some(AudioMediaType::Pcm) {
        let rate = sample_rate.ok_or(AudioValidationError::MissingPcmSampleRate)?;
        if !(MIN_PCM_SAMPLE_RATE..=MAX_PCM_SAMPLE_RATE).contains(&rate) {
            return Err(AudioValidationError::InvalidPcmSampleRate(rate));
        }
        if bytes.is_empty() || !bytes.len().is_multiple_of(2) {
            return Err(AudioValidationError::InvalidPcmByteLength(bytes.len()));
        }
        let duration_seconds = (bytes.len() / 2) as f64 / f64::from(rate);
        let meta = AudioMetadata {
            duration_seconds,
            sample_rate: Some(rate),
            channels: Some(1),
            wav_decoded_bytes: Some(bytes.len() as u64),
        };
        return finalize_audio_info(AudioMediaType::Pcm, bytes.len(), meta, None);
    }

    if let Some(media_type) = media_type_hint {
        if sample_rate.is_some() {
            return Err(AudioValidationError::SampleRateNotAllowed(media_type));
        }
        let meta = parse_container_as(media_type, bytes)
            .ok_or(AudioValidationError::UnparsableContainer(media_type))?;
        return finalize_audio_info(media_type, bytes.len(), meta, None);
    }

    let (media_type, meta) = sniff_and_parse_container(bytes).ok_or_else(|| {
        AudioValidationError::UnsupportedFormat("unrecognized container header".to_owned())
    })?;
    if sample_rate.is_some() {
        return Err(AudioValidationError::SampleRateNotAllowed(media_type));
    }
    finalize_audio_info(media_type, bytes.len(), meta, None)
}

pub fn load_audio_for_prompt(
    path: &Path,
    bytes: &[u8],
    sample_rate: Option<u32>,
) -> Result<ValidatedAudio, AudioValidationError> {
    let ext_hint = path
        .extension()
        .and_then(std::ffi::OsStr::to_str)
        .and_then(AudioMediaType::from_extension);

    let info = if ext_hint == Some(AudioMediaType::Pcm) {
        validate_audio_bytes(bytes, Some(AudioMediaType::Pcm), sample_rate)?
    } else {
        if let Some(media_type) = ext_hint
            && sample_rate.is_some()
        {
            return Err(AudioValidationError::SampleRateNotAllowed(media_type));
        }
        match sniff_and_parse_container(bytes) {
            Some((media_type, meta)) => {
                if sample_rate.is_some() {
                    return Err(AudioValidationError::SampleRateNotAllowed(media_type));
                }
                finalize_audio_info(media_type, bytes.len(), meta, None)?
            }
            None => {
                return Err(match ext_hint {
                    Some(media_type) => AudioValidationError::UnparsableContainer(media_type),
                    None => {
                        let detail = path
                            .extension()
                            .and_then(std::ffi::OsStr::to_str)
                            .map_or_else(
                                || "unknown extension and container".to_owned(),
                                |ext| format!(".{ext}"),
                            );
                        AudioValidationError::UnsupportedFormat(detail)
                    }
                });
            }
        }
    };

    let prefix = format!("data:{};base64,", info.media_type.canonical_mime());
    let encoded_len = bytes.len().div_ceil(3).saturating_mul(4);
    let url_len = prefix.len().saturating_add(encoded_len);
    if url_len > MAX_AUDIO_DATA_URL_BYTES {
        return Err(AudioValidationError::DataUrlTooLarge {
            bytes: url_len,
            max_bytes: MAX_AUDIO_DATA_URL_BYTES,
        });
    }
    let mut audio_url = String::with_capacity(url_len);
    audio_url.push_str(&prefix);
    nanocode_sys::base64::STANDARD.encode_string(bytes, &mut audio_url);
    let format = (info.media_type == AudioMediaType::Pcm)
        .then(|| sample_rate.map(InputAudioFormat::pcm))
        .flatten();
    Ok(ValidatedAudio {
        audio_url,
        format,
        info,
    })
}

fn analyze_data_url_uncached(
    audio_url: &str,
    format: Option<&InputAudioFormat>,
) -> CachedUrlAnalysis {
    let Some((mime, payload)) = split_base64_data_url(audio_url) else {
        return CachedUrlAnalysis {
            duration_seconds: None,
            validated: Err(AudioValidationError::InvalidDataUrl),
        };
    };
    let Some(media_type) = AudioMediaType::from_mime(mime) else {
        return CachedUrlAnalysis {
            duration_seconds: None,
            validated: Err(AudioValidationError::UnsupportedFormat(mime.to_owned())),
        };
    };

    let sample_rate = match (media_type, format) {
        (AudioMediaType::Pcm, None) => {
            return CachedUrlAnalysis {
                duration_seconds: None,
                validated: Err(AudioValidationError::MissingPcmSampleRate),
            };
        }
        (AudioMediaType::Pcm, Some(fmt)) => {
            if !fmt.media_type.eq_ignore_ascii_case("audio/pcm") {
                return CachedUrlAnalysis {
                    duration_seconds: None,
                    validated: Err(AudioValidationError::InvalidPcmFormat),
                };
            }
            if !(MIN_PCM_SAMPLE_RATE..=MAX_PCM_SAMPLE_RATE).contains(&fmt.sample_rate) {
                return CachedUrlAnalysis {
                    duration_seconds: None,
                    validated: Err(AudioValidationError::InvalidPcmSampleRate(fmt.sample_rate)),
                };
            }
            Some(fmt.sample_rate)
        }
        (_, Some(_)) => {
            return CachedUrlAnalysis {
                duration_seconds: None,
                validated: Err(AudioValidationError::SampleRateNotAllowed(media_type)),
            };
        }
        (_, None) => None,
    };

    if audio_url.len() > MAX_AUDIO_DATA_URL_BYTES {
        return CachedUrlAnalysis {
            duration_seconds: None,
            validated: Err(AudioValidationError::DataUrlTooLarge {
                bytes: audio_url.len(),
                max_bytes: MAX_AUDIO_DATA_URL_BYTES,
            }),
        };
    }

    let bytes = match nanocode_sys::base64::STANDARD.decode(payload) {
        Ok(bytes) => bytes,
        Err(_) => {
            nanocode_trace::trace!(
                error = "Base64Error",
                "failed to decode audio payload for validation/estimation"
            );
            return CachedUrlAnalysis {
                duration_seconds: None,
                validated: Err(AudioValidationError::InvalidBase64),
            };
        }
    };

    let meta = if media_type == AudioMediaType::Pcm {
        let Some(rate) = sample_rate else {
            return CachedUrlAnalysis {
                duration_seconds: None,
                validated: Err(AudioValidationError::MissingPcmSampleRate),
            };
        };
        if bytes.is_empty() || !bytes.len().is_multiple_of(2) {
            return CachedUrlAnalysis {
                duration_seconds: None,
                validated: Err(AudioValidationError::InvalidPcmByteLength(bytes.len())),
            };
        }
        AudioMetadata {
            duration_seconds: (bytes.len() / 2) as f64 / f64::from(rate),
            sample_rate: Some(rate),
            channels: Some(1),
            wav_decoded_bytes: Some(bytes.len() as u64),
        }
    } else {
        let Some(meta) = parse_container_as(media_type, &bytes) else {
            nanocode_trace::trace!("failed to read audio metadata for validation/estimation");
            return CachedUrlAnalysis {
                duration_seconds: None,
                validated: Err(AudioValidationError::UnparsableContainer(media_type)),
            };
        };
        meta
    };

    let duration_seconds = meta
        .duration_seconds
        .is_finite()
        .then_some(meta.duration_seconds);
    let validated = finalize_audio_info(media_type, bytes.len(), meta, Some(audio_url.len()));
    CachedUrlAnalysis {
        duration_seconds,
        validated,
    }
}

fn finalize_audio_info(
    media_type: AudioMediaType,
    raw_bytes: usize,
    meta: AudioMetadata,
    actual_url_bytes: Option<usize>,
) -> Result<AudioInfo, AudioValidationError> {
    let url_bytes = actual_url_bytes.unwrap_or_else(|| {
        let prefix_len = "data:".len() + media_type.canonical_mime().len() + ";base64,".len();
        prefix_len.saturating_add(raw_bytes.div_ceil(3).saturating_mul(4))
    });
    if url_bytes > MAX_AUDIO_DATA_URL_BYTES {
        return Err(AudioValidationError::DataUrlTooLarge {
            bytes: url_bytes,
            max_bytes: MAX_AUDIO_DATA_URL_BYTES,
        });
    }
    if !meta.duration_seconds.is_finite() || meta.duration_seconds <= 0.0 {
        return Err(AudioValidationError::UnparsableContainer(media_type));
    }
    if meta.duration_seconds < MIN_AUDIO_DURATION_SECONDS {
        return Err(AudioValidationError::DurationTooShort {
            duration_ms: (meta.duration_seconds * 1000.0).floor().max(0.0) as u64,
        });
    }
    if meta.duration_seconds > MAX_AUDIO_DURATION_SECONDS {
        return Err(AudioValidationError::DurationTooLong {
            duration_seconds: meta.duration_seconds.ceil().min(u64::MAX as f64) as u64,
        });
    }
    let decoded_bytes = decoded_pcm_bytes(media_type, raw_bytes, meta);
    if decoded_bytes > MAX_AUDIO_DECODED_BYTES {
        return Err(AudioValidationError::DecodedTooLarge {
            decoded_bytes,
            max_bytes: MAX_AUDIO_DECODED_BYTES,
        });
    }
    Ok(AudioInfo {
        media_type,
        duration_seconds: meta.duration_seconds,
        sample_rate: meta.sample_rate,
        channels: meta.channels,
        raw_bytes: raw_bytes as u64,
        decoded_bytes,
    })
}

#[must_use]
pub(crate) fn decoded_pcm_bytes(
    media_type: AudioMediaType,
    raw_bytes: usize,
    meta: AudioMetadata,
) -> u64 {
    if media_type == AudioMediaType::Pcm {
        return raw_bytes as u64;
    }
    if let Some(wav_bytes) = meta.wav_decoded_bytes {
        return wav_bytes;
    }
    let rate = f64::from(meta.sample_rate.unwrap_or(FALLBACK_SAMPLE_RATE));
    let channels = f64::from(meta.channels.unwrap_or(FALLBACK_CHANNELS));
    let estimated = (meta.duration_seconds * rate * channels * 2.0).ceil();
    let estimated = if !estimated.is_finite() || estimated >= u64::MAX as f64 {
        u64::MAX
    } else {
        estimated.max(0.0) as u64
    };
    estimated.max(raw_bytes as u64)
}

fn split_base64_data_url(audio_url: &str) -> Option<(&str, &str)> {
    let (metadata, payload) = audio_url.split_once(',')?;
    if !metadata.get(..5)?.eq_ignore_ascii_case("data:") {
        return None;
    }
    let mut parts = metadata[5..].split(';');
    let mime = parts.next()?;
    if !parts.any(|part| part.eq_ignore_ascii_case("base64")) {
        return None;
    }
    Some((mime, payload))
}

fn parse_container_as(media_type: AudioMediaType, bytes: &[u8]) -> Option<AudioMetadata> {
    match media_type {
        AudioMediaType::Wav => wav::metadata(bytes),
        AudioMediaType::Mpeg => mpeg::metadata(bytes),
        AudioMediaType::Mp4 => mp4::metadata(bytes),
        AudioMediaType::Webm => matroska::metadata(bytes),
        AudioMediaType::Ogg => ogg::metadata(bytes),
        AudioMediaType::Pcm => None,
    }
}

fn sniff_and_parse_container(bytes: &[u8]) -> Option<(AudioMediaType, AudioMetadata)> {
    if bytes.starts_with(b"RIFF") {
        return wav::metadata(bytes).map(|meta| (AudioMediaType::Wav, meta));
    }
    if bytes.starts_with(b"OggS") {
        return ogg::metadata(bytes).map(|meta| (AudioMediaType::Ogg, meta));
    }
    if bytes.starts_with(&matroska::EBML_MAGIC) {
        return matroska::metadata(bytes).map(|meta| (AudioMediaType::Webm, meta));
    }
    if bytes.get(4..8) == Some(b"ftyp") {
        return mp4::metadata(bytes).map(|meta| (AudioMediaType::Mp4, meta));
    }
    mpeg::metadata(bytes).map(|meta| (AudioMediaType::Mpeg, meta))
}

const fn approx_token_count(text: &str) -> usize {
    text.len()
        .saturating_add(APPROX_BYTES_PER_TOKEN.saturating_sub(1))
        / APPROX_BYTES_PER_TOKEN
}

fn ticks_to_seconds(ticks: u64, numerator: u64, denom: u64) -> Option<f64> {
    (denom != 0).then_some(ticks as f64 * numerator as f64 / denom as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_wav(sample_rate: u32, channels: u16, bits_per_sample: u16, frames: u32) -> Vec<u8> {
        let block_align = channels * (bits_per_sample / 8);
        let data_len = frames * u32::from(block_align);
        let byte_rate = sample_rate * u32::from(block_align);
        let riff_len = 36 + data_len;
        let mut out = Vec::with_capacity((8 + riff_len) as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&riff_len.to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&sample_rate.to_le_bytes());
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&block_align.to_le_bytes());
        out.extend_from_slice(&bits_per_sample.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_len.to_le_bytes());
        out.resize(out.len() + data_len as usize, 0);
        out
    }

    fn make_mp3_cbr(
        sample_rate_idx: u8,
        bitrate_idx: u8,
        mono: bool,
        frame_count: usize,
    ) -> Vec<u8> {
        let rates = [44_100u32, 48_000, 32_000];
        let bitrates = [
            0u32, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320,
        ];
        let rate = rates[usize::from(sample_rate_idx)];
        let bitrate = bitrates[usize::from(bitrate_idx)];
        let frame_len = (144_000 * bitrate / rate) as usize;
        let channel_mode = if mono { 0b11u8 } else { 0b00u8 };
        let header = [
            0xff,
            0xfb,
            (bitrate_idx << 4) | (sample_rate_idx << 2),
            channel_mode << 6,
        ];
        let mut out = Vec::with_capacity(frame_len * frame_count);
        for _ in 0..frame_count {
            out.extend_from_slice(&header);
            out.resize(out.len() + frame_len - 4, 0);
        }
        out
    }

    #[test]
    fn validates_wav_and_estimates_tokens_and_decoded_bytes() {
        let wav = make_wav(16_000, 1, 16, 16_000);
        let loaded = load_audio_for_prompt(Path::new("clip.wav"), &wav, None).unwrap();
        assert_eq!(loaded.info.media_type, AudioMediaType::Wav);
        assert_eq!(loaded.format, None);
        assert!((loaded.info.duration_seconds - 1.0).abs() < 1e-6);
        assert_eq!(loaded.info.sample_rate, Some(16_000));
        assert_eq!(loaded.info.channels, Some(1));
        assert_eq!(loaded.info.decoded_bytes, 32_000);
        assert_eq!(estimate_audio_token_count(&loaded.audio_url, None), 10);
        let validated = validate_audio_data_url(&loaded.audio_url, None).unwrap();
        assert_eq!(validated, loaded.info);
    }

    #[test]
    fn validates_pcm_requires_format_and_rejects_non_pcm_sample_rate() {
        let pcm = vec![0u8; 24_000 * 2]; // 1.0s mono s16le @ 24kHz
        let err = load_audio_for_prompt(Path::new("raw.pcm"), &pcm, None).unwrap_err();
        assert_eq!(err, AudioValidationError::MissingPcmSampleRate);

        let err = load_audio_for_prompt(Path::new("raw.pcm"), &pcm, Some(4_000)).unwrap_err();
        assert_eq!(err, AudioValidationError::InvalidPcmSampleRate(4_000));

        let loaded = load_audio_for_prompt(Path::new("raw.pcm"), &pcm, Some(24_000)).unwrap();
        assert_eq!(loaded.info.media_type, AudioMediaType::Pcm);
        assert_eq!(loaded.format, Some(InputAudioFormat::pcm(24_000)));
        assert_eq!(loaded.info.decoded_bytes, 48_000);
        assert_eq!(
            estimate_audio_token_count(&loaded.audio_url, loaded.format.as_ref()),
            10
        );
        assert!(validate_audio_data_url(&loaded.audio_url, None).is_err());
        assert_eq!(
            validate_audio_data_url(&loaded.audio_url, loaded.format.as_ref()).unwrap(),
            loaded.info
        );

        let wav = make_wav(16_000, 1, 16, 16_000);
        let err = load_audio_for_prompt(Path::new("clip.wav"), &wav, Some(16_000)).unwrap_err();
        assert_eq!(
            err,
            AudioValidationError::SampleRateNotAllowed(AudioMediaType::Wav)
        );
    }

    #[test]
    fn rejects_too_short_and_unparsable_and_mismatched_mime() {
        let short_wav = make_wav(16_000, 1, 16, 160); // 10ms < 25ms
        let err = load_audio_for_prompt(Path::new("short.wav"), &short_wav, None).unwrap_err();
        assert!(matches!(err, AudioValidationError::DurationTooShort { .. }));

        let mp3 = make_mp3_cbr(1, 9, true, 20); // ~0.48s mono 48kHz MP3
        let loaded = load_audio_for_prompt(Path::new("clip.mp3"), &mp3, None).unwrap();
        assert_eq!(loaded.info.media_type, AudioMediaType::Mpeg);
        assert_eq!(loaded.info.sample_rate, Some(48_000));
        assert_eq!(loaded.info.channels, Some(1));
        assert!(loaded.info.decoded_bytes > mp3.len() as u64);

        let mislabeled = loaded.audio_url.replacen("audio/mpeg", "audio/wav", 1);
        assert_eq!(
            validate_audio_data_url(&mislabeled, None).unwrap_err(),
            AudioValidationError::UnparsableContainer(AudioMediaType::Wav)
        );

        let alias = loaded.audio_url.replacen("audio/mpeg", "audio/mp3", 1);
        let alias_info = validate_audio_data_url(&alias, None).unwrap();
        assert_eq!(alias_info.media_type, AudioMediaType::Mpeg);
        assert_eq!(
            canonicalize_audio_data_url(&alias, AudioMediaType::Mpeg).as_deref(),
            Some(loaded.audio_url.as_str())
        );
    }

    fn make_ogg_opus(channels: u8, granule_samples: u64) -> Vec<u8> {
        fn ogg_page(flags: u8, granule: u64, serial: u32, seq: u32, payload: &[u8]) -> Vec<u8> {
            assert!(payload.len() < 255);
            let mut page = Vec::with_capacity(28 + payload.len());
            page.extend_from_slice(b"OggS");
            page.push(0); // version
            page.push(flags);
            page.extend_from_slice(&granule.to_le_bytes());
            page.extend_from_slice(&serial.to_le_bytes());
            page.extend_from_slice(&seq.to_le_bytes());
            page.extend_from_slice(&0u32.to_le_bytes()); // crc placeholder
            page.push(1); // 1 segment
            page.push(payload.len() as u8);
            page.extend_from_slice(payload);
            let crc = ogg_crc(&page);
            page[22..26].copy_from_slice(&crc.to_le_bytes());
            page
        }
        fn ogg_crc(page: &[u8]) -> u32 {
            let mut crc = 0u32;
            for &b in page {
                crc ^= u32::from(b) << 24;
                for _ in 0..8 {
                    crc = if crc & 0x8000_0000 != 0 {
                        (crc << 1) ^ 0x04c1_1db7
                    } else {
                        crc << 1
                    };
                }
            }
            crc
        }
        let mut opus_head = Vec::with_capacity(19);
        opus_head.extend_from_slice(b"OpusHead");
        opus_head.push(1); // version
        opus_head.push(channels);
        opus_head.extend_from_slice(&0u16.to_le_bytes()); // pre-skip
        opus_head.extend_from_slice(&48_000u32.to_le_bytes());
        opus_head.extend_from_slice(&0u16.to_le_bytes()); // gain
        opus_head.push(0); // mapping family 0
        let mut out = ogg_page(0x02, 0, 1, 0, &opus_head);
        out.extend_from_slice(&ogg_page(0x04, granule_samples, 1, 1, b"x"));
        out
    }

    fn atom(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + body.len());
        out.extend_from_slice(&((8 + body.len()) as u32).to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(body);
        out
    }

    fn full_atom(kind: &[u8; 4], version: u8, body: &[u8]) -> Vec<u8> {
        let mut inner = Vec::with_capacity(4 + body.len());
        inner.push(version);
        inner.extend_from_slice(&[0, 0, 0]);
        inner.extend_from_slice(body);
        atom(kind, &inner)
    }

    fn make_m4a(
        sample_rate: u32,
        channels: u16,
        sample_count: u32,
        fragmented_no_sidx: bool,
    ) -> Vec<u8> {
        let mut mp4a_body = vec![0u8; 28];
        mp4a_body[16..18].copy_from_slice(&channels.to_be_bytes());
        mp4a_body[24..26].copy_from_slice(&(sample_rate as u16).to_be_bytes());
        let mp4a = atom(b"mp4a", &mp4a_body);
        let mut stsd_body = Vec::new();
        stsd_body.extend_from_slice(&1u32.to_be_bytes());
        stsd_body.extend_from_slice(&mp4a);
        let stsd = full_atom(b"stsd", 0, &stsd_body);

        let mut stts_body = Vec::new();
        if sample_count > 0 {
            stts_body.extend_from_slice(&1u32.to_be_bytes());
            stts_body.extend_from_slice(&sample_count.to_be_bytes());
            stts_body.extend_from_slice(&1u32.to_be_bytes());
        } else {
            stts_body.extend_from_slice(&0u32.to_be_bytes());
        }
        let stts = full_atom(b"stts", 0, &stts_body);
        let stsc = full_atom(b"stsc", 0, &0u32.to_be_bytes());
        let stsz = full_atom(b"stsz", 0, &[0; 8]);
        let stbl = atom(b"stbl", &[stsd, stts, stsc, stsz].concat());
        let minf = atom(b"minf", &stbl);

        let mut mdhd_body = vec![0u8; 16];
        mdhd_body[8..12].copy_from_slice(&sample_rate.to_be_bytes());
        let dur_u32 = if fragmented_no_sidx {
            u32::MAX
        } else {
            sample_count
        };
        mdhd_body[12..16].copy_from_slice(&dur_u32.to_be_bytes());
        let mdhd = full_atom(b"mdhd", 0, &mdhd_body);
        let mdia = atom(b"mdia", &[mdhd, minf].concat());

        let mut tkhd_body = vec![0u8; 16];
        tkhd_body[8..12].copy_from_slice(&1u32.to_be_bytes());
        let tkhd = full_atom(b"tkhd", 0, &tkhd_body);
        let track_atom = atom(&0x7472_616bu32.to_be_bytes(), &[tkhd, mdia].concat());

        let mut moov_children = track_atom;
        if fragmented_no_sidx {
            moov_children.extend_from_slice(&atom(b"mvex", &[]));
        }
        let moov = atom(b"moov", &moov_children);
        let ftyp = atom(b"ftyp", b"M4A     M4A ");
        [ftyp, moov].concat()
    }

    fn ebml_elem(id: &[u8], body: &[u8]) -> Vec<u8> {
        assert!(body.len() < 127);
        let mut out = Vec::with_capacity(id.len() + 1 + body.len());
        out.extend_from_slice(id);
        out.push(0x80 | (body.len() as u8));
        out.extend_from_slice(body);
        out
    }

    fn make_webm(duration_ms: Option<f32>, sample_rate: f32, channels: u8) -> Vec<u8> {
        let header = ebml_elem(&matroska::EBML_MAGIC, &ebml_elem(&[0x42, 0x82], b"webm"));
        let mut info_body = ebml_elem(&[0x2a, 0xd7, 0xb1], &1_000_000u32.to_be_bytes());
        if let Some(ms) = duration_ms {
            info_body.extend_from_slice(&ebml_elem(&[0x44, 0x89], &ms.to_be_bytes()));
        }
        let info = ebml_elem(&[0x15, 0x49, 0xa9, 0x66], &info_body);

        let mut audio_body = ebml_elem(&[0xb5], &sample_rate.to_be_bytes());
        audio_body.extend_from_slice(&ebml_elem(&[0x9f], &[channels]));
        let audio = ebml_elem(&[0xe1], &audio_body);

        let mut entry = ebml_elem(&[0xd7], &[1]);
        entry.extend_from_slice(&ebml_elem(&[0x73, 0xc5], &[1]));
        entry.extend_from_slice(&ebml_elem(&[0x86], b"A_OPUS"));
        entry.extend_from_slice(&audio);
        let tracks = ebml_elem(&[0x16, 0x54, 0xae, 0x6b], &ebml_elem(&[0xae], &entry));

        let segment = ebml_elem(&[0x18, 0x53, 0x80, 0x67], &[info, tracks].concat());
        [header, segment].concat()
    }

    #[test]
    fn validates_ogg_m4a_and_webm_and_rejects_unknown_duration() {
        let ogg = make_ogg_opus(1, 48_000);
        let loaded_ogg = load_audio_for_prompt(Path::new("clip.ogg"), &ogg, None).unwrap();
        assert_eq!(loaded_ogg.info.media_type, AudioMediaType::Ogg);
        assert_eq!(loaded_ogg.info.sample_rate, Some(48_000));
        assert_eq!(loaded_ogg.info.channels, Some(1));
        assert!((loaded_ogg.info.duration_seconds - 1.0).abs() < 1e-6);
        assert_eq!(loaded_ogg.info.decoded_bytes, 96_000);

        let m4a = make_m4a(24_000, 1, 24_000, false);
        let loaded_m4a = load_audio_for_prompt(Path::new("clip.m4a"), &m4a, None).unwrap();
        assert_eq!(loaded_m4a.info.media_type, AudioMediaType::Mp4);
        assert_eq!(loaded_m4a.info.sample_rate, Some(24_000));
        assert_eq!(loaded_m4a.info.channels, Some(1));
        assert!((loaded_m4a.info.duration_seconds - 1.0).abs() < 1e-6);
        assert_eq!(loaded_m4a.info.decoded_bytes, 48_000);

        let fragmented = make_m4a(24_000, 1, 0, true);
        assert_eq!(
            load_audio_for_prompt(Path::new("frag.m4a"), &fragmented, None).unwrap_err(),
            AudioValidationError::UnparsableContainer(AudioMediaType::Mp4)
        );

        let webm = make_webm(Some(1000.0), 48_000.0, 2);
        let loaded_webm = load_audio_for_prompt(Path::new("clip.webm"), &webm, None).unwrap();
        assert_eq!(loaded_webm.info.media_type, AudioMediaType::Webm);
        assert_eq!(loaded_webm.info.sample_rate, Some(48_000));
        assert_eq!(loaded_webm.info.channels, Some(2));
        assert!((loaded_webm.info.duration_seconds - 1.0).abs() < 1e-6);
        assert_eq!(loaded_webm.info.decoded_bytes, 192_000);

        let headerless_webm = make_webm(None, 48_000.0, 1);
        assert_eq!(
            load_audio_for_prompt(Path::new("stream.webm"), &headerless_webm, None).unwrap_err(),
            AudioValidationError::UnparsableContainer(AudioMediaType::Webm)
        );

        let zero_dur_webm = make_webm(Some(0.0), 48_000.0, 1);
        assert_eq!(
            load_audio_for_prompt(Path::new("zero.webm"), &zero_dur_webm, None).unwrap_err(),
            AudioValidationError::UnparsableContainer(AudioMediaType::Webm)
        );
    }

    #[test]
    fn enforces_64_mib_decoded_budget_even_for_compressed_audio() {
        // 48kHz stereo @ 128kbps MP3: ~360s = ~5.76 MB raw, but 48000*2*2*360 = 69.12 MB decoded > 64 MiB
        let frames = 15_000;
        let mp3 = make_mp3_cbr(1, 9, false, frames);
        let err = validate_audio_bytes(&mp3, Some(AudioMediaType::Mpeg), None).unwrap_err();
        assert!(matches!(err, AudioValidationError::DecodedTooLarge { .. }));
    }

    #[test]
    fn validates_quicktime_v2_m4a_sample_rate_and_channels_at_spec_offsets() {
        let mut mp4a_body = vec![0u8; 64];
        mp4a_body[8..10].copy_from_slice(&2u16.to_be_bytes());
        mp4a_body[28..32].copy_from_slice(&64u32.to_be_bytes());
        mp4a_body[32..40].copy_from_slice(&16_000.0f64.to_be_bytes());
        mp4a_body[40..44].copy_from_slice(&1u32.to_be_bytes());
        let mp4a = atom(b"mp4a", &mp4a_body);
        let mut stsd_body = Vec::new();
        stsd_body.extend_from_slice(&1u32.to_be_bytes());
        stsd_body.extend_from_slice(&mp4a);
        let stsd = full_atom(b"stsd", 0, &stsd_body);

        let samples_400s: u32 = 16_000 * 400;
        let mut stts_body = Vec::new();
        stts_body.extend_from_slice(&1u32.to_be_bytes());
        stts_body.extend_from_slice(&samples_400s.to_be_bytes());
        stts_body.extend_from_slice(&1u32.to_be_bytes());
        let stts = full_atom(b"stts", 0, &stts_body);
        let stsc = full_atom(b"stsc", 0, &0u32.to_be_bytes());
        let stsz = full_atom(b"stsz", 0, &[0; 8]);
        let stbl = atom(b"stbl", &[stsd, stts, stsc, stsz].concat());
        let minf = atom(b"minf", &stbl);

        let mut mdhd_body = vec![0u8; 16];
        mdhd_body[8..12].copy_from_slice(&16_000u32.to_be_bytes());
        mdhd_body[12..16].copy_from_slice(&samples_400s.to_be_bytes());
        let mdhd = full_atom(b"mdhd", 0, &mdhd_body);
        let mdia = atom(b"mdia", &[mdhd, minf].concat());

        let mut tkhd_body = vec![0u8; 16];
        tkhd_body[8..12].copy_from_slice(&1u32.to_be_bytes());
        let tkhd = full_atom(b"tkhd", 0, &tkhd_body);
        let track_atom = atom(&0x7472_616bu32.to_be_bytes(), &[tkhd, mdia].concat());
        let moov = atom(b"moov", &track_atom);
        let ftyp = atom(b"ftyp", b"M4A     M4A ");
        let m4a_v2 = [ftyp, moov].concat();

        let loaded = load_audio_for_prompt(Path::new("v2.m4a"), &m4a_v2, None).unwrap();
        assert_eq!(loaded.info.media_type, AudioMediaType::Mp4);
        assert_eq!(loaded.info.sample_rate, Some(16_000));
        assert_eq!(loaded.info.channels, Some(1));
        assert!((loaded.info.duration_seconds - 400.0).abs() < 1e-6);
        assert_eq!(loaded.info.decoded_bytes, 12_800_000);
    }

    #[test]
    fn enforces_1200_second_duration_limit() {
        // 8kHz mono PCM @ 1201s = 19.2 MB (< 64 MiB decoded and < 50 MiB URL), rejected by duration cap
        let pcm = vec![0u8; 8_000 * 2 * 1_201];
        let err = validate_audio_bytes(&pcm, Some(AudioMediaType::Pcm), Some(8_000)).unwrap_err();
        assert!(matches!(err, AudioValidationError::DurationTooLong { .. }));
    }
}
