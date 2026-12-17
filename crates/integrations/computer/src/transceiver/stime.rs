use super::{STIME_HEADER, STIME_HEADROOM, TransceiverError, sim};

fn nal(input: &[u8], matches: impl Fn(u8) -> bool) -> Option<usize> {
    input
        .windows(4)
        .position(|window| matches!(window, [0, 0, 1, byte] if matches(byte & 0x1f)))
}

pub fn inject_stime_sei(
    input: &[u8],
    ntp_ms: u64,
    elapsed_us: i64,
) -> Result<Vec<u8>, TransceiverError> {
    let Some(index) = nal(input, |kind| (1..=5).contains(&kind)) else {
        return Err(TransceiverError::InvalidEvent("Missing H.264 slice".into()));
    };
    let at = match index.checked_sub(1) {
        Some(prev) if input.get(prev) == Some(&0) => prev,
        _ => index,
    };
    let (prefix, suffix) = input.split_at(at);
    let mut out = Vec::with_capacity(input.len() + STIME_HEADROOM);
    out.extend_from_slice(prefix);
    out.extend_from_slice(&[0, 0, 0, 1, 6]);
    out.extend_from_slice(&STIME_HEADER);
    if sim::mutated(sim::Mutation::CorruptStimeSei)
        && let Some(last) = out.last_mut()
    {
        *last = 2;
    }
    let seconds = (ntp_ms / 1_000) as u32;
    let fraction = ((ntp_ms % 1_000) << 32).div_ceil(1_000) as u32;
    let ntp = (u64::from(seconds) << 32) | u64::from(fraction);
    let mut zeros = 0;
    for word in [ntp.to_be_bytes(), elapsed_us.to_be_bytes()] {
        for byte in word {
            if zeros == 2 && byte <= 3 {
                out.push(3);
                zeros = 0;
            }
            out.push(byte);
            zeros = if byte == 0 { zeros + 1 } else { 0 };
        }
    }
    const ESCAPED_SENTINEL_AND_STOP: [u8; 12] = [0x80, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0x80];
    out.extend_from_slice(&ESCAPED_SENTINEL_AND_STOP);
    out.extend_from_slice(suffix);
    Ok(out)
}

#[must_use]
pub fn extract_stime_sei(mut input: &[u8]) -> Option<(u64, i64)> {
    while let Some(start) = nal(input, |kind| kind == 6) {
        input = input.get(start + 4..)?;
        if let Some(body) = input.strip_prefix(&STIME_HEADER)
            && let Some(stamp) = decode_stamp(body)
        {
            return Some(stamp);
        }
    }
    None
}

fn decode_stamp(ebsp: &[u8]) -> Option<(u64, i64)> {
    let mut bytes = ebsp.iter().copied();
    let mut payload = [0_u8; 24];
    let mut zeros = 0;
    for value in &mut payload {
        let mut byte = bytes.next()?;
        if zeros == 2 {
            match byte {
                0..=2 => return None,
                3 => {
                    byte = bytes.next().filter(|b| *b <= 3)?;
                    zeros = 0;
                }
                _ => {}
            }
        }
        *value = byte;
        zeros = if byte == 0 { zeros + 1 } else { 0 };
    }
    if bytes.next()? != 0x80 || !payload.ends_with(&i64::MIN.to_be_bytes()) {
        return None;
    }
    let seconds = u32::from_be_bytes(payload.get(..4)?.try_into().ok()?);
    let fraction = u32::from_be_bytes(payload.get(4..8)?.try_into().ok()?);
    let elapsed_us = i64::from_be_bytes(payload.get(8..16)?.try_into().ok()?);
    Some((
        u64::from(seconds) * 1_000 + ((u64::from(fraction) * 1_000) >> 32),
        elapsed_us,
    ))
}
