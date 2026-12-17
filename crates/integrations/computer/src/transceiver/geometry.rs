use super::{Platform, TransceiverError, sim};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScreenGeometry {
    logical_width: f64,
    logical_height: f64,
    backing_scale: f64,
    frame_width: u32,
    frame_height: u32,
}

fn invalid_geometry() -> TransceiverError {
    TransceiverError::InvalidEvent("Invalid screen geometry".into())
}

pub fn capture_size(display_w: u32, display_h: u32) -> Result<(u32, u32), TransceiverError> {
    if display_w == 0 || display_h == 0 {
        return Err(invalid_geometry());
    }
    let w = f64::from(display_w);
    let h = f64::from(display_h);
    let scale = 1.0_f64.min(1920.0 / w).min(1080.0 / h);
    let even = |dimension: f64| ((dimension * scale).round() as u32 & !1).max(2);
    Ok((even(w), even(h)))
}

impl ScreenGeometry {
    pub fn capture_size(w: u32, h: u32) -> Result<(u32, u32), TransceiverError> {
        capture_size(w, h)
    }

    pub fn new(
        logical_width: f64,
        logical_height: f64,
        backing_scale: f64,
        frame_width: u32,
        frame_height: u32,
    ) -> Result<Self, TransceiverError> {
        if frame_width == 0
            || frame_height == 0
            || [
                logical_width,
                logical_height,
                backing_scale,
                logical_width * backing_scale,
                logical_height * backing_scale,
            ]
            .iter()
            .any(|dimension| !dimension.is_finite() || *dimension <= 0.0)
        {
            return Err(invalid_geometry());
        }
        Ok(Self {
            logical_width,
            logical_height,
            backing_scale,
            frame_width,
            frame_height,
        })
    }

    pub const fn frame_size(self) -> (u32, u32) {
        (self.frame_width, self.frame_height)
    }

    pub const fn backing_scale(self) -> f64 {
        self.backing_scale
    }

    pub const fn logical_size(self) -> (f64, f64) {
        (self.logical_width, self.logical_height)
    }

    pub fn map_frame_point(self, x: f64, y: f64) -> Result<(f64, f64), TransceiverError> {
        let width = f64::from(self.frame_width);
        let height = f64::from(self.frame_height);
        if (!(0.0..width).contains(&x) || !(0.0..height).contains(&y))
            && !sim::mutated(sim::Mutation::IgnoreGeometryBounds)
        {
            return Err(TransceiverError::InvalidCommand(
                "Point outside capture".into(),
            ));
        }
        Ok((
            x / width * self.logical_width,
            y / height * self.logical_height,
        ))
    }
}

impl Platform {
    pub fn capture_size(self, w: u32, h: u32) -> Result<(u32, u32), TransceiverError> {
        if self == Self::Macos {
            return capture_size(w, h);
        }
        let long = (270_u64 * u64::from(w.max(h)))
            .checked_div(u64::from(w.min(h)))
            .and_then(|v| u32::try_from(2 * v).ok())
            .ok_or_else(invalid_geometry)?;
        Ok(if w > h { (long, 540) } else { (540, long) })
    }
}
