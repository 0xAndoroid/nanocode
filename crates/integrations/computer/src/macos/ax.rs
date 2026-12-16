#![allow(unsafe_code, non_upper_case_globals)]

use crate::Button;
use nanocode_sys::core_foundation::{Object, Reference, TypeId};
use nanocode_sys::libc;
use std::{
    ffi::c_void,
    ptr,
    sync::atomic::{AtomicI64, Ordering},
    thread,
    time::Duration,
};

pub type AXError = i32;
pub const AX_SUCCESS: AXError = 0;
pub const AX_NO_VALUE: AXError = -25212;
const AX_POINT: u32 = 1;
const AX_SIZE: u32 = 2;
const MESSAGING_TIMEOUT: f32 = 1.0;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CGPoint {
    x: f64,
    y: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CGSize {
    width: f64,
    height: f64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CGRect {
    x: f64,
    y: f64,
    width: f64,
    height: f64,
}

#[link(name = "ApplicationServices", kind = "framework")]
unsafe extern "C" {
    static kAXTrustedCheckOptionPrompt: Reference;
    fn AXIsProcessTrusted() -> bool;
    fn AXIsProcessTrustedWithOptions(options: Reference) -> bool;
    fn AXValueGetValue(value: Reference, kind: u32, out: *mut c_void) -> bool;
    fn AXUIElementGetTypeID() -> TypeId;
    fn AXUIElementCreateApplication(pid: i32) -> Reference;
    fn AXUIElementCopyAttributeValue(
        element: Reference,
        attribute: Reference,
        value: *mut Reference,
    ) -> AXError;
    fn AXValueGetTypeID() -> TypeId;
    fn AXUIElementSetMessagingTimeout(element: Reference, seconds: f32) -> AXError;
    fn AXUIElementSetAttributeValue(
        element: Reference,
        attribute: Reference,
        value: Reference,
    ) -> AXError;
    fn AXUIElementCopyActionNames(element: Reference, names: *mut Reference) -> AXError;
    fn AXUIElementPerformAction(element: Reference, action: Reference) -> AXError;
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    static kCFBooleanTrue: Reference;
}

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    fn CGEventCreateKeyboardEvent(source: Reference, key: u16, down: bool) -> Reference;
    fn CGEventSetFlags(event: Reference, flags: u64);
    fn CGEventKeyboardSetUnicodeString(event: Reference, length: usize, text: *const u16);
    fn CGEventPostToPid(pid: i32, event: Reference);
    fn CGWindowListCopyWindowInfo(option: u32, relative_to: u32) -> Reference;
    fn CGWindowListCreateImage(
        bounds: CGRect,
        option: u32,
        window: u32,
        image_option: u32,
    ) -> Reference;
    fn CGPreflightScreenCaptureAccess() -> bool;
    fn CGRequestScreenCaptureAccess() -> bool;
    fn CGEventCreateMouseEvent(source: Reference, kind: u32, at: CGPoint, button: u32)
    -> Reference;
    fn CGEventCreateScrollWheelEvent(
        source: Reference,
        units: u32,
        count: u32,
        wheel: i32,
        ...
    ) -> Reference;
    fn CGEventSetLocation(event: Reference, at: CGPoint);
    fn CGEventSourceCreate(state: i32) -> Reference;
    fn CGEventSourceKeyState(state_id: i32, key: u16) -> bool;
    fn CGEventSetIntegerValueField(event: Reference, field: u32, value: i64);
    fn CGSessionCopyCurrentDictionary() -> Reference;
}

#[link(name = "ImageIO", kind = "framework")]
unsafe extern "C" {
    static kCGImageDestinationLossyCompressionQuality: Reference;
    fn CGImageDestinationCreateWithData(
        data: Reference,
        kind: Reference,
        count: usize,
        options: Reference,
    ) -> Reference;
    fn CGImageDestinationAddImage(destination: Reference, image: Reference, properties: Reference);
    fn CGImageDestinationFinalize(destination: Reference) -> bool;
    fn CGColorSpaceCreateDeviceRGB() -> Reference;
    fn CGDataProviderCreateWithData(
        info: *mut c_void,
        data: *const c_void,
        size: usize,
        release_data: Option<unsafe extern "C" fn(*mut c_void, *const c_void, usize)>,
    ) -> Reference;
    fn CGImageCreate(
        width: usize,
        height: usize,
        bits_per_component: usize,
        bits_per_pixel: usize,
        bytes_per_row: usize,
        space: Reference,
        bitmap_info: u32,
        provider: Reference,
        decode: *const f64,
        should_interpolate: bool,
        intent: u32,
    ) -> Reference;
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFBundleGetValueForInfoDictionaryKey(bundle: Reference, key: Reference) -> Reference;
    fn CFBundleGetIdentifier(bundle: Reference) -> Reference;
    fn CFBundleCreate(allocator: Reference, url: Reference) -> Reference;
    fn CFURLCreateFromFileSystemRepresentation(
        allocator: Reference,
        path: *const u8,
        length: isize,
        directory: bool,
    ) -> Reference;
}

pub fn trusted() -> bool {
    unsafe { AXIsProcessTrusted() }
}

pub fn request_trust() -> bool {
    let prompt = unsafe { Object::from_get_rule(kAXTrustedCheckOptionPrompt) }
        .expect("kAXTrustedCheckOptionPrompt is a constant string");
    let options = Object::dictionary(&[(&prompt, &Object::true_value())]);
    unsafe { AXIsProcessTrustedWithOptions(options.as_ptr()) }
}

pub fn screen_recording() -> bool {
    unsafe { CGPreflightScreenCaptureAccess() }
}

pub(crate) fn escape_pressed() -> bool {
    unsafe { CGEventSourceKeyState(1, 53) }
}

pub fn request_screen_recording() -> bool {
    unsafe { CGRequestScreenCaptureAccess() }
}

pub fn locked() -> bool {
    let Some(session) = (unsafe { Object::from_create_rule(CGSessionCopyCurrentDictionary()) })
    else {
        return false;
    };
    session
        .dictionary_find(&Object::static_string("CGSSessionScreenIsLocked"))
        .and_then(|locked| locked.boolean())
        .unwrap_or(false)
}

pub struct Element(Object);

unsafe impl Send for Element {}

impl Element {
    pub fn application(pid: i32) -> Option<Self> {
        let object = unsafe { Object::from_create_rule(AXUIElementCreateApplication(pid)) };
        object.map(Self::bounded)
    }

    fn bounded(object: Object) -> Self {
        unsafe { AXUIElementSetMessagingTimeout(object.as_ptr(), MESSAGING_TIMEOUT) };
        Self(object)
    }

    fn copy(&self, attribute: &str) -> Result<Object, AXError> {
        let name = Object::string(attribute);
        let mut value: Reference = ptr::null();
        let error =
            unsafe { AXUIElementCopyAttributeValue(self.0.as_ptr(), name.as_ptr(), &mut value) };
        if error != AX_SUCCESS {
            return Err(error);
        }
        unsafe { Object::from_create_rule(value) }.ok_or(AX_NO_VALUE)
    }

    pub fn text(&self, attribute: &str) -> Option<String> {
        let value = self.copy(attribute).ok()?;
        value.text()
    }

    pub fn element(&self, attribute: &str) -> Option<Self> {
        let value = self.copy(attribute).ok()?;
        let kind = unsafe { AXUIElementGetTypeID() };
        (value.type_id() == kind).then(|| Self::bounded(value))
    }

    pub fn elements(&self, attribute: &str, max: usize) -> Vec<Self> {
        let Ok(value) = self.copy(attribute) else {
            return Vec::new();
        };
        let kind = unsafe { AXUIElementGetTypeID() };
        value
            .array_values(max)
            .into_iter()
            .filter(|item| item.type_id() == kind)
            .map(Self::bounded)
            .collect()
    }

    pub fn is_window(&self) -> bool {
        self.text("AXRole").as_deref() == Some("AXWindow")
    }

    pub fn set_string_attribute(&self, attribute: &str, value: &str) -> Result<(), AXError> {
        let attr = Object::string(attribute);
        let val = Object::string(value);
        let err =
            unsafe { AXUIElementSetAttributeValue(self.0.as_ptr(), attr.as_ptr(), val.as_ptr()) };
        if err == AX_SUCCESS { Ok(()) } else { Err(err) }
    }

    pub fn actions(&self) -> Vec<String> {
        let mut names: Reference = ptr::null();
        let err = unsafe { AXUIElementCopyActionNames(self.0.as_ptr(), &mut names) };
        if err != AX_SUCCESS {
            return Vec::new();
        }
        let Some(array) = (unsafe { Object::from_create_rule(names) }) else {
            return Vec::new();
        };
        array
            .array_values(32)
            .into_iter()
            .filter_map(|item| item.text())
            .collect()
    }

    pub fn perform_action(&self, action: &str) -> Result<(), AXError> {
        let name = Object::string(action);
        let err = unsafe { AXUIElementPerformAction(self.0.as_ptr(), name.as_ptr()) };
        if err == AX_SUCCESS { Ok(()) } else { Err(err) }
    }

    pub fn frame(&self) -> Option<(f64, f64, f64, f64)> {
        let position = self.copy("AXPosition").ok()?;
        let size = self.copy("AXSize").ok()?;
        let kind = unsafe { AXValueGetTypeID() };
        if position.type_id() != kind || size.type_id() != kind {
            return None;
        }
        let mut at = CGPoint::default();
        let mut dim = CGSize::default();
        let ok = unsafe {
            AXValueGetValue(position.as_ptr(), AX_POINT, (&raw mut at).cast())
                && AXValueGetValue(size.as_ptr(), AX_SIZE, (&raw mut dim).cast())
        };
        ok.then_some((at.x, at.y, dim.width, dim.height))
    }
}

pub fn post_key(pid: i32, code: u16, flags: u64, down: bool, text: Option<&[u16]>) {
    let event =
        unsafe { Object::from_create_rule(CGEventCreateKeyboardEvent(ptr::null(), code, down)) };
    let Some(event) = event else {
        return;
    };
    unsafe {
        CGEventSetFlags(event.as_ptr(), flags);
        if let Some(text) = text {
            CGEventKeyboardSetUnicodeString(event.as_ptr(), text.len(), text.as_ptr());
        }
        CGEventPostToPid(pid, event.as_ptr());
    }
}

const HID_SYSTEM_STATE: i32 = 1;
const MOUSE_MOVED: u32 = 5;
const LEFT_MOUSE_DOWN: u32 = 1;
const LEFT_MOUSE_UP: u32 = 2;
const RIGHT_MOUSE_DOWN: u32 = 3;
const RIGHT_MOUSE_UP: u32 = 4;
const LEFT_MOUSE_DRAGGED: u32 = 6;
const OTHER_MOUSE_DOWN: u32 = 25;
const OTHER_MOUSE_UP: u32 = 26;
const MOUSE_BUTTON_LEFT: u32 = 0;
const MOUSE_BUTTON_RIGHT: u32 = 1;
const MOUSE_BUTTON_CENTER: u32 = 2;
const FIELD_CLICK_STATE: u32 = 1;
const FIELD_BUTTON_NUMBER: u32 = 3;
const FIELD_MOUSE_DELTA_X: u32 = 4;
const FIELD_MOUSE_DELTA_Y: u32 = 5;
const FIELD_SUBTYPE: u32 = 7;
const FIELD_TARGET_PID: u32 = 40;
const FIELD_WINDOW_NUMBER: u32 = 51;
const FIELD_CLICK_GROUP: u32 = 58;
const FIELD_WINDOW_UNDER_POINTER: u32 = 91;
const FIELD_WINDOW_THAT_CAN_HANDLE: u32 = 92;
const SUBTYPE_TOUCH: i64 = 3;
const SCROLL_PIXELS: u32 = 0;
const SCROLL_AXES: u32 = 2;
const PRIMER_SETTLE: Duration = Duration::from_millis(4);
const PRESS_HOLD: Duration = Duration::from_millis(8);
const CLICK_GAP: Duration = Duration::from_millis(80);
const DRAG_STEPS: usize = 12;
const DRAG_STEP_DELAY: Duration = Duration::from_millis(8);

static GESTURES: AtomicI64 = AtomicI64::new(0);

const fn mouse_kinds(button: Button) -> (u32, u32, u32) {
    match button {
        Button::Left => (LEFT_MOUSE_DOWN, LEFT_MOUSE_UP, MOUSE_BUTTON_LEFT),
        Button::Right => (RIGHT_MOUSE_DOWN, RIGHT_MOUSE_UP, MOUSE_BUTTON_RIGHT),
        Button::Middle => (OTHER_MOUSE_DOWN, OTHER_MOUSE_UP, MOUSE_BUTTON_CENTER),
    }
}

struct Gesture {
    pid: i32,
    window: Option<u32>,
    group: i64,
}

impl Gesture {
    fn new(pid: i32, window: Option<u32>) -> Self {
        Self {
            pid,
            window,
            group: GESTURES.fetch_add(1, Ordering::Relaxed) + 1,
        }
    }

    fn stamp(&self, event: &Object) {
        unsafe {
            CGEventSetIntegerValueField(event.as_ptr(), FIELD_TARGET_PID, self.pid.into());
            if let Some(window) = self.window {
                CGEventSetIntegerValueField(event.as_ptr(), FIELD_WINDOW_NUMBER, window.into());
                CGEventSetIntegerValueField(event.as_ptr(), FIELD_CLICK_GROUP, self.group);
                CGEventSetIntegerValueField(
                    event.as_ptr(),
                    FIELD_WINDOW_UNDER_POINTER,
                    window.into(),
                );
                CGEventSetIntegerValueField(
                    event.as_ptr(),
                    FIELD_WINDOW_THAT_CAN_HANDLE,
                    window.into(),
                );
            }
        }
    }

    fn post(&self, event: Option<Object>) {
        let Some(event) = event else {
            return;
        };
        self.stamp(&event);
        unsafe { CGEventPostToPid(self.pid, event.as_ptr()) };
    }

    fn mouse_with_delta(
        &self,
        kind: u32,
        at: (f64, f64),
        button: u32,
        clicks: u32,
        flags: u64,
        delta: Option<(i64, i64)>,
    ) {
        let source = unsafe { Object::from_create_rule(CGEventSourceCreate(HID_SYSTEM_STATE)) };
        let source_pointer = source.as_ref().map_or(ptr::null(), Object::as_ptr);
        let event = unsafe {
            Object::from_create_rule(CGEventCreateMouseEvent(
                source_pointer,
                kind,
                CGPoint { x: at.0, y: at.1 },
                button,
            ))
        };
        drop(source);
        if let Some(event) = &event {
            unsafe {
                if flags != 0 {
                    CGEventSetFlags(event.as_ptr(), flags);
                }
                CGEventSetIntegerValueField(event.as_ptr(), FIELD_CLICK_STATE, clicks.into());
                CGEventSetIntegerValueField(event.as_ptr(), FIELD_BUTTON_NUMBER, button.into());
                if let Some((dx, dy)) = delta {
                    CGEventSetIntegerValueField(event.as_ptr(), FIELD_MOUSE_DELTA_X, dx);
                    CGEventSetIntegerValueField(event.as_ptr(), FIELD_MOUSE_DELTA_Y, dy);
                }
                CGEventSetIntegerValueField(event.as_ptr(), FIELD_SUBTYPE, SUBTYPE_TOUCH);
            }
        }
        self.post(event);
    }

    fn mouse(&self, kind: u32, at: (f64, f64), button: u32, clicks: u32, flags: u64) {
        self.mouse_with_delta(kind, at, button, clicks, flags, None);
    }

    fn prime(&self, at: (f64, f64), button: u32) {
        self.mouse(MOUSE_MOVED, at, button, 0, 0);
        thread::sleep(PRIMER_SETTLE);
    }
}

pub fn click_with(
    pid: i32,
    window: Option<u32>,
    at: (f64, f64),
    button: Button,
    count: u32,
    flags: u64,
    duration: Option<Duration>,
) {
    let (down, up, number) = mouse_kinds(button);
    let hold = duration.unwrap_or(PRESS_HOLD);
    let gesture = Gesture::new(pid, window);
    gesture.prime(at, number);
    for clicks in 1..=count.max(1) {
        gesture.mouse(down, at, number, clicks, flags);
        thread::sleep(hold);
        gesture.mouse(up, at, number, clicks, flags);
        if clicks < count {
            thread::sleep(CLICK_GAP);
        }
    }
}

pub fn press_key_for(pid: i32, code: u16, flags: u64, duration: Duration) {
    post_key(pid, code, flags, true, None);
    if !duration.is_zero() {
        thread::sleep(duration);
    }
    post_key(pid, code, flags, false, None);
}

pub fn drag(pid: i32, window: Option<u32>, from: (f64, f64), to: (f64, f64)) {
    let (down, up, number) = mouse_kinds(Button::Left);
    let gesture = Gesture::new(pid, window);
    gesture.prime(from, number);
    gesture.mouse(down, from, number, 1, 0);
    thread::sleep(PRESS_HOLD);
    let mut prev = from;
    for step in 1..=DRAG_STEPS {
        let t = step as f64 / DRAG_STEPS as f64;
        let next = (from.0 + (to.0 - from.0) * t, from.1 + (to.1 - from.1) * t);
        let dx = (next.0 - prev.0).round() as i64;
        let dy = (next.1 - prev.1).round() as i64;
        gesture.mouse_with_delta(LEFT_MOUSE_DRAGGED, next, number, 1, 0, Some((dx, dy)));
        prev = next;
        thread::sleep(DRAG_STEP_DELAY);
    }
    gesture.mouse(up, to, number, 1, 0);
}

pub fn scroll(pid: i32, window: Option<u32>, at: (f64, f64), horizontal: i32, vertical: i32) {
    let gesture = Gesture::new(pid, window);
    gesture.prime(at, MOUSE_BUTTON_LEFT);
    let source = unsafe { Object::from_create_rule(CGEventSourceCreate(HID_SYSTEM_STATE)) };
    let source_pointer = source.as_ref().map_or(ptr::null(), Object::as_ptr);
    let event = unsafe {
        Object::from_create_rule(CGEventCreateScrollWheelEvent(
            source_pointer,
            SCROLL_PIXELS,
            SCROLL_AXES,
            vertical,
            horizontal,
        ))
    };
    drop(source);
    if let Some(event) = &event {
        unsafe { CGEventSetLocation(event.as_ptr(), CGPoint { x: at.0, y: at.1 }) };
    }
    gesture.post(event);
}

pub fn screenshot_window_id(id: u32, max_b64: usize) -> Result<Option<Vec<u8>>, String> {
    const INCLUDING_WINDOW: u32 = 1 << 3;
    const BOUNDS_IGNORE_FRAMING: u32 = 1 << 0;
    const NOMINAL_RESOLUTION: u32 = 1 << 4;
    if !unsafe { CGPreflightScreenCaptureAccess() } {
        return Err(
            "screenshots need Screen Recording permission; the state above stands without one"
                .into(),
        );
    }
    let null = CGRect {
        x: f64::INFINITY,
        y: f64::INFINITY,
        width: 0.0,
        height: 0.0,
    };
    let image = unsafe {
        Object::from_create_rule(CGWindowListCreateImage(
            null,
            INCLUDING_WINDOW,
            id,
            BOUNDS_IGNORE_FRAMING | NOMINAL_RESOLUTION,
        ))
    };
    let image = image.ok_or("the window could not be captured")?;
    let max_raw = (max_b64 / 4) * 3;
    Ok([0.8, 0.5, 0.3]
        .into_iter()
        .filter_map(|quality| jpeg(&image, quality))
        .find(|bytes| bytes.len() <= max_raw))
}

pub fn encode_bgra_jpeg(
    bgra: &[u8],
    width: usize,
    height: usize,
    bytes_per_row: usize,
    qualities: &[f64],
    max_b64: usize,
) -> Option<Vec<u8>> {
    const BITMAP_INFO_BGRA: u32 = (2 << 12) | 2;
    let space = unsafe { Object::from_create_rule(CGColorSpaceCreateDeviceRGB()) }?;
    let provider = unsafe {
        Object::from_create_rule(CGDataProviderCreateWithData(
            ptr::null_mut(),
            bgra.as_ptr().cast(),
            bgra.len(),
            None,
        ))
    }?;
    let image = unsafe {
        Object::from_create_rule(CGImageCreate(
            width,
            height,
            8,
            32,
            bytes_per_row,
            space.as_ptr(),
            BITMAP_INFO_BGRA,
            provider.as_ptr(),
            ptr::null(),
            false,
            0,
        ))
    }?;
    let max_raw = (max_b64 / 4) * 3;
    qualities
        .iter()
        .filter_map(|&quality| jpeg(&image, quality))
        .find(|bytes| bytes.len() <= max_raw)
}

fn jpeg(image: &Object, quality: f64) -> Option<Vec<u8>> {
    let data = Object::mutable_data()?;
    let kind = Object::string("public.jpeg");
    let destination = unsafe {
        Object::from_create_rule(CGImageDestinationCreateWithData(
            data.as_ptr(),
            kind.as_ptr(),
            1,
            ptr::null(),
        ))
    }?;
    let key = unsafe { Object::from_get_rule(kCGImageDestinationLossyCompressionQuality) }
        .expect("kCGImageDestinationLossyCompressionQuality is a constant string");
    let options = Object::dictionary(&[(&key, &Object::number(quality))]);
    unsafe { CGImageDestinationAddImage(destination.as_ptr(), image.as_ptr(), options.as_ptr()) };
    if !unsafe { CGImageDestinationFinalize(destination.as_ptr()) } {
        return None;
    }
    Some(data.data_bytes())
}

pub fn processes() -> Vec<(i32, String)> {
    let mut pids = vec![0i32; 8192];
    let count =
        unsafe { libc::proc_listallpids(pids.as_mut_ptr().cast(), (pids.len() * 4) as i32) };
    pids.truncate(count.max(0) as usize);
    pids.into_iter()
        .filter(|&pid| pid > 0)
        .filter_map(|pid| {
            let mut buffer = vec![0u8; 4096];
            let length =
                unsafe { libc::proc_pidpath(pid, buffer.as_mut_ptr().cast(), buffer.len() as u32) };
            (length > 0).then(|| {
                (
                    pid,
                    String::from_utf8_lossy(&buffer[..length as usize]).into_owned(),
                )
            })
        })
        .collect()
}

pub fn bundle_info(path: &str) -> (String, String, bool) {
    let stem = path
        .rsplit('/')
        .next()
        .unwrap_or(path)
        .trim_end_matches(".app")
        .to_owned();
    let url = unsafe {
        Object::from_create_rule(CFURLCreateFromFileSystemRepresentation(
            ptr::null(),
            path.as_ptr(),
            path.len() as isize,
            true,
        ))
    };
    let Some(url) = url else {
        return (String::new(), stem, false);
    };
    let Some(bundle) =
        (unsafe { Object::from_create_rule(CFBundleCreate(ptr::null(), url.as_ptr())) })
    else {
        return (String::new(), stem, false);
    };
    let value = |object: Reference| unsafe { Object::from_get_rule(object) };
    let string = |object: Reference| value(object).and_then(|value| value.text());
    let key = |name: &str| {
        let name = Object::string(name);
        unsafe { CFBundleGetValueForInfoDictionaryKey(bundle.as_ptr(), name.as_ptr()) }
    };
    let truthy = |object: Reference| {
        value(object).is_some_and(|value| {
            value
                .boolean()
                .or_else(|| value.is_string().then(|| value.text_equals("1")))
                .or_else(|| value.integer().map(|n| n != 0))
                .unwrap_or(false)
        })
    };
    let id = string(unsafe { CFBundleGetIdentifier(bundle.as_ptr()) }).unwrap_or_default();
    let name = string(key("CFBundleDisplayName"))
        .or_else(|| string(key("CFBundleName")))
        .unwrap_or(stem);
    let background = truthy(key("LSUIElement")) || truthy(key("LSBackgroundOnly"));
    (id, name, background)
}

pub fn on_screen() -> Vec<i32> {
    const ON_SCREEN_ONLY: u32 = 1 << 0;
    const EXCLUDE_DESKTOP: u32 = 1 << 4;
    let windows = unsafe {
        Object::from_create_rule(CGWindowListCopyWindowInfo(
            ON_SCREEN_ONLY | EXCLUDE_DESKTOP,
            0,
        ))
    };
    let Some(windows) = windows else {
        return Vec::new();
    };
    let k_layer = Object::static_string("kCGWindowLayer");
    let k_pid = Object::static_string("kCGWindowOwnerPID");
    windows
        .array_values(4096)
        .into_iter()
        .filter(|window| window.dictionary_value(&k_layer).and_then(|v| v.integer()) == Some(0))
        .filter_map(|window| {
            window
                .dictionary_value(&k_pid)
                .and_then(|v| v.integer())
                .map(|pid| pid as i32)
        })
        .collect()
}

pub fn pid_alive(pid: i64) -> bool {
    if pid <= 0 {
        return false;
    }
    let alive = unsafe { libc::kill(pid as i32, 0) == 0 };
    if !alive {
        return false;
    }
    let mut buffer = [0u8; 4096];
    unsafe { libc::proc_pidpath(pid as i32, buffer.as_mut_ptr().cast(), buffer.len() as u32) > 0 }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct WindowSnapshot {
    pub frontmost: Option<(i64, u32)>,
    pub target: Option<(u32, (f64, f64, f64, f64))>,
}

pub fn focus_app(pid: i64) {
    let Some(app) = Element::application(pid as i32) else {
        return;
    };
    let attr = Object::static_string("AXFrontmost");
    unsafe {
        let _ = AXUIElementSetAttributeValue(app.0.as_ptr(), attr.as_ptr(), kCFBooleanTrue);
    }
}

pub fn window_snapshot(target_pid: i64) -> WindowSnapshot {
    const ON_SCREEN_ONLY: u32 = 1 << 0;
    const EXCLUDE_DESKTOP: u32 = 1 << 4;
    let windows = unsafe {
        Object::from_create_rule(CGWindowListCopyWindowInfo(
            ON_SCREEN_ONLY | EXCLUDE_DESKTOP,
            0,
        ))
    };
    let Some(windows) = windows else {
        return WindowSnapshot::default();
    };
    let k_layer = Object::static_string("kCGWindowLayer");
    let k_pid = Object::static_string("kCGWindowOwnerPID");
    let k_num = Object::static_string("kCGWindowNumber");
    let k_bounds = Object::static_string("kCGWindowBounds");
    let k_x = Object::static_string("X");
    let k_y = Object::static_string("Y");
    let k_w = Object::static_string("Width");
    let k_h = Object::static_string("Height");
    let mut frontmost = None;
    let mut fallback_frontmost = None;
    let mut target = None;
    let mut fallback_target = None;
    for entry in windows.array_values(512) {
        if entry.dictionary_value(&k_layer).and_then(|v| v.integer()) != Some(0) {
            continue;
        }
        let Some(owner_pid) = entry.dictionary_value(&k_pid).and_then(|v| v.integer()) else {
            continue;
        };
        let Some(win_num) = entry
            .dictionary_value(&k_num)
            .and_then(|v| v.integer())
            .and_then(|n| u32::try_from(n).ok())
            .filter(|&n| n != 0)
        else {
            continue;
        };
        let Some(bounds) = entry.dictionary_value(&k_bounds) else {
            continue;
        };
        let (Some(x), Some(y), Some(w), Some(h)) = (
            bounds.dictionary_value(&k_x).and_then(|v| v.float()),
            bounds.dictionary_value(&k_y).and_then(|v| v.float()),
            bounds.dictionary_value(&k_w).and_then(|v| v.float()),
            bounds.dictionary_value(&k_h).and_then(|v| v.float()),
        ) else {
            continue;
        };
        if w < 1.0 || h < 1.0 {
            continue;
        }
        if w <= 160.0 && h <= 36.0 {
            if fallback_frontmost.is_none() {
                fallback_frontmost = Some((owner_pid, win_num));
            }
            if fallback_target.is_none() && owner_pid == target_pid {
                fallback_target = Some((win_num, (x, y, w, h)));
            }
            continue;
        }
        if frontmost.is_none() {
            frontmost = Some((owner_pid, win_num));
        }
        if target.is_none() && owner_pid == target_pid {
            target = Some((win_num, (x, y, w, h)));
        }
        if frontmost.is_some() && target.is_some() {
            break;
        }
    }
    WindowSnapshot {
        frontmost: frontmost.or(fallback_frontmost),
        target: target.or(fallback_target),
    }
}

#[derive(Clone, Debug)]
pub struct WindowInfo {
    pub window_id: u32,
    pub pid: i64,
    pub owner_name: String,
    pub title: String,
    pub frame: (f64, f64, f64, f64),
}

pub fn list_windows_cg(wanted_pid: Option<i64>) -> Vec<WindowInfo> {
    const ON_SCREEN_ONLY: u32 = 1 << 0;
    const EXCLUDE_DESKTOP: u32 = 1 << 4;
    let windows = unsafe {
        Object::from_create_rule(CGWindowListCopyWindowInfo(
            ON_SCREEN_ONLY | EXCLUDE_DESKTOP,
            0,
        ))
    };
    let Some(windows) = windows else {
        return Vec::new();
    };
    let k_layer = Object::static_string("kCGWindowLayer");
    let k_pid = Object::static_string("kCGWindowOwnerPID");
    let k_num = Object::static_string("kCGWindowNumber");
    let k_owner = Object::static_string("kCGWindowOwnerName");
    let k_name = Object::static_string("kCGWindowName");
    let k_bounds = Object::static_string("kCGWindowBounds");
    let k_x = Object::static_string("X");
    let k_y = Object::static_string("Y");
    let k_w = Object::static_string("Width");
    let k_h = Object::static_string("Height");
    let mut out = Vec::new();
    for entry in windows.array_values(512) {
        if entry.dictionary_value(&k_layer).and_then(|v| v.integer()) != Some(0) {
            continue;
        }
        let Some(pid) = entry.dictionary_value(&k_pid).and_then(|v| v.integer()) else {
            continue;
        };
        if let Some(wanted) = wanted_pid
            && pid != wanted
        {
            continue;
        }
        let Some(window_id) = entry
            .dictionary_value(&k_num)
            .and_then(|v| v.integer())
            .and_then(|n| u32::try_from(n).ok())
            .filter(|&n| n != 0)
        else {
            continue;
        };
        let Some(bounds) = entry.dictionary_value(&k_bounds) else {
            continue;
        };
        let (Some(x), Some(y), Some(w), Some(h)) = (
            bounds.dictionary_value(&k_x).and_then(|v| v.float()),
            bounds.dictionary_value(&k_y).and_then(|v| v.float()),
            bounds.dictionary_value(&k_w).and_then(|v| v.float()),
            bounds.dictionary_value(&k_h).and_then(|v| v.float()),
        ) else {
            continue;
        };
        if w < 1.0 || h < 1.0 || (w <= 160.0 && h <= 36.0) {
            continue;
        }
        let owner_name = entry
            .dictionary_value(&k_owner)
            .and_then(|v| v.text())
            .unwrap_or_default();
        let title = entry
            .dictionary_value(&k_name)
            .and_then(|v| v.text())
            .unwrap_or_default();
        out.push(WindowInfo {
            window_id,
            pid,
            owner_name,
            title,
            frame: (x, y, w, h),
        });
    }
    out
}
