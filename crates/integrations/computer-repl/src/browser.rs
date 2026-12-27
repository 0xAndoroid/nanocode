use nanocode_sync::Atom;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    io::{self, BufRead, BufReader, Read, Write},
    os::unix::{
        fs::DirBuilderExt as _,
        fs::PermissionsExt as _,
        net::{UnixListener, UnixStream},
    },
    path::{Path, PathBuf},
    sync::Arc,
    thread,
    time::Duration,
};

pub const HOST_NAME: &str = "xyz.nanocode.browser";
pub const EXTENSION_ID: &str = "hifgmffkihloigeaannkmimoglgminee";
const MANIFEST: &str = include_str!("browser/manifest.json");
const BACKGROUND: &str = include_str!("browser/background.js");
const HELLO_TIMEOUT: Duration = Duration::from_millis(1500);
const REPL: &str = include_str!("browser/repl.mjs");

#[cfg(target_os = "macos")]
const BROWSERS: &[(&str, &str)] = &[
    ("Chrome", "Library/Application Support/Google/Chrome"),
    (
        "Chrome Beta",
        "Library/Application Support/Google/Chrome Beta",
    ),
    (
        "Chrome Canary",
        "Library/Application Support/Google/Chrome Canary",
    ),
    (
        "Chrome for Testing",
        "Library/Application Support/Google/Chrome for Testing",
    ),
    ("Chromium", "Library/Application Support/Chromium"),
    ("Edge", "Library/Application Support/Microsoft Edge"),
    (
        "Brave",
        "Library/Application Support/BraveSoftware/Brave-Browser",
    ),
    ("Arc", "Library/Application Support/Arc/User Data"),
    ("Vivaldi", "Library/Application Support/Vivaldi"),
];

#[cfg(not(target_os = "macos"))]
const BROWSERS: &[(&str, &str)] = &[
    ("Chrome", ".config/google-chrome"),
    ("Chrome Beta", ".config/google-chrome-beta"),
    ("Chrome for Testing", ".config/google-chrome-for-testing"),
    ("Chromium", ".config/chromium"),
    ("Edge", ".config/microsoft-edge"),
    ("Brave", ".config/BraveSoftware/Brave-Browser"),
    ("Vivaldi", ".config/vivaldi"),
];

#[derive(Clone, Debug)]
pub struct Browser {
    pub name: String,
    pub root: PathBuf,
}

impl Browser {
    pub fn host_manifest(&self) -> PathBuf {
        let root = self.root.clone();
        #[cfg(target_os = "macos")]
        let root = if self.name == "Brave"
            && let Some(support) = root.parent().and_then(Path::parent)
        {
            support.join("Google/Chrome")
        } else {
            root
        };
        root.join("NativeMessagingHosts")
            .join(format!("{HOST_NAME}.json"))
    }

    pub fn extension_loaded(&self) -> bool {
        let Ok(entries) = fs::read_dir(&self.root) else {
            return false;
        };
        entries.flatten().any(|entry| {
            let profile = entry.path();
            ["Secure Preferences", "Preferences"].iter().any(|file| {
                fs::read(profile.join(file))
                    .ok()
                    .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
                    .is_some_and(|preferences| {
                        preferences["extensions"]["settings"][EXTENSION_ID].is_object()
                    })
            }) || extension_state_mentions(&profile)
        })
    }
}

fn extension_state_mentions(profile: &Path) -> bool {
    let Ok(files) = fs::read_dir(profile.join("Extension State")) else {
        return false;
    };
    files.flatten().any(|file| {
        fs::read(file.path()).is_ok_and(|bytes| {
            bytes
                .windows(EXTENSION_ID.len())
                .any(|window| window == EXTENSION_ID.as_bytes())
        })
    })
}

pub fn browsers(home: &Path) -> Vec<Browser> {
    BROWSERS
        .iter()
        .map(|(name, path)| Browser {
            name: (*name).to_owned(),
            root: home.join(path),
        })
        .filter(|browser| browser.root.is_dir())
        .collect()
}

pub fn browser(home: &Path, name: &str) -> io::Result<Browser> {
    if Path::new(name).is_absolute() {
        return Ok(Browser {
            name: name.to_owned(),
            root: PathBuf::from(name),
        });
    }
    BROWSERS
        .iter()
        .find(|(known, _)| known.eq_ignore_ascii_case(name))
        .map(|(known, path)| Browser {
            name: (*known).to_owned(),
            root: home.join(path),
        })
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                format!(
                    "unknown browser {name:?}; use one of {} or an absolute Chromium user data directory",
                    BROWSERS
                        .iter()
                        .map(|(known, _)| *known)
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            )
        })
}

pub fn extension_dir(state: &Path) -> PathBuf {
    state.join("extension")
}

pub fn provider(state: &Path) -> PathBuf {
    state.join("browser.mjs")
}

fn launcher_path(state: &Path) -> PathBuf {
    state.join("browser-host")
}

fn quote(text: &str) -> String {
    format!("'{}'", text.replace('\'', "'\\''"))
}

fn write_mode(path: &Path, bytes: &[u8], mode: u32) -> io::Result<()> {
    let temporary = path.with_extension("tmp");
    fs::write(&temporary, bytes)?;
    fs::set_permissions(&temporary, fs::Permissions::from_mode(mode))?;
    fs::rename(temporary, path)
}

pub fn install(
    state: &Path,
    program: &Path,
    arguments: &[&str],
    browsers: &[Browser],
) -> io::Result<PathBuf> {
    fs::create_dir_all(state)?;
    let extension = extension_dir(state);
    fs::create_dir_all(&extension)?;
    write_mode(&extension.join("manifest.json"), MANIFEST.as_bytes(), 0o644)?;
    write_mode(
        &extension.join("background.js"),
        BACKGROUND.as_bytes(),
        0o644,
    )?;
    write_mode(&provider(state), REPL.as_bytes(), 0o600)?;
    let program = program
        .to_str()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "program path is not UTF-8"))?;
    let mut script = format!("#!/bin/sh\nexec {}", quote(program));
    for argument in arguments {
        script.push(' ');
        script.push_str(&quote(argument));
    }
    script.push_str(" \"$@\"\n");
    let launcher = launcher_path(state);
    write_mode(&launcher, script.as_bytes(), 0o755)?;
    let manifest = serde_json::to_vec_pretty(&json!({
        "name": HOST_NAME,
        "description": "nanocode computer use: connects the nanocode extension to cua_repl",
        "path": launcher,
        "type": "stdio",
        "allowed_origins": [format!("chrome-extension://{EXTENSION_ID}/")],
    }))?;
    for browser in browsers {
        let path = browser.host_manifest();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        write_mode(&path, &manifest, 0o644)?;
    }
    Ok(extension)
}

pub fn uninstall(state: &Path, browsers: &[Browser]) -> io::Result<Vec<String>> {
    let launcher = launcher_path(state);
    let mut removed = Vec::new();
    for browser in browsers {
        let path = browser.host_manifest();
        let ours = fs::read(&path)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
            .is_some_and(|manifest| manifest["path"] == launcher.to_string_lossy().as_ref());
        if ours {
            fs::remove_file(&path)?;
            removed.push(browser.name.clone());
        }
    }
    let _ = fs::remove_file(launcher);
    let _ = fs::remove_file(provider(state));
    let extension = extension_dir(state);
    if extension.is_dir() {
        fs::remove_dir_all(extension)?;
    }
    Ok(removed)
}

fn read_frame(input: &mut impl Read) -> io::Result<Option<Vec<u8>>> {
    let mut length = [0; 4];
    match input.read_exact(&mut length) {
        Ok(()) => {}
        Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(error) => return Err(error),
    }
    let mut body = vec![0; u32::from_ne_bytes(length) as usize];
    input.read_exact(&mut body)?;
    Ok(Some(body))
}

fn write_frame(output: &mut impl Write, body: &[u8]) -> io::Result<()> {
    let length = u32::try_from(body.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "message too large"))?;
    output.write_all(&length.to_ne_bytes())?;
    output.write_all(body)?;
    output.flush()
}

type Clients = Arc<Atom<BTreeMap<u64, Arc<UnixStream>>>>;

pub fn host_dir(socket: &Path) -> PathBuf {
    socket.with_extension("d")
}

pub fn connected(socket: &Path) -> io::Result<Vec<Value>> {
    let entries = match fs::read_dir(host_dir(socket)) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        entries => entries?,
    };
    let mut browsers = Vec::new();
    for entry in entries {
        let path = entry?.path();
        if path.extension().is_none_or(|ext| ext != "sock") {
            continue;
        }
        let stream = match UnixStream::connect(&path) {
            Ok(stream) => stream,
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::ConnectionRefused | io::ErrorKind::NotFound
                ) =>
            {
                continue;
            }
            Err(error) => return Err(error),
        };
        stream.set_read_timeout(Some(HELLO_TIMEOUT))?;
        let mut line = String::new();
        BufReader::new(stream).read_line(&mut line)?;
        browsers.push(serde_json::from_str(&line)?);
    }
    Ok(browsers)
}

fn send(message: &Value) -> io::Result<()> {
    write_frame(&mut io::stdout().lock(), &serde_json::to_vec(message)?)
}

fn client(id: u64, stream: &UnixStream, hello: &[u8]) -> io::Result<()> {
    let mut writer = stream;
    writer.write_all(hello)?;
    writer.write_all(b"\n")?;
    for line in BufReader::new(stream).lines() {
        let mut message: Value = serde_json::from_str(&line?)?;
        if message["type"] != "call" {
            return Err(io::Error::other("expected browser call"));
        }
        message["session"] = json!(id.to_string());
        message["id"] = json!([id, message["id"]]);
        send(&message)?;
    }
    Ok(())
}

fn accept(listener: UnixListener, hello: Vec<u8>, clients: Clients) -> io::Result<()> {
    let hello = Arc::new(hello);
    for (index, stream) in listener.incoming().enumerate() {
        let stream = Arc::new(stream?);
        stream.set_write_timeout(Some(HELLO_TIMEOUT))?;
        let id = u64::try_from(index).map_err(io::Error::other)?;
        let clients = Arc::clone(&clients);
        let hello = Arc::clone(&hello);
        thread::Builder::new().spawn(move || {
            clients.update(|all| all.insert(id, Arc::clone(&stream)));
            let result = client(id, &stream, &hello);
            clients.update(|all| all.remove(&id));
            send(&json!({"type":"session_ended", "session":id.to_string()}))?;
            result
        })?;
    }
    Ok(())
}

fn forward(body: &[u8], clients: &Clients) -> io::Result<()> {
    let mut reply: Value = serde_json::from_slice(body)?;
    let Some(id) = reply["id"][0].as_u64() else {
        return Err(io::Error::other("missing browser client id"));
    };
    if let Some(stream) = clients.read(|all| all.get(&id).cloned()) {
        reply["id"] = reply["id"][1].take();
        let mut writer = &*stream;
        let mut bytes = serde_json::to_vec(&reply)?;
        bytes.push(b'\n');
        if writer.write_all(&bytes).is_err() {
            stream.shutdown(std::net::Shutdown::Both).ok();
        }
    }
    Ok(())
}

pub fn serve_host(socket: &Path) -> io::Result<()> {
    let mut input = io::stdin().lock();
    send(&json!({"type":"hello"}))?;
    let Some(hello) = read_frame(&mut input)? else {
        return Ok(());
    };
    if serde_json::from_slice::<Value>(&hello)?["type"] != "hello" {
        return Err(io::Error::other("expected browser hello"));
    }
    let dir = host_dir(socket);
    fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(&dir)?;
    let path = dir.join(format!("{}.sock", std::process::id()));
    if path.exists() {
        fs::remove_file(&path)?;
    }
    let listener = UnixListener::bind(&path)?;
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600))?;
    let clients = Clients::default();
    let shared = Arc::clone(&clients);
    thread::Builder::new().spawn(move || accept(listener, hello, shared))?;
    let result = (|| {
        while let Some(body) = read_frame(&mut input)? {
            forward(&body, &clients)?;
        }
        Ok(())
    })();
    fs::remove_file(path)?;
    result
}
