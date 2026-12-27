#![cfg(not(target_family = "wasm"))]

pub mod ax_diff;
mod backend;
#[cfg(unix)]
mod browser_repl;
#[cfg(target_os = "macos")]
pub mod bundle;
#[cfg(target_os = "macos")]
pub mod embedded;
mod keys;
#[cfg(target_os = "macos")]
mod macos;
mod policy;
pub mod session;
pub mod stream;
mod tools;
pub mod transceiver;
pub mod usage;
#[cfg(target_os = "macos")]
mod worker;

pub use backend::{App, Button, Direction};
pub use keys::{Chord, Key, Modifiers};
#[cfg(unix)]
pub use nanocode_computer_repl::browser;
pub use nanocode_computer_repl::{browser_socket, embedded_driver};
pub use policy::{AppIdentity, Leases, Policy, SENSITIVE, app_key, sensitive};
pub use session::{LiveHud, LiveSnapshot, LiveStep};
pub use stream::{DesktopMode, check_deadline, step_line};
pub use tools::{ComputerConfig, ComputerTools, DesktopTool};
