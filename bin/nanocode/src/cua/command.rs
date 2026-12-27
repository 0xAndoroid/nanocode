use super::*;

#[inline(never)]
pub(super) fn cua(
    args: CuaArgs,
    state: PathBuf,
) -> nanocode_sync::future::LocalBoxFuture<'static, Result<()>> {
    Box::pin(async move {
        let home = home()?;
        match args.command {
            CuaCommand::Install {
                browser: names,
                skip_driver,
            } => {
                if !skip_driver && cfg!(target_os = "macos") {
                    #[cfg(target_os = "macos")]
                    {
                        let driver = embedded_driver()?;
                        run(Command::new(&driver).arg("install-app").arg(&driver))?;
                        run(Command::new(driver).arg("request-permissions"))?;
                    }
                } else if !skip_driver {
                    return Err(
                        "Native TURBO desktop control currently requires macOS ScreenCaptureKit."
                            .into(),
                    );
                }
                let browsers = selected(&home, &names)?;
                if browsers.is_empty() {
                    println!(
                        "No Chromium browser found; pass --browser NAME or a user data directory"
                    );
                    return Ok(());
                }
                let extension = browser::install(
                    &state,
                    &std::env::current_exe()?,
                    &["cua", "browser-host"],
                    &browsers,
                )?;
                for browser in &browsers {
                    println!(
                        "{}: native host {} — extension {}",
                        browser.name,
                        browser.host_manifest().display(),
                        if browser.extension_loaded() {
                            "loaded"
                        } else {
                            "not loaded yet"
                        }
                    );
                }
                if browsers.iter().any(browser::Browser::extension_loaded) {
                    println!(
                        "Reload the nanocode extension in chrome://extensions to apply updates."
                    );
                }
                if browsers.iter().any(|browser| !browser.extension_loaded()) {
                    println!(
                        "
Load the nanocode extension once in each browser: open chrome://extensions, turn on Developer mode, choose Load unpacked and pick
  {}
Its ID is {}.",
                        extension.display(),
                        browser::EXTENSION_ID
                    );
                }
            }
            CuaCommand::Uninstall { browser: names } => {
                let browsers = selected(&home, &names)?;
                let removed = browser::uninstall(&state, &browsers)?;
                println!(
                    "Removed the nanocode native host from {}; remove the nanocode extension from chrome://extensions",
                    if removed.is_empty() {
                        "no browser".to_owned()
                    } else {
                        removed.join(", ")
                    }
                );
            }
            CuaCommand::Status => {
                match nanocode_computer_repl::embedded_driver() {
                    Some(path) => println!("cua-driver: {}", path.display()),
                    None => println!("cua-driver: in-process macOS ScreenCaptureKit"),
                }
                #[cfg(target_os = "macos")]
                if let Ok(driver) = embedded_driver() {
                    let _ = run(Command::new(driver).arg("permissions"));
                }
                for browser in browser::browsers(&home) {
                    println!(
                        "{}: native host {}, extension {}",
                        browser.name,
                        if browser.host_manifest().is_file() {
                            "installed"
                        } else {
                            "missing"
                        },
                        if browser.extension_loaded() {
                            "loaded"
                        } else {
                            "not loaded"
                        }
                    );
                }
                let socket = browser_socket(&home);
                println!("browser hosts: {}", browser::host_dir(&socket).display());
                for host in browser::connected(&socket)? {
                    println!(
                        "connected: {} (extension {})",
                        host["browser"]["name"].as_str().unwrap_or("unknown"),
                        host["extension"].as_str().unwrap_or("unknown"),
                    );
                }
            }
            #[cfg(target_os = "macos")]
            CuaCommand::DriverMcp => nanocode_computer::embedded::serve_stdio().await?,
            CuaCommand::BrowserHost { .. } => {
                let socket = browser_socket(&home);
                nanocode_platform::spawn_blocking(move || browser::serve_host(&socket)).await??;
            }
        }
        Ok(())
    })
}
