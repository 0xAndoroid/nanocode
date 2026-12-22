pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

pub fn context() -> Result<std::sync::Arc<nanocode_home::SessionContext>> {
    Ok(std::sync::Arc::new(
        nanocode_home::SessionContext::from_process_env(
            nanocode_home::AgentHome::from_env()?
                .nanocode_home()
                .to_path_buf(),
            nanocode_home::SessionSettings::default(),
            nanocode_home::shell::chosen().map_or(
                nanocode_home::SessionShell::Disabled,
                nanocode_home::SessionShell::Bundled,
            ),
            Some(std::sync::Arc::new(|_, _| Ok(()))),
        ),
    ))
}

pub fn main(run: impl Future<Output = Result<()>>) {
    let outcome = nanocode_executor::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|error| error.into())
        .and_then(|runtime| runtime.block_on(run));
    if let Err(error) = outcome {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
