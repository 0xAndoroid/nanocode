pub fn apply() -> Result<(), String> {
    for name in ["NANOCODE_CELL_MEMORY", "NANOCODE_CELL_INTERRUPT_CHECKS"] {
        if std::env::var_os(name).is_some() {
            return Err(format!(
                "{name} is a JavaScript cell setting unsupported by Python"
            ));
        }
    }
    Ok(())
}
