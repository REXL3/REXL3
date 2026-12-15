//! `rexl3-quant allocate|plan|recipe|presets|refine`: the advanced module's commands, run by `rexl3-sage` (crate
//! `gb-sage`). This crate does not depend on that one; the command is handed to the `rexl3-sage` binary beside this one
//! (or `REXL3_SAGE`, or on `PATH`), and when it is not built the user is told how to build it.

use std::path::PathBuf;
use std::process::ExitCode;

/// The commands handed over.
pub const COMMANDS: &[&str] = &["allocate", "plan", "recipe", "presets", "refine"];

pub const NOT_BUILT: &str = "this command is part of the advanced quantization module (rexl3-sage), which is not built.\n\
build it with: cargo build --release -p gb-sage --bin rexl3-sage\n\
(it is placed beside rexl3-quant; or set REXL3_SAGE to its path)";

fn find() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("REXL3_SAGE") {
        return Some(PathBuf::from(p)).filter(|p| p.exists());
    }
    if let Some(dir) = std::env::current_exe().ok().and_then(|e| e.parent().map(PathBuf::from)) {
        let p = dir.join("rexl3-sage");
        if p.exists() {
            return Some(p);
        }
    }
    std::env::var_os("PATH").and_then(|path| std::env::split_paths(&path).map(|d| d.join("rexl3-sage")).find(|p| p.exists()))
}

pub fn command(cmd: &str, argv: impl Iterator<Item = String>) -> ExitCode {
    let Some(bin) = find() else {
        eprintln!("error: {cmd}: {NOT_BUILT}");
        return ExitCode::from(4);
    };
    match std::process::Command::new(&bin).arg(cmd).args(argv).status() {
        Ok(s) => ExitCode::from(s.code().unwrap_or(1).clamp(0, 255) as u8),
        Err(e) => {
            eprintln!("error: {}: {e}", bin.display());
            ExitCode::FAILURE
        }
    }
}
