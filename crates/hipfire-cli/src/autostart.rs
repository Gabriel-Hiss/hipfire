// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! `hipfire autostart`: start a light serve when the user logs in to Windows.
//!
//! The entry is a value under the per-user `Run` key, which needs no
//! administrator rights and runs at that user's logon. It starts this
//! `hipfire.exe` as `serve --light --detach`, so the serve that comes up holds
//! no daemon and no GPU memory until the first request.

use anyhow::{bail, Result};
use clap::{Args, Subcommand};
use std::path::Path;

#[derive(Args, Debug)]
pub(crate) struct AutostartArgs {
    #[command(subcommand)]
    action: AutostartAction,
}

#[derive(Subcommand, Debug)]
#[cfg_attr(not(windows), allow(dead_code))]
enum AutostartAction {
    /// Start a light serve (`serve --light --detach`) at every Windows logon,
    /// with this hipfire executable.
    Enable {
        /// Model the serve loads on its first request (default:
        /// `serve.default_model`).
        #[arg(long)]
        model: Option<String>,
        /// Port to serve on (default: `serve.port`).
        #[arg(long)]
        port: Option<u16>,
    },
    /// Remove the logon entry. A running serve keeps running; `hipfire stop`
    /// stops it.
    Disable,
    /// Print the logon entry, if there is one.
    Status,
}

#[cfg(windows)]
const RUN_KEY: &str = r"HKCU\Software\Microsoft\Windows\CurrentVersion\Run";
#[cfg(windows)]
const RUN_VALUE: &str = "hipfire-serve";

pub(crate) fn autostart_command(args: AutostartArgs) -> Result<()> {
    #[cfg(windows)]
    {
        windows::run(args.action)
    }
    #[cfg(not(windows))]
    {
        let _ = args;
        bail!(
            "hipfire autostart registers a Windows logon entry; elsewhere run \
             `hipfire serve --light` from your service manager (for example a systemd user unit)"
        )
    }
}

/// The command line the logon entry runs.
#[cfg_attr(not(windows), allow(dead_code))]
fn logon_command(executable: &Path, model: Option<&str>, port: Option<u16>) -> Result<String> {
    let mut words = vec![
        quote_arg(&executable.display().to_string())?,
        "serve".to_owned(),
        "--light".to_owned(),
        "--detach".to_owned(),
    ];
    if let Some(model) = model {
        words.push("--model".to_owned());
        words.push(quote_arg(model)?);
    }
    if let Some(port) = port {
        words.push(port.to_string());
    }
    Ok(words.join(" "))
}

/// One argument for a Windows command line (`CommandLineToArgvW` rules).
/// Backslashes are literal except before a quote, so a quoted argument
/// doubles its trailing backslashes to keep its closing quote.
#[cfg_attr(not(windows), allow(dead_code))]
fn quote_arg(arg: &str) -> Result<String> {
    if arg.contains('"') {
        bail!("{arg:?} contains a double quote, which a logon command cannot carry");
    }
    if arg.is_empty() {
        return Ok("\"\"".to_owned());
    }
    if !arg.contains([' ', '\t']) {
        return Ok(arg.to_owned());
    }
    let trailing = arg.len() - arg.trim_end_matches('\\').len();
    Ok(format!("\"{arg}{}\"", "\\".repeat(trailing)))
}

#[cfg(windows)]
mod windows {
    use super::{logon_command, AutostartAction, RUN_KEY, RUN_VALUE};
    use anyhow::{bail, Context, Result};
    use std::process::Command;

    pub(super) fn run(action: AutostartAction) -> Result<()> {
        match action {
            AutostartAction::Enable { model, port } => {
                let executable =
                    std::env::current_exe().context("locating this hipfire executable")?;
                let command = logon_command(&executable, model.as_deref(), port)?;
                reg(&[
                    "add", RUN_KEY, "/v", RUN_VALUE, "/t", "REG_SZ", "/d", &command, "/f",
                ])?;
                println!("hipfire autostart enabled: at logon, {command}");
                Ok(())
            }
            AutostartAction::Disable => {
                if registered()?.is_none() {
                    println!("hipfire autostart is not enabled");
                    return Ok(());
                }
                reg(&["delete", RUN_KEY, "/v", RUN_VALUE, "/f"])?;
                println!("hipfire autostart disabled (a running serve keeps running)");
                Ok(())
            }
            AutostartAction::Status => {
                match registered()? {
                    Some(command) => println!("hipfire autostart enabled: at logon, {command}"),
                    None => println!("hipfire autostart is not enabled"),
                }
                Ok(())
            }
        }
    }

    /// The registered command, or `None` when the value does not exist.
    fn registered() -> Result<Option<String>> {
        let output = Command::new("reg")
            .args(["query", RUN_KEY, "/v", RUN_VALUE])
            .output()
            .context("running reg.exe")?;
        if !output.status.success() {
            return Ok(None);
        }
        let stdout = String::from_utf8_lossy(&output.stdout);
        Ok(stdout.lines().find_map(|line| {
            let rest = line.trim_start().strip_prefix(RUN_VALUE)?;
            let data = rest.trim_start().strip_prefix("REG_SZ")?;
            Some(data.trim().to_owned())
        }))
    }

    fn reg(args: &[&str]) -> Result<()> {
        let output = Command::new("reg")
            .args(args)
            .output()
            .context("running reg.exe")?;
        if !output.status.success() {
            bail!(
                "reg {} failed: {}",
                args[0],
                String::from_utf8_lossy(&output.stderr).trim()
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logon_command_quotes_paths_with_spaces_and_keeps_their_closing_quote() {
        let command = logon_command(
            Path::new(r"C:\Program Files\hipfire\hipfire.exe"),
            Some(r"C:\My Models\eg2 text\"),
            Some(11500),
        )
        .unwrap();
        assert_eq!(
            command,
            r#""C:\Program Files\hipfire\hipfire.exe" serve --light --detach --model "C:\My Models\eg2 text\\" 11500"#
        );
    }

    #[test]
    fn logon_command_without_options_is_a_bare_light_serve() {
        let command = logon_command(Path::new(r"C:\hipfire\hipfire.exe"), None, None).unwrap();
        assert_eq!(command, r"C:\hipfire\hipfire.exe serve --light --detach");
    }

    #[test]
    fn a_model_with_a_double_quote_is_refused() {
        assert!(logon_command(Path::new("hipfire.exe"), Some("a\"b"), None).is_err());
    }
}
