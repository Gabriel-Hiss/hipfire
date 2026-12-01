// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! `hipfire autostart`: a light serve that runs in the background beside the
//! main install, started at every Windows logon.
//!
//! The background serve has its own hipfire home, `<home>/autostart`: its own
//! `serve.pid`, `serve.log` and `config.toml`, and copies of `hipfire.exe` and
//! the daemon in `bin/`, so it runs while a serve of the main install runs and
//! never holds the build output open. It reads models from the main install's
//! models directory and listens on the main `serve.port` + 1 by default. Its
//! daemon reserves the GPU in a lock directory of its own (`HIPFIRE_LOCK_DIR`),
//! so it shares the card with the main install's daemon instead of failing
//! while that one holds it.
//!
//! The logon entry is a value under the per-user `Run` key (no administrator
//! rights) that runs `<home>\autostart\bin\hipfire-autostart.exe`, a GUI
//! program that runs `hipfire.exe autostart start` without opening a window.

use crate::Paths;
use anyhow::Result;
use clap::{Args, Subcommand};

#[derive(Args, Debug)]
pub(crate) struct AutostartArgs {
    #[command(subcommand)]
    action: AutostartAction,
}

#[derive(Subcommand, Debug)]
#[cfg_attr(not(windows), allow(dead_code))]
enum AutostartAction {
    /// Set up the background light serve with this hipfire, start it, and
    /// start it at every Windows logon. Run it again after a rebuild to update
    /// the copied binaries.
    Enable {
        /// Model the serve loads on its first request (default: the background
        /// home's `serve.default_model`).
        #[arg(long)]
        model: Option<String>,
        /// Port to serve on (default: the main `serve.port` + 1).
        #[arg(long)]
        port: Option<u16>,
    },
    /// Remove the logon entry and stop the background serve.
    Disable,
    /// Start the background serve now; the logon entry runs this.
    Start,
    /// Stop the background serve; the logon entry stays.
    Stop,
    /// Print the logon entry and whether the background serve runs.
    Status,
}

pub(crate) fn autostart_command(paths: &Paths, args: AutostartArgs) -> Result<()> {
    #[cfg(windows)]
    {
        windows::run(paths, args.action)
    }
    #[cfg(not(windows))]
    {
        let _ = (paths, args);
        anyhow::bail!(
            "hipfire autostart registers a Windows logon entry; elsewhere run \
             `hipfire serve --light` from your service manager (for example a systemd user unit)"
        )
    }
}

#[cfg(windows)]
mod windows {
    use super::AutostartAction;
    use crate::Paths;
    use anyhow::{anyhow, bail, Context, Result};
    use hipfire_config::ConfigPaths;
    use std::path::{Path, PathBuf};
    use std::process::Command;

    const RUN_KEY: &str = r"HKCU\Software\Microsoft\Windows\CurrentVersion\Run";
    const RUN_VALUE: &str = "hipfire-serve";
    /// Where Task Manager's "Startup apps" (and Settings > Apps > Startup)
    /// record a user's on/off switch for a `Run` value. The `Run` value stays
    /// when the switch is off, so an entry can look enabled and never start.
    const APPROVED_KEY: &str =
        r"HKCU\Software\Microsoft\Windows\CurrentVersion\Explorer\StartupApproved\Run";

    pub(super) fn run(paths: &Paths, action: AutostartAction) -> Result<()> {
        let background = background_paths(paths);
        match action {
            AutostartAction::Enable { model, port } => {
                stop_if_running(&background)?;
                let bin = background.root.join("bin");
                std::fs::create_dir_all(&bin)
                    .with_context(|| format!("creating {}", bin.display()))?;
                let executable =
                    std::env::current_exe().context("locating this hipfire executable")?;
                let launcher = executable.with_file_name("hipfire-autostart.exe");
                if !launcher.is_file() {
                    bail!(
                        "{} is missing; build it with `cargo build --release -p hipfire-cli`",
                        launcher.display()
                    );
                }
                let daemon = crate::find_daemon(paths).ok_or_else(|| {
                    anyhow!("no daemon binary for this install; build it or set HIPFIRE_DAEMON_BIN")
                })?;
                install_binary(&executable, &bin.join("hipfire.exe"))?;
                install_binary(&launcher, &bin.join("hipfire-autostart.exe"))?;
                install_binary(&daemon, &bin.join("daemon.exe"))?;
                let port = match port {
                    Some(port) => port,
                    None => main_port(paths)?,
                };
                crate::set_global_config(&background, "serve.port", &port.to_string())?;
                if let Some(model) = model {
                    crate::set_global_config(&background, "serve.default_model", &model)?;
                }
                let command = format!("\"{}\"", bin.join("hipfire-autostart.exe").display());
                reg(&[
                    "add", RUN_KEY, "/v", RUN_VALUE, "/t", "REG_SZ", "/d", &command, "/f",
                ])?;
                // Enabling also turns the Startup-apps switch back on: a value
                // left at "disabled" would keep the new entry from running.
                clear_startup_switch()?;
                println!("hipfire autostart enabled: at logon, {command}");
                start(&background)
            }
            AutostartAction::Disable => {
                if registered()?.is_some() {
                    reg(&["delete", RUN_KEY, "/v", RUN_VALUE, "/f"])?;
                    clear_startup_switch()?;
                    println!("hipfire autostart disabled");
                } else {
                    println!("hipfire autostart is not enabled");
                }
                stop_if_running(&background).map(drop)
            }
            AutostartAction::Start => start(&background),
            AutostartAction::Stop => {
                if !stop_if_running(&background)? {
                    println!("the background serve is not running");
                }
                Ok(())
            }
            AutostartAction::Status => {
                match registered()? {
                    Some(command) if startup_switched_off()? => println!(
                        "hipfire autostart registered but switched off in Windows Startup apps, \
                         so it does not run at logon ({command}); `hipfire autostart enable` \
                         switches it back on"
                    ),
                    Some(command) => println!("hipfire autostart enabled: at logon, {command}"),
                    None => println!("hipfire autostart is not enabled"),
                }
                match running(&background) {
                    Some(record) => println!(
                        "background serve running (PID {}, port {}, home {})",
                        record.pid,
                        record
                            .port
                            .map_or_else(|| "unknown".to_owned(), |port| port.to_string()),
                        background.root.display()
                    ),
                    None => println!(
                        "background serve not running (home {})",
                        background.root.display()
                    ),
                }
                Ok(())
            }
        }
    }

    /// The background serve's hipfire home, reading the main install's models.
    fn background_paths(paths: &Paths) -> Paths {
        let mut config = ConfigPaths::under(paths.root.join("autostart"));
        config.models = paths.models.clone();
        Paths::from_config(config)
    }

    /// The main install's `serve.port` + 1.
    fn main_port(paths: &Paths) -> Result<u16> {
        let (_, resolved) = crate::resolved_global(paths, true)?;
        let port = crate::config_u64(&resolved, "serve.port")?;
        u16::try_from(port)
            .ok()
            .and_then(|port| port.checked_add(1))
            .ok_or_else(|| anyhow!("serve.port {port} leaves no next port; pass --port"))
    }

    /// Copy `source` to `target` unless both name the same file (`enable` run
    /// from the installed copy).
    fn install_binary(source: &Path, target: &Path) -> Result<()> {
        if let (Ok(a), Ok(b)) = (std::fs::canonicalize(source), std::fs::canonicalize(target)) {
            if a == b {
                return Ok(());
            }
        }
        std::fs::copy(source, target)
            .map(drop)
            .with_context(|| format!("copying {} to {}", source.display(), target.display()))
    }

    /// The live `serve.pid` record of the background serve.
    fn running(background: &Paths) -> Option<crate::serve::ServePidRecord> {
        let raw = std::fs::read_to_string(background.root.join("serve.pid")).ok()?;
        crate::serve::parse_pid_record(&raw)
            .filter(|record| crate::process_identity::pid_alive(record.pid))
    }

    fn start(background: &Paths) -> Result<()> {
        let executable = background.root.join("bin").join("hipfire.exe");
        if !executable.is_file() {
            bail!(
                "{} is missing; run `hipfire autostart enable` first",
                executable.display()
            );
        }
        background_hipfire(&executable, background, &["serve", "--light", "--detach"])
    }

    /// Stop the background serve if it runs; whether it ran.
    fn stop_if_running(background: &Paths) -> Result<bool> {
        if running(background).is_none() {
            return Ok(false);
        }
        let installed = background.root.join("bin").join("hipfire.exe");
        let executable: PathBuf = if installed.is_file() {
            installed
        } else {
            std::env::current_exe().context("locating this hipfire executable")?
        };
        background_hipfire(&executable, background, &["stop"])?;
        Ok(true)
    }

    /// Run `executable args` as the background serve's hipfire: its home, the
    /// main install's models, and a GPU lock directory of its own. The serve
    /// this starts outlives us, so our own standard handles are made
    /// non-inheritable first: otherwise a pipe our caller reads
    /// (`hipfire autostart enable | tail`) reaches the serve as an extra
    /// inherited handle and the reader never sees end of file.
    fn background_hipfire(executable: &Path, background: &Paths, args: &[&str]) -> Result<()> {
        crate::serve::windows_detach::keep_std_handles_private();
        let status = Command::new(executable)
            .args(args)
            .env("HIPFIRE_HOME", &background.root)
            .env("HIPFIRE_MODELS_DIR", &background.models)
            .env("HIPFIRE_LOCK_DIR", background.root.join("gpu-locks"))
            .status()
            .with_context(|| format!("running {}", executable.display()))?;
        if !status.success() {
            bail!(
                "`hipfire {}` for the background serve failed ({status})",
                args.join(" ")
            );
        }
        Ok(())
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

    /// Whether the Startup-apps switch for our `Run` value is off. Windows
    /// stores it as a REG_BINARY whose first byte is even when on (02, 06)
    /// and odd when off (03, 07); no value means on.
    fn startup_switched_off() -> Result<bool> {
        let output = Command::new("reg")
            .args(["query", APPROVED_KEY, "/v", RUN_VALUE])
            .output()
            .context("running reg.exe")?;
        if !output.status.success() {
            return Ok(false);
        }
        let stdout = String::from_utf8_lossy(&output.stdout);
        Ok(stdout
            .lines()
            .find_map(|line| {
                let rest = line.trim_start().strip_prefix(RUN_VALUE)?;
                let data = rest.trim_start().strip_prefix("REG_BINARY")?.trim();
                u8::from_str_radix(data.get(..2)?, 16).ok()
            })
            .is_some_and(|first| first & 1 == 1))
    }

    /// Drop the Startup-apps switch for our `Run` value, which Windows reads
    /// as on. A missing value is already that.
    fn clear_startup_switch() -> Result<()> {
        if startup_switched_off()? {
            reg(&["delete", APPROVED_KEY, "/v", RUN_VALUE, "/f"])?;
        }
        Ok(())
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
