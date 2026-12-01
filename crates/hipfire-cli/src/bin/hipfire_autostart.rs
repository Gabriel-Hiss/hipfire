// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Windows logon launcher for `hipfire autostart`.
//!
//! The logon entry cannot start `hipfire.exe` directly: a console program
//! started at logon opens a terminal window. This program is built for the
//! Windows GUI subsystem, so it opens none, and it runs the `hipfire.exe`
//! beside it as `autostart start` without a window.

#![cfg_attr(windows, windows_subsystem = "windows")]

#[cfg(windows)]
fn main() {
    use std::os::windows::process::CommandExt;

    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let status = std::env::current_exe()
        .map(|exe| exe.with_file_name("hipfire.exe"))
        .and_then(|hipfire| {
            std::process::Command::new(hipfire)
                .args(["autostart", "start"])
                .creation_flags(CREATE_NO_WINDOW)
                .status()
        });
    std::process::exit(match status {
        Ok(status) => status.code().unwrap_or(1),
        Err(_) => 1,
    });
}

#[cfg(not(windows))]
fn main() {
    eprintln!("hipfire-autostart is the Windows logon launcher for `hipfire autostart`");
    std::process::exit(2);
}
