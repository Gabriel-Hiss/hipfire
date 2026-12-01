// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Free VRAM on the whole card, every process counted.
//!
//! On Windows `hipMemGetInfo` reports this process's view: another process's
//! allocations do not lower its free figure. The card's dedicated memory in
//! use by every process is the `GPU Adapter Memory` performance counter of
//! the adapter, named by its LUID, which HIP reports. Elsewhere the HIP figure
//! already counts every process, so there is nothing to add.

/// MB of the card's `total_bytes` not in use by any process, or `None` when
/// the system figure is unavailable (not Windows, no LUID, no counter).
pub(crate) fn free_mb(
    hip: &hip_bridge::HipRuntime,
    device_id: i32,
    total_bytes: usize,
) -> Option<u64> {
    let used = imp::dedicated_usage_bytes(hip.device_luid(device_id)?)?;
    Some((total_bytes as u64).saturating_sub(used) / (1024 * 1024))
}

#[cfg(windows)]
mod imp {
    use std::ffi::c_void;

    const PDH_FMT_LARGE: u32 = 0x0000_0400;

    #[repr(C)]
    struct PdhFmtCounterValue {
        status: u32,
        large: i64,
    }

    #[link(name = "pdh")]
    extern "system" {
        fn PdhOpenQueryW(source: *const u16, user: usize, query: *mut *mut c_void) -> u32;
        fn PdhAddEnglishCounterW(
            query: *mut c_void,
            path: *const u16,
            user: usize,
            counter: *mut *mut c_void,
        ) -> u32;
        fn PdhCollectQueryData(query: *mut c_void) -> u32;
        fn PdhGetFormattedCounterValue(
            counter: *mut c_void,
            format: u32,
            kind: *mut u32,
            value: *mut PdhFmtCounterValue,
        ) -> u32;
        fn PdhCloseQuery(query: *mut c_void) -> u32;
    }

    /// The counter's instance name for a LUID: `luid_0x<high>_0x<low>_phys_0`,
    /// LUID being `{ LowPart: u32, HighPart: i32 }` in that byte order.
    pub(super) fn counter_path(luid: [u8; 8]) -> String {
        let low = u32::from_le_bytes([luid[0], luid[1], luid[2], luid[3]]);
        let high = u32::from_le_bytes([luid[4], luid[5], luid[6], luid[7]]);
        format!(r"\GPU Adapter Memory(luid_0x{high:08x}_0x{low:08x}_phys_0)\Dedicated Usage")
    }

    pub(super) fn dedicated_usage_bytes(luid: [u8; 8]) -> Option<u64> {
        let path: Vec<u16> = counter_path(luid).encode_utf16().chain([0]).collect();
        let mut query = std::ptr::null_mut();
        // SAFETY: PDH writes the query handle into the local; it is closed
        // below on every path once opened.
        if unsafe { PdhOpenQueryW(std::ptr::null(), 0, &mut query) } != 0 {
            return None;
        }
        let mut counter = std::ptr::null_mut();
        let mut value = PdhFmtCounterValue {
            status: 0,
            large: 0,
        };
        let mut kind = 0u32;
        // SAFETY: `path` is NUL-terminated UTF-16 and outlives the call; the
        // counter handle belongs to `query`, which stays open until the end.
        let ok = unsafe {
            PdhAddEnglishCounterW(query, path.as_ptr(), 0, &mut counter) == 0
                && PdhCollectQueryData(query) == 0
                && PdhGetFormattedCounterValue(counter, PDH_FMT_LARGE, &mut kind, &mut value) == 0
        };
        // SAFETY: `query` was opened above and is not used after this.
        unsafe { PdhCloseQuery(query) };
        (ok && value.status == 0 && value.large >= 0).then_some(value.large as u64)
    }
}

#[cfg(not(windows))]
mod imp {
    pub(super) fn dedicated_usage_bytes(_luid: [u8; 8]) -> Option<u64> {
        None
    }
}

#[cfg(all(test, windows))]
mod tests {
    #[test]
    fn counter_path_names_the_adapter_high_part_first() {
        let luid = [0xdb, 0x2b, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00];
        assert_eq!(
            super::imp::counter_path(luid),
            r"\GPU Adapter Memory(luid_0x00000000_0x00012bdb_phys_0)\Dedicated Usage"
        );
    }
}
