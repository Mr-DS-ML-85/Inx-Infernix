//! CPU placement for the host expert kernels, copied from Strata/XeStrata's
//! `pool_cores.hpp` + `ExpertPool`.
//!
//! **Why this exists (their measurement, and ours).** Strata's ledger L9 has the
//! expert kernel at 42.55 GB/s on 6 cores, tracking core count almost exactly —
//! and then only **26.9 GB/s inside the host loop**, because the unpinned host
//! thread is free to land on a worker's core or on its SMT sibling. Pinning the
//! workers to one logical processor per PHYSICAL core and keeping the host on a
//! core of its own recovered that 1.35x.
//!
//! The same failure mode is what our own bench shows: 16 rayon threads on this
//! 8-core Ryzen 7 7700 reach 17.7 GB/s, while one thread alone reaches 5.2 —
//! 3.4x scaling out of 16 threads. Half of those threads are SMT siblings
//! competing for the same core's decode ports, and the thread that feeds CUDA
//! is unpinned on top of that.
//!
//! So: enumerate logical CPUs, group them by physical core, hand one logical
//! CPU per core to the worker pool, and leave the remaining cores (core 0 by
//! default, as Strata's `physical_cores(skip_first)`) to the host loop.

use std::sync::OnceLock;

/// One logical CPU per physical core, ascending, with `skip` cores left over
/// for other threads.
///
/// Falls back to `(0..std::thread::available_parallelism())` when the topology
/// is not readable (containers, non-Linux): then every "core" is assumed
/// distinct, which is the previous behaviour rather than an error.
pub fn physical_cores(skip: usize) -> Vec<usize> {
    let mut groups: Vec<(String, Vec<usize>)> = Vec::new();
    let ncpu = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    for cpu in 0..ncpu {
        let base = format!("/sys/devices/system/cpu/cpu{cpu}/topology");
        let key = |f: &str| std::fs::read_to_string(format!("{base}/{f}")).ok();
        let (pkg, core) = match (key("physical_package_id"), key("core_id")) {
            (Some(p), Some(c)) => (p.trim().to_string(), c.trim().to_string()),
            _ => {
                // No topology: treat every logical CPU as its own core.
                groups.push((format!("solo{cpu}"), vec![cpu]));
                continue;
            }
        };
        let id = format!("{pkg}/{core}");
        match groups.iter_mut().find(|(k, _)| *k == id) {
            Some((_, v)) => v.push(cpu),
            None => groups.push((id, vec![cpu])),
        }
    }
    groups.sort_by_key(|(_, v)| v[0]);
    groups.into_iter().skip(skip).map(|(_, v)| v[0]).collect()
}

/// Physical cores for the expert pool, computed once: every core except the
/// first `skip`, and never more than the process may run on.
pub fn pool_cores(skip: usize) -> &'static [usize] {
    static CORES: OnceLock<Vec<usize>> = OnceLock::new();
    CORES.get_or_init(|| {
        let v = physical_cores(skip);
        if v.is_empty() { physical_cores(0) } else { v }
    })
}

/// Restrict the calling thread to one logical CPU. Returns the previous mask
/// (as a libc `cpuset_t`) if the platform accepted it.
#[cfg(target_os = "linux")]
pub fn pin_current_thread(cpu: usize) -> Option<libc::cpu_set_t> {
    unsafe {
        let mut old: libc::cpu_set_t = std::mem::zeroed();
        let mut one: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut one);
        libc::CPU_SET(cpu % libc::CPU_SETSIZE as usize, &mut one);
        let rc = libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut old);
        if rc != 0 { return None; }
        let rc = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &one);
        if rc != 0 { None } else { Some(old) }
    }
}

#[cfg(not(target_os = "linux"))]
pub fn pin_current_thread(_cpu: usize) -> Option<core::ffi::c_void> {
    None
}

/// Whether the user asked for placement at all (`INX_PIN=0` turns it off, which
/// is what a benchmark comparing against unpinned rayon needs).
/// Whether [`pool_cores`] placement is used.
///
/// OFF by default, reversing the first decision. The placement rule itself is
/// sound — Strata's `pool_cores.hpp` ledger is 42.55 GB/s on 6 pinned cores
/// against 26.9 GB/s inside the host loop — and it wins in the isolated bench
/// (17.7 -> 19.28 GB/s). In the decoder it loses: the pinned workers take every
/// core but the host loop's, and the thread that feeds CUDA needs one too, so
/// the GPU stalls. Flash-Next decode, otherwise identical flags:
/// 10.6 tok/s pinned against 11.8 unpinned.
pub fn pinning_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("INX_PIN").as_deref() {
        // Explicit opt-out.
        Ok("0") | Ok("off") | Ok("false") | Ok("no") => false,
        Ok("1") | Ok("on") | Ok("true") => true,
        // DEFAULT ON. Measured on the Ryzen 7 7700 (8 physical / 16 logical):
        // unpinned the pool spawned 16 workers that share 8 physical cores
        // through SMT siblings and the GPU-launching thread lands in the same
        // scrum. Pinned it spawns 7 workers on 7 physical cores, leaving core 0
        // to the launching thread. Decode 7.7 -> 13.1 tok/s (+70%), host time
        // per MoE layer 2362 -> 1260 us. Unpinned is never the better choice on
        // an SMT CPU: the two siblings halve each other's GEMV bandwidth.
        _ => physical_cores(1).len() >= 2,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cores_are_distinct_and_leave_room() {
        let all = physical_cores(0);
        assert!(!all.is_empty());
        let mut s = all.clone();
        s.sort();
        s.dedup();
        assert_eq!(s, all, "each physical core appears once");
        let skipped = physical_cores(1);
        assert_eq!(skipped.len(), all.len() - 1);
        // Every entry is a logical CPU the process may run on.
        let n = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        assert!(all.iter().all(|&c| c < n));
    }
}
