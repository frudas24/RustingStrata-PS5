//! Host RAM cap: `total physical RAM - margin`, or an explicit ceiling.
//!
//! The cap bounds memory the process owns outright (baked tensors, LoRA factors, parked conversation states). The
//! mmapped GGUF is page cache the OS can evict, so a model larger than RAM still loads and streams.

/// Total physical RAM in bytes, capped by visible Linux cgroup limits when lower.
pub fn total_ram() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let m = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
        let kb = m.lines().find_map(|l| l.strip_prefix("MemTotal:")?.trim().strip_suffix("kB")?.trim().parse::<u64>().ok());
        if let Some(k) = kb {
            let bytes = k.checked_mul(1024)?;
            return Some(cgroup_limits().0.map_or(bytes, |c| c.min(bytes)));
        }
    }
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemStatus {
            len: u32,
            load: u32,
            total: u64,
            avail: u64,
            rest: [u64; 5],
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(m: *mut MemStatus) -> i32;
        }
        let mut m = MemStatus { len: size_of::<MemStatus>() as u32, load: 0, total: 0, avail: 0, rest: [0; 5] };
        if unsafe { GlobalMemoryStatusEx(&mut m) } != 0 && m.total > 0 {
            return Some(m.total);
        }
    }
    None
}

/// Linux's estimate of RAM that can be reclaimed without swapping. Unlike total_ram,
/// this includes reclaimable file cache and reflects the current workload.
pub fn available_ram() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let m = std::fs::read_to_string("/proc/meminfo").ok()?;
        return m.lines().find_map(|l| l.strip_prefix("MemAvailable:")?.trim()
            .strip_suffix("kB")?.trim().parse::<u64>().ok()?.checked_mul(1024));
    }
    #[cfg(not(target_os = "linux"))]
    None
}

/// Visible cgroup limits and conservative allocation headroom. Standard Linux mounts only;
/// an ancestor hidden by a container namespace is not observable.
#[cfg(target_os = "linux")]
fn cgroup_limits() -> (Option<u64>, Option<u64>) {
    let membership = std::fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
    cgroup_limits_at(std::path::Path::new("/sys/fs/cgroup"), &membership)
}

#[cfg(target_os = "linux")]
fn cgroup_limits_at(root: &std::path::Path, membership: &str) -> (Option<u64>, Option<u64>) {
    use std::path::{Component, Path};
    let read = |p: &Path| std::fs::read_to_string(p).ok()?.trim().parse::<u64>().ok();
    let mut limit: Option<u64> = None;
    let mut headroom: Option<u64> = None;
    let mut scan = |base: &Path, own: &str, max: &str, current: &str| {
        let mut dir = base.to_path_buf();
        for c in Path::new(own).components() {
            match c {
                Component::Normal(n) => dir.push(n),
                Component::RootDir | Component::CurDir => {},
                _ => { dir = base.to_path_buf(); break; }
            }
        }
        loop {
            if let Some(v) = read(&dir.join(max)) {
                limit = Some(limit.map_or(v, |l| l.min(v)));
                if let Some(used) = read(&dir.join(current)) {
                    let room = v.saturating_sub(used);
                    headroom = Some(headroom.map_or(room, |h| h.min(room)));
                }
            }
            if dir == base || !dir.pop() || !dir.starts_with(base) { break; }
        }
    };
    if let Some(own) = membership.lines().find_map(|l| l.strip_prefix("0::")) {
        scan(root, own, "memory.max", "memory.current");
    } else if let Some(own) = membership.lines().find_map(|l| {
        let mut fields = l.splitn(3, ':');
        fields.next()?;
        fields.next()?.split(',').any(|v| v == "memory").then(|| fields.next()).flatten()
    }) {
        scan(&root.join("memory"), own, "memory.limit_in_bytes", "memory.usage_in_bytes");
    }
    (limit, headroom)
}

/// Conservative budget for new owned allocations, not the PS5 heap budget.
/// Cgroup usage includes page cache: this can reject allocations that reclaim could fit.
pub fn allocation_headroom() -> Option<u64> {
    let available = available_ram();
    #[cfg(target_os = "linux")]
    if let Some(room) = cgroup_limits().1 { return Some(available.map_or(room, |a| a.min(room))); }
    available
}

/// Usable cap in bytes: `max_ram` if nonzero, else `total - margin`. `None` means unlimited (RAM undetectable).
pub fn ram_cap(margin: u64, max_ram: u64) -> Option<u64> {
    if max_ram > 0 {
        return Some(max_ram);
    }
    Some(total_ram()?.saturating_sub(margin))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_max_ram_wins() {
        assert_eq!(ram_cap(512 << 20, 8 << 30), Some(8 << 30));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn cgroup_ancestors_and_headroom() {
        let root = std::env::temp_dir().join(format!("strata-cgroup-u1-{}", std::process::id()));
        let child = root.join("outer/inner");
        std::fs::create_dir_all(&child).unwrap();
        for (p, v) in [("memory.max", "max"), ("outer/memory.max", "1000"), ("outer/memory.current", "900"),
            ("outer/inner/memory.max", "500"), ("outer/inner/memory.current", "100")] {
            std::fs::write(root.join(p), v).unwrap();
        }
        assert_eq!(cgroup_limits_at(&root, "0::/outer/inner"), (Some(500), Some(100)));
        assert_eq!(cgroup_limits_at(&root, "0::/../../outer"), (None, None));
        std::fs::write(child.join("memory.current"), "600").unwrap();
        assert_eq!(cgroup_limits_at(&root, "0::/outer/inner"), (Some(500), Some(0)));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn margin_is_subtracted() {
        if let Some(t) = total_ram() {
            assert_eq!(ram_cap(1 << 30, 0), Some(t.saturating_sub(1 << 30)));
        }
    }
}
