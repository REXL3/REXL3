//! The prefix snapshots' disk arena: the same pages as [`super::snap_pages`], and each snapshot's fixed state, in one file on NVMe instead of
//! host memory. Off unless `REXL3_DSV41_PREFIX_DISK_GIB` names a size.
//!
//! The file never has a name (`O_TMPFILE`), so nothing a client sent outlives the process, a crash included, and no other account can
//! open it. It is read and written with `O_DIRECT`: a buffered write of this size makes a GB10 that serves at a few GiB of
//! `MemAvailable` reclaim the server's own memory (`bailing_moe_v3::spill` measured it). A freed page's blocks go back to the
//! filesystem. Every page's checksum stays in memory and is checked on every read, so a page the drive damaged is an error, which the
//! engine turns into a cold prefill, never a wrong reply.

use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Disk bytes the snapshots of one rank may take, in GiB. Unset or 0: the snapshots stay in host memory.
pub const DISK_ENV: &str = "REXL3_DSV41_PREFIX_DISK_GIB";
/// The most [`DISK_ENV`] takes.
pub const MAX_DISK_GIB: u64 = 1024;
/// Free bytes the filesystem keeps: a snapshot that would leave less is not taken.
pub const DISK_FLOOR_BYTES: u64 = 20 << 30;
/// Snapshot slots a disk pool has at most; their state is on disk too, so a slot costs memory only for its page list and carries.
pub const MAX_DISK_SNAPSHOTS: usize = 256;
/// Pages moved at a time: the memory a capture or a restore borrows is this many pages.
pub const BATCH_PAGES: usize = 64;
/// Host memory a disk pool is charged at admission: one batch, and the slots' page lists and carries.
pub const HOST_BYTES: u64 = 64 << 20;
const IO_THREADS: usize = 8;
const ALIGN: usize = 4096;

fn parse_gib(raw: Option<&str>) -> Result<u64, String> {
    let Some(v) = raw.map(str::trim).filter(|v| !v.is_empty()) else { return Ok(0) };
    v.parse::<u64>()
        .ok()
        .filter(|&n| n <= MAX_DISK_GIB)
        .ok_or_else(|| format!("{DISK_ENV}={v:?}: a whole number of GiB from 0 (off) to {MAX_DISK_GIB}"))
}

/// The disk pool's size in GiB, 0 when it is off. `Err` names a value that is not one.
pub fn asked_gib() -> Result<u64, String> {
    parse_gib(gb_cuda::dsv4_moe::runtime_env(DISK_ENV).as_deref())
}

/// The disk pool's bytes, `None` when it is off (or misspelt, which the boot has refused by then).
pub fn asked_bytes() -> Option<u64> {
    asked_gib().ok().filter(|&n| n > 0).map(|n| n << 30)
}

/// `$XDG_CACHE_HOME/rexl3/prefix/dsv41`, else under `~/.cache`.
fn cache_dir() -> Result<PathBuf, String> {
    let base = std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
        .ok_or("neither XDG_CACHE_HOME nor HOME is set")?;
    Ok(base.join("rexl3").join("prefix").join("dsv41"))
}

/// Refuse at the boot what would otherwise leave the server without its cache: a bad size, or a directory that cannot hold the file.
pub fn check() -> Result<(), String> {
    room().map(|_| ())
}

/// The bytes the filesystem has above [`DISK_FLOOR_BYTES`], `u64::MAX` when the pool is off or the filesystem does not say. `Err`: why
/// this rank cannot keep its snapshots on disk.
pub fn room() -> Result<u64, String> {
    if asked_gib()? == 0 {
        return Ok(u64::MAX);
    }
    let Some(free) = SnapDisk::open(0, ALIGN)?.free_bytes() else { return Ok(u64::MAX) };
    if free <= DISK_FLOOR_BYTES {
        return Err(format!("{DISK_ENV}: the filesystem has {free} bytes free, and {DISK_FLOOR_BYTES} must stay free"));
    }
    Ok(free - DISK_FLOOR_BYTES)
}

/// A zeroed buffer at an address `O_DIRECT` takes.
pub struct AlignedBuf {
    buf: Vec<u8>,
    off: usize,
    len: usize,
}

impl AlignedBuf {
    pub fn new(len: usize) -> AlignedBuf {
        let buf = vec![0u8; len + ALIGN];
        let off = buf.as_ptr().align_offset(ALIGN);
        AlignedBuf { buf, off, len }
    }
}

impl std::ops::Deref for AlignedBuf {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.buf[self.off..self.off + self.len]
    }
}

impl std::ops::DerefMut for AlignedBuf {
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.buf[self.off..self.off + self.len]
    }
}

/// A 64-bit checksum over four lanes of words; each step is a bijection of its lane, so any one changed word changes the sum.
fn checksum(bytes: &[u8]) -> u64 {
    const K: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut lanes = [K, K.rotate_left(17), K.rotate_left(31), K.rotate_left(47)];
    let mut chunks = bytes.chunks_exact(32);
    for c in &mut chunks {
        for (l, w) in lanes.iter_mut().zip(c.chunks_exact(8)) {
            *l = (*l ^ u64::from_le_bytes(w.try_into().unwrap())).wrapping_mul(K).rotate_left(29);
        }
    }
    for (i, &b) in chunks.remainder().iter().enumerate() {
        let l = &mut lanes[i % 4];
        *l = (*l ^ u64::from(b)).wrapping_mul(K).rotate_left(29);
    }
    lanes.iter().fold(bytes.len() as u64, |h, &l| gb_cuda::state_digest::mix64(h ^ l))
}

/// The file, cut into pages of `page_bytes`.
pub struct SnapDisk {
    file: File,
    page_bytes: usize,
    /// Each page's checksum when it was last written.
    sums: Vec<u64>,
    /// What the file has taken and given since it was opened, checksums included.
    pub wrote: Moved,
    pub read: Moved,
}

/// Bytes moved one way, and the time it took.
#[derive(Debug, Default)]
pub struct Moved {
    bytes: AtomicU64,
    nanos: AtomicU64,
}

impl Moved {
    fn add(&self, bytes: usize, started: std::time::Instant) {
        self.bytes.fetch_add(bytes as u64, Ordering::Relaxed);
        self.nanos.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    /// `(bytes, milliseconds)` so far.
    pub fn so_far(&self) -> (u64, f64) {
        (self.bytes.load(Ordering::Relaxed), self.nanos.load(Ordering::Relaxed) as f64 / 1e6)
    }
}

impl SnapDisk {
    /// A file for `pages` pages under the account's cache directory. It takes no disk until a page is written.
    pub fn open(pages: usize, page_bytes: usize) -> Result<SnapDisk, String> {
        let dir = cache_dir()?;
        SnapDisk::open_in(&dir, pages, page_bytes).map_err(|e| format!("the prefix cache's disk arena in {}: {e}", dir.display()))
    }

    #[cfg(target_os = "linux")]
    pub fn open_in(dir: &Path, pages: usize, page_bytes: usize) -> io::Result<SnapDisk> {
        use std::os::unix::fs::OpenOptionsExt;
        assert!(page_bytes > 0 && page_bytes % ALIGN == 0, "a page of {page_bytes} bytes");
        crate::families::bailing_moe_v3::spill::private_dir(dir)?;
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .mode(0o600)
            .custom_flags(libc::O_TMPFILE | libc::O_DIRECT)
            .open(dir)?;
        file.set_len((pages * page_bytes) as u64)?;
        Ok(SnapDisk { file, page_bytes, sums: vec![0; pages], wrote: Moved::default(), read: Moved::default() })
    }

    #[cfg(not(target_os = "linux"))]
    pub fn open_in(_dir: &Path, _pages: usize, _page_bytes: usize) -> io::Result<SnapDisk> {
        Err(io::Error::new(io::ErrorKind::Unsupported, "the disk arena is Linux only"))
    }

    /// Free bytes on the file's filesystem.
    pub fn free_bytes(&self) -> Option<u64> {
        use std::os::fd::AsRawFd;
        // SAFETY: a zeroed statvfs is a valid out-parameter, and the descriptor is open.
        let (rc, st) = unsafe {
            let mut st: libc::statvfs = std::mem::zeroed();
            (libc::fstatvfs(self.file.as_raw_fd(), &mut st), st)
        };
        #[allow(clippy::unnecessary_cast)]
        (rc == 0).then(|| (st.f_bavail as u64).saturating_mul(st.f_frsize as u64))
    }

    /// Run `f` over `(file offset, bytes of buf)` on a few threads, one call for each run of neighbouring pages a thread has (one large
    /// transfer keeps the drive busier than a page at a time), and give back each page's checksum after it.
    fn each<F>(&self, ids: &[u32], buf: &mut [u8], f: F) -> io::Result<Vec<u64>>
    where
        F: Fn(u64, &mut [u8]) -> io::Result<()> + Sync,
    {
        assert_eq!(buf.len(), ids.len() * self.page_bytes);
        assert!(ids.iter().all(|&id| (id as usize) < self.sums.len()), "a page past the arena");
        let per = ids.len().div_ceil(IO_THREADS).max(1);
        let mut out = vec![0u64; ids.len()];
        std::thread::scope(|s| {
            let parts = buf.chunks_mut(per * self.page_bytes).zip(ids.chunks(per)).zip(out.chunks_mut(per));
            let running: Vec<_> = parts
                .map(|((buf, ids), out)| {
                    let f = &f;
                    s.spawn(move || -> io::Result<()> {
                        for (first, n) in super::snap_pages::runs(ids) {
                            let bytes = &mut buf[first * self.page_bytes..(first + n) * self.page_bytes];
                            f(ids[first] as u64 * self.page_bytes as u64, bytes)?;
                        }
                        for (page, out) in buf.chunks_exact(self.page_bytes).zip(out) {
                            *out = checksum(page);
                        }
                        Ok(())
                    })
                })
                .collect();
            running.into_iter().try_for_each(|h| h.join().expect("a page transfer does not panic"))
        })?;
        Ok(out)
    }

    /// Write `buf`, one page after another, as pages `ids`. `buf` starts at an [`AlignedBuf`]'s first byte.
    pub fn write(&mut self, ids: &[u32], buf: &mut [u8]) -> io::Result<()> {
        let started = std::time::Instant::now();
        let sums = self.each(ids, buf, |at, bytes| self.file.write_all_at(bytes, at))?;
        self.wrote.add(buf.len(), started);
        for (&id, sum) in ids.iter().zip(sums) {
            self.sums[id as usize] = sum;
        }
        Ok(())
    }

    /// Read pages `ids` into `buf`. `Err` when a page is not what [`Self::write`] put there.
    pub fn read(&self, ids: &[u32], buf: &mut [u8]) -> io::Result<()> {
        let started = std::time::Instant::now();
        let sums = self.each(ids, buf, |at, bytes| self.file.read_exact_at(bytes, at))?;
        self.read.add(buf.len(), started);
        match ids.iter().zip(sums).find(|&(&id, sum)| self.sums[id as usize] != sum) {
            Some((id, _)) => {
                Err(io::Error::new(io::ErrorKind::InvalidData, format!("prefix cache page {id} came back from disk changed")))
            }
            None => Ok(()),
        }
    }

    /// Write `parts`, end to end, over pages `ids` (the rest of the last page zeroed).
    pub fn write_parts(&mut self, ids: &[u32], parts: &[Vec<u8>]) -> io::Result<()> {
        let total: usize = parts.iter().map(Vec::len).sum();
        if total > ids.len() * self.page_bytes {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("{total} bytes do not fit {} pages", ids.len())));
        }
        let mut buf = AlignedBuf::new(BATCH_PAGES.min(ids.len()) * self.page_bytes);
        let (mut part, mut from) = (0, 0);
        for ids in ids[..total.div_ceil(self.page_bytes)].chunks(BATCH_PAGES) {
            let out = &mut buf[..ids.len() * self.page_bytes];
            let mut at = 0;
            while at < out.len() && part < parts.len() {
                let n = (parts[part].len() - from).min(out.len() - at);
                out[at..at + n].copy_from_slice(&parts[part][from..from + n]);
                (at, from) = (at + n, from + n);
                if from == parts[part].len() {
                    (part, from) = (part + 1, 0);
                }
            }
            out[at..].fill(0);
            self.write(ids, out)?;
        }
        Ok(())
    }

    /// The parts [`Self::write_parts`] wrote to `ids`, by their lengths.
    pub fn read_parts(&self, ids: &[u32], lens: &[usize]) -> io::Result<Vec<Vec<u8>>> {
        let total: usize = lens.iter().sum();
        let mut buf = AlignedBuf::new(BATCH_PAGES.min(ids.len()) * self.page_bytes);
        let mut out: Vec<Vec<u8>> = lens.iter().map(|&n| Vec::with_capacity(n)).collect();
        let mut part = 0;
        for ids in ids[..total.div_ceil(self.page_bytes)].chunks(BATCH_PAGES) {
            let got = &mut buf[..ids.len() * self.page_bytes];
            self.read(ids, got)?;
            let mut at = 0;
            while at < got.len() && part < lens.len() {
                let n = (lens[part] - out[part].len()).min(got.len() - at);
                out[part].extend_from_slice(&got[at..at + n]);
                at += n;
                if out[part].len() == lens[part] {
                    part += 1;
                }
            }
        }
        Ok(out)
    }

    /// Give pages `first..first + n` back to the filesystem; they read as zeros, which no written page's checksum matches.
    pub fn free(&mut self, first: u32, n: usize) {
        self.sums[first as usize..first as usize + n].fill(0);
        #[cfg(target_os = "linux")]
        {
            use std::os::fd::AsRawFd;
            let (at, len) = (first as i64 * self.page_bytes as i64, n as i64 * self.page_bytes as i64);
            // SAFETY: a range of the open file; the call touches no memory.
            let rc = unsafe {
                libc::fallocate(self.file.as_raw_fd(), libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE, at, len)
            };
            if rc != 0 {
                eprintln!("rexl3 level=warn event=dsv41_prefix_disk_free_failed error=\"{}\"", io::Error::last_os_error());
            }
        }
    }

    /// Bytes the file takes on disk now.
    #[cfg(test)]
    pub fn disk_bytes(&self) -> u64 {
        use std::os::unix::fs::MetadataExt;
        self.file.metadata().unwrap().blocks() * 512
    }

    /// Flip one byte of page `id` behind the checksum's back.
    #[cfg(test)]
    pub fn damage(&self, id: u32) -> io::Result<()> {
        let mut page = AlignedBuf::new(self.page_bytes);
        let at = id as u64 * self.page_bytes as u64;
        self.file.read_exact_at(&mut page, at)?;
        page[self.page_bytes / 2] ^= 1;
        self.file.write_all_at(&page, at)
    }
}

#[cfg(all(test, target_os = "linux"))]
pub(super) mod tests {
    use super::*;

    /// A directory on the build's own filesystem: a temporary one can be a memory filesystem, which refuses `O_DIRECT`.
    pub fn disk_dir(name: &str) -> PathBuf {
        let exe = std::env::current_exe().unwrap();
        exe.parent().unwrap().join(format!("snap-disk-{name}-{}", std::process::id()))
    }

    fn fill(buf: &mut [u8], seed: u64) {
        for (i, w) in buf.chunks_exact_mut(8).enumerate() {
            w.copy_from_slice(&gb_cuda::state_digest::mix64(seed ^ i as u64).to_le_bytes());
        }
    }

    #[test]
    fn pages_come_back_as_written_and_the_file_has_no_name() {
        let dir = disk_dir("round");
        let mut d = SnapDisk::open_in(&dir, 200, 8192).unwrap();
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0, "nothing to find in the directory");
        assert_eq!(d.disk_bytes(), 0, "an unused arena takes no disk");
        let ids: Vec<u32> = (0..130).map(|i| (i * 7) % 200).collect();
        let mut buf = AlignedBuf::new(ids.len() * 8192);
        fill(&mut buf, 1);
        let want = buf.to_vec();
        d.write(&ids, &mut buf).unwrap();
        buf.fill(0);
        d.read(&ids, &mut buf).unwrap();
        assert!(*buf == want[..]);
        // any subset, in any order
        let mut one = AlignedBuf::new(2 * 8192);
        d.read(&[ids[9], ids[3]], &mut one).unwrap();
        assert!(one[..8192] == want[9 * 8192..10 * 8192] && one[8192..] == want[3 * 8192..4 * 8192]);
        std::fs::remove_dir(&dir).unwrap();
    }

    #[test]
    fn a_damaged_page_and_a_freed_one_are_errors() {
        let dir = disk_dir("damage");
        let mut d = SnapDisk::open_in(&dir, 8, 4096).unwrap();
        let mut buf = AlignedBuf::new(8 * 4096);
        fill(&mut buf, 2);
        d.write(&[0, 1, 2, 3, 4, 5, 6, 7], &mut buf).unwrap();
        // the filesystem may add a block or two of its own for the file's extents
        let blocks = |d: &SnapDisk| d.disk_bytes() / 4096;
        assert!((8..=10).contains(&blocks(&d)), "{} blocks", blocks(&d));
        d.damage(5).unwrap();
        let mut one = AlignedBuf::new(4096);
        assert_eq!(d.read(&[5], &mut one).unwrap_err().kind(), io::ErrorKind::InvalidData);
        d.read(&[4], &mut one).unwrap();
        let before = blocks(&d);
        d.free(2, 2);
        assert!((6..=before - 1).contains(&blocks(&d)), "a freed page's blocks go back: {} of {before}", blocks(&d));
        assert!(d.read(&[2], &mut one).is_err());
        // and a written page is good again
        d.write(&[5], &mut one).unwrap();
        d.read(&[5], &mut one).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }

    /// Neighbouring pages go to the file as one transfer and scattered ones alone; either way each lands on its own place.
    #[test]
    fn runs_and_scattered_pages_land_where_their_ids_say() {
        let dir = disk_dir("runs");
        let mut d = SnapDisk::open_in(&dir, 128, 4096).unwrap();
        let ids: Vec<u32> = (40..75).chain([3, 9, 10, 11, 100]).chain(12..30).collect();
        let mut buf = AlignedBuf::new(ids.len() * 4096);
        fill(&mut buf, 5);
        d.write(&ids, &mut buf).unwrap();
        for (page, &id) in buf.chunks_exact(4096).zip(&ids) {
            let mut one = AlignedBuf::new(4096);
            d.read(&[id], &mut one).unwrap();
            assert!(one[..] == *page, "page {id}");
        }
        let mut back = AlignedBuf::new(ids.len() * 4096);
        d.read(&ids, &mut back).unwrap();
        assert!(back[..] == buf[..]);
        assert_eq!((d.wrote.so_far().0, d.read.so_far().0), (ids.len() as u64 * 4096, 2 * ids.len() as u64 * 4096));
        std::fs::remove_dir(&dir).unwrap();
    }

    #[test]
    fn parts_of_any_length_come_back_and_too_many_are_refused() {
        let dir = disk_dir("parts");
        let mut d = SnapDisk::open_in(&dir, 80, 4096).unwrap();
        let ids: Vec<u32> = (3..75).collect();
        let parts: Vec<Vec<u8>> =
            [5usize, 0, 4096, 70_001, 0, 200_000, 3].iter().map(|&n| (0..n).map(|i| (i * 31 + n) as u8).collect()).collect();
        let lens: Vec<usize> = parts.iter().map(Vec::len).collect();
        d.write_parts(&ids, &parts).unwrap();
        assert_eq!(d.read_parts(&ids, &lens).unwrap(), parts);
        assert_eq!(d.write_parts(&ids, &[vec![0; 72 * 4096 + 1]]).unwrap_err().kind(), io::ErrorKind::InvalidInput);
        d.write_parts(&ids, &[vec![7; 72 * 4096]]).unwrap();
        assert_eq!(d.read_parts(&ids, &[72 * 4096]).unwrap(), [vec![7; 72 * 4096]]);
        std::fs::remove_dir(&dir).unwrap();
    }

    #[test]
    fn every_single_byte_moves_the_checksum() {
        let mut page = vec![0u8; 4096 + 5];
        let zero = checksum(&page);
        for i in 0..page.len() {
            page[i] = 1;
            assert_ne!(checksum(&page), zero, "byte {i}");
            page[i] = 0;
        }
    }

    #[test]
    fn the_size_is_a_whole_number_of_gib() {
        assert_eq!([None, Some(""), Some("0"), Some(" 32 ")].map(|v| parse_gib(v).unwrap()), [0, 0, 0, 32]);
        for bad in ["-1", "32G", "1.5", "1025"] {
            assert!(parse_gib(Some(bad)).unwrap_err().contains(DISK_ENV), "{bad}");
        }
    }
}
