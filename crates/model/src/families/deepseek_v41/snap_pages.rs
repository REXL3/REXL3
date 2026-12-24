//! The host pages a prefix snapshot's append-only planes live in: one page holds [`PAGE_TOKENS`] tokens of every KV source
//! layer's compressed entries and index keys, is reference-counted by the snapshots that contain it, and goes back to the
//! operating system the moment the last of them is released.
//!
//! A page is shared only between snapshots PROVEN to hold the same rows. The proof is a slot's [`Lineage`]: the pages last
//! captured from (or restored into) that slot, cut back to the first row any later forward wrote. A lineage holds no
//! reference: each entry remembers the page's generation, so a page freed (and perhaps reused) since then no longer
//! matches and is captured again.

use super::snap_disk::{AlignedBuf, SnapDisk};
use std::borrow::Cow;
use std::collections::BTreeSet;

/// Tokens a page covers: the engine's own page (`gb_sched::prefix::BLOCK_TOKENS`), so its page budget is these pages.
pub const PAGE_TOKENS: usize = gb_sched::prefix::BLOCK_TOKENS;

/// One plane's part of a page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlanePart {
    pub layer: usize,
    /// The layer's compression ratio (tokens an entry).
    pub ratio: usize,
    /// Bytes of one entry.
    pub row: usize,
    /// The part's place in the page.
    pub offset: usize,
    /// The indexer's keys (`true`) or the compressed plane (`false`).
    pub index_k: bool,
}

impl PlanePart {
    /// Entries of this plane in one whole page.
    pub fn rows_per_page(&self) -> usize {
        PAGE_TOKENS / self.ratio
    }
    /// Bytes of this plane in one whole page.
    pub fn bytes_per_page(&self) -> usize {
        self.rows_per_page() * self.row
    }
    /// Bytes of this plane in the partial last page of a prefix of `len` tokens (0: the prefix ends on a page).
    pub fn tail_bytes(&self, len: usize) -> usize {
        (len / self.ratio - (len / PAGE_TOKENS) * self.rows_per_page()) * self.row
    }
}

/// Where every plane's rows sit in a page, and the page's bytes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PageLayout {
    pub parts: Vec<PlanePart>,
    /// Bytes of one page, a whole number of OS pages.
    pub bytes: usize,
}

const OS_PAGE: usize = 4096;

impl PageLayout {
    /// The layout for source layers given as `(layer, ratio, compressed row bytes, index key bytes)`. `Err` names a ratio
    /// that does not divide a page: its groups would straddle two pages and could not be shared.
    pub fn new(sources: &[(usize, usize, usize, usize)]) -> Result<PageLayout, String> {
        let (mut parts, mut at) = (Vec::with_capacity(sources.len() * 2), 0usize);
        for &(layer, ratio, cmp_row, ik_row) in sources {
            if ratio == 0 || PAGE_TOKENS % ratio != 0 {
                return Err(format!("layer {layer}'s compression ratio {ratio} does not divide a {PAGE_TOKENS}-token page"));
            }
            for (row, index_k) in [(cmp_row, false), (ik_row, true)] {
                let p = PlanePart { layer, ratio, row, offset: at, index_k };
                at += p.bytes_per_page();
                parts.push(p);
            }
        }
        Ok(PageLayout { parts, bytes: at.next_multiple_of(OS_PAGE) })
    }
}

/// Pages a prefix of `len` tokens spans, a partial last page included.
pub fn pages_for(len: usize) -> usize {
    len.div_ceil(PAGE_TOKENS)
}

/// The consecutive runs of `ids`, as `(index of the run's first page in ids, pages)`: each is one rectangle to copy.
pub fn runs(ids: &[u32]) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    for (i, &id) in ids.iter().enumerate() {
        match out.last_mut() {
            Some((s, n)) if ids[*s] as usize + *n == id as usize => *n += 1,
            _ => out.push((i, 1)),
        }
    }
    out
}

/// A slot's proof of which pages hold its first rows: `(page, generation)` in prefix order, whole pages only.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Lineage(Vec<(u32, u64)>);

impl Lineage {
    /// Forget everything (the slot starts another sequence).
    pub fn clear(&mut self) {
        self.0.clear();
    }
    /// A forward writes rows from `position` on: the page holding it, and every later one, no longer matches the slot.
    pub fn wrote_from(&mut self, position: usize) {
        self.0.truncate(position / PAGE_TOKENS);
    }
    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.0.len()
    }
}

/// The page arena: one lazily committed anonymous mapping, so an unused page costs nothing and a freed one is returned to the
/// OS by `MADV_DONTNEED` instead of staying in the allocator.
///
/// Or, with [`HostPages::on_disk`], the same pages in a file: they have no address, and move through [`HostPages::disk`].
pub struct HostPages {
    base: *mut u8,
    disk: Option<SnapDisk>,
    page_bytes: usize,
    refs: Vec<u32>,
    gens: Vec<u64>,
    /// Lowest first, so a prompt's pages come out consecutive and copy as one rectangle.
    free: BTreeSet<u32>,
}

// SAFETY: the mapping is owned by this value alone; a page's bytes are only written through `&mut self`.
unsafe impl Send for HostPages {}
unsafe impl Sync for HostPages {}

impl HostPages {
    /// An arena of `pages` pages of `page_bytes` each. Nothing is committed until a page is written.
    pub fn new(pages: usize, page_bytes: usize) -> Result<HostPages, String> {
        let bytes = pages.checked_mul(page_bytes).ok_or("the snapshot page arena overflows")?;
        let mut base = std::ptr::null_mut();
        if bytes > 0 {
            // SAFETY: a fresh private anonymous mapping, checked below.
            base = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    bytes,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_NORESERVE,
                    -1,
                    0,
                )
            } as *mut u8;
            if base as *mut libc::c_void == libc::MAP_FAILED {
                return Err(format!("the snapshot page arena ({bytes} bytes): {}", std::io::Error::last_os_error()));
            }
            // Huge pages would round a page's cost up and keep a neighbour's memory after a free.
            #[cfg(target_os = "linux")]
            // SAFETY: the range just mapped.
            unsafe {
                libc::madvise(base as *mut libc::c_void, bytes, libc::MADV_NOHUGEPAGE);
            }
        }
        Ok(HostPages {
            base,
            disk: None,
            page_bytes,
            refs: vec![0; pages],
            gens: vec![0; pages],
            free: (0..pages as u32).collect(),
        })
    }

    /// An arena of `pages` pages in `disk`, whose first pages are this arena's (the file may hold more, for its owner's own use).
    pub fn on_disk(pages: usize, page_bytes: usize, disk: SnapDisk) -> HostPages {
        let (refs, gens, free) = (vec![0; pages], vec![0; pages], (0..pages as u32).collect());
        HostPages { base: std::ptr::null_mut(), disk: Some(disk), page_bytes, refs, gens, free }
    }

    /// The file the pages are in, when they are not in memory.
    pub fn disk(&self) -> Option<&SnapDisk> {
        self.disk.as_ref()
    }
    pub fn disk_mut(&mut self) -> Option<&mut SnapDisk> {
        self.disk.as_mut()
    }
    /// Page `id`'s bytes, from memory or from the file.
    pub fn page(&self, id: u32) -> std::io::Result<Cow<'_, [u8]>> {
        match &self.disk {
            Some(d) => {
                let mut buf = AlignedBuf::new(self.page_bytes);
                d.read(&[id], &mut buf)?;
                Ok(Cow::Owned(buf.to_vec()))
            }
            // SAFETY: a whole page of the mapping, which nothing writes while a snapshot holds it.
            None => Ok(Cow::Borrowed(unsafe { std::slice::from_raw_parts(self.ptr(id, 0), self.page_bytes) })),
        }
    }

    pub fn page_bytes(&self) -> usize {
        self.page_bytes
    }
    /// Pages some snapshot holds.
    pub fn used(&self) -> usize {
        self.refs.len() - self.free.len()
    }
    /// The address of byte `offset` of page `id`.
    pub fn ptr(&self, id: u32, offset: usize) -> *mut u8 {
        assert!((id as usize) < self.refs.len() && offset < self.page_bytes && !self.base.is_null());
        // SAFETY: inside the mapping, by the check above.
        unsafe { self.base.add(id as usize * self.page_bytes + offset) }
    }
    /// How many of `lineage`'s first pages, at most `max`, still hold what they held when it was recorded.
    pub fn shared(&self, lineage: &Lineage, max: usize) -> usize {
        lineage.0.iter().take(max).take_while(|&&(id, gen)| self.refs[id as usize] > 0 && self.gens[id as usize] == gen).count()
    }
    /// Whether the arena has the pages a snapshot of `len` tokens adds to those it shares with `lineage`.
    pub fn fits(&self, lineage: &Lineage, len: usize) -> bool {
        pages_for(len) - self.shared(lineage, len / PAGE_TOKENS) <= self.free.len()
    }
    /// The pages of a snapshot of `len` tokens: the first ones shared with `lineage` (each gains a reference), the rest new. Returns them
    /// with the number shared; `None`, and nothing changed, when the arena has too few free pages.
    pub fn take(&mut self, lineage: &Lineage, len: usize) -> Option<(Vec<u32>, usize)> {
        if !self.fits(lineage, len) {
            return None;
        }
        let shared = self.shared(lineage, len / PAGE_TOKENS);
        let total = pages_for(len);
        let mut ids: Vec<u32> = lineage.0[..shared].iter().map(|&(id, _)| id).collect();
        for &id in &ids {
            self.refs[id as usize] += 1;
        }
        while ids.len() < total {
            let id = self.free.pop_first().expect("counted above");
            self.refs[id as usize] = 1;
            self.gens[id as usize] += 1;
            ids.push(id);
        }
        Some((ids, shared))
    }
    /// The lineage of a slot whose first `len` tokens are exactly what `ids` hold. A partial last page is left out: the next rows go into it.
    pub fn lineage(&self, ids: &[u32], len: usize) -> Lineage {
        Lineage(ids[..len / PAGE_TOKENS].iter().map(|&id| (id, self.gens[id as usize])).collect())
    }
    /// Drop one reference to each of `ids`; a page nothing holds any more goes back to the OS.
    pub fn release(&mut self, ids: &[u32]) {
        let mut freed: Vec<u32> = Vec::new();
        for &id in ids {
            let r = &mut self.refs[id as usize];
            assert!(*r > 0, "snapshot page {id} released twice");
            *r -= 1;
            if *r == 0 {
                freed.push(id);
                self.free.insert(id);
            }
        }
        for (start, n) in runs(&freed) {
            if let Some(d) = &mut self.disk {
                d.free(freed[start], n);
                continue;
            }
            // SAFETY: whole pages of the mapping that nothing references; they read as zeros if touched again.
            unsafe {
                libc::madvise(self.ptr(freed[start], 0) as *mut libc::c_void, n * self.page_bytes, libc::MADV_DONTNEED);
            }
        }
    }
}

impl Drop for HostPages {
    fn drop(&mut self) {
        if !self.base.is_null() {
            // SAFETY: the mapping made in `new`, unmapped once.
            unsafe {
                libc::munmap(self.base as *mut libc::c_void, self.refs.len() * self.page_bytes);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The V4.1 pack's sources at q4: 368 + 80 B an entry, ratios 2, 2, 2, 1.
    fn q4() -> PageLayout {
        PageLayout::new(&[(2, 2, 368, 80), (8, 2, 368, 80), (14, 2, 368, 80), (20, 1, 368, 80)]).unwrap()
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_disk_arena_counts_and_frees_like_a_memory_one() {
        let dir = super::super::snap_disk::tests::disk_dir("arena");
        let mut a = HostPages::on_disk(16, 4096, SnapDisk::open_in(&dir, 20, 4096).unwrap());
        let (first, shared) = a.take(&Lineage::default(), 3 * PAGE_TOKENS).unwrap();
        assert_eq!((first.len(), shared, a.used()), (3, 0, 3));
        let mut buf = AlignedBuf::new(3 * 4096);
        for (i, page) in buf.chunks_mut(4096).enumerate() {
            page.fill(i as u8 + 1);
        }
        a.disk_mut().unwrap().write(&first, &mut buf).unwrap();
        let line = a.lineage(&first, 3 * PAGE_TOKENS);
        let (longer, shared) = a.take(&line, 4 * PAGE_TOKENS).unwrap();
        assert_eq!((shared, a.used()), (3, 4));
        a.release(&first);
        assert_eq!(a.page(longer[2]).unwrap()[..], [3u8; 4096], "still held by the longer one");
        a.release(&longer);
        assert_eq!((a.used(), a.disk().unwrap().disk_bytes()), (0, 0), "the last holder gives the disk back");
        std::fs::remove_dir(&dir).unwrap();
    }

    #[test]
    fn a_page_is_256_tokens_of_every_source_plane() {
        let l = q4();
        assert_eq!(l.bytes, 286_720);
        assert_eq!(l.parts.len(), 8);
        // the parts tile the page, and a prefix's whole pages plus its tail are exactly its rows
        let mut at = 0;
        for p in &l.parts {
            assert_eq!(p.offset, at);
            at += p.bytes_per_page();
            for len in [1, 2, 255, 256, 257, 130_000, 261_071] {
                let whole = len / PAGE_TOKENS * p.bytes_per_page();
                assert_eq!(whole + p.tail_bytes(len), len / p.ratio * p.row, "{p:?} at {len}");
            }
        }
        assert!(PageLayout::new(&[(2, 3, 368, 80)]).unwrap_err().contains("ratio 3"));
    }

    #[test]
    fn a_longer_snapshot_of_the_same_rows_shares_the_whole_pages_only() {
        let mut a = HostPages::new(16, 4096).unwrap();
        let (p1, s1) = a.take(&Lineage::default(), 1_000).unwrap();
        assert_eq!((p1.len(), s1), (4, 0));
        let lin = a.lineage(&p1, 1_000);
        assert_eq!(lin.len(), 3, "the partial fourth page is private");
        let (p2, s2) = a.take(&lin, 1_500).unwrap();
        assert_eq!((p2.len(), s2), (6, 3));
        assert_eq!(p2[..3], p1[..3]);
        assert_ne!(p2[3], p1[3]);
        assert_eq!(a.used(), 7);
        // the parent goes: only its private page is free, and the child still holds the rest
        a.release(&p1);
        assert_eq!(a.used(), 6);
        a.release(&p2);
        assert_eq!(a.used(), 0);
    }

    #[test]
    fn a_divergence_ends_the_sharing_at_the_page_written() {
        let mut a = HostPages::new(16, 4096).unwrap();
        let (p1, _) = a.take(&Lineage::default(), 1_024).unwrap();
        let mut lin = a.lineage(&p1, 1_024);
        lin.wrote_from(1_024);
        assert_eq!(a.shared(&lin, 4), 4, "appending past the end changes nothing");
        lin.wrote_from(511);
        assert_eq!(a.shared(&lin, 4), 1);
        lin.clear();
        assert_eq!(a.shared(&lin, 4), 0);
    }

    #[test]
    fn a_page_freed_since_is_never_shared_even_when_reused() {
        let mut a = HostPages::new(4, 4096).unwrap();
        let (p1, _) = a.take(&Lineage::default(), 512).unwrap();
        let lin = a.lineage(&p1, 512);
        a.release(&p1);
        assert_eq!(a.shared(&lin, 2), 0, "freed");
        let (p2, _) = a.take(&Lineage::default(), 512).unwrap();
        assert_eq!(p1, p2, "the same pages, taken by another prompt");
        assert_eq!(a.shared(&lin, 2), 0, "and still not a match");
        assert!(a.take(&lin, 1_024).is_none(), "too few free pages: refused, and nothing taken");
        assert_eq!(a.used(), 2);
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn a_freed_page_goes_back_to_the_os() {
        let resident = |a: &HostPages, id: u32| {
            let mut v = vec![0u8; a.page_bytes() / OS_PAGE];
            // SAFETY: `v` has one byte an OS page of the range.
            let rc = unsafe { libc::mincore(a.ptr(id, 0) as *mut libc::c_void, a.page_bytes(), v.as_mut_ptr()) };
            assert_eq!(rc, 0);
            v.iter().filter(|&&b| b & 1 == 1).count()
        };
        let mut a = HostPages::new(4, 64 << 10).unwrap();
        let (p, _) = a.take(&Lineage::default(), 512).unwrap();
        for &id in &p {
            // SAFETY: a page this test holds.
            unsafe { std::ptr::write_bytes(a.ptr(id, 0), 7, a.page_bytes()) };
            assert_eq!(resident(&a, id), 16);
        }
        a.release(&p);
        assert_eq!(p.iter().map(|&id| resident(&a, id)).sum::<usize>(), 0);
    }

    #[test]
    fn runs_are_the_consecutive_stretches() {
        assert_eq!(runs(&[]), vec![]);
        assert_eq!(runs(&[3, 4, 5, 9, 1, 2]), vec![(0, 3), (3, 1), (4, 2)]);
    }
}
