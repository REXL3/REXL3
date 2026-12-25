//! Bounded primary-tensor reads. Engram sidecars are mmap-only and cannot
//! accidentally take this whole-tensor upload path.

use super::plan::LoadClass;
use std::path::Path;

pub fn read_primary_extent(path: &Path, offset: u64, out: &mut [u8], class: LoadClass) -> Result<(), String> {
    if class == LoadClass::EngramSidecar {
        return Err("Engram sidecars must stay on NVMe; bulk primary reads are forbidden".into());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        let file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        file.read_exact_at(out, offset).map_err(|e| format!("{}: bounded read at {offset}: {e}", path.display()))?;
        return Ok(());
    }
    #[cfg(not(unix))]
    {
        use std::io::{Read, Seek, SeekFrom};
        let mut file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        file.seek(SeekFrom::Start(offset)).map_err(|e| e.to_string())?;
        file.read_exact(out).map_err(|e| format!("{}: {e}", path.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::hy_v4_flash::plan::LoadClass;

    #[test]
    fn primary_reads_are_bounded_and_engram_bulk_upload_is_refused() {
        let path = std::env::temp_dir().join(format!("hy4-loader-{}", std::process::id()));
        std::fs::write(&path, [0, 1, 2, 3, 4, 5, 6]).unwrap();
        let mut out = [0; 4];
        read_primary_extent(&path, 2, &mut out, LoadClass::Resident).unwrap();
        assert_eq!(out, [2, 3, 4, 5]);
        assert!(read_primary_extent(&path, 0, &mut out, LoadClass::EngramSidecar).unwrap_err().contains("NVMe"));
        std::fs::remove_file(path).unwrap();
    }
}
