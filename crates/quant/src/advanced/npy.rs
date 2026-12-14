//! The `.npy` arrays the measurement stages read and write: little-endian `f4`, `f8`, `i4`, `i8` and `u4`, C order, format
//! versions 1 to 3. Logits files of the reference tools and of the scan's producers are in this format.

use std::io::{self, Read, Write};
use std::path::Path;

/// A dense array read from an `.npy` file, widened to f64.
#[derive(Clone, Debug, PartialEq)]
pub struct Array {
    pub shape: Vec<usize>,
    pub data: Vec<f64>,
}

impl Array {
    /// Row `i` of a 2-D array.
    pub fn row(&self, i: usize) -> &[f64] {
        let w = self.shape.get(1).copied().unwrap_or(1);
        &self.data[i * w..(i + 1) * w]
    }
    pub fn rows(&self) -> usize {
        self.shape.first().copied().unwrap_or(0)
    }
    pub fn cols(&self) -> usize {
        self.shape.get(1).copied().unwrap_or(1)
    }
}

/// The largest header the reader takes. numpy's headers are a few hundred bytes; a longer length field means a corrupt or
/// crafted file, and it is refused before any buffer of that size is allocated.
const MAX_HEADER: usize = 1 << 20;

fn bad(path: &Path, what: impl std::fmt::Display) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("{}: {what}", path.display()))
}

fn field<'a>(header: &'a str, key: &str) -> Option<&'a str> {
    let at = header.find(&format!("'{key}'"))? + key.len() + 2;
    let rest = header[at..].trim_start().strip_prefix(':')?.trim_start();
    Some(rest)
}

/// Reads an `.npy` file.
pub fn read(path: &Path) -> io::Result<Array> {
    let mut f = std::fs::File::open(path)?;
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic)?;
    if &magic[..6] != b"\x93NUMPY" {
        return Err(bad(path, "not an .npy file"));
    }
    let hlen = match magic[6] {
        1 => {
            let mut b = [0u8; 2];
            f.read_exact(&mut b)?;
            u16::from_le_bytes(b) as usize
        }
        2 | 3 => {
            let mut b = [0u8; 4];
            f.read_exact(&mut b)?;
            u32::from_le_bytes(b) as usize
        }
        v => return Err(bad(path, format!("format version {v} is not read"))),
    };
    if hlen > MAX_HEADER {
        return Err(bad(path, format!("header length {hlen} exceeds {MAX_HEADER} bytes")));
    }
    let mut h = vec![0u8; hlen];
    f.read_exact(&mut h)?;
    let header = String::from_utf8_lossy(&h).to_string();
    let descr = field(&header, "descr").ok_or_else(|| bad(path, "header has no descr"))?;
    let descr = descr.trim_start_matches(['\'', '"']);
    let dtype: String = descr.chars().take_while(|c| *c != '\'' && *c != '"').collect();
    if field(&header, "fortran_order").is_some_and(|v| v.starts_with("True")) {
        return Err(bad(path, "Fortran order is not read"));
    }
    let shape_txt = field(&header, "shape").ok_or_else(|| bad(path, "header has no shape"))?;
    let inner: String = shape_txt.trim_start_matches('(').chars().take_while(|c| *c != ')').collect();
    let shape: Vec<usize> = inner
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>().map_err(|_| bad(path, format!("shape `{inner}`"))))
        .collect::<io::Result<_>>()?;
    // element counts are checked: a crafted shape whose product wraps must not read as a small or empty array
    let n = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| bad(path, format!("shape {shape:?} overflows")))?;
    let mut body = Vec::new();
    f.read_to_end(&mut body)?;
    let (size, conv): (usize, fn(&[u8]) -> f64) = match dtype.as_str() {
        "<f8" => (8, |b| f64::from_le_bytes(b.try_into().unwrap_or([0; 8]))),
        "<f4" => (4, |b| f32::from_le_bytes(b.try_into().unwrap_or([0; 4])) as f64),
        "<i8" => (8, |b| i64::from_le_bytes(b.try_into().unwrap_or([0; 8])) as f64),
        "<i4" => (4, |b| i32::from_le_bytes(b.try_into().unwrap_or([0; 4])) as f64),
        "<u4" => (4, |b| u32::from_le_bytes(b.try_into().unwrap_or([0; 4])) as f64),
        d => return Err(bad(path, format!("dtype `{d}` is not read (f4, f8, i4, i8, u4 are)"))),
    };
    let want = n.checked_mul(size).ok_or_else(|| bad(path, format!("shape {shape:?} overflows")))?;
    if body.len() != want {
        return Err(bad(path, format!("{} data bytes, the shape {shape:?} needs {want}", body.len())));
    }
    Ok(Array { shape, data: body.chunks_exact(size).map(conv).collect() })
}

/// Which element type [`write`] stores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    F4,
    F8,
    I8,
}

/// Writes an `.npy` file (format version 1).
pub fn write(path: &Path, shape: &[usize], data: &[f64], dtype: Dtype) -> io::Result<()> {
    let n: usize = shape.iter().product();
    if n != data.len() {
        return Err(bad(path, format!("{} values for shape {shape:?}", data.len())));
    }
    let descr = match dtype {
        Dtype::F4 => "<f4",
        Dtype::F8 => "<f8",
        Dtype::I8 => "<i8",
    };
    let dims = match shape.len() {
        1 => format!("({},)", shape[0]),
        _ => format!("({})", shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(", ")),
    };
    let mut header = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {dims}, }}");
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut out = Vec::with_capacity(10 + header.len() + data.len() * 8);
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    for v in data {
        match dtype {
            Dtype::F4 => out.extend_from_slice(&(*v as f32).to_le_bytes()),
            Dtype::F8 => out.extend_from_slice(&v.to_le_bytes()),
            Dtype::I8 => out.extend_from_slice(&(*v as i64).to_le_bytes()),
        }
    }
    let tmp = path.with_extension("npy.part");
    std::fs::File::create(&tmp)?.write_all(&out)?;
    std::fs::rename(&tmp, path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arrays_round_trip_in_every_written_type() {
        let d = std::env::temp_dir().join(format!("npy-rt-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        for (t, v) in [(Dtype::F8, 0.1f64), (Dtype::F4, 0.5), (Dtype::I8, 3.0)] {
            let p = d.join("a.npy");
            let data: Vec<f64> = (0..6).map(|i| i as f64 * v).collect();
            write(&p, &[2, 3], &data, t).unwrap();
            let a = read(&p).unwrap();
            assert_eq!(a.shape, [2, 3]);
            assert_eq!(a.row(1), &data[3..]);
        }
        let p = d.join("b.npy");
        write(&p, &[4], &[1.0, 2.0, 3.0, 4.0], Dtype::F8).unwrap();
        assert_eq!(read(&p).unwrap().shape, [4]);
        std::fs::write(&p, b"not numpy").unwrap();
        assert!(read(&p).unwrap_err().to_string().contains("not an .npy"));
        std::fs::remove_dir_all(&d).ok();
    }

    /// An `.npy` file of format version 1: `header` (padded the way numpy pads it) and `body` after it.
    fn npy_bytes(header: &str, body: &[u8]) -> Vec<u8> {
        let mut h = header.to_string();
        while (10 + h.len() + 1) % 64 != 0 {
            h.push(' ');
        }
        h.push('\n');
        let mut out = b"\x93NUMPY\x01\x00".to_vec();
        out.extend_from_slice(&(h.len() as u16).to_le_bytes());
        out.extend_from_slice(h.as_bytes());
        out.extend_from_slice(body);
        out
    }

    #[test]
    fn crafted_headers_are_refused_without_wrapping_or_big_allocations() {
        let d = std::env::temp_dir().join(format!("npy-crafted-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join("crafted.npy");
        // a 4 GiB header length (version 2): refused before a buffer of that size is allocated
        let mut huge = b"\x93NUMPY\x02\x00".to_vec();
        huge.extend_from_slice(&u32::MAX.to_le_bytes());
        huge.extend_from_slice(b"{}");
        std::fs::write(&p, &huge).unwrap();
        assert!(read(&p).unwrap_err().to_string().contains("header length"));
        // 2^32 x 2^32 elements wraps to 0 in usize: refused, not read as an empty array
        let wrap = "{'descr': '<f8', 'fortran_order': False, 'shape': (4294967296, 4294967296), }";
        std::fs::write(&p, npy_bytes(wrap, &[])).unwrap();
        assert!(read(&p).unwrap_err().to_string().contains("overflows"));
        // a shape whose data is missing: refused with both byte counts
        let three = "{'descr': '<f8', 'fortran_order': False, 'shape': (3,), }";
        std::fs::write(&p, npy_bytes(three, &[0u8; 16])).unwrap();
        let e = read(&p).unwrap_err().to_string();
        assert!(e.contains("16 data bytes") && e.contains("needs 24"), "{e}");
        std::fs::write(&p, npy_bytes(three, &[0u8; 24])).unwrap();
        assert_eq!(read(&p).unwrap().shape, [3]);
        std::fs::remove_dir_all(&d).ok();
    }
}
