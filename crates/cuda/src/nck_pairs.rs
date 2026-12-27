//! The routed experts' outputs between two ranks of a NemoChonk group (`csrc/nck_pairs.cu`): [`pack`] writes the weighted, BF16-rounded
//! outputs of the pairs this rank computed, which is all the combine reads of them, and [`combine_norm`] is
//! [`crate::nmc_ffn::combine_norm_for`] over those of the two ranks. The tests hold the two against that kernel byte for byte.

use crate::nmc_ffn::TOP_K;
use crate::rt::{CudaError, DevBuf, Stream};
use std::ops::Range;

mod ffi {
    use core::ffi::c_void;
    crate::launchers! {
        pub fn gb_nck_pairs_pack(
            latent: i32,
            y: *const f32,
            wts: *const f32,
            pick: *const i32,
            place: *const u32,
            lo: i32,
            hi: i32,
            out: *mut c_void,
            rows: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_nck_pairs_combine(
            latent: i32,
            mine: *const c_void,
            peer: *const c_void,
            pick: *const i32,
            place: *const u32,
            lo: i32,
            hi: i32,
            wn: *const f32,
            eps: f32,
            out: *mut c_void,
            rows: i32,
            stream: *mut c_void,
        ) -> i32;
    }
}

/// The routing of a call: the rows' picks (i32 `[rows][10]`), the experts this rank holds, and where a pair lies among its owner's packed
/// ones (u32 `[rows * 10]`; `None`: at its own index, in a buffer with a place for every pair).
#[derive(Clone, Copy)]
pub struct Pairs<'a> {
    pub latent: usize,
    pub pick: &'a DevBuf,
    pub own: &'a Range<usize>,
    pub place: Option<&'a DevBuf>,
    pub rows: usize,
}

impl Pairs<'_> {
    fn place(&self) -> *const u32 {
        self.place.map_or(core::ptr::null(), |p| p.ptr() as *const u32)
    }

    fn check(&self) {
        need(self.pick, self.rows * TOP_K * 4, "picks");
        if let Some(p) = self.place {
            need(p, self.rows * TOP_K * 4, "places");
        }
    }
}

fn need(buf: &DevBuf, bytes: usize, what: &str) {
    assert!(buf.bytes() >= bytes, "nck_pairs: {what} holds {} bytes, needs {bytes}", buf.bytes());
}

/// Gives every pair its place among its owner's, in pair order, and returns the pairs of `own` and of the others.
pub fn places(pick: &[i32], own: &Range<usize>, place: &mut [u32]) -> (usize, usize) {
    let (mut mine, mut peer) = (0u32, 0u32);
    for (e, at) in pick.iter().zip(place.iter_mut()) {
        let n = if own.contains(&(*e as usize)) { &mut mine } else { &mut peer };
        *at = *n;
        *n += 1;
    }
    (mine as usize, peer as usize)
}

/// `out[place][latent] = bf16(y * weight)` for this rank's pairs; `y` fp32 `[rows * 10][latent]`, `out` BF16. The caller holds `out` to
/// this rank's pairs (to every pair without places).
pub fn pack(st: &Stream, p: Pairs<'_>, y: &DevBuf, weights: &DevBuf, out: &mut DevBuf) -> Result<(), CudaError> {
    p.check();
    need(y, p.rows * TOP_K * p.latent * 4, "y");
    need(weights, p.rows * TOP_K * 4, "weights");
    CudaError::check(unsafe {
        ffi::gb_nck_pairs_pack(
            p.latent as i32,
            y.ptr() as *const f32,
            weights.ptr() as *const f32,
            p.pick.ptr() as *const i32,
            p.place(),
            p.own.start as i32,
            p.own.end as i32,
            out.ptr(),
            p.rows as i32,
            st.raw(),
        )
    })
}

/// The combined, normed latent rows (BF16 `[rows][latent]`) of the two ranks' packed products.
pub fn combine_norm(
    st: &Stream,
    p: Pairs<'_>,
    mine: &DevBuf,
    peer: &DevBuf,
    norm: &DevBuf,
    eps: f32,
    out: &mut DevBuf,
) -> Result<(), CudaError> {
    p.check();
    need(norm, p.latent * 4, "norm weight");
    need(out, p.rows * p.latent * 2, "output");
    CudaError::check(unsafe {
        ffi::gb_nck_pairs_combine(
            p.latent as i32,
            mine.ptr(),
            peer.ptr(),
            p.pick.ptr() as *const i32,
            p.place(),
            p.own.start as i32,
            p.own.end as i32,
            norm.ptr() as *const f32,
            eps,
            out.ptr(),
            p.rows as i32,
            st.raw(),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nck_geom::Geom;

    #[test]
    fn every_pair_has_a_place_among_its_owners() {
        let mut at = [9; 6];
        assert_eq!(places(&[3, 300, 255, 256, 0, 511], &(0..256), &mut at), (3, 3));
        assert_eq!(at, [0, 0, 1, 1, 2, 2]);
        assert_eq!(places(&[3, 300, 255, 256, 0, 511], &(256..512), &mut at), (3, 3));
        assert_eq!(at, [0, 0, 1, 1, 2, 2]);
        assert_eq!(places(&[1, 2], &(256..512), &mut at[..2]), (0, 2));
    }

    /// Both ranks' packed products combined are the single kernel's rows, with products that round to either zero, any split of the
    /// picks (all on one rank included), calls on both sides of 128 rows, and with and without places.
    #[test]
    fn two_ranks_products_combine_to_the_single_kernels_rows() {
        if !crate::rt::device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
        let st = Stream::new().unwrap();
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for g in [Geom::NANO, Geom::FLASH] {
            let l = g.latent;
            for (rows, share) in [(1usize, 50), (3, 0), (4, 100), (128, 50), (129, 50), (1000, 30)] {
                let n = rows * TOP_K;
                let pick: Vec<i32> = (0..n).map(|_| (next() % 256) as i32 + if next() % 100 < share { 0 } else { 256 }).collect();
                let y: Vec<u32> = (0..n * l)
                    .map(|i| match (rows, next() % 1024) {
                        // the last call also has a few values of any bit pattern, NaN and infinities among them
                        (1000, 0) if i % 64 == 0 => next() as u32,
                        (_, 1) => (-0.0f32).to_bits(),
                        // the smallest values of either sign: their products round to a zero of that sign
                        (_, 2) => 1,
                        (_, 3) => 0x8000_0001,
                        _ => (((i as f32) * 0.37).sin() * (next() % 1000) as f32 * 1e-2).to_bits(),
                    })
                    .collect();
                // one weight in eight is zero: a whole pair of zeros of both signs
                let w: Vec<f32> = (0..n).map(|_| if next() % 8 == 0 { 0.0 } else { (next() % 1000) as f32 * 1.7e-3 }).collect();
                let norm: Vec<f32> = (0..l).map(|_| 0.5 + (next() % 1000) as f32 * 1e-3).collect();
                let (y, w, norm) =
                    (DevBuf::from_slice(&y).unwrap(), DevBuf::from_slice(&w).unwrap(), DevBuf::from_slice(&norm).unwrap());
                let dpick = DevBuf::from_slice(&pick).unwrap();
                let mut want = DevBuf::zeroed(rows * l * 2).unwrap();
                crate::nmc_ffn::combine_norm_for(g, &st, &y, &w, &norm, 1e-5, &mut want, rows).unwrap();
                st.sync().unwrap();
                let want = want.to_vec::<u16>().unwrap();
                assert!(want.iter().any(|&v| v & 0x7fff != 0 && v & 0x7f80 != 0x7f80), "no finite value to compare");
                let mut at = vec![0u32; n];
                let (low, high) = places(&pick, &(0..256), &mut at);
                let at = DevBuf::from_slice(&at).unwrap();
                for placed in [false, true] {
                    let place = placed.then_some(&at);
                    let mut packed = [low, high].map(|c| DevBuf::zeroed(if placed { c.max(1) } else { n } * l * 2).unwrap());
                    for (rank, own) in [0..256, 256..512].iter().enumerate() {
                        pack(&st, Pairs { latent: l, pick: &dpick, own, place, rows }, &y, &w, &mut packed[rank]).unwrap();
                    }
                    for (rank, own) in [0..256, 256..512].iter().enumerate() {
                        let mut out = DevBuf::zeroed(rows * l * 2).unwrap();
                        let p = Pairs { latent: l, pick: &dpick, own, place, rows };
                        combine_norm(&st, p, &packed[rank], &packed[1 - rank], &norm, 1e-5, &mut out).unwrap();
                        st.sync().unwrap();
                        let got = out.to_vec::<u16>().unwrap();
                        let bad = got.iter().zip(&want).filter(|(a, b)| a != b).count();
                        assert_eq!(bad, 0, "latent {l}, {rows} rows, rank {rank}, places {placed}");
                    }
                }
            }
        }
    }
}
