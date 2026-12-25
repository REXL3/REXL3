## New features and improvements

- Added Day-0 support for `tencent/Hy4-flash` and `tencent/Hy4.1-flash`: a 42-layer trunk with hyper-connection
  residual streams, gated multi-head latent attention switching between sparse and sliding-window layers, and a
  latent-space mixture-of-experts feed-forward stage. The large Engram n-gram tables are streamed from NVMe instead
  of being held in device memory.
- Speculative decoding covers both drafted variants: `Hy4-flash` uses the 5-step DFly2.0 drafter, while
  `Hy4.1-flash` adds the 7-step DFly2.1 drafter with `fuse012` draft fusion, low-rank logit correction, and
  anchor-based sampling. Decode runs under CUDA graphs and supports prefix caching.
