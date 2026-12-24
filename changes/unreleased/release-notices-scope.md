## Bug fixes

- `NOTICE` and `THIRD_PARTY_NOTICES.md` on main are again the versions of the engine source beside them. The attributions
  of kernels, a tokenizer and test data added with v0.1.5 were only in the engine source archive (#265).
- A release pull request may now carry these two files. The scope check refused them, which is why they fell behind (#265).
