//! The tensor-parallel rendezvous nonce is 32 bytes from the kernel's random source on every platform that builds `gb-model`:
//! `getrandom(2)` on Linux, `getentropy(2)` on macOS. A buffer that was never filled would read as all zeros, and two draws
//! would then be equal, so both are checked here.

use gb_model::tp_auth::fresh_nonce;

#[test]
fn fresh_nonce_is_filled_from_the_kernel_on_this_platform() {
    let a = fresh_nonce().expect("the kernel's random source");
    let b = fresh_nonce().expect("the kernel's random source");
    assert_ne!(a, [0u8; 32], "the first nonce is all zeros: the buffer was not filled");
    assert_ne!(b, [0u8; 32], "the second nonce is all zeros: the buffer was not filled");
    assert_ne!(a, b, "two draws from the kernel's random source were equal");
}
