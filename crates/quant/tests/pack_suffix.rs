//! The quantizer names its packs with the project's suffix, `-SAGE-REXL3` (method first, engine second).

#[test]
fn packs_carry_the_sage_rexl3_suffix() {
    assert_eq!(gb_quant::PACK_SUFFIX, "-SAGE-REXL3");
}
