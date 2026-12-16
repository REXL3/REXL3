# Output-correction fixture

`fixture.safetensors` and `fixture.json` are a small synthetic case (64 inputs, 32 intermediate values, 486 rows over 40
documents, random weights) produced by the reference implementation the quantizer's output correction is checked
against (`tests/output_correction.rs`). No model weights are included. `fixture.json` holds the reference's chosen
strength, its held-out errors and the gate's decision; the safetensors file holds the inputs, the train sums and the
corrected weight.
