//! Multimodal feature splicing into the four-stream text embedding input.

pub fn splice_image_features(
    embeddings: &mut [f32],
    placeholder_rows: &[usize],
    features: &[f32],
    hidden: usize,
) -> Result<usize, String> {
    if hidden == 0 || embeddings.len() % hidden != 0 || features.len() != placeholder_rows.len() * hidden {
        return Err(format!(
            "vision splice shapes: embeddings {}, features {}, placeholders {}, hidden {hidden}",
            embeddings.len(),
            features.len(),
            placeholder_rows.len()
        ));
    }
    let rows = embeddings.len() / hidden;
    for &row in placeholder_rows {
        if row >= rows {
            return Err(format!("image placeholder row {row} is outside {rows} embedding rows"));
        }
    }
    for (index, &row) in placeholder_rows.iter().enumerate() {
        let dst = &mut embeddings[row * hidden..(row + 1) * hidden];
        dst.copy_from_slice(&features[index * hidden..(index + 1) * hidden]);
    }
    Ok(placeholder_rows.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_features_replace_only_placeholder_rows() {
        let mut embeddings = vec![0.0f32; 5 * 2];
        let replaced = splice_image_features(&mut embeddings, &[1, 3], &[1.0, 2.0, 3.0, 4.0], 2).unwrap();
        assert_eq!(replaced, 2);
        assert_eq!(embeddings, [0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 3.0, 4.0, 0.0, 0.0]);
        assert!(splice_image_features(&mut embeddings, &[0], &[1.0], 2).is_err());
    }
}
