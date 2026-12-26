//! Numeric readout at the decision model's readout rows.
//!
//! The readout is deliberately small and exact: collect the logits of the trained option label tokens, subtract the
//! row maximum, exponentiate after temperature scaling, normalize, and select the first maximum. No generation step is
//! involved; the row already is the complete answer distribution.

/// Per-option probability data in caller-visible option order.
#[derive(Clone, Debug, PartialEq)]
pub struct OptionProbability {
    pub code: String,
    pub label: String,
    pub token_id: u32,
    pub logit: f64,
    pub probability: f64,
}

/// The numeric answer for one question.
#[derive(Clone, Debug, PartialEq)]
pub struct DecisionReadout {
    pub options: Vec<OptionProbability>,
    /// First maximum in option order, matching the Nemotron/System-One tie rule.
    pub selected_index: usize,
    pub selected_code: String,
    pub selected_label: String,
    /// Probability of the selected option.
    pub confidence: f64,
    /// `sum(index * probability)` for `score` questions.
    pub expected_score: Option<f64>,
    /// The noul semantic value (`false`/`true`) for noul questions.
    pub noul_option: Option<String>,
}

/// Numerically stable softmax of logits after temperature scaling. Temperature scales the logits by division, as in
/// the serving reference.
pub fn softmax(logits: &[f32], temperature: f64) -> Result<Vec<f64>, String> {
    if logits.is_empty() {
        return Err("decision readout needs at least one label logit".into());
    }
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(format!("decision temperature {temperature} is not finite and positive"));
    }
    let scaled: Vec<f64> = logits
        .iter()
        .map(|&x| {
            let x = x as f64 / temperature;
            if !x.is_finite() {
                Err("decision readout logit is not finite".to_string())
            } else {
                Ok(x)
            }
        })
        .collect::<Result<_, _>>()?;
    let max = scaled.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = scaled.iter().map(|x| (x - max).exp()).collect();
    let sum: f64 = exps.iter().sum();
    if !sum.is_finite() || sum <= 0.0 {
        return Err("decision readout softmax underflowed".into());
    }
    Ok(exps.into_iter().map(|x| x / sum).collect())
}

/// Read one `choice`, `score` or `noul` distribution. `codes`, `labels` and `token_ids` must be the same length and in
/// the same option order. Ties select the first maximum.
pub fn readout(
    logits_row: &[f32],
    kind: &str,
    codes: &[String],
    labels: &[String],
    token_ids: &[u32],
    temperature: f64,
    noul_options: Option<&[String; 2]>,
) -> Result<DecisionReadout, String> {
    if codes.len() != labels.len() || codes.len() != token_ids.len() || codes.is_empty() {
        return Err("decision readout codes, labels and token ids must be nonempty and equally long".into());
    }
    let vocab = logits_row.len();
    if token_ids.iter().any(|&id| id as usize >= vocab) {
        return Err(format!("a decision label token id is outside the logits row of {vocab} values"));
    }
    let logits: Vec<f32> = token_ids.iter().map(|&id| logits_row[id as usize]).collect();
    let probabilities = softmax(&logits, temperature)?;
    let mut selected_index = 0usize;
    for (i, &p) in probabilities.iter().enumerate().skip(1) {
        if p > probabilities[selected_index] {
            selected_index = i;
        }
    }
    let options = codes
        .iter()
        .zip(labels)
        .zip(token_ids)
        .zip(logits.iter().copied())
        .zip(probabilities.iter().copied())
        .map(|((((code, label), &token_id), logit), probability)| OptionProbability {
            code: code.clone(),
            label: label.clone(),
            token_id,
            logit: logit as f64,
            probability,
        })
        .collect::<Vec<_>>();
    let expected_score =
        if kind == "score" { Some(probabilities.iter().enumerate().map(|(i, p)| i as f64 * p).sum()) } else { None };
    let noul_option = if kind == "noul" {
        let names = noul_options.ok_or("noul readout needs the two noul option names")?;
        if codes.len() != 2 {
            return Err("noul readout needs exactly two options".into());
        }
        Some(names[selected_index].clone())
    } else {
        None
    };
    Ok(DecisionReadout {
        options,
        selected_index,
        selected_code: codes[selected_index].clone(),
        selected_label: labels[selected_index].clone(),
        confidence: probabilities[selected_index],
        expected_score,
        noul_option,
    })
}

/// Encode every trained label and require exactly one token. A multi-token label cannot be read from a single model
/// row and is refused before serving rather than silently compared against a mismatched logit.
pub fn label_token_ids<E>(labels: &[String], mut encode: impl FnMut(&str) -> Result<Vec<u32>, E>) -> Result<Vec<u32>, String>
where
    E: std::fmt::Display,
{
    labels
        .iter()
        .map(|label| {
            let ids = encode(label).map_err(|e| format!("label {label:?} could not be tokenized: {e}"))?;
            match ids.as_slice() {
                [id] => Ok(*id),
                _ => Err(format!("label {label:?} tokenizes to {} tokens, not exactly one", ids.len())),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row() -> Vec<f32> {
        let mut row = vec![-100.0f32; 256];
        row[10] = 1.0;
        row[11] = 3.0;
        row[12] = 3.0;
        row[13] = -1.0;
        row
    }

    fn parts() -> (Vec<String>, Vec<String>, Vec<u32>) {
        (
            vec!["A".into(), "B".into(), "C".into(), "D".into()],
            vec!["no".into(), "maybe".into(), "yes".into(), "unknown".into()],
            vec![10, 11, 12, 13],
        )
    }

    #[test]
    fn softmax_is_normalized_temperature_scaled_and_stable() {
        let p = softmax(&[1000.0, 1001.0], 1.0).unwrap();
        assert!((p[0] + p[1] - 1.0).abs() < 1e-15);
        assert!((p[1] - 0.7310585786300049).abs() < 1e-12);
        let cold = softmax(&[1.0, 3.0], 2.0).unwrap();
        let hot = softmax(&[1.0, 3.0], 0.5).unwrap();
        assert!(cold[1] < p_less_hot(hot[1]));
    }

    fn p_less_hot(x: f64) -> f64 {
        x
    }

    #[test]
    fn first_maximum_wins_choice_ties() {
        let (codes, labels, ids) = parts();
        let r = readout(&row(), "choice", &codes, &labels, &ids, 1.0, None).unwrap();
        assert_eq!(r.selected_index, 1);
        assert_eq!(r.selected_code, "B");
        assert_eq!(r.confidence, r.options[1].probability);
        assert_eq!(r.options.len(), 4);
        assert!(r.options[1].probability > r.options[0].probability);
        assert_eq!(r.expected_score, None);
    }

    #[test]
    fn score_is_the_probability_weighted_zero_based_index() {
        let (codes, labels, ids) = parts();
        let r = readout(&row(), "score", &codes, &labels, &ids, 1.0, None).unwrap();
        let want: f64 = r.options.iter().enumerate().map(|(i, o)| i as f64 * o.probability).sum();
        assert_eq!(r.expected_score, Some(want));
    }

    #[test]
    fn noul_maps_index_zero_to_false_and_index_one_to_true() {
        let row = vec![0.0f32, 2.0];
        let r = readout(
            &row,
            "noul",
            &["A".into(), "B".into()],
            &["no".into(), "yes".into()],
            &[0, 1],
            1.0,
            Some(&["false".into(), "true".into()]),
        )
        .unwrap();
        assert_eq!(r.selected_index, 1);
        assert_eq!(r.noul_option.as_deref(), Some("true"));
    }

    #[test]
    fn malformed_rows_and_multitoken_labels_are_refused() {
        let (codes, labels, ids) = parts();
        assert!(readout(&row(), "choice", &codes, &labels, &[10, 999, 12, 13], 1.0, None).is_err());
        assert!(readout(&row(), "choice", &codes, &labels, &ids, 0.0, None).is_err());
        assert_eq!(label_token_ids(&["A".to_string()], |_| Ok::<Vec<u32>, &'static str>(vec![7])).unwrap(), vec![7]);
        assert!(label_token_ids(&["AB".to_string()], |_| Ok::<Vec<u32>, &'static str>(vec![7, 8])).is_err());
    }
}
