//! How many calibration rows each expert of a layer saw.
//!
//! An expert's down projection is encoded against the statistics of that expert's own activations, which exist only
//! for the tokens routed to it. With 512 experts and 16 active per token an expert sees about 3% of the calibration
//! tokens, and some see far fewer. This module makes that visible: every layer conversion reports the experts under a
//! floor, and never encodes one from a thin statistic without saying so.

use serde_json::{json, Value};

/// Rows routed to each expert of one layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Coverage {
    pub rows: Vec<u64>,
}

/// What to do with an expert whose row count is under the floor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColdPolicy {
    /// stop: the layer is not converted until the calibration covers every expert
    Refuse,
    /// encode the expert's down projection against the layer's pooled activation statistic, and name it in the report
    Pooled,
}

impl Coverage {
    /// From a capture's routing counts (`capture.json`, `routing_counts`).
    pub fn new(rows: Vec<u64>, experts: usize) -> Result<Coverage, String> {
        if rows.len() != experts {
            return Err(format!("routing counts for {} experts, the layer has {experts}", rows.len()));
        }
        Ok(Coverage { rows })
    }

    /// The experts with fewer than `floor` rows, ascending.
    pub fn cold(&self, floor: u64) -> Vec<usize> {
        self.rows.iter().enumerate().filter(|(_, r)| **r < floor).map(|(e, _)| e).collect()
    }

    pub fn total(&self) -> u64 {
        self.rows.iter().sum()
    }

    /// The smallest, median and largest row counts and the experts under `floor`.
    pub fn report(&self, floor: u64) -> Value {
        let mut s = self.rows.clone();
        s.sort_unstable();
        let cold = self.cold(floor);
        json!({
            "experts": self.rows.len(), "floor": floor, "rows_total": self.total(),
            "rows_min": s.first(), "rows_median": s.get(s.len() / 2), "rows_max": s.last(),
            "cold": cold.len(), "cold_experts": cold, "never_routed": self.rows.iter().filter(|r| **r == 0).count(),
        })
    }
}

/// The smallest floor that makes sense for a `k`-wide input: fewer than `k` rows cannot span the input, whatever the
/// rows are. A recipe may ask for more.
pub fn rank_floor(k: usize) -> u64 {
    k as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn experts_under_the_floor_are_listed_in_order() {
        let c = Coverage::new(vec![900, 0, 1536, 1535, 40_000], 5).unwrap();
        assert_eq!(c.cold(rank_floor(1536)), vec![0, 1, 3]);
        assert_eq!(c.cold(0), Vec::<usize>::new());
        let r = c.report(1536);
        assert_eq!((r["cold"].as_u64(), r["never_routed"].as_u64(), r["rows_total"].as_u64()), (Some(3), Some(1), Some(43_971)));
        assert_eq!(r["rows_median"].as_u64(), Some(1535));
    }

    #[test]
    fn counts_for_another_expert_count_are_refused() {
        assert!(Coverage::new(vec![1, 2, 3], 4).unwrap_err().contains("3 experts"));
    }
}
