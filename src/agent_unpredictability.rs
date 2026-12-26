//! Agent unpredictability analysis — measuring and characterizing chaotic behavior in agent systems.

use serde::{Deserialize, Serialize};
// Sensitivity and fractal dimension imports used by analysis functions
use crate::symbolic::{encode_itinerary, shannon_entropy_rate, topological_entropy, Partition};

/// Metric type for agent behavior.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum BehaviorMetric {
    /// Raw scalar observations.
    Scalar(Vec<f64>),
    /// Vector observations (e.g., multi-dimensional state).
    Vector(Vec<Vec<f64>>),
    /// Categorical/discrete observations.
    Categorical(Vec<usize>),
}

/// Result of unpredictability analysis.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnpredictabilityReport {
    /// Estimated Lyapunov exponent (positive = chaotic).
    pub lyapunov_exponent: f64,
    /// Whether the behavior is classified as chaotic.
    pub is_chaotic: bool,
    /// Correlation dimension estimate (if applicable).
    pub correlation_dim: Option<f64>,
    /// Shannon entropy rate of symbolic encoding.
    pub entropy_rate: f64,
    /// Topological entropy estimate.
    pub topological_entropy: f64,
    /// Predictability score (0 = perfectly predictable, 1 = maximally unpredictable).
    pub unpredictability_score: f64,
    /// Qualitative description.
    pub description: String,
}

/// Analyze unpredictability of a scalar time series.
///
/// Fits a local 1D map model and computes Lyapunov exponent,
/// then supplements with entropy-based measures.
pub fn analyze_scalar_unpredictability(
    series: &[f64],
    partition_boundaries: Vec<f64>,
) -> UnpredictabilityReport {
    let unknown = |description: &str| UnpredictabilityReport {
        lyapunov_exponent: f64::NAN,
        is_chaotic: false,
        correlation_dim: None,
        entropy_rate: f64::NAN,
        topological_entropy: f64::NAN,
        unpredictability_score: f64::NAN,
        description: description.to_string(),
    };
    if series.len() < 10 {
        return unknown("Insufficient data");
    }
    if series.iter().any(|x| !x.is_finite()) {
        return unknown("The series has values that are not finite numbers");
    }

    // Symbolic encoding
    let partition = Partition::new(partition_boundaries);
    let symbols = encode_itinerary(series, &partition);

    // Entropy measures
    let entropy_rate = shannon_entropy_rate(&symbols);
    let topo_entropy = topological_entropy(&symbols, 5.min(series.len() / 2));

    let period = exact_period(series);
    // Estimate the exponent from the divergence of near neighbours
    let le = match period {
        Some(_) => f64::NAN,
        None => estimate_lyapunov_from_series(series),
    };
    let chaotic = le > CHAOS_THRESHOLD;

    let score = if period.is_some() {
        0.0
    } else if le.is_nan() {
        f64::NAN
    } else {
        let le_component = (le / 2.0).clamp(0.0, 1.0);
        let entropy_component = (entropy_rate / 2.0f64.ln()).clamp(0.0, 1.0);
        0.5 * le_component + 0.5 * entropy_component
    };

    let description = match period {
        Some(p) => format!("Repeats with period {p}"),
        None if le.is_nan() => "Not known: too few near neighbours".to_string(),
        None if chaotic => {
            "Nearby states diverge: chaos, or noise, which this cannot tell apart".to_string()
        }
        None => "No clear divergence of nearby states".to_string(),
    };

    UnpredictabilityReport {
        lyapunov_exponent: le,
        is_chaotic: chaotic,
        correlation_dim: None,
        entropy_rate,
        topological_entropy: topo_entropy,
        unpredictability_score: score,
        description,
    }
}

/// Smallest exponent, in nats per step, that is reported as chaos.
const CHAOS_THRESHOLD: f64 = 0.1;

fn spread(series: &[f64]) -> f64 {
    let lo = series.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = series.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    hi - lo
}

/// The period, if the whole series repeats at least three times over.
fn exact_period(series: &[f64]) -> Option<usize> {
    let tol = 1e-8 * spread(series);
    (1..=(series.len() / 3).min(1000))
        .find(|&p| (p..series.len()).all(|i| (series[i] - series[i - p]).abs() <= tol))
}

/// Mean of ln(d1/d0) over pairs of nearest neighbours, where a state is two
/// successive values. NaN if there are too few near pairs to say.
fn estimate_lyapunov_from_series(series: &[f64]) -> f64 {
    let n = series.len();
    let range = spread(series);
    if n < 20 || !(range > 0.0 && range.is_finite()) {
        return f64::NAN;
    }
    let dist = |i: usize, j: usize| (series[i] - series[j]).hypot(series[i - 1] - series[j - 1]);
    let (near, tiny) = (0.1 * range, 1e-10 * range);
    // At most about 2000 query points, so long series stay quick.
    let stride = (n / 2000).max(1);
    let mut sum = 0.0;
    let mut count = 0usize;
    for i in (1..n - 1).step_by(stride) {
        let nearest = (1..n - 1)
            .filter(|&j| i.abs_diff(j) >= 5)
            .map(|j| (dist(i, j), j))
            .filter(|&(d, _)| d > tiny && d < near)
            .min_by(|a, b| a.0.total_cmp(&b.0));
        if let Some((d0, j)) = nearest {
            let d1 = dist(i + 1, j + 1);
            if d1 > 0.0 {
                sum += (d1 / d0).ln();
                count += 1;
            }
        }
    }
    if count < 10 {
        f64::NAN
    } else {
        sum / count as f64
    }
}

/// Agent behavior profile — summary statistics for monitoring.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentProfile {
    pub variance: f64,
    pub autocorrelation_lag1: f64,
    pub entropy_rate: f64,
    pub unpredictability_score: f64,
    pub behavioral_regime: BehavioralRegime,
}

/// Classification of agent behavioral regime.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum BehavioralRegime {
    FixedPoint,
    Periodic,
    Quasiperiodic,
    Chaotic,
    Unknown,
}

/// Build an agent behavior profile from a scalar time series.
pub fn build_agent_profile(series: &[f64]) -> AgentProfile {
    let n = series.len() as f64;
    if n < 3.0 || series.iter().any(|x| !x.is_finite()) {
        return AgentProfile {
            variance: f64::NAN,
            autocorrelation_lag1: f64::NAN,
            entropy_rate: f64::NAN,
            unpredictability_score: f64::NAN,
            behavioral_regime: BehavioralRegime::Unknown,
        };
    }

    // Variance
    let mean: f64 = series.iter().sum::<f64>() / n;
    let variance: f64 = series.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n;

    // Autocorrelation at lag 1
    let mut num = 0.0;
    let mut den = 0.0;
    for i in 1..series.len() {
        num += (series[i] - mean) * (series[i - 1] - mean);
    }
    for x in series {
        den += (x - mean).powi(2);
    }
    let acf1 = if den.abs() > 1e-15 { num / den } else { 0.0 };

    let report = analyze_scalar_unpredictability(series, vec![mean]);

    let regime = match exact_period(series) {
        Some(1) => BehavioralRegime::FixedPoint,
        Some(_) => BehavioralRegime::Periodic,
        None if report.is_chaotic => BehavioralRegime::Chaotic,
        None => BehavioralRegime::Unknown,
    };

    AgentProfile {
        variance,
        autocorrelation_lag1: acf1,
        entropy_rate: report.entropy_rate,
        unpredictability_score: report.unpredictability_score,
        behavioral_regime: regime,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_constant_series() {
        let series = vec![1.0; 100];
        let profile = build_agent_profile(&series);
        assert_eq!(profile.behavioral_regime, BehavioralRegime::FixedPoint);
        assert!(profile.variance < 1e-10);
    }

    #[test]
    fn test_periodic_series() {
        let series: Vec<f64> = (0..200).map(|i| (i as f64 * 0.1).sin()).collect();
        let profile = build_agent_profile(&series);
        assert!(profile.autocorrelation_lag1.abs() > 0.5);
    }

    #[test]
    fn test_chaotic_logistic_series() {
        let mut x = 0.1_f64;
        let mut series = Vec::new();
        for _ in 0..500 {
            series.push(x);
            x = 4.0 * x * (1.0 - x);
        }
        let report = analyze_scalar_unpredictability(&series, vec![0.5]);
        assert!(
            report.lyapunov_exponent > -0.5,
            "Should show some divergence, got LE={}",
            report.lyapunov_exponent
        );
    }

    #[test]
    fn test_unpredictability_report() {
        let series: Vec<f64> = (0..100).map(|i| (i as f64 * 0.5).sin()).collect();
        let report = analyze_scalar_unpredictability(&series, vec![0.0]);
        assert!(!report.is_chaotic);
        assert!(!report.description.is_empty());
    }

    #[test]
    fn test_insufficient_data() {
        let series = vec![1.0, 2.0];
        let report = analyze_scalar_unpredictability(&series, vec![1.5]);
        assert!(report.unpredictability_score.is_nan());
    }

    #[test]
    fn test_agent_profile_random() {
        // Pseudo-random series
        let series: Vec<f64> = (0..500)
            .map(|i| {
                let x = ((i as f64 * 127.1 + 311.7).sin() * 43758.5453) % 1.0;
                x.abs()
            })
            .collect();
        let profile = build_agent_profile(&series);
        assert!(
            profile.variance > 0.01,
            "Random series should have variance > 0"
        );
    }
}
