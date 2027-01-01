use lau_chaos_theory::*;
use nalgebra::{DMatrix, DVector};

fn logistic(r: f64, x0: f64, n: usize) -> Vec<f64> {
    let mut x = x0;
    for _ in 0..1000 {
        x = r * x * (1.0 - x);
    }
    (0..n)
        .map(|_| {
            x = r * x * (1.0 - x);
            x
        })
        .collect()
}

#[test]
fn series_exponent_matches_ln_2_for_the_logistic_map() {
    let rep = analyze_scalar_unpredictability(&logistic(4.0, 0.1234, 3000), vec![0.5]);
    assert!(
        (rep.lyapunov_exponent - 2f64.ln()).abs() < 0.1,
        "{}",
        rep.lyapunov_exponent
    );
    assert!(rep.is_chaotic);
    // and regular series are not called chaotic
    for s in [
        logistic(3.2, 0.3, 500),
        (0..3000).map(|i| (i as f64 * 0.1).sin()).collect(),
        vec![2.0; 50],
    ] {
        assert!(!analyze_scalar_unpredictability(&s, vec![0.5]).is_chaotic);
    }
}

#[test]
fn entropy_rate_weights_each_state() {
    // two symbols: the rate can never pass ln 2
    let s: Vec<usize> = logistic(4.0, 0.1234, 3000)
        .iter()
        .map(|&x| (x > 0.5) as usize)
        .collect();
    assert!((shannon_entropy_rate(&s) - 2f64.ln()).abs() < 0.02);
}

#[test]
fn map_exponent_leaves_out_the_transient() {
    let le = lyapunov_exponent_map(|x| x, |_| 2.0, 1.0, 1000);
    assert!((le - 2f64.ln()).abs() < 1e-9, "{le}");
}

#[test]
fn flow_exponent_of_a_linear_system() {
    let f = |x: &DVector<f64>| (x * -14.0, DMatrix::from_element(1, 1, -14.0));
    let le = lyapunov_exponents_flow(f, &DVector::from_element(1, 1.0), 0.01, 1000, 7);
    assert!((le[0] + 14.0).abs() < 0.01, "{}", le[0]);
}

#[test]
fn kaplan_yorke_of_a_contracting_system_is_zero() {
    assert_eq!(kaplan_yorke_dimension(&[-1.0, -2.0]), 0.0);
}

#[test]
fn normal_forms_are_named() {
    use BifurcationType::*;
    assert_eq!(classify_bifurcation(1.0, -2.0, 1.0), SaddleNode);
    assert_eq!(classify_bifurcation(1.0, -2.0, 0.0), Transcritical);
    assert_eq!(classify_bifurcation(1.0, 0.0, 0.0), Pitchfork);
}

#[test]
fn smooth_escape_uses_log_base_two() {
    // c = 3 escapes at i = 1 with |z| = 3
    let want = 2.0 - (3f64.ln() / 2f64.ln()).log2();
    assert!((mandelbrot(3.0, 0.0, 50).smooth_escape.unwrap() - want).abs() < 1e-12);
    assert!(!mandelbrot(f64::NAN, 0.0, 50).in_set);
}

#[test]
fn period_doublings_and_superstable_points() {
    // values from Strogatz, Nonlinear Dynamics and Chaos, section 10
    let p = logistic_bifurcation_points(2.8, 3.55, 3000);
    assert!(p.iter().any(|r| (r - 3.0).abs() < 0.01), "{p:?}");
    assert!((superstable_parameter(1) - 3.236068).abs() < 1e-4);
    assert!((superstable_parameter(2) - 3.498562).abs() < 1e-4);
    let d = estimate_feigenbaum_delta(&[3.0, 3.449490, 3.544090]);
    assert!((d - 4.7515).abs() < 0.01, "{d}");
}
