use lau_chaos_theory::*;

#[test]
fn logistic_lyapunov_exact_cases() {
    let f = |r: f64| move |x: f64| r * x * (1.0 - x);
    let df = |r: f64| move |x: f64| r * (1.0 - 2.0 * x);
    let lam4 = lyapunov_exponent_map(f(4.0), df(4.0), 0.3, 100_000);
    assert!((lam4 - std::f64::consts::LN_2).abs() < 0.01, "{lam4}");
    // Fixed point at r=2.5: lambda = ln|f'(0.6)| = ln 0.5.
    // Regression: transient iterates must not inflate the average.
    let lam25 = lyapunov_exponent_map(f(2.5), df(2.5), 0.3, 10_000);
    assert!((lam25 - 0.5f64.ln()).abs() < 0.01, "{lam25}");
}

#[test]
fn feigenbaum_estimate_is_positive_ratio() {
    let d = estimate_feigenbaum_delta(&[3.0, 3.44949, 3.54409, 3.564407]);
    assert!((d - 4.6562).abs() < 0.001, "{d}");
    assert!((verify_feigenbaum_delta() - d).abs() < 0.01);
}
