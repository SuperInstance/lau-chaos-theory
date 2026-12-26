//! Sensitivity analysis — Lyapunov exponents for maps and continuous systems.

use nalgebra::{DMatrix, DVector};

/// Most iterations or steps an exponent estimate runs. More gives NaN.
const MAX_ITER: usize = 100_000_000;

/// Compute the Lyapunov exponent for a 1D map x_{n+1} = f(x_n).
///
/// Uses the formula: λ = (1/N) Σ ln|f'(x_n)|
pub fn lyapunov_exponent_map<F, G>(f: F, df: G, x0: f64, n: usize) -> f64
where
    F: Fn(f64) -> f64,
    G: Fn(f64) -> f64,
{
    if n == 0 || n > MAX_ITER {
        return f64::NAN;
    }
    let mut x = x0;
    for _ in 0..n / 10 {
        x = f(x);
    }
    let mut sum = 0.0;
    for _ in 0..n {
        if !x.is_finite() {
            return f64::NAN;
        }
        // A zero derivative gives -inf: the orbit is superstable.
        sum += df(x).abs().ln();
        x = f(x);
    }
    sum / n as f64
}

/// Compute all Lyapunov exponents for an n-dimensional map.
///
/// Uses QR decomposition method for the Jacobian product.
pub fn lyapunov_exponents_map<F, G>(f: F, _jacobian: G, x0: &DVector<f64>, n: usize) -> Vec<f64>
where
    F: Fn(&DVector<f64>) -> (DVector<f64>, DMatrix<f64>),
    G: Fn(&DVector<f64>) -> (DVector<f64>, DMatrix<f64>),
{
    let dim = x0.nrows();
    let unknown = vec![f64::NAN; dim];
    if n == 0 || n > MAX_ITER {
        return unknown;
    }
    let mut x = x0.clone();
    let mut q = DMatrix::<f64>::identity(dim, dim);
    let mut sums = vec![0.0f64; dim];
    let transient = n / 10;

    for i in 0..(n + transient) {
        let (x_new, jac) = f(&x);
        if x_new.nrows() != dim || jac.nrows() != dim || jac.ncols() != dim {
            return unknown;
        }
        x = x_new;
        let qr = (jac * &q).qr();
        let r = qr.r();
        q = qr.q();
        if !x.iter().all(|v| v.is_finite()) {
            return unknown;
        }
        if i >= transient {
            for (j, sum) in sums.iter_mut().enumerate() {
                *sum += r[(j, j)].abs().ln();
            }
        }
    }
    sums.iter().map(|s| s / n as f64).collect()
}

/// Compute Lyapunov exponents for a continuous system (flow) using time integration.
///
/// `f` returns (dx/dt, jacobian) at a given state.
/// Uses RK4 integration with periodic QR reorthonormalization.
pub fn lyapunov_exponents_flow<F>(
    f: F,
    x0: &DVector<f64>,
    dt: f64,
    n_steps: usize,
    renorm_interval: usize,
) -> Vec<f64>
where
    F: Fn(&DVector<f64>) -> (DVector<f64>, DMatrix<f64>),
{
    let dim = x0.nrows();
    let unknown = vec![f64::NAN; dim];
    if !(dt > 0.0 && dt.is_finite()) || renorm_interval == 0 || n_steps == 0 || n_steps > MAX_ITER {
        return unknown;
    }
    let fits = |dx: &DVector<f64>, j: &DMatrix<f64>| {
        dx.nrows() == dim && j.nrows() == dim && j.ncols() == dim
    };
    let mut x = x0.clone();
    let mut q = DMatrix::<f64>::identity(dim, dim);
    let mut sums = vec![0.0f64; dim];

    // Transient (Euler steps, only to approach the attractor)
    for _ in 0..n_steps / 10 {
        let (dx, j) = f(&x);
        if !fits(&dx, &j) {
            return unknown;
        }
        x += &(dx * dt);
    }

    for step in 0..n_steps {
        // RK4 on the state and on the tangent vectors together
        let (dx1, j1) = f(&x);
        if !fits(&dx1, &j1) {
            return unknown;
        }
        let k1 = &j1 * &q;
        let (dx2, j2) = f(&(&x + &dx1 * (dt * 0.5)));
        if !fits(&dx2, &j2) {
            return unknown;
        }
        let k2 = &j2 * (&q + &k1 * (dt * 0.5));
        let (dx3, j3) = f(&(&x + &dx2 * (dt * 0.5)));
        if !fits(&dx3, &j3) {
            return unknown;
        }
        let k3 = &j3 * (&q + &k2 * (dt * 0.5));
        let (dx4, j4) = f(&(&x + &dx3 * dt));
        if !fits(&dx4, &j4) {
            return unknown;
        }
        let k4 = &j4 * (&q + &k3 * dt);

        x += &((dx1 + dx2 * 2.0 + dx3 * 2.0 + dx4) * (dt / 6.0));
        q += (k1 + k2 * 2.0 + k3 * 2.0 + k4) * (dt / 6.0);
        if !x.iter().chain(q.iter()).all(|v| v.is_finite()) {
            return unknown;
        }

        // Reorthonormalize, and once more at the very end
        if (step + 1) % renorm_interval == 0 || step + 1 == n_steps {
            let qr = q.qr();
            let r = qr.r();
            for (j, sum) in sums.iter_mut().enumerate() {
                *sum += r[(j, j)].abs().ln();
            }
            q = qr.q();
        }
    }

    let total_time = n_steps as f64 * dt;
    sums.iter().map(|s| s / total_time).collect()
}

/// Maximum Lyapunov exponent (convenience wrapper).
pub fn max_lyapunov(exponents: &[f64]) -> f64 {
    if exponents.is_empty() || exponents.iter().any(|x| x.is_nan()) {
        return f64::NAN;
    }
    exponents.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
}

/// Check if a system exhibits chaos (positive max Lyapunov exponent).
pub fn is_chaotic(exponents: &[f64]) -> bool {
    max_lyapunov(exponents) > 0.0
}

/// Kaplan-Yorke dimension estimate from Lyapunov spectrum.
pub fn kaplan_yorke_dimension(exponents: &[f64]) -> f64 {
    if exponents.is_empty() || exponents.iter().any(|x| x.is_nan()) {
        return f64::NAN;
    }
    let mut sorted: Vec<f64> = exponents.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));

    // j = how many of the largest exponents have a non-negative sum
    let mut sum = 0.0f64;
    let mut j = 0usize;
    for &exp in &sorted {
        if sum + exp >= 0.0 {
            sum += exp;
            j += 1;
        } else {
            break;
        }
    }

    if j == 0 {
        0.0
    } else if j < sorted.len() {
        j as f64 + sum / sorted[j].abs()
    } else {
        j as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{DMatrix, DVector};

    #[test]
    fn test_logistic_lyapunov_stable() {
        let f = |x: f64| 3.2 * x * (1.0 - x);
        let df = |x: f64| 3.2 * (1.0 - 2.0 * x);
        let le = lyapunov_exponent_map(f, df, 0.1, 10000);
        assert!(le < 0.0, "Period-2 should have negative LE, got {}", le);
    }

    #[test]
    fn test_logistic_lyapunov_chaotic() {
        let f = |x: f64| 4.0 * x * (1.0 - x);
        let df = |x: f64| 4.0 * (1.0 - 2.0 * x);
        let le = lyapunov_exponent_map(f, df, 0.1, 50000);
        assert!(
            (le - 2.0f64.ln()).abs() < 0.1,
            "LE should be ~ln(2)={:.3}, got {:.3}",
            2.0f64.ln(),
            le
        );
    }

    #[test]
    fn test_logistic_lyapunov_r3() {
        let f = |x: f64| 3.0 * x * (1.0 - x);
        let df = |x: f64| 3.0 * (1.0 - 2.0 * x);
        let le = lyapunov_exponent_map(f, df, 0.2, 50000);
        assert!(le.abs() < 0.05, "LE near 0 at r=3, got {}", le);
    }

    #[test]
    fn test_tent_map_lyapunov() {
        let f = |x: f64| if x < 0.5 { 2.0 * x } else { 2.0 * (1.0 - x) };
        let df = |x: f64| if x < 0.5 { 2.0 } else { -2.0 };
        let le = lyapunov_exponent_map(f, df, 0.3, 50000);
        assert!(
            (le - 2.0f64.ln()).abs() < 0.1,
            "Tent map LE should be ~ln(2), got {:.3}",
            le
        );
    }

    #[test]
    fn test_henon_lyapunov_correct() {
        let f = |x: &DVector<f64>| -> (DVector<f64>, DMatrix<f64>) {
            let xn = 1.0 - 1.4 * x[0] * x[0] + 0.3 * x[1];
            let yn = x[0];
            let new_x = DVector::from_vec(vec![xn, yn]);
            let jac = DMatrix::from_row_slice(2, 2, &[-2.8 * x[0], 0.3, 1.0, 0.0]);
            (new_x, jac)
        };
        let g = |x: &DVector<f64>| -> (DVector<f64>, DMatrix<f64>) { f(x) };
        let x0 = DVector::from_vec(vec![0.0, 0.0]);
        let exps = lyapunov_exponents_map(f, g, &x0, 20000);
        assert!(
            exps[0] > 0.0,
            "Hénon max LE should be positive, got {}",
            exps[0]
        );
        assert!(
            exps[1] < 0.0,
            "Hénon min LE should be negative, got {}",
            exps[1]
        );
    }

    #[test]
    fn test_lorenz_lyapunov() {
        let sigma = 10.0_f64;
        let rho = 28.0_f64;
        let beta = 8.0 / 3.0;
        let f = move |x: &DVector<f64>| -> (DVector<f64>, DMatrix<f64>) {
            let dx = DVector::from_vec(vec![
                sigma * (x[1] - x[0]),
                x[0] * (rho - x[2]) - x[1],
                x[0] * x[1] - beta * x[2],
            ]);
            let jac = DMatrix::from_row_slice(
                3,
                3,
                &[
                    -sigma,
                    sigma,
                    0.0,
                    rho - x[2],
                    -1.0,
                    -x[0],
                    x[1],
                    x[0],
                    -beta,
                ],
            );
            (dx, jac)
        };
        let x0 = DVector::from_vec(vec![1.0, 1.0, 1.0]);
        let exps = lyapunov_exponents_flow(f, &x0, 0.01, 50000, 10);
        assert!(
            exps[0] > 0.3,
            "Lorenz max LE should be >0.3, got {}",
            exps[0]
        );
        assert!(is_chaotic(&exps), "Lorenz should be chaotic");
        let dky = kaplan_yorke_dimension(&exps);
        assert!(
            dky > 1.8 && dky < 2.5,
            "KY dimension should be ~2.06, got {}",
            dky
        );
    }

    #[test]
    fn test_kaplan_yorke_dimension() {
        let exps = vec![0.906, 0.0, -14.572];
        let dky = kaplan_yorke_dimension(&exps);
        assert!(
            (dky - 2.062).abs() < 0.01,
            "KY dim should be ~2.062, got {}",
            dky
        );
    }

    #[test]
    fn test_is_chaotic() {
        assert!(is_chaotic(&[0.5, -2.0]));
        assert!(!is_chaotic(&[-0.5, -2.0]));
    }
}
