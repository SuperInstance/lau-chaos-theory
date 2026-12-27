# lau-chaos-theory

Nonlinear dynamics, computed numerically: Lyapunov exponents for maps
and flows, fractal dimension estimators, bifurcation scanning, RK4
integration of the classical attractors (Lorenz, Rössler, Hénon–Heiles,
Chua), Poincaré sections, symbolic dynamics, the logistic period-doubling
cascade, and escape-time fractals. Every quantity here is a finite-time,
finite-sample estimate; the README states what each estimator actually
averages, because in chaos theory the estimator *is* the claim.

```toml
[dependencies]
lau-chaos-theory = "0.1.1"
```

## Why it exists

How sensitive is this system to its initial conditions, how complex is
its attractor, and where does its qualitative behaviour change? The
crate computes the standard numerical answers. The negative space: no
rigorous/interval-validated dynamics (estimates are not proofs), no
continuation methods for bifurcation curves, no delay embedding of
measured time series beyond the agent-unpredictability heuristics, and
no plotting. Two defects in earlier releases are fixed and recorded
here: the 1-D Lyapunov estimator included transient iterates in its sum
while dividing by the post-transient count (biasing magnitudes up by a
factor $1.1$), and `estimate_feigenbaum_delta` returned the negative of
the ratio it documented. Both are corrected in this release, with
regression tests.

## Theory

**Lyapunov exponents.** For a 1-D map, $\lambda = \lim_N \frac1N\sum
\ln|f'(x_n)|$; `lyapunov_exponent_map(f, df, x0, n)` discards the first
$n/10$ iterates as transient and averages $\ln|f'|$ over the next $n$.
Iterates where $f'(x)=0$ contribute nothing to the sum (they are
skipped, not $-\infty$) — for superstable orbits the estimate is
therefore biased upward, and $\lambda = -\infty$ is never returned. If
the orbit escapes to non-finite values, the average over the iterates
seen so far is returned. For the logistic map at $r=4$ the exact value
is $\ln 2 \approx 0.6931$; the estimator converges to it as $1/\sqrt n$
fluctuations allow. Multi-dimensional maps and flows use the QR method:
propagate tangent vectors through Jacobians, reorthonormalise by QR,
average $\ln|R_{ii}|$ (per iterate for maps, per unit time for flows
with RK4 variational integration). `is_chaotic` is `max λ > 0` — a
finite-time estimate's sign, not a theorem about the system.
`kaplan_yorke_dimension` interpolates the exponent spectrum in the
usual way.

**Fractal dimensions.** Box-counting, correlation, and information
dimensions are least-squares slopes of $\log N(\varepsilon)$-style
quantities against $\log(1/\varepsilon)$ over caller-supplied scales.
The slope over a chosen scale range is the estimate; including scales
where the point set saturates (too coarse) or thins out (too fine)
biases it, and the crate does not choose the scaling region for you.

**Bifurcations.** `detect_bifurcations_1d` scans a parameter grid for
fixed-point stability changes via $|f'|$ crossing 1; classification is
by the multiplier's sign/value (saddle-node/transcritical/pitchfork/
flip heuristics). `detect_hopf_bifurcation` scans for eigenvalue pairs
crossing the imaginary axis. Grid resolution bounds location accuracy;
tangential crossings can be missed entirely.

**Attractors.** Lorenz ($\sigma=10,\rho=28,\beta=8/3$ default),
Rössler, Hénon–Heiles, Chua integrated by fixed-step RK4 returning the
trajectory; Hénon map iterated directly. Fixed step means accuracy is
the caller's `dt` responsibility — in a chaotic system, trajectory
error grows as $e^{\lambda t}$ regardless of integrator order; what
survives is attractor geometry and statistics, not pointwise values.

**Period doubling.** `logistic_bifurcation_points` detects period
changes of the logistic map on a parameter grid (period detection by
return within $10^{-8}$ after transient, up to period 200; chaotic
parameters report period 0). `estimate_feigenbaum_delta` forms
$(r_n - r_{n-1})/(r_{n+1} - r_n)$ from the last three points — with
the published bifurcation values $r_2=3.44949$, $r_3=3.54409$,
$r_4=3.564407$ this gives $\approx 4.656$, approaching
$\delta = 4.669201609\ldots$ (`FEIGENBAUM_DELTA`) as more cascade levels
are resolved. `superstable_parameter` grid-searches for the parameter
where the critical point is periodic with period $2^n$.

**Symbolic dynamics.** Partitions of the line into symbol intervals,
itinerary encoding, shift spaces with allowed-transition matrices,
topological entropy estimated from block counts in a finite sequence,
and Shannon entropy rate of a symbol sequence.

**Fractals.** Escape-time iteration for Mandelbrot/Julia/burning-ship
sets and grids: a point is "in the set" if it has not escaped by
`max_iter`. That is a resolution statement, not membership proof.

**Agent unpredictability.** Heuristic profile of a scalar series
(entropy-rate and sensitivity-flavoured statistics) — descriptive
statistics with dynamical names, not a chaos test. Do not cite it as
evidence an agent is chaotic.

## Worked example

Logistic map at $r=4$: $\lambda = \ln 2$. At $r=2.5$ the fixed point
$x^*=0.6$ has $f'(x^*) = 2.5(1-2\cdot0.6) = -0.5$, so
$\lambda = \ln 0.5$.

```rust
use lau_chaos_theory::*;

let logistic = |r: f64| move |x: f64| r * x * (1.0 - x);
let deriv = |r: f64| move |x: f64| r * (1.0 - 2.0 * x);

let lam4 = lyapunov_exponent_map(logistic(4.0), deriv(4.0), 0.3, 100_000);
assert!((lam4 - std::f64::consts::LN_2).abs() < 0.01, "lambda(4) = {lam4}");
let lam25 = lyapunov_exponent_map(logistic(2.5), deriv(2.5), 0.3, 10_000);
assert!((lam25 - 0.5f64.ln()).abs() < 0.01, "lambda(2.5) = {lam25}");

let delta = estimate_feigenbaum_delta(&[3.0, 3.44949, 3.54409, 3.564407]);
assert!((delta - 4.6562).abs() < 0.001, "delta = {delta}");
assert!(delta > 0.0);

let traj = lorenz_integrate(&LorenzParams::default(), [1.0, 1.0, 1.0], 0.01, 1000);
assert_eq!(traj.len(), 1000);
assert!(traj.iter().all(|s| s.iter().all(|v| v.is_finite())));
```

## API guide

Modules: `sensitivity`, `fractal_dimension`, `bifurcation`,
`attractors`, `poincare`, `symbolic`, `period_doubling`,
`fractal_gen`, `agent_unpredictability`; re-exported at the root.
Inputs are closures (`Fn(f64) -> f64` maps/derivatives,
`Fn(&DVector) -> (DVector, DMatrix)` for flows), parameter structs with
`Default`, and point slices. Failure modes: no error types — escaping
orbits, empty inputs, and degenerate scales return partial averages,
zeros, or NaN as documented per function; check finiteness of results
you depend on.

## Honest limitations

- All exponents/dimensions are finite-sample estimates with no error
  bars computed.
- Fixed-step RK4 only; no adaptive stepping, no stiff solvers.
- Bifurcation location accuracy is grid resolution; classification is
  heuristic.
- Fractal dimension depends on caller-chosen scales (see Theory).

## Not this? Look next

- Need entropy of a symbol/distribution sequence as information theory?
  Use [lau-information-theory](https://github.com/SuperInstance/lau-information-theory).
- Need filtering/spectral analysis of a measured series? Use
  [lau-signal-processing](https://github.com/SuperInstance/lau-signal-processing).
- Need matrix decompositions (Jacobian spectra)? Use
  [lau-matrix-analysis](https://github.com/SuperInstance/lau-matrix-analysis).

## Goes with

Recipe: integrate an attractor (`lorenz_integrate`) → Poincaré section
(`poincare_section`) → symbolise (`encode_itinerary`) → entropy rate
here or in
[lau-information-theory](https://github.com/SuperInstance/lau-information-theory);
filter noisy observations first with
[lau-signal-processing](https://github.com/SuperInstance/lau-signal-processing).
Handoff types: `Vec<[f64; 3]>` trajectories, `&[f64]` series, `f64`
exponents.

## Help improve / expand

- Standard-error estimate for `lyapunov_exponent_map` (batch means) as a
  new function; the point estimate must not change.
- Adaptive RK (embedded error estimate) for attractor integration,
  opt-in; fixed-step trajectories are regression-pinned.
- An orbit whose estimated $\lambda$ at $r=4$ with $n=10^6$ lands
  outside $\ln 2 \pm 0.005$ falsifies the estimator claim — submit $x_0$.

## References

- Strogatz, S. H. (2015). *Nonlinear Dynamics and Chaos*, 2nd ed.
  Westview Press.
- Ott, E. (2002). *Chaos in Dynamical Systems*, 2nd ed. Cambridge
  University Press. (Lyapunov spectra, Kaplan–Yorke, fractal dimensions.)
- Feigenbaum, M. J. (1978). Quantitative universality for a class of
  nonlinear transformations. *J. Statistical Physics* 19(1), 25–52.

MIT. Dependencies: `nalgebra`, `serde`.
