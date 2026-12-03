# Inference (System ID & State Estimation)

!!! note "Access"
    These names are **not** brought in by `using RestrictedSpinDynamics`. Reach them with
    `using RestrictedSpinDynamics.Inference` (then `fit`, `uncertainty`, `smooth`, ... are in scope), or call
    them qualified as `RestrictedSpinDynamics.Inference.fit`.

`RestrictedSpinDynamics.Inference` estimates the generator's structural parameters or the state from measured
FIDs, and reports the Cramer-Rao uncertainty. The theory (the estimator, the Fisher geometry, identifiability,
model selection, the parameter/state duality, and the Leggett-Garg test) is in
[Inference and System Identification](@ref); this page is the API reference.

[`fit`](@ref RestrictedSpinDynamics.Inference.fit) returns one fit-result NamedTuple. Read it with the
[`cost`](@ref RestrictedSpinDynamics.Inference.cost)/[`loglik`](@ref RestrictedSpinDynamics.Inference.loglik)/[`residuals`](@ref RestrictedSpinDynamics.Inference.residuals)
accessors (and `rss`/`nobs`, derived from `residuals`), and take the Cramer-Rao error bars from the
uncertainty NamedTuple. The diagnostics
[`info_criteria`](@ref RestrictedSpinDynamics.Inference.info_criteria), [`fit_report`](@ref
RestrictedSpinDynamics.Inference.fit_report), and [`multistart`](@ref RestrictedSpinDynamics.Inference.multistart)
accept any fit result. `fit` runs two ways: a joint structural fit over several conditions, and a separable
(VARPRO) fit through a [`Separable`](@ref RestrictedSpinDynamics.Inference.Separable) spec, which concentrates
out the per-component amplitudes of a multi-line FID.

A direct [`hsvd`](@ref RestrictedSpinDynamics.Inference.hsvd) line estimator supplies seed-free
frequency/damping estimates to start a structural `fit` (the time-domain least-squares is otherwise multimodal
in the frequencies); [`flat_prior`](@ref RestrictedSpinDynamics.Inference.flat_prior) regularizes only the flat
Fisher directions of a rank-deficient fit; and [`noise_weights`](@ref RestrictedSpinDynamics.Inference.noise_weights)
sets the inverse-variance weighting from a signal-free FID tail.

## A Worked Fit

Synthesize a noisy FID from a known two-spin system, then recover its coupling and dephasing rate with
Cramer-Rao error bars.

```@example inference
using RestrictedSpinDynamics, RestrictedSpinDynamics.Inference, Random

N = 2
basis = restricted_basis(N, N)

# a known two-spin system: a 5 Hz offset, a 6 Hz J-coupling, and dephasing
Ltrue = build_liouvillian(basis, hamiltonian(zeeman(N, [0.0, 5.0]), jcoupling(N, 1, 2, 6.0));
                          jumps = dephasing(N, 1:N, 1.0))
c0 = ComplexF64.(state(basis, polarized(1:N, :x)))
ts = collect(0.0:0.01:0.5)
Sp = reduce(op_add, [spin_pm(N, s, +1) for s in 1:N])          # the detected ⟨I+⟩

# synthesize a noisy measured FID
clean = propagate(basis, Ltrue, c0, ts; observables = ["Ip" => Sp]).traces["Ip"]
Random.seed!(1); σ = 0.02
fid = clean .+ σ .* (randn(length(ts)) .+ im .* randn(length(ts)))

# fit the coupling and the dephasing rate back (the unit terms are the parameter handles)
data = (mod = modulation(N, hamiltonian(zeeman(N, [0.0, 5.0]))), c0 = c0, ts = ts, op = Sp,
        target = fid, weights = 1/σ^2)
r = fit(basis, [data], Any[jcoupling(N, 1, 2, 1.0) => 3.0, dephasing(N, 1:N, 1.0) => 0.3];
        optimizer = :natural, iters = 40, uncertainty = true, σ = σ)

(J = round(r.params[1]; digits = 3), R2 = round(r.params[2]; digits = 3),
 stderr = round.(r.uncertainty.stderr; digits = 3))         # true J = 6.0, R2 = 1.0
```

## Black-Box (Residual-Function) Fitting

When the model is outside the structural `fit`, fit through a residual function `resfn(θ) -> Vector{Float64}`.
That covers data that isn't a measured FID (digitized figures, derived features), nonlinear feedback
(`Selective` self-drives), parameters that aren't generator coefficients (pump timing, transport times,
detunings), and expensive simulations.
[`cmaes`](@ref RestrictedSpinDynamics.Inference.cmaes) provides a derivative-free global search, and
[`fit_residual`](@ref RestrictedSpinDynamics.Inference.fit_residual) refines it with Levenberg-Marquardt on a
batched finite-difference Jacobian. Both take `mapper = pmap`, so each Jacobian or CMA generation runs as one
parallel wave on Distributed workers.
[`stack_residuals`](@ref RestrictedSpinDynamics.Inference.stack_residuals) weights heterogeneous blocks
equally. The result is the standard fit NamedTuple, so `uncertainty` (Laplace posterior), `info_criteria`,
`fit_report` and `multistart` apply.

```@example blackbox
using RestrictedSpinDynamics.Inference, Random

ts = collect(0:0.05:3); σ = 0.02
data = 2.0 .* exp.(-1.5 .* ts) .+ 0.1 .+ σ .* randn(Xoshiro(1), length(ts))
model(θ) = θ[1] .* exp.(-θ[2] .* ts) .+ θ[3]

# two blocks of very different length: the decay curve and a derived feature (the late-time plateau mean);
# per-block σ keeps every residual in noise units, so the error bars and info_criteria are calibrated
late = ts .> 2.5
resfn(θ) = first(stack_residuals(:decay => model(θ) .- data,
                                 :plateau => [sum(model(θ)[late] .- data[late]) / count(late)];
                                 weights = (decay = σ, plateau = σ / sqrt(count(late)))))

prior = GaussianPrior([2.0, 1.0, 0.0]; sd = [5.0, 5.0, 1.0])     # broad, physically motivated
g = cmaes(resfn, [1.0, 0.5, 0.0]; transform = [:linear, :log, :linear], maxgen = 60)      # global stage
r = fit_residual(resfn, g.params; transform = [:linear, :log, :linear], prior = prior, σ = 1.0,
                 step = 1e-4, uncertainty = true, names = ["A", "k", "c"])
(params = round.(r.params; digits = 3), stderr = round.(r.uncertainty.stderr; digits = 3),
 aicc = round(info_criteria(r).aicc; digits = 1))
```

## Best Practices for Power Users

- **Pick the entry point by what the model is.** A measured FID with generator-coefficient parameters goes to
  the structural `fit` (exact sensitivities, fastest and most accurate). A multi-line FID with linear amplitudes
  goes to the separable `fit`. Everything else goes to `fit_residual`. All three share the same LM core and
  result shape.
- **Seed, then refine.** LM is local. Seed FIDs with `hsvd`, and black-box problems with a short `cmaes` run.
  Then check uniqueness with `multistart`: a spread in the refits is a warning, whatever the error bars say.
- **Work in noise units.** Divide residuals by the measurement σ (`noise_weights` for FIDs), or pass `σ`. Prior
  weights, `info_criteria` and the error bars only mean something then. If σ is estimated from the residuals
  (the default), say so when reporting.
- **Balance heterogeneous data.** Long blocks (spectra on fine grids) otherwise swamp short ones (envelopes,
  scalar ratios). Inspect `block_rss` at the optimum.
  - **Calibrated case:** `stack_residuals` with per-block σ is the right weighting when each block's noise is
    known.
  - **Unknown or structured errors** (digitized figures, model error): `:equal` is a deliberate modeling
    choice that rescales the effective noise. Then fit with `σ = nothing` (noise estimated from the residuals)
    and say so, because σ = 1 error bars are no longer calibrated.
- **Parametrize for the optimizer.** Use `:log` for rates and positive scales, `:logit` or bounds for
  physically bounded quantities. If an optimum sits on a bound, the bound is doing the fitting: report it, don't
  hide it.
- **Priors encode independent knowledge, not the answer.** Build `GaussianPrior(mean; sd)` from physics or
  earlier measurements. A parameter whose posterior stderr is close to its prior sd was not constrained by the
  data.
- **Check identifiability before quoting numbers.** Near-zero `uncertainty(r).identifiability.values` are flat
  directions. Those eigenvalues are in the parameters' units: rescale the Fisher matrix first (`D·F·D`, with D the
  prior sd or a typical magnitude of each parameter), otherwise a parameter measured in large units (a detuning
  in Hz) looks flat even when it is tightly determined. Fix them by reparametrizing (fit the combination) or regularizing (`flat_prior`). Correlations above
  about 0.95 mean only a combination is measured.
- **Compare models on identical data and residual definitions.** Count nuisance parameters (carrier shifts,
  scale factors) in `k`. Prefer AICc for small `n`; BIC penalizes extra parameters harder.
- **Match the finite-difference step to the objective.** Smooth physics: a relative step of about 1e-5 to 1e-4.
  Rough objectives (envelope maxima, internal grid searches, histogrammed features): 1-5%. Freeze every source
  of randomness inside `resfn` (fixed seeds), or LM chases noise.
- **Expensive models:** use `mapper = pmap` (one Jacobian wave or one CMA generation per call), make `popsize` a
  multiple of the worker count, and load identical code on every worker.
- **Laplace error bars are local and Gaussian.** For strongly nonlinear or multimodal problems, cross-check them
  against the `multistart` spread or a profile scan before trusting them.

```@autodocs
Modules = [RestrictedSpinDynamics.Inference]
Private = false
```
