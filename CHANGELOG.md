# Changelog

All notable changes to RestrictedSpinDynamics.jl are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-11-24

### Added

- **Bosonic and cavity-QED sector (promoted to stable; present but unexported/deferred in v0.9.1).** A
  second-quantized boson surface beside the spin engine: the `BosonLabel`/`BosonDict` ladder algebra
  (`bcreate`/`bdestroy`/`bnumber`, `boson_mult`/`boson_comm`, `bgrade`/`bweight`), `boson_hamiltonian`, a
  moment-hierarchy generator, and `boson_relaxation` (cavity loss, thermal, dephasing, two-photon loss, and the
  `spin_pump` gain that drives the RASER). Spectral-density channels `caldeira_leggett_relaxation` (T1) and
  `dephasing_bath_relaxation` (T2). Coherent / thermal / squeezed / Fock states and their moments, with
  `wigner`, `photon_distribution`, `mandel_q`, `fano_factor`, and quadrature/number-variance readouts.
- **Spin-boson and polariton sector.** `SpinBosonLabel`/`SpinBosonDict`, `spinboson_hamiltonian`,
  `spinboson_relaxation`, `polariton_op`, and normal-mode analysis for Tavis-Cummings / Dicke cavity-QED and
  polariton dynamics.
- **Exact-Fock engine** (`fock.jl`). A dense truncated-Fock reference for the bosonic and spin-boson sectors
  (`FockSpinSpace`, `fock_spin_state`, `fock_dm`, `fock_moments`): the exactness gate the moment hierarchy is
  validated against.
- **Spin-boson mappings.** Holstein-Primakoff (and a Taylor-truncated variant), Dyson-Maleev, Villain, and
  Schwinger-boson representations of collective spin, for cross-checking the discrete-variable spin engine
  against continuous-variable bosonic truncations.
- **HEOM, an exact structured-bath non-Markovian solver.** Hierarchical equations of motion join the existing
  non-Markovian suite (phenomenological `pome`, Nakajima-Zwanzig `memory_kernel` / `effective_liouvillian`, and
  `tcl_generator`) as the first-principles, numerically-exact option for structured baths: `heom_generator` /
  `heom_propagate` / `heom_steady_state` with `LorentzianBath` and `DrudeLorentzBath`, plus a matrix-free
  variant for large hierarchies.
- **Fermionic sector and transport baths** (`basis/fermion.jl`). A `FermionLabel`/`FermionDict` Jordan-Wigner /
  Grassmann algebra (`fcreate`/`fdestroy`/`fnumber`, `fermion_hamiltonian`) and the fermionic HEOM
  (`FermionicLorentzianBath`, `FermionicDrudeBath`, `FermionicHEOMGenerator`) for electron-transport /
  Anderson-impurity (odd-coupling) baths.
- **Conduction-electron (Korringa/Knight) bath.** `korringa_relaxation` (the detailed-balance spin-flip channel
  with the Korringa law 1/T1 proportional to T), `knight` (the coherent Knight-shift term), `korringa_operators`,
  and the Ohmic `electron_bath` for its non-Markovian (HEOM) form: a bath bosonic in statistics but relaxing
  nuclear spins.
- **Operator-growth and Krylov-complexity diagnostics.** `krylov_complexity`, `lanczos_coefficients` /
  `lanczos_loss`, and the grade-flow horizon tools `grade_flow_horizon` / `grade_flow_decompose` /
  `grade_purity_profile` / `minimum_grade`.
- **Quantum-thermodynamic resource tools.** `athermality`, `thermomajorization` / `thermomajorizes` /
  `thermomajorization_curve`, `majorization`, `lorenz_curve`, `gibbs_state`, and `free_energy` for quantifying
  imported order (hyperpolarization) as a resource.
- `steady_state(...; method = :auto | :direct | :iterative, tol, maxiter, krylovdim, x0)`: a matrix-free
  restarted-GMRES branch (KrylovKit, no new dependency) on the trace-pinned system, with memory
  O(krylovdim · dim). `:auto` keeps direct sparse LU up to dim 50_000 (`STEADY_STATE_DIRECT_MAX`) and
  switches to GMRES above. The cutover is a memory guard: direct LU is faster than cold GMRES at every
  dimension measured, but its fill-in scales superlinearly with nnz(𝓛), so an unusually dense generator
  can exhaust memory at large dim (the old 10 GB / 50 GB LU walls on dense dipolar RASER networks). `x0` warm-starts a parameter sweep from the previous point (critical-slowing mitigation
  near threshold); non-convergence warns and returns the best iterate rather than falling back to an
  unaffordable LU. Results below the cutover are unchanged.
- Multithreading on the independent compute loops, active when Julia starts with threads
  (`JULIA_NUM_THREADS`): ALL `build_liouvillian` column assemblies (Pauli, ladder/weight-sector, and
  spherical-tensor methods) plus the boson and spin-boson moment generators (chunked tasks, provably
  identical output - per-column scratch and `sparse`'s triplet sort make the build order-independent,
  asserted bitwise in the tests for all three Liouvillian methods), `sweep_field`/`rate_vs_field`
  (`threaded` kwarg, default on with threads; each point is independent, note concurrent steady-state
  factorizations multiply peak memory), and the ensemble CPU engine (per-block propagator exponentials
  and stepping; BLAS is pinned to one thread inside threaded regions to avoid oversubscription).
  Single-threaded behavior is unchanged.
- `ladder_mult` on dense `LadderLabel`s walks only the operand support (sites where both strings are
  non-identity can branch; exclusive sites merge with coefficient 1) instead of rebuilding its
  accumulator at every one of the N sites. Weight-sector Liouvillian assembly on a 22-spin grade-3
  sector drops from 16.6 s to 2.3 s single-threaded; results are identical (the N > 64 sparse ladder
  label already walked its support).
- `propagate(...; method = :cached, cache_droptol = 1e-12)`: a sparse step propagator `exp(dt·𝓛)` built
  once by Taylor scaled-squaring with a drop tolerance and reused across a uniform sampling grid - the
  acquisition fast path (one sparse matvec per sample instead of a fresh Krylov subspace). ~10x on a
  12-spin grade-3 J-chain 2048-point FID at ~1e-8 whole-run accuracy; non-uniform or off-grid `ts` throw.
  Default method stays `:krylov` (general-purpose, no accuracy knob).
- `observables` accepts bare operators everywhere the kwarg exists (the whole `propagate` family, the
  reachability/ZTE/detectability surfaces, HEOM/POME/TCL/memory-kernel propagation): a bare operator is
  auto-named `"obs1"`, `"obs2"`, ... in argument order, and a single pair or single operator no longer
  needs wrapping in a vector. `name => op` pairs are unchanged and keep their names. The seeds-style
  arguments (`observable_labels`, `detectable`, `reachable_labels`' `seeds`/`observables`) take the same
  forms through one normalizer, so pairs, bare operators, and label vectors are interchangeable across
  the package.
- `op_scale(A, c)`: scalar multiple of an operator dict in any representation, completing the operator
  algebra alongside `op_add`/`op_mult`.
- `ik_labels` / `ik_basis` (Experimental): Spinach-compatible IK-0/IK-1/IK-2 interaction-topology basis
  schemes over a coupling matrix. IK-1 keeps supports inside some connected coupling-graph set of size
  <= `inter_level`; IK-2 keeps supports inside some spin's closed neighbourhood (with a `max_dim` budget
  that aborts the dense-graph blowup). Dimensions reproduce the spynach kernel exactly on chain and star
  graphs and on 22-proton strychnine (5,764 labels at IK-1 level 3); IK-0 equals grade truncation. Like
  Spinach's schemes these are controlled approximations, not generator-closed. `weight = w` composes
  the IK support rule with a coherence-order block in the ladder representation (the Spinach
  `projections` idea): for a weight-conserving generator detected in one coherence order it evaluates
  the SAME IK-truncated dynamics exactly - strychnine IK-1 drops from 5,764 labels to 1,288 and the
  cached-propagator FID from 7.2 s to 0.7 s (10x) at 1e-7 deviation.
- `save_trajectory` on `propagate_sequence`/`propagate(basis, segments, c0)` (default `false`): the
  O(dim x total samples) global trajectory is now opt-in; `trajectory === nothing` otherwise. Traces,
  boundaries and `final_state` are unaffected.
- Multirate splitting for `order = :rk4`: `propagate(basis, mod, ...; slow, slow_dt)` takes a slow generator (jumps
  or an assembled superoperator) out of the per-stage matvecs and applies it as Strang half-steps every `slow_dt`
  (each integrated by RK4 sub-steps under a Gershgorin bound). For weak dense terms such as a cross-correlated
  dipolar network (>90% of the nonzeros at ~0.05 /s) this is several times faster; `slow` without `:rk4` throws.
- `reset_super` on symmetry-adapted bases: `sites` must be whole classes (`SpinClasses`) or all sites
  (`PointGroup`), and `ρ_target` must be G-invariant (checked orbit by orbit).
- `order = :rk4` for closed-loop (`Selective`) propagation: matrix-free classical Runge-Kutta. Each stage reads
  the gains on its own stage state and applies `L_base·c + Σ g_j D_j·c` as matvecs, so there is no per-step sparse
  assembly and no Krylov call. On a 5-spin RASER network it was ~10x faster and ~13x more accurate than `:heun` at
  the same step. `dt` must resolve the generator's spectral radius (h·|λ|max < 2.8); a non-finite step throws.
- **`dd_cross_correlation`**: the angular dipole-dipole cross-correlation coefficient `P2(cos θ)` between two
  internuclear vectors (or two coordinate pairs), the `ρ` entry of the correlation matrix fed to
  `kossakowski_matrix` for cross-correlated dipolar relaxation.
- **Black-box (residual-function) fitting in `Inference`** (`src/inference/blackbox.jl`), for models outside the
  structural `fit`: no measured FID (digitized or derived data), nonlinear feedback, non-generator parameters,
  and expensive simulations. The fit target is any `resfn(θ) -> Vector`.
  - `fit_residual`: Levenberg-Marquardt on a batched finite-difference Jacobian, with bounds,
    `:log`/`:logit` transforms, a `GaussianPrior` MAP penalty, and an optional Laplace posterior. With a
    parallel `mapper`, the damping ladder is also evaluated as one batch (`_lm_step_batched`), which accepts the
    same step as the sequential search.
  - `cmaes`: a derivative-free global stage, (μ/μ_w, λ) CMA-ES with reflective box bounds, deterministic for a
    seed.
  - `fd_jacobian`: the public batched Jacobian.
  - `stack_residuals` / `block_rss`: balanced multi-block costs.
  - `uncertainty(result)`: now also accepts residual fits (Laplace / Gauss-approximate posterior, identifiability
    spectrum).
  - `GaussianPrior(mean; sd)`: a constructor from per-parameter standard deviations.

  Everything returns the standard fit-result NamedTuple, so `info_criteria`, `fit_report` and `multistart`
  apply unchanged. `mapper = pmap` runs each Jacobian wave or CMA generation as one batch on Distributed workers
  (no new dependency).
- **Inference docs:** a worked black-box example and a "Best Practices for Power Users" section.
- **`reset_super(basis, sites, ρ_target)`:** the flow-replacement (reset) channel `D(ρ) = ρ_target ⊗ Tr_sites(ρ) − ρ`,
  assembled directly in basis coordinates from the Pauli algebra.
  - It is identical to the Lindblad jump expansion `Σ w_k D[|e_k><j|]` to 1e-14, and to `singlet_refresh` for a
    singlet target.
  - It never materializes the 4^k-jump expansion. For a 11-isochromat cluster basis with a 3-spin reset per
    isochromat, peak memory drops from 7.5 GiB to 0.7 GiB and setup from about 30 s to under 1 s.
- **`drive` accepts a precomputed superoperator** (a square matrix on the basis coefficient vector, e.g. from
  `reset_super`).
  - It is used as given and skipped by the sector preflight.
  - Reachability flooding refuses it with an explicit error.

### Changed

- **v1.0 public-API lock.** The naming grammar and the stability tiers (stable / scope-limited stable /
  experimental) are frozen and recorded in `docs/src/stability.md` as the single source of truth; per-symbol
  stability admonitions are removed from docstrings and guide pages.
- **Relaxation-backend documentation restructured** by sector (spin vs boson): the reduction ladder and its
  rung enumeration sit with the figure, the conduction-electron (Korringa/Knight) bath bridges the two sectors,
  and the higher-spin and bosonic navigation entries are no longer marked Experimental.
- Time-dependent generator assembly is in place: `propagate_timedep`, the `:euler`/`:heun` closed-loop
  steppers, the GRAPE forward and adjoint passes, and the fit forward-sensitivity Jacobian refill one
  preallocated buffer on a precomputed union sparsity pattern instead of allocating a fresh sparse matrix
  (and a `copy(Lk')`) every step. Per-entry addition order matches the old chain, so assembled generators
  are identical; mixed sparse/dense inputs keep the legacy path.
- Closed-loop (`Selective`) propagation order defaults to `:auto`: with an explicit `dt` it selects
  `:rk4` (matrix-free, ~10x faster and more accurate per step than `:heun` on the 5-spin RASER benchmark),
  without `dt` it stays on `:euler`, whose Krylov `expv` step is exact for a constant gain at the sample
  spacing. A too-coarse `dt` under `:rk4` throws (plus a one-time Gershgorin warning at setup);
  pass `order = :euler`/`:heun`/`:rk4` to override the selection.
- `check_sector_closure` (and so `build_liouvillian`'s `check_sector`) tests the jump SET for invariance
  (`is_invariant(sym, jumps)`), so Kossakowski eigen-jumps that are invariant only as a sum are accepted.
- Pauli `build_liouvillian` assembly is memory-lean for many-term jumps: L†L is reduced once per jump, and each
  column's duplicates are compacted before it is appended, so peak memory scales with nnz(𝓛) instead of
  Σ_jumps |L|²·dim. Cross-correlated dipolar networks (≈100-term Kossakowski jumps) at dim ~10⁴ previously ran out of
  memory. Results are unchanged.
- `reset_super` projects the target with `dot` (no k-site matmul per string); same result, much faster at k ≳ 6.
- **One LM core for residual fits:** the separable (VARPRO) `fit` now runs on the shared `_lm_residual` loop that
  also drives `fit_residual` (no behavior change; `test_fitting.jl` unchanged and passing).
- **`_fd_jac`:** takes a per-parameter `scale` and a batch `mapper`; the defaults reproduce the old step rule
  exactly.
- **`build_liouvillian` drops cancellation residue:** entries below 1e-14 of the largest entry are removed
  (relative, so physical rates are never dropped). Jump lists whose dissipators cancel analytically, such as a
  Lindblad reset to a target state built from |e_k><j| jumps, previously stored about 25× more entries than the
  true superoperator (2048 vs 81 for a 3-spin reset). Every matvec and every per-step generator sum of the
  feedback stepper carried that residue. A feedback-driven RASER simulation with such a reset runs 2.6× faster,
  with results identical to 1.5e-7.

### Fixed

- **`DipolarRelaxation` had a dead `secular` keyword and a silently-incomplete transverse rate.** The
  `secular` kwarg/field was accepted and stored but never read (a benchmark against the Spinach kernel's
  full Bloch-Redfield `R2` first exposed it) - removed. The backend's `R2` carries only the lifetime
  (W₀/W₁/W₂ transition) contribution and omits the secular adiabatic `J(0)` dephasing that dominates `R2`
  in slow tumbling; its longitudinal rates (`ρ`, `σ`, hence `R1` and the NOE) are exact and unchanged. The
  scope is now stated in the docstring (use `redfield_jumps` or `DipolarSecondKind` for a full transverse
  dipolar rate) and locked by a test. A full-BRW `R2` on `DipolarRelaxation` itself is a planned follow-up.
- **`reset_super` rejected invariant targets at roundoff level.** Coefficients below 1e-14 were dropped before
  the symmetry check, so an orbit straddling the cut (one member 1.1e-14, its partner 0.9e-14) failed the member
  count and threw "not invariant". Missing members now count as zero.
- **Krylov propagation froze at large N.** The stationary-step skip in `propagate` compared `norm(L·c)` against
  an absolute floor (`1e-12 · max(norm(c), 1)`). Coefficients carry a factor 1/2 per identity site, so every
  state's norm scales like 2^-N, and for N ≳ 40 every step was skipped as "stationary". The test is now
  relative to `norm(c)`. Regression test: a precessing spin inside 48 spins.
- **Sign-convention documentation.** The `thermal_relaxation` docstring said "`H = +2πν Iz` puts the ground
  state at −z, so positive-temperature equilibrium has `p_eq < 0`", while the RASER self-drive recipe (the
  mean-field `D[S⁺]` limit) stabilizes +z, the NMR convention. The two only agree if Larmor offsets are passed
  negated, which was not stated anywhere, so mixing them silently swapped which state is inverted.
  `thermal_relaxation`, `zeeman` and the self-drive recipe in the basis-reduction guide now state one
  convention explicitly: `zeeman` is sign-neutral; for the NMR convention (`ω₀ = −γB₀`, thermal +z, lasing
  from the lower hemisphere) pass the Larmor offsets negated. No code behavior changed.

### Tests

- Gated validation battery: `scripts/validation/run_validation.jl` runs every `validate_*.jl` as a
  subprocess, each now ending in `@assert`s against its analytic or exact reference (previously several
  printed a verdict and exited 0 regardless), and exits nonzero on any failure. A `--quick` flag skips the
  long gates for a fast inner loop. Each gate writes its figure data to `data/*.csv` and a companion
  `plot_*.jl` renders from that CSV alone, so a figure can no longer silently disagree with the check that
  produced it. The battery is opt-in (never part of CI or `Pkg.test`); the fast unit suite remains the
  always-on gate.
- CI now exercises the threaded assembly, `sweep_field`, and ensemble paths with a `JULIA_NUM_THREADS = 4`
  matrix entry (the threaded-equality tests pass trivially via the serial branch at one thread).

## [0.9.1] - 2026-10-27

Adds the inverse-problem layer on top of the restricted-basis engine: an **Inference** submodule for system
identification and state estimation, and a **GRAPE** adjoint optimizer for control. CUDA becomes a weak
dependency, so CPU-only installs stay lean.

### Added

- **Inference submodule** (`RestrictedSpinDynamics.Inference`; system ID and state estimation). Fit structural
  parameters such as couplings and relaxation rates to measured FIDs with calibrated Cramer-Rao uncertainty;
  variable-projection (VARPRO) fits of multi-line signals; natural-gradient and Levenberg-Marquardt optimizers
  with exact forward sensitivities; Hankel-SVD line estimation; moving-horizon state estimation; corrected-AIC
  and BIC model selection; and Leggett-Garg two-time correlators. Documented on the Inference and Inference
  Theory manual pages.
- **Control (GRAPE)**: adjoint-state optimization of pulse amplitudes, parametric pulse shapes, and structural
  parameters, reusing the same forward and backward generator. Documented on the Control manual page.

### Changed

- **CUDA is now a weak dependency** (`[weakdeps]` plus a package extension), so CPU-only installs no longer
  pull the CUDA stack. The GPU backend activates on `using CUDA`; GPU users add CUDA explicitly.

### Tests

- Added a product-state coupled-propagation exactness gate: `build_liouvillian` matches an independent dense
  `-i[H, .]` reference across the `ising`, `xy`, and `jcoupling` couplings to machine precision.

## [0.9.0] - 2026-10-10

First public release. The API is stable in practice but held at 0.9 ahead of 1.0 pending the
convergence-theory publication. Alongside the existing restricted-basis engine (Pauli-string algebra, grade
truncation, sparse Lindblad Liouvillian, matrix-free Krylov propagation, symmetry adaptation, relaxation
backends, chemical exchange, and shaped/pulse-sequence control), this release introduces and stabilizes
the generator/state-informed **basis-truncation** subsystem and its **control-informed** extensions, ships
an experimental **higher-spin (spin > 1/2) spherical-tensor** backend, and documents the grade-truncation
**convergence theory** (the gauge-invariant grade-raising ratio and its open directions) in the manual.

### Public API & stability

- Designated the stable public surface (see `docs/src/stability.md`): the numerics engine carrying an
  EXACT/CROSS unit-test gate. Some subsystems are stable with a documented scope caveat (`propagate_gpu`
  CUDA, `mean_field_reduce` mean-field, 1D-irrep symmetry, region sectors, the relaxation validity scopes).
  **Experimental** (ships, API may change): the higher-spin spherical-tensor backend
  (`spin_tensor.jl`, `quadrupole`, `QuadrupolarRelaxation`, and the rank-resolved `dla_report`), the
  detection-noise family (`nyquist_sigma`/`add_detection_noise`/`add_detection_noise_real`),
  `zero_track_elimination`'s `:dual`/`:importance` criterion + `track_importance`, and the
  `Spectral` and `AHT` submodules (both tested but under active development).

### Changed - API naming/syntax cleanup (breaking, pre-1.0)

- Renamed `build_hamiltonian` -> `hamiltonian` (now `hamiltonian(N; freqs, couplings)` and
  `hamiltonian(::SpinSystem)` methods alongside the `hamiltonian(terms...)` composer); `build_liouvillian`
  is the sole `build_*`.
- Renamed the channel composer `dissipators(...)` -> `dissipator(...)` (singular, matching the other
  composers), and the second-kind jump builder `scalar2_relaxation` -> `scalar_second_kind_relaxation`.
- Renamed the transverse-drive term/builder `rf_drive` -> `drive_field` and `rf_hamiltonian` ->
  `drive_hamiltonian` (the "RF" name was NMR-specific; the term is a generic transverse drive - the package
  models any spin system). `ω1` (Rabi amplitude) is unchanged.
- De-exported the low-level `add_zz!`/`add_dot!`/`add_dipolar!` mutators; build coherent terms with the
  composer terms (`ising`/`jcoupling`/`dipolar`) via `hamiltonian(...)`.
- Removed `radiation_damping_drive` from the public API: the mean-field RASER self-drive is now a
  documented `drive` + `Selective` + `total_spin_op` recipe (Propagation & sequences page), not an export.
- No deprecated aliases are shipped: all in-repo call sites (and the downstream RASERmodel script) were
  migrated to the new names.

### Added - API completeness

- A `csa(...)` composer term (completing `zeeman`/`jcoupling`/`ising`/`dipolar`/`csa`).
- Symbol-axis overloads (`:x`/`:y`/`:z`) on `spin_op`/`total_spin_op`/`spin_weight` (the `Int` 1/2/3 forms
  are still accepted); `field_component`'s ladder-charge argument renamed `s` -> `sign`.
- `dipolar_second_kind_relaxation` (Family-C jump builder, parity with the scalar one).
- Return-shape consistency: `drift` on `propagate_sle`/`propagate_blocks`, and a full `trajectory` on
  `propagate_sequence`; every `propagate_*` now leads with `ts, traces, drift, trajectory`.

### Added - higher-spin / spherical-tensor backend (spin > 1/2, `src/spin_tensor.jl`) - EXPERIMENTAL

- A mixed-radix spherical-tensor representation for spin > 1/2 systems: `SpinTensorLabel`, `TensorDict`,
  `spin_tensor_basis`, `spin_matrix`, `spin_dim`, `st_bits`, and the operator/algebra surface
  `tensor_op`, `tensor_table`, `tensor_state`, `st_grade`, `st_weight`, `st_rank`. Runs alongside the
  spin-1/2 Pauli-string engine (which is unchanged).
- `quadrupole` / `quadrupole_hamiltonian` - the coherent quadrupolar term for spin >= 1.
- `QuadrupolarRelaxation` / `quadrupole_relaxation` - the spin >= 1 quadrupolar T1 relaxation model and
  jump-list builder (following the package `RelaxationModel` / `*_relaxation` grammar).
- `dla_report` and a rank-resolved (radix) method on `dla_dimension` - report the dynamical-Lie-algebra
  closure grade resolved by tensor rank, so higher-spin truncation floors can be certified the same way as
  the spin-1/2 case.
- The higher-spin surface is marked **EXPERIMENTAL** (ships, API may change); the spin-1/2 engine and its
  stability guarantees are unaffected.

### Changed - tests

- Consolidated the 34 test files into one-per-subsystem files (currently 18, incl. `test_higher_spin.jl`
  gating the spherical-tensor backend and `test_noise.jl` gating the detection-noise family), each wrapped
  in a
  `@testset verbose = true` so the run prints a per-subsystem breakdown; added `test/test_aht.jl` gating the
  `AHT` submodule.

### Added - lossless basis truncation (`src/truncation.jl`)

- `reachable_labels` / `reachable_basis` - the generator-informed keep-set / basis: the grade-`kmax`
  strings dynamically reachable from an initial state. `direction=:forward` is exact for the full state;
  `direction=:observable` intersects with the set backward-reachable from `observables` (exact for `<O(t)>`,
  typically smaller). Closed under the generator, so the restricted dynamics equal the grade-`kmax`
  dynamics exactly (zero boundary leakage).
- `support_labels` - the current support of a coefficient vector (the reachability seed).
- `keepset_leakage` - the boundary-leakage superoperator `QLP` for an arbitrary keep-set; `norm` of its
  block certifies whether a truncation is lossless.

### Added - control-informed reachability (`src/sequence.jl`)

- `reachable_basis` / `reachable_labels` for a `Modulation` - one union flood over the drift and every
  drive generator, exact for any envelope schedule (state-dependent `Selective` envelopes included, since
  reachability depends on the fixed generator, not its strength).
- `reachable_bases` - the per-segment structural reachable bases of a `Segment` list (precomputable).
- `propagate_sequence_adaptive` - propagation through a `Segment` sequence carrying a per-segment reachable
  basis that grows and shrinks across the sequence; lossless relative to grade-`kmax` `propagate_sequence`.

### Added - lossy compression (`src/truncation.jl`)

- `zero_track_elimination` (ZTE) - lossy pruning of tracks that do not populate, with honest,
  state-weighted meters: `residual_flow` (the actual boundary flow over the test trajectory) alongside the
  worst-case operator-norm `residual_leakage`, plus a first-order `obs_error` estimate.
- `propagate_adaptive` - adaptive state-space restriction: grow a small basis toward the reachable set
  (lossless when the growth keeps pace with the spreading), with an optional amplitude-based lossy `drop`
  (thresholded or mass-budgeted) that shrinks the basis to follow a collapsing support under relaxation.

### Added - tooling

- `scripts/analysis/adaptive_basis_benchmark.jl` - a compression/accuracy/wall-clock benchmark of the
  truncation solvers across a matrix of spin-system types, sweeping the lossy `drop_tol` to trace the
  accuracy/cost Pareto frontier (writes `data/adaptive_basis_benchmark.csv`).
- `test/test_truncation.jl` - correctness gates for the subsystem (losslessness, honest meters, the
  amplitude/dual criterion divergence, per-segment and modulation reachability, relaxation shrink).

### Experimental

- `zero_track_elimination`'s observable-aware `criterion=:dual`/`:importance` path and the `importance`
  keyword, and the `track_importance` query, are marked experimental: an offline, two-pass observable-error
  heuristic whose API may change. The default ZTE `:amplitude` path and all meters are stable.

### Notes

- The observable-aware (adjoint/dual) importance is deliberately confined to the offline ZTE path; it is
  not used for online `propagate_adaptive` dropping, where a per-chunk costate would be myopic. Online
  dropping uses the causal amplitude signal.
