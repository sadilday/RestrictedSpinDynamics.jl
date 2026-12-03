# V1 Public API & Stability

What the stability tiers mean, and which exports are not yet stable. The stable tier is the numerics
engine held to exact / cross-check tests: full-grade assembly reproduces exact diagonalization (spin-1/2,
and the dense dᴺ Lindblad for higher spin), and every reduction (symmetry, coherence sectors,
reachability) reproduces the full basis.

| Tier | Contract |
|:------|:----------|
| **Stable** | semver: no rename or meaning change without a major-version bump |
| **Stable, scope-limited** | equally supported, but read the documented physical/scope caveat |
| **Experimental** | ships and works, but the API may still change |

## Experimental Exceptions

Everything exported is **stable** unless it appears below.

| Area | Experimental symbols | Note |
|:------|:----------------------|:------|
| **Feedback analysis** | [`linearize`](@ref), [`fixed_point`](@ref), [`feedback_threshold`](@ref) | Hermitian case, dense, small-system tools |
| **IK topology bases** | [`ik_labels`](@ref), [`ik_basis`](@ref) | Spinach-compatible IK-0/IK-1/IK-2 basis schemes over the coupling graph, as explicit label enumerations (dimensions verified against the spynach kernel on chain, star, and a 22-spin natural product). Not generator-closed; a controlled approximation like Spinach's, to be validated per problem; `weight = w` composes the scheme with an exact coherence-order block (ladder representation). The label rule is fixed; the keyword surface may still move |
| **Control / GRAPE frontier** | [`ParametricDrive`](@ref)/[`parametric_drive`](@ref) | parametric (CRAB) pulse shapes: a few optimizable envelope parameters in place of one amplitude per interval. The control core is scope-limited stable (below) |
| **Time-dependent MHE** (`Inference` submodule) | the `Modulation` method of [`moving_horizon`](@ref RestrictedSpinDynamics.Inference.moving_horizon) (the `MovingHorizonTD` filter) | recursive state estimation under a time-dependent generator, re-forming the window propagation each step. The LTI MHE and the fitting surface are scope-limited stable (below) |
| **Observability verdicts** | [`stabilizable`](@ref), [`detectable`](@ref), [`zero_track_elimination`](@ref) `:dual`/`:importance` | the default `:amplitude` ZTE path is stable |
| **Readout & noise** | [`spectrum`](@ref)/[`peaks`](@ref), [`nyquist_sigma`](@ref)/[`add_detection_noise`](@ref)/[`add_detection_noise_real`](@ref) | deterministic post-processing, no unit-test gate yet |
| **Post-Markovian ME** | [`pome`](@ref), [`POME`](@ref) | exponential memory kernel only; CP not guaranteed for all `γ` |
| **HEOM** | [`heom_generator`](@ref)/[`HEOMGenerator`](@ref)/[`HEOMMatrixFree`](@ref), [`heom_propagate`](@ref)/[`heom_steady_state`](@ref), [`BosonicBath`](@ref)/[`LorentzianBath`](@ref)/[`DrudeLorentzBath`](@ref) | hierarchical equations of motion: numerically-exact, non-perturbative spin + bosonic-bath dynamics via auxiliary density operators (the extend-the-Liouvillian sibling of the projection family). Single-pole Lorentzian (exact pseudomode) and finite-T Drude-Lorentz/Matsubara baths, one or more independent baths (local bath per spin), time evolution and steady state, Shi-Chen ADO rescaling. Scale knobs: an assembled or matrix-free (`assemble = false`) generator, static importance truncation (`importance_threshold`), and grade-truncated ADOs (`ado_grade`). The conduction-electron (Korringa/Knight) bath is handled via the even, bilinear spin coupling [`electron_bath`](@ref) (bosonic statistics); the odd-coupling (electron-transport) fermionic bath, with its Grassmann/parity bookkeeping, runs through the fermionic HEOM (below) |
| **Korringa/Knight electron bath** | [`korringa_relaxation`](@ref)/[`korringa_operators`](@ref), [`knight`](@ref), [`electron_bath`](@ref) | spin relaxation and frequency shift by a conduction-electron Fermi sea via hyperfine `A·I·S_e`. The bath operator is a bilinear (even) spin density, so it obeys bosonic statistics: the Markovian channel is the Korringa law `1/T1 ∝ T` plus the coherent Knight shift, and the non-Markovian / structured-bath case runs through the bosonic HEOM `electron_bath` |
| **Fermionic HEOM** | [`FermionicLorentzianBath`](@ref)/[`FermionicDrudeBath`](@ref)/[`FermionicBath`](@ref), [`heom_generator`](@ref)/[`FermionicHEOMGenerator`](@ref) | the odd-coupling (Grassmann) fermionic bath: a system couples through a single `c`/`c†` Jordan-Wigner string (electron transport / resonant level / Anderson impurity), with 0/1-occupation ADOs and anticommutation-signed couplings. The single-Lorentzian pseudomode, a multi-pole (two-pseudomode) bath, and the interacting single-impurity Anderson model (two spin species with Coulomb `U n↑n↓`, one bath per species via a vector of `(Q, bath)` couplings) are all validated against the exact fermionic solve to machine precision; the finite-T continuum bath [`FermionicDrudeBath`](@ref) uses a fermionic Matsubara expansion (`n_matsubara`) |
| **Adiabatic elimination** | [`adiabatic_elimination`](@ref) | fold of a fast-decaying Hilbert manifold (Reiter-Sorensen); `space = :hilbert` gives a reduced GKSL `(hamiltonian, jumps)`, `space = :liouville` the exact-Markovian Schur superoperator; dense small-`N`, perturbative in the coupling; the manifold cousin of the grade-block [`effective_liouvillian`](@ref) |
| **Coupled (singlet/triplet) basis** | [`couple`](@ref), [`CoupledBasis`](@ref), [`CoupledState`](@ref), [`coupled_op`](@ref) | Clebsch-Gordan recoupling of a subset into its total-spin basis, native per representation (Pauli/ladder/tensor); dense small-subset readout lens, grade-mixing (not a propagation basis) |
| **Multigrade tiering** | [`grade_tiers`](@ref), [`grade_reduce`](@ref) | per-grade-shell FOM auto-truncation; `err_est` is a monotone indicator, not a bound; an initially populated memory region is carried by the kernel inhomogeneity (`complement0`) |
| **Grade-flow truncation** | [`grade_purity_profile`](@ref), [`grade_flow_horizon`](@ref), [`grade_flow_decompose`](@ref), [`minimum_grade`](@ref) | the grade-flow horizon: per-grade Hilbert-Schmidt mass, the a-priori cutoff horizon `R = J/γ` read off the generator (`kmax ~ R + O(√R)`), and its Poisson-channel (Matsubara-analogue) decomposition. [`minimum_grade`](@ref) composes the DLA closure floor, the support-reachability grade, and the dissipation horizon into one recommended cutoff (with an `exact` flag). Mean-field band estimates, validated against the dense companion |
| **Operator growth (Lanczos/Krylov)** | [`lanczos_coefficients`](@ref), [`lanczos_loss`](@ref), [`krylov_complexity`](@ref) | the exact operator-growth lens on the Lanczos chain of `𝓛 = [H,·]`: the coefficients `b_n` (the exact counterpart of the mean-field grade-raising velocity), the dissipative on-site loss `d_n` (the microscopic origin of `Γ_g ~ gγ`), and the complexity `K(t)` whose dissipative saturation is the operator-growth reading of the finite grade horizon ([Liu, Tang, Zhai](@ref ref-liu-krylov-2023)). A dense diagnostic, meaningful on the full or high-grade generator; the recursion truncates with a grade-truncated basis |
| **Majorization & reachability** | [`lorenz_curve`](@ref)/[`majorizes`](@ref), [`reachable_expectation_bound`](@ref), [`gibbs_state`](@ref)/[`thermomajorization_curve`](@ref)/[`thermomajorizes`](@ref)/[`free_energy`](@ref)/[`athermality`](@ref) | dense-companion mixedness/thermodynamics diagnostics: the majorization (Lorenz-curve) order on density-matrix spectra and its monotonicity witness, the coherent-control reachability ceiling `max⟨O⟩ = Σ λ↓(ρ₀)·μ↓(O)`, and thermomajorization + athermality (the Gibbs-rescaled resource order under thermal operations, for hyperpolarization). Small systems (needs the full spectrum); energy-incoherent for thermomajorization |
| **Backend handoff contract** | [`SpinContract`](@ref)/[`spin_contract`](@ref), [`to_quantumcumulants`](@ref) | neutral multi-backend model spec for cross-checking RSD's grade engine against an independent closure (QuantumCumulants cumulants, RaserCumulants). The CV extension ([`ModelContract`](@ref)/[`model_contract`](@ref), the [`BosonMapping`](@ref) mapping-family axis `TwoLevel`/`DysonMaleev`/`HolsteinPrimakoff`/`HolsteinPrimakoffTaylor`/`Villain`/`Schwinger`, and the `::ModelContract` render) adds a coil mode; stable as of v1.0.0, with the rest of the bosonic/Fock/fermionic surface (below) |
| **Submodules** | `Spectral`, `AHT` (reached as `RestrictedSpinDynamics.Spectral.*` / `.AHT.*`) | see [Spectral (Contour)](@ref), [Average Hamiltonian (AHT)](@ref) |

**Scope-limited** stable symbols (the higher-spin spherical-tensor `radix` path (validated to machine
precision against exact dᴺ references; read the per-site-dimension and quadrupolar caveats), the GPU
backend, the batched ensemble, Weiss mean-field reduction, the
secular coupling forms, region selection, the 1D-irrep symmetry path, the thermalized
[`davies_jumps`](@ref)/[`bengs_levitt_jumps`](@ref) backends (whose Boltzmann fixed point is exact only to
leading order in `β`), the conditional no-jump generator (`no_jump_hamiltonian`/`no_jump_liouvillian`,
Pauli-representation only), and each relaxation backend's validity window) are fully supported but carry a
physical/usage caveat, documented at each symbol's docstring where it is read in context rather than
duplicated here.

The **projection reductions** are scope-limited stable: [`effective_liouvillian`](@ref) is the Markovian
Nakajima-Zwanzig Schur complement (with a Drazin fallback for a singular `Q𝓛Q`, `generalized = true`),
[`memory_kernel`](@ref)/[`MemoryKernel`](@ref) the non-Markovian pseudomode kernel (the `rank`/`method`/`tol`
reduction surface), and [`tcl_generator`](@ref)/[`TCLGenerator`](@ref) the time-convolutionless generator
(`order = 2`/`:exact`). The committed API is the `(basis, L, kept)` call and those reduction keywords; the
physical scope is that the Markovian and TCL forms break down at strong coupling and that the eliminated block
must be invertible (or Drazin-regularized). See [Nakajima-Zwanzig Formalism](@ref).

The **bosonic / spin-boson / exact-Fock / fermionic surface** (v1.0.0) is **stable**: the API is committed
under SemVer. The notes below are physical-usage scope (documented at each symbol and in the guides), not a
weaker stability guarantee:

- The **grade-truncated moment hierarchy** ([`BosonLabel`](@ref)/[`boson_moment_generator`](@ref),
  [`SpinBosonLabel`](@ref)/[`spinboson_moment_generator`](@ref), [`moment_expect`](@ref),
  [`normal_modes`](@ref), the `*_hamiltonian`/`*_relaxation` builders, [`displace`](@ref),
  [`polariton_op`](@ref), and the field/spin readouts) is a semi-convergent Heisenberg-picture truncation,
  *exact* only when the operator algebra closes at grade `≤ kmax` and accurate near the vacuum / below
  threshold. It is cross-checked as a unit test against the exact-Fock engine and converges to it with grade.
- The **dense exact-Fock engine** ([`FockSpinSpace`](@ref), dense [`steady_state`](@ref)/[`liouvillian_gap`](@ref),
  [`wigner`](@ref)/[`squeezing`](@ref)/photon statistics, [`adaptive_ncut`](@ref)) is exact but limited to small
  `N` and low occupation (dense `(ncut+1)^M · 2^N`); it is the reference the closure is validated against.
- The **fermionic Jordan-Wigner layer** ([`FermionLabel`](@ref)/[`fermion_mult`](@ref), [`jordan_wigner`](@ref),
  [`hopping`](@ref)/[`density_interaction`](@ref)/[`fermion_hamiltonian`](@ref)) is **stable**: it maps to Pauli
  strings and runs on the stable spin engine, gated by the analytic free-fermion (XY / tight-binding) exactness
  benchmark. Both fermion baths are implemented separately as **experimental** HEOM (see the HEOM rows above):
  the conduction-electron (Korringa/Knight) bath through the even spin coupling `electron_bath`, and the
  odd-coupling (electron-transport) fermionic bath through the fermionic `heom_generator`. A native fermionic
  grade basis (rather than the JW→Pauli route) is a planned additive later-release extension that does not
  change this stable API.

The **control and inference core** is scope-limited stable. The GRAPE optimizer `control`,
`ControlProblem`, `control_gradient`, `grape` with the `MaximizeExpectation`, `StateOverlap`, `TrajectoryFit`
objectives and `Actuator`/`actuator` hold for control-affine systems (Selective, state-dependent drives are
unsupported). The FID fitting and uncertainty surface `fit`, `uncertainty` with `flat_prior` (null-space regularization of
the flat Fisher directions), `multistart`, `info_criteria`, `fit_report` with the spec types `Condition`,
`GaussianPrior`, `info_prior`, `Separable`, the `cost`, `loglik`, `residuals` accessors, and `noise_weights`
(inverse-variance weights estimated from a signal-free FID tail) hold for Gaussian detection noise (`rss`/`nobs`
are derived from `residuals`, not exported). The state estimators `tomography`, `smooth`, the LTI
`moving_horizon`, and `step!` share that scope. The line estimator `hsvd` (seed-free frequencies, dampings, and
amplitudes, gated against the analytic AB quartet and the published Govindaraju lactate table) and the
`leggett_garg` macrorealism test (gated against the analytic `K3` to `1e-5`; assumes noninvasive measurability)
are scope-limited stable in the same submodule. Reached as `RestrictedSpinDynamics.Inference.*` (namespaced, not re-exported).

## Naming Convention (v1)

| Kind | Convention |
|:------|:------------|
| Types | `UpperCamelCase` |
| Module-level constants | `SCREAMING_SNAKE_CASE` |
| Everything else exported | `snake_case` |

Well-known physics acronyms (`BPP`, `CSA`) stay all-caps inside type names, matching Julia stdlib (`SVD`,
`LU`, `QR`); a mechanism's lowercase composer term and its `UpperCamelCase` model type deliberately pair
(e.g. the `csa` builder and the `CSARelaxation` model).

A physical mechanism `xxx` uses a fixed suffix grammar ("second kind" is always spelled with words, never
a digit):

| Suffix | Role | Example |
|:--------|:------|:---------|
| `xxx` | coherent composer term (a `PauliDict`) | `csa` |
| `xxx_hamiltonian` | coherent all-in-one builder | `csa_hamiltonian` |
| `XxxRelaxation` / `XxxSecondKind` | a `RelaxationModel` type | `CSARelaxation` |
| `xxx_relaxation` / `xxx_second_kind_relaxation` | Lindblad jump-list builder (the [`dissipator`](@ref) idiom) | `csa_relaxation` |
| `xxx_operators` | bare operator list for [`redfield_jumps`](@ref) / Kossakowski | `csa_operators` |

## Argument Convention (v1)

Term / channel / jump builders take the spin count `N` first, then structural positionals, then physics
keywords:

| Name | Role | Accepted values |
|:------|:------|:-----------------|
| `N` | spin count (first positional) | |
| `s` | site index | |
| `axis` | Cartesian axis (a `Symbol`) | `:x` / `:y` / `:z` (or `Int` `1` / `2` / `3`) |
| `sign` | ladder charge | `-1` / `0` / `+1` |

## Layers

One composer per specification surface ([`hamiltonian`](@ref), [`dissipator`](@ref), [`state`](@ref),
[`sequence`](@ref), [`modulation`](@ref)); the verb layer ([`restricted_basis`](@ref),
[`build_liouvillian`](@ref), [`propagate`](@ref), [`expect`](@ref)) stays single-call. `build_liouvillian`
is the only `build_*` (there is no `build_hamiltonian`).

[`propagate`](@ref) is the unified propagation verb: it dispatches on the *type* of the generator handed to
it (a sparse `L`, a Hamiltonian `PauliDict`, a [`Modulation`](@ref), a `Vector{Segment}`, an SLE `(Ls, W)`
pair, a [`SymmetryBlocks`](@ref), or an [`ExchangeNetwork`](@ref)), with keyword flags (`method=:krylov|:dense`, `backend=:cpu|:gpu`,
`adaptive`) for execution variants. Every `propagate_*` name ([`propagate_dense`](@ref),
[`propagate_gpu`](@ref), [`propagate_timedep`](@ref), [`propagate_modulation`](@ref),
[`propagate_adaptive`](@ref), [`propagate_sequence`](@ref), [`propagate_sequence_adaptive`](@ref),
[`propagate_sle`](@ref), [`propagate_blocks`](@ref), [`propagate_ensemble`](@ref)) remains exported as a
thin forwarder into the matching [`propagate`](@ref) method, so existing call sites are unchanged.

v1.0.0 execution-variant notes: `method = :cached` joins `:krylov`/`:dense` (a cached sparse step
propagator for uniform grids, accuracy set by `cache_droptol`); [`steady_state`](@ref) gains
`method = :auto | :direct | :iterative` with `x0` warm starts (`:auto` stays on the direct LU up to dim
50,000, GMRES above);
[`sweep_field`](@ref)/[`rate_vs_field`](@ref) gain `threaded` (default on when Julia has threads; per-point
results identical). One BREAKING default: [`propagate_sequence`](@ref) returns `trajectory = nothing`
unless `save_trajectory = true` (the field remains in the NamedTuple contract).

## Return Values

Every `propagate_*` returns a NamedTuple that always leads with `ts, traces`; only genuinely scalar/vector
results ([`steady_state`](@ref), [`initial_rate`](@ref)) return bare values. Because [`propagate`](@ref)
dispatches across generators, the fields *beyond* `ts, traces` depend on which one it was handed:

| generator handed to `propagate` | fields beyond `ts, traces` |
| :--- | :--- |
| sparse `L` (`method=:krylov`/`:dense`), `PauliDict` H (non-adaptive), `Modulation` | `drift, trajectory` |
| `PauliDict` H with `adaptive=true` | `drift, dims, basis_history, dropped_mass` |
| `Vector{Segment}` with `adaptive=false` | `boundaries, drift, trajectory, final_state` |
| `Vector{Segment}` with `adaptive=true` | `boundaries, dims, basis_history, final_state` |
| SLE `(Ls, W)` | `drift` |
| `SymmetryBlocks` | `drift` (`= NaN`, not measured) |
| `Ensemble` | `per_block_traces, drift` |
| `ExchangeNetwork` | `final` (per-compartment; here `traces` is a per-compartment NamedTuple, not a Dict) |
