# Benchmarks

What the restricted-basis method buys in practice: **exact reductions** that shrink the state
space (and compose), a matrix-free **propagator that scales** to large `N`, and the **reduced-dynamics and
non-normal diagnostics** that come with grade truncation. All timings below are on an RTX 4070 (+ CPU); the
scripts that produce them live under `scripts/validation/` and `scripts/analysis/` and write the committed
CSVs in `data/`. Correctness against analytic and exact references is on [Validation](validation.md).

## Headline

![Strychnine 2D NOESY: the experiment beside the RSD pulse-sequence
simulation.](assets/validation/noesy_pulseq_strychnine.png)

The measured strychnine NOESY
([IMSERC teaching dataset](https://imserc.northwestern.edu/guide/tutorials/specdata/spectra/str_noesy.html))
beside the RSD pulse-sequence simulation, magnitude and phase-sensitive States.

What makes this 22-spin natural product tractable is the restricted basis: a grade-3 cut of 43,726 rows in
place of the `4^22 ≈ 1.8e13` rows of full Liouville space. The full worked experiment (the DFT inputs, the
pulse program, and the gates) is in
[Reachability, Control, and the Adaptive Basis](@ref "A Full 2D Experiment: Strychnine NOESY").

## Shrinking the State Space

The method's core is a stack of **exact, composable** reductions. Grade truncation sets the ceiling; on top
of it, point-group / permutation symmetry, generator- and observable-informed reachability, and (for a fast
subsystem) mean-field elimination each shrink the basis along an independent axis, so they multiply.

### Grade and Symmetry

Independent of the dynamics, exact reductions shrink the basis itself:

- **Coherence-order sectors:** `restricted_basis(N, kmax; parity = :even)` ~2x; `weight = w` ~3-8x.
- **Site-permutation symmetry:** [`SpinClasses`](@ref) collapses one class of magnetically-equivalent
  spins to `C(kmax+3, 3)` rows *independent of N* (spin-1/2; the `3`s become `d^2-1` for spin-S): at
  `N = 30, kmax = 4` that is **2,333,431 -> 35**.
- **Multi-dimensional irreps:** on Oh (`N = 6, kmax = 4`) the full block decomposition takes the spectrum
  **5.7x faster than a dense `eigen`**, matching it to 4e-12.
- **The ceiling:** a full 64-spin symmetric sector is just `C(6, 3) = 20` rows (`kmax = 3`) versus
  `4^64 ≈ 3.4e38` in full Liouville space. The `N <= 64` limit is structural (the propagation floor is in
  [Reduced Dynamics and Diagnostics](@ref)).

### Reachability and the Observable-Informed Basis

The generator/state-informed truncation ([`reachable_basis`](@ref), [`propagate_adaptive`](@ref)) keeps
only the grade-`kmax` strings actually reachable from the initial state (and, in the observable-informed
`:observable` direction, back-reachable from the observable). It is *lossless* (the restricted dynamics
equal the full grade-`kmax` dynamics to machine precision) and the compression **grows with system
size**, because the full grade-`kmax` basis grows far faster than the reachable set.

| System | full grade-3 dim | reachable dim | lossless compression | obs_err |
| :--- | :--- | :--- | :--- | :--- |
| chain, N=8, local | 1,789 | 221 | 8.1x | 1e-16 |
| chain, N=16, local | 16,249 | 1,069 | 15.2x | 1e-16 |
| chain, N=20, local | 32,551 | 1,733 | 18.8x | 1e-16 |
| **8x 3-clusters, N=24, local (hero)** | **57,205** | **16** | **3,575x** | **6e-16** |

![Reachable-set lossless compression versus full basis dimension](assets/benchmarks/adaptive_compression.png)

A small observable error can be traded for a little more compression, by one of two mechanisms.

![Lossy compression by two mechanisms: static zero-track elimination versus the online adaptive drop, on
a compression-versus-error plane.](assets/benchmarks/adaptive_pareto.png)

The gain is modest within a usable error budget, and [`zero_track_elimination`](@ref) (teal) takes it
near-losslessly: pruning once from a test trajectory with a flow meter, a sub-1% drop still compresses 6-8x
for free. [`propagate_adaptive`](@ref)'s online drop (orange) does not reach that low error but buys a
little more compression per unit error. The plot stops at 10%, since no magnetic-resonance workflow operates
past a few percent, and the large compression stays with the lossless reductions above.

The online adaptive engine runs on the CPU; the static [`reachable_basis`](@ref) reduced generator can be
handed to `propagate(...; backend = :gpu)` when it is large enough to benefit (see the note in
[`propagate_adaptive`](@ref)).

### Composing Reductions

These reductions stack, and the automatic ones adapt to the problem. A good stress
case is a heterogeneous mixture: a nitroxide radical (TEMPOL-like: electron + ¹⁵N + ring protons) in solvent,
some of it coupled to the radical, some bulk. The electron is a hyperfine hub for its own molecule, so what
an observable needs depends on where it sits.

![Adaptive reductions on a radical plus solvent mixture: the observable-informed basis, and the composed reductions.](assets/figures/f6_observable_informed.png)

**(a)** The `:observable` direction keeps only the strings on a path from state to observable, so the basis is
tailored to each probe: **5 rows** for a bulk-solvent proton (997x) up to **139** for a radical proton pulling
in the paramagnetic cluster (36x), each lossless (`obs_err = 0`). **(b)** The reductions compose into one stack: for the radical
proton, grade truncation (4984) then observable-informed reachability (139) then [`mean_field_reduce`](@ref)
folding the fast electron into a mean field plus a relaxation channel (16 rows), **312x together** (the fold
also removes the stiff GHz electron clock). [`grade_tiers`](@ref) automates the grade on top; the axes multiply.

## Propagation at Scale

With the basis reduced, the matrix-free Krylov propagator scales to large `N`, and an exact batched
propagator handles inhomogeneous ensembles.

### Backend Scaling

For a fixed grade (`kmax = 3`) the restricted basis grows polynomially in `N`, and the matrix-free Krylov
propagator ([`propagate`](@ref)) tracks the sparse `nnz(𝓛)` rather than the dense `dim^2`. The dense
matrix-exponential reference ([`propagate_dense`](@ref)) hits a storage wall early; the
[`propagate_gpu`](@ref) path pulls ahead at large `N`.

| N | basis dim | nnz(𝓛) | dense (s) | Krylov CPU (s) | Krylov GPU (s) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 10 | 3,676 | 34,195 | 9.2 | 0.09 | 2.2 |
| 20 | 32,551 | 315,290 | DNF (17 GB) | 0.78 | 2.0 |
| 31 | 125,644 | 1,231,909 | DNF (253 GB) | 4.6 | 2.5 |

At N=10 the sparse Krylov path already beats dense ~100x; by N=31 the dense reference would need ~253 GB,
while the GPU propagates the 125,644-row system in ~2.5 s. The GPU path carries a fixed ~1.5 s CUDA
warm-up floor, so it only wins once the work exceeds it. Dropping the assembly cancellation residue in
v1.0.0 cut nnz(𝓛) roughly 10x on this family, which is most of the speedup over earlier releases.

Acquisition-style runs sample a constant generator on a uniform grid. For these, `propagate(...;
method = :cached)` precomputes one sparse step propagator `exp(dt·𝓛)` by Taylor scaled-squaring with a
drop tolerance, then reapplies it as a single sparse matvec per sample. The 22-proton strychnine 2,048-point
FID (grade 2, dim 2,146) drops from 7.2 s to 0.15 s, and a 12-spin J-chain (dim 6,571) from 9.0 s to
1.1 s, at ~4e-8 whole-run deviation from the Krylov reference. The tradeoff is the one-time propagator
build and its fill-in, so on short traces or very large bases the matrix-free Krylov default stays ahead.

![Backend wall-time versus N](assets/benchmarks/backend_scaling.png)

### Batched Inhomogeneous Ensembles

An inhomogeneous ensemble is binned into `M` isochromats, independent generators `L_m = L0 + δ_m·D`
sharing a (SpinClasses-reduced) basis, summed at readout. [`propagate_ensemble`](@ref) forms the exact
per-block propagator `exp(dt·L_m)` ahead of time and applies it to all `M` blocks as a single batched matvec
(`gemm_strided_batched!` on the GPU). It is machine-precision exact, and reframing the per-isochromat
Krylov loop as a batched dense propagator is the dominant win; the device is secondary.

| M isochromats | Liouville rows | per-isochromat loop (s) | batched CPU (s) | batched GPU (s) |
| :--- | :--- | :--- | :--- | :--- |
| 1,000 | 20,000 | 2.63 | 0.06 | 0.08 |
| 5,000 | 100,000 | 13.11 | 0.34 | 0.34 |
| 20,000 | 400,000 | 52.53 | 1.82 | 1.64 |

The batched reformulation is ~30x over the loop on the CPU alone (v1.0.0 restructures its readout as one
GEMM per sample and threads the per-block stepping and propagator exponentials); the GPU adds a further
~1.1x at large `M` (it is launch/overhead-bound at these small per-block sizes, so `precision = :single`
gives no gain).

![Ensemble batching wall-time versus M](assets/benchmarks/ensemble_batching.png)

### Stationary States

A steady state is a direct sparse solve ([`steady_state`](@ref)), not an integration: the trace-pinned
`𝓛 c = 0` is factorized once. On the structured generators this basis produces, the LU fill-in scales
near-linearly (a worst-case dense cross-correlated generator factors in 0.33 GB at dim 23,000), so a direct
solve covers the whole feasible restricted-basis range and memory is not the binding constraint. Solver
selection and the warm-start sweep idiom are on [Time Propagation](@ref).

## Reduced Dynamics and Diagnostics

Grade truncation discards the high-order complement; this block is about what that costs and how to control
it, by folding the complement back onto the kept core as a memory kernel rather than dropping it.

### The Memory Kernel

Grade truncation need not *drop* the discarded correlations. The complement can be folded back onto the kept
core as a Nakajima-Zwanzig memory kernel ([`grade_tiers`](@ref) / [`grade_reduce`](@ref) assign each grade
shell one of the tiers `:exact`, `:memory` (non-Markovian kernel), `:markov` (Schur fold,
[`effective_liouvillian`](@ref)), or `:drop`, under one `err_tol` knob; see
[Nakajima-Zwanzig Formalism](@ref)).

Whether such a complement can be folded cheaply is set by the complement generator `Q𝓛Q`; its
non-normality and the transient-growth meters that bound the kernel norm are on
[Nakajima-Zwanzig Formalism](@ref) and [Spectral (Contour)](@ref).

![The memory-kernel norm bounded by the non-normal spectral tools, on an engineered and a physical
kernel.](assets/figures/f7_memory_kernel.png)

An engineered transient-growth kernel and a physical monotone one, with the bounds that classify them;
the panel-by-panel reading is on [Nakajima-Zwanzig Formalism](@ref).

### The Grade Horizon on a Molecular Family

How high a grade cutoff a molecule needs is read off the generator before any propagation
([`grade_flow_horizon`](@ref), [`minimum_grade`](@ref)): the mean-field horizon ``R = J/\gamma`` sets the
recommended ``k_{\max}``. Run across a homologous fatty-acid series (saturated C4 to C20, the iso-branched hair
lipid 18-MEA, and unsaturated oleic; model aliphatic couplings), the horizon is flat with molecular size. A
41-proton 18-MEA asks for the same grade cutoff as a 7-proton butyric acid, so the reduced basis stays bounded
as the chain grows: chain length raises the total coupling, not the grade cost.

![The grade horizon across a fatty-acid family, and the field dependence of the coupling
parameter.](assets/figures/fatty_acid_family.png)

**(a)** The grade horizon ``R = J/\gamma`` versus proton count, flat across the family. **(b)** The coupling
parameter ``\zeta = \sum|J|/\Delta\delta``, the mean-field estimate of the branching ratio
([The Convergence Rate](@ref)), versus field for three members; lowering the field crosses the
``\zeta = 1`` weak/strong divide (dashed), where the system enters the strongly-coupled regime that does drive
the cutoff up. The horizon is a mean-field estimate on model couplings; real J-matrices enter through the
PySCF/DFT coupling pipeline.

## Reproducing

```
julia --project scripts/analysis/adaptive_basis_benchmark.jl    # -> data/adaptive_basis_benchmark.csv
julia --project scripts/validation/benchmark_backends.jl        # -> data/benchmark_backends.csv
julia --project scripts/validation/benchmark_ensemble.jl        # -> data/benchmark_ensemble.csv
julia --project scripts/analysis/grade_lossy_pareto.jl         # -> data/grade_lossy_pareto.csv (adaptive vs ZTE frontier)
julia --project=scripts scripts/analysis/plot_benchmarks.jl     # -> docs/src/assets/benchmarks/*.png
julia --project=scripts scripts/analysis/fatty_acid_family.jl   # -> docs/src/assets/figures/fatty_acid_family.png
```

The guide figures embedded across the manual come from the same CSV-in / PNG-out pipeline:

```
julia --project=scripts scripts/analysis/emit_docs_figure_data.jl     # -> data/basis_scaling.csv, relaxation_dispersion.csv, symmetry_compression.csv
julia --project=scripts scripts/validation/validate_higher_spin.jl    # -> data/higher_spin_{exactness,scale,trace}.csv (also the exactness gate)
julia --project scripts/analysis/observable_informed_showcase.jl      # -> data/observable_informed.csv, reduction_stack.csv (F6)
julia --project=scripts scripts/analysis/memory_kernel_bounds.jl      # -> data/memory_kernel_bounds_{toy,physical}.csv (F7)
julia --project=scripts scripts/analysis/plot_docs_figures.jl         # -> docs/src/assets/figures/f1..f7*.png
```

F2 overlays two grade-convergence regimes: the weakly-correlated chain (`grade_memory.jl` ->
`grade_memory_cost.csv`) and the collective superradiant burst (`grade_accuracy_collective.jl` ->
`grade_accuracy_collective.csv`, a `SpinClasses`-exact reference at N=12). F3 reuses
`adaptive_basis_benchmark.csv`, `symmetry_compression.csv`, `f3_spotlights.csv`; F6 and F7 use the two
showcase scripts above.
