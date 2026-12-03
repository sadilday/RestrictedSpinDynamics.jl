# Exact-Fock Engine

The exact-Fock engine is mostly a validation tool. The [bosonic moment hierarchy](@ref "Bosonic Modes and Spin-Boson Systems")
scales to many modes and spins but truncates by grade, a semi-convergent approximation exact only when the
operator algebra closes at grade ``\le k_{\max}``. This engine drops that closure: it builds the **full density
matrix** on a truncated Fock ``\otimes`` spin space and integrates the dense Lindblad equation directly, so
wherever the two overlap it certifies the moment result. The dense `(ncut+1)^M · 2^N` space grows fast,
confining it to small systems and low occupation, far short of the macroscopic ``\langle n\rangle`` the moment
and cumulant pictures are built for. It renders the same [`BosonLabel`](@ref) / [`SpinBosonLabel`](@ref)
algebra into matrices; [`dense_operator`](@ref) is the uniform-cutoff special case of its mode embedding.

## The Space

[`FockSpinSpace`](@ref)`(ncuts, N)` is the Hilbert space ``\mathrm{Fock}(n_1)\otimes\dots\otimes
\mathrm{Fock}(n_M)\otimes(\text{spin-}\tfrac12)^{\otimes N}``: `M` bosonic modes with per-mode cutoffs
`ncuts`, followed by `N` spins (modes first, spins last). A scalar `ncut` is the single-mode shorthand.

## Building and Solving a Model

Build the Hamiltonian and jump operators **symbolically**, with the bosonic / spin-boson algebra and its
named-term builders ([`spinboson_hamiltonian`](@ref), [`spinboson_relaxation`](@ref), or the `b*`/`sb*`
monomials directly), and hand the symbolic dicts straight to the engine: [`steady_state`](@ref)`(s, H, jumps)`
renders them onto `s` via [`dense_operator`](@ref) internally, then finds the stationary state by a
shift-invert Krylov eigensolve (`KrylovKit`), returning `(; ρ, resid, λ, gap)`.

```julia
using RestrictedSpinDynamics

s     = FockSpinSpace(12, 1)                                        # one mode (cutoff 12) + one spin-1/2
H     = spinboson_hamiltonian(1; detuning = 0.0, tc_coupling = 0.3) # Tavis-Cummings cell, a SpinBosonDict
jumps = spinboson_relaxation(1; cavity_loss = 1.0, spin_pump = 0.5, spin_decay = 0.1)   # (dict, rate) list
ss    = steady_state(s, H, jumps)                                   # ss.ρ is the stationary density matrix
n̄     = expect(s, ss.ρ, bnumber(1))                                # steady photon number (symbolic observable)
```

[`expect`](@ref)`(s, ρ, op) = real(tr(op·ρ))` reads any observable (a `BosonDict`/`SpinBosonDict` or a dense
matrix) off the density matrix. Transient evolution is [`propagate`](@ref)`(s, H, jumps, ρ0, ts)`, and
[`liouvillian_gap`](@ref)`(s, H, jumps)` returns the spectral gap (the slowest relaxation rate), a mixing-time
/ metastability diagnostic. Passing an `ρ0` seed to `steady_state` warm-starts the solve near a known state
(useful when sweeping a parameter). Under the hood the engine assembles the dense Lindbladian
(`liouvillian_dense`) or applies it matrix-free (`lindblad_action`); power users can pass pre-built dense `H`
and jump matrices directly instead of symbolic dicts.

## Photon Statistics, Quadratures, and the Wigner Function

The engine carries the field observables the moment vector can only approximate:

```julia
photon_distribution(s, ss.ρ)    # P(n), the diagonal of the reduced mode (single-mode)
fano_factor(s, ss.ρ)            # Var(n)/⟨n⟩  (1 = Poisson/coherent, <1 = sub-Poissonian)
mandel_q(s, ss.ρ)              # Fano - 1 (the Mandel Q parameter)
quadrature_variance(s, ss.ρ, θ)  # Var(X_θ) of the θ quadrature
squeezing(s, ss.ρ)             # the minimal quadrature variance below the ½ vacuum level, if any
```

[`wigner`](@ref)`(ρ_mode, xs, ps)` renders the single-mode Wigner quasiprobability over a phase-space grid
(take the reduced mode first for a spin-boson state). These are the signatures (antibunching, squeezing,
non-Gaussian negativity) that distinguish a genuinely quantum field from its Gaussian moment surrogate.

## Convergence: Choosing the Cutoff

A truncated Fock space is exact only once the cutoff `ncut` is well above the occupied levels.
[`adaptive_ncut`](@ref) grows the cutoff until a target observable stops changing, so a result is reported at
a certified truncation rather than a guessed one:

```julia
build(s) = (my_H(s), my_jumps(s))                 # a closure returning (H, jumps) for a given space
ncut, ρ  = adaptive_ncut(N, build; ncut0 = 8, ncut_max = 256, tol = 1e-8)
```

[`resize_density`](@ref) re-expresses a density matrix on a larger or smaller cutoff when continuing a solve.

## The Excitation Sector

A number-conserving model (Tavis-Cummings without pump) is block-diagonal in the total excitation number.
[`build_sector_liouvillian`](@ref) and [`steady_state_sector`](@ref) solve within a single coherence sector, the dense
counterpart of the `number = w` block of [`restricted_basis`](@ref), a large saving when the dynamics stay
near a fixed excitation.

## Dense States

Ready-made density matrices seed a solve or serve as references: [`fock_dm`](@ref) (a number state),
[`coherent_dm`](@ref), [`thermal_dm`](@ref), [`squeezed_dm`](@ref) for the mode, and [`spin_excited_dm`](@ref)
/ [`spin_mixed_dm`](@ref) for the spins; [`fock_spin_state`](@ref) tensors a mode state with a spin state into
a full `FockSpinSpace` density matrix.

## Reference

```@autodocs
Modules = [RestrictedSpinDynamics]
Pages = ["fock.jl"]
Private = false
```
