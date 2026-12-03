# Bosonic Modes and Spin-Boson Systems

RSD's bosonic sector adds a harmonic mode (a cavity or coil field) to the spin engine and couples it to the
spins, extending the discrete spin dynamics with a continuous-variable (CV) mode. The motivating case is the
RASER: a spin ensemble radiating into a coil mode. Unlike the spin bases, the bosonic basis is handled in
the **moment (Heisenberg) picture** with a grade-truncated closure, described below. The operator algebra
itself (the `a`/`a†` monomials and the mixed spin-boson strings) lives on the
[Pauli, Ladder, Tensor & Bosonic Algebra](@ref "Bosonic and Mixed Spin-Boson Strings") page; the workflow
that builds on it is here.

## The Bosonic Mode

A single mode is written in normal-ordered monomials ``a^{\dagger m} a^n`` ([`BosonLabel`](@ref)). A product
of two monomials is a *sum*, because ``a\,a^\dagger = a^\dagger a + 1``: the contraction term lowers the grade
by two. [`boson_mult`](@ref) therefore accumulates into a [`BosonDict`](@ref) (`Σ coeff * monomial`). Grade is
the total ladder count ``m + n`` ([`bgrade`](@ref)), and [`bweight`](@ref) is the net photon number
``m - n``. The packed encoding carries up to eight modes.

Build a grade-truncated bosonic basis with the `boson` path of [`restricted_basis`](@ref):

```julia
basis = restricted_basis(1, 4; boson = true)          # one mode, monomials with m + n <= 4
```

## The Moment Picture

A spin density matrix is a grade-bounded polynomial in the Pauli strings, so the spin basis represents
``\rho`` directly. A bosonic ``\rho`` is **not**: even a coherent state ``|\alpha\rangle`` has all orders in
``a, a^\dagger``. So the grade-truncated bosonic basis is not a density basis; it is a **moment** (Heisenberg)
object. [`boson_moment_generator`](@ref) assembles the adjoint generator ``G`` with

```math
\frac{d\,\mathbf{m}}{dt} = G\,\mathbf{m}, \qquad m_\alpha = \langle \text{monomial}_\alpha \rangle ,
```

from the adjoint Lindbladian ``\mathcal{L}^\dagger O = i[H, O] + \sum_j \text{rate}_j\,(L_j^\dagger O L_j -
\tfrac{1}{2}\{L_j^\dagger L_j, O\})``, the Heisenberg picture, dual to the Schrodinger density generator that
[`build_liouvillian`](@ref) assembles (see [trace duality](@ref "The Adjoint and Trace Duality")). Terms of
grade ``> k_{\max}`` are dropped on lookup; that is a
**semi-convergent truncation**, exact only when the operator algebra closes at grade ``\le k_{\max}``. This is the scalable, low-occupation tool; the exact density treatment is a dense Fock
solver (see [Scope](@ref "Scope and the Exact Companion")) that cannot reach macroscopic ``\langle n\rangle``.

### Worked Example: A Damped, Driven Oscillator

``H = \Delta\,a^\dagger a + \varepsilon(a + a^\dagger)`` with cavity loss ``L = a`` at rate ``\kappa``. The
Heisenberg equations of motion close at first order and are reproduced exactly:

```julia
Δ, ε, κ = 1.0, 0.4, 0.7
basis = restricted_basis(1, 2; boson = true)
H = boson_hamiltonian(; detuning = Δ, drive = ε)       # Δ a†a + ε(a† + a)
G = boson_moment_generator(basis, H; jumps = boson_relaxation(; cavity_loss = κ))   # L = a at rate κ
# d<a>/dt = -iΔ<a> - iε<I> - (κ/2)<a>;   d<a†a>/dt = -κ<a†a> + iε(<a> - <a†>)
```

The amplitude ``\langle a\rangle`` decays at ``\kappa/2``, the number ``\langle a^\dagger a\rangle`` at
``\kappa``, and the coherent drive feeds the number through ``\langle a\rangle``/``\langle a^\dagger\rangle``.

## Coupling Spins to the Mode

A [`SpinBosonLabel`](@ref) pairs a spin ladder string with a boson monomial. The two factors commute
(``[a, \sigma] = 0``), so [`spinboson_mult`](@ref) is `ladder_mult` ``\times`` `boson_mult`. The excitation charge
[`sbweight`](@ref) is the net photon number plus the net spin raising, ``\#a^\dagger - \#a + \#\sigma^+ -
\#\sigma^-``. Build a mixed basis with the `spinboson` path:

```julia
basis = restricted_basis(1, 4; spinboson = true, nmode = 1)     # 1 spin + 1 mode, total grade <= 4
```

The motivating Hamiltonian is Tavis-Cummings, ``H = \Delta\,a^\dagger a + \tfrac{\omega_0}{2}\sum_k \sigma^z_k
+ g\sum_k (a^\dagger \sigma^-_k + a\,\sigma^+_k)``, built by the [`spinboson_hamiltonian`](@ref) named-term
composer (the mixed companion of the spin [`hamiltonian`](@ref)):

```julia
H = spinboson_hamiltonian(1; detuning = 0.0, zeeman = 1.0, tc_coupling = 0.8)   # Δa†a + (ω0/2)σz + g(a†σ⁻+aσ⁺)
G = spinboson_moment_generator(basis, H)
```

`dicke_coupling` adds the counter-rotating ``a^\dagger\sigma^+ + a\sigma^-`` (the full Dicke model);
`drive`/`kerr`/`squeeze` carry over from [`boson_hamiltonian`](@ref). For a richer spin part than the flat
`zeeman` term (couplings, site inhomogeneity, the whole spin surface), compose from pre-built parts: a
`boson` Hamiltonian, a `spin` Hamiltonian from the full [`hamiltonian`](@ref) composer, and an `interaction`:

```julia
H = spinboson_hamiltonian(N;
        boson       = boson_hamiltonian(; detuning = Δ, kerr = χ),
        spin        = hamiltonian(zeeman(N, offsets), jcoupling(N, 1, 2, J)),   # full spin composer
        interaction = spinboson_hamiltonian(N; tc_coupling = g))
```

The `spin` part is given in the Pauli representation (what [`hamiltonian`](@ref) returns) and re-expressed in
the ladder basis internally; the three parts and any flat named terms are summed. For a coupling outside the
Tavis-Cummings / Dicke set, build the `interaction` dict with the operator-product layer
(`RestrictedSpinDynamics.sbop_mult`).

### The Excitation Sector

The Tavis-Cummings coupling conserves [`sbweight`](@ref): ``a^\dagger \sigma^-`` raises the photon number by
one and lowers a spin by one, net zero. So a number-conserving ``H`` yields a generator block-diagonal in the
excitation. Passing `number = w` builds only that block:

```julia
restricted_basis(2, 2; spinboson = true, nmode = 1, number = 0)   # the w = 0 excitation block
```

Each of ``N`` spins carries at most one excitation, so a pump-free shot is capped at ``\langle a^\dagger
a\rangle \le N + n_{\text{initial}}``. That cap is the exact finite ``w``-block: energy conservation realized
as a basis reduction. Above threshold the incoherent pump (a ``\sigma^+`` gain channel) breaks the sector:
it injects excitations, and the state is no longer energy-capped.

## Dissipation and Readout

Name dissipation channels with [`boson_relaxation`](@ref) / [`spinboson_relaxation`](@ref): cavity loss,
thermal `(κ, n̄)`, dephasing, two-photon loss, gain, and (mixed) per-spin decay/pump/dephasing; the `spin_pump`
gain is what breaks the excitation sector:

```julia
jumps = spinboson_relaxation(N; cavity_loss = κ, spin_pump = w)
```

For *derived* models rather than phenomenological rates, two bath channels compute their rates from a spectral
density. [`caldeira_leggett_relaxation`](@ref) is the amplitude-damping (`T1`) channel: damping and thermal occupation from the
bath spectral density `J(ω)` and temperature (`κ = J(ω₀)`, `n̄ = 1/(e^{ω₀/T} − 1)`, steady `⟨a†a⟩ = n̄`), the
Born-Markov / quantum-Brownian-motion channel. [`dephasing_bath_relaxation`](@ref) is its pure-dephasing (`T2`) sibling:
a fluctuating mode frequency `H = δω(t) a†a` gives the pure-dephasing channel `L = a†a` at the zero-frequency
noise rate `Γφ = S_δω(0)` (ohmic `Γφ = 2ηT`, flat `Γφ = coupling`), leaving `⟨a†a⟩` fixed while damping
coherences. Together they are the bosonic analogue of the spin Redfield/Davies backends.

Read observables off a moment vector `m` (from `exp(tG)·m0`) with [`moment_expect`](@ref)`(basis, m, O)`, where
`O` is an operator dict. Elementary observables come from the exported constructors ([`bnumber`](@ref),
[`sb_number`](@ref), ...); a *non-elementary* `O` is composed with the internal operator products (accessed
qualified, `RestrictedSpinDynamics.bop_mult` / `.sbop_mult`), e.g. `a†a†aa` for the second-order coherence
``g^{(2)}(0)``, or `p†p` for a [`polariton_op`](@ref) number (`p = u·a + v·S⁻`).

## Normal Modes (the Bogoliubov / Polariton Basis)

[`normal_modes`](@ref)`(basis, G)` diagonalizes the first-moment (grade-1) drift block of a boson generator
into its dissipative normal modes: each eigenvalue `λ = -Γ/2 - iω` gives a mode frequency `ω` and linewidth
`Γ`, with the eigenvector its Bogoliubov/Hopfield composition. For two coupled modes this is the beam-splitter
normal-mode splitting with the loss shared across the modes (the inherited damping + cross-damping, now
explicit). The transform is a *linear* notion, so it is exact on a bilinear boson generator; for spin-boson
**polaritons**, Holstein-Primakoff-bosonize the collective spin into a mode (valid at low excitation) and pass
the resulting multi-mode boson generator; the hard-core-spin coupling routes through `⟨σz⟩` at grade 2 and so
does not appear in the native first-moment block. Pass `squeezing = true` for the active case
(counter-rotating / squeeze terms): the Nambu-doubled `{a, a†}` block, whose modes come in particle-hole `±`
pairs and soften toward a parametric instability.

## Above Threshold: The Displaced Frame

Representing a macroscopic field from the vacuum needs grade ``\sim \langle n\rangle``, which blows up. The fix
is to displace ``a \to \alpha + \delta a`` onto the mean field; the fluctuations ``\delta a`` are small
(grade-2, Gaussian, near threshold), so low grade suffices again. The catch: the free-running RASER steady
state is **phase-symmetric**, with ``\langle a\rangle = 0`` as a point, a phase-diffusing ring, not a fixed
``\alpha``. A single static displacement is therefore ill-defined for the free-runner; use instead a
**co-moving** ``\alpha(t)`` along the semiclassical trajectory, **phase-invariant** amplitude/number moments,
or an **injected phase reference** (a drive) that pins ``\alpha``. The displaced frame done algebraically is
the cumulant expansion (cumulants are the connected/displaced moments), so above threshold the natural
description is the cumulant mean-field one rather than the origin-centered moment hierarchy.

## Scope and the Exact Companion

The grade truncation is approximate (semi-convergent), exact only under algebra closure at grade ``\le
k_{\max}``; it is accurate near the vacuum / below threshold and degrades as the coupling or occupation grows.
For small systems a dense Fock ``\otimes`` spin solver is the exact ground-truth twin that validates the
closure where the two overlap. The packed bosonic encoding supports up to eight modes.

## See Also

- [Pauli, Ladder, Tensor & Bosonic Algebra](@ref "Bosonic and Mixed Spin-Boson Strings"): the operator
  algebra reference.
- [Basis & Symmetry](@ref): [`restricted_basis`](@ref) and its sectors.
- [Reachability, Control, and the Adaptive Basis](@ref): driving and optimizing a mode.
