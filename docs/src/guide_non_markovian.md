# Non-Markovian Dynamics

A Lindblad master equation assumes the bath forgets faster than the system evolves, so the dissipator is a
fixed, time-local generator. That assumption breaks when the bath has memory: a slow or structured spectral
density, strong system-bath coupling, or a low temperature where the bath correlation time is no longer short.
RSD offers three routes to the resulting non-Markovian dynamics: derive a dissipator from the bath, reduce the
Liouvillian over an internal complement, or extend it with the bath memory carried explicitly.

## Choosing a Method

Pick the route from the bath and the regime. Each row links to the guide or reference that develops it.

| Bath / regime | Method | Where |
|:--|:--|:--|
| Classical stochastic modulation (random fields, chemical exchange) | [`sle`](@ref) / `two_state_exchange` | [Relaxation Backends](@ref), [The Reduction Ladder](@ref) |
| Weak quantum bath, short memory (Born-Markov) | [`redfield_jumps`](@ref) / [`davies_jumps`](@ref) / [`bengs_levitt_jumps`](@ref) | [Relaxation Backends](@ref) |
| Phenomenological exponential memory | [`pome`](@ref) | [Relaxation Backends](@ref) |
| An internal grade or subspace complement treated as the bath | [`memory_kernel`](@ref) / [`tcl_generator`](@ref) / [`effective_liouvillian`](@ref) | [Nakajima-Zwanzig Formalism](@ref) |
| An external bosonic bath, strong coupling or low temperature, exact | [`heom_generator`](@ref) | this guide |

The first three rows build a dissipator and feed it to the usual [`propagate`](@ref). The last two keep the
bath memory explicitly.

## Reduce versus Extend

The projection family and the hierarchy sit on opposite sides of one choice: shrink the state or grow it.

The Nakajima-Zwanzig family *reduces*. It splits the Liouville space into a kept part and a complement, then
folds the complement back into a smaller generator on the kept space. [`effective_liouvillian`](@ref) is the
Markovian limit (a Schur complement), [`memory_kernel`](@ref) keeps the full memory as a few auxiliary pole
blocks, and [`tcl_generator`](@ref) gives a time-local generator on the kept space. The complement is part of
the system itself (a grade shell or a fast spin), so this route needs no model of an external bath. The
[Nakajima-Zwanzig Formalism](@ref) guide develops it.

The hierarchy *extends*. For a genuine external bosonic bath, [`heom_generator`](@ref) enlarges the state with
a tower of auxiliary density operators that carry the bath memory exactly, with no Born or Markov step. It is
the numerically-exact, non-perturbative member of the family.

## Hierarchical Equations of Motion

### The Idea

The system is the spin density operator in a restricted Pauli basis (``\rho = \sum_\alpha c_\alpha P_\alpha``),
coupled to a bosonic bath through a Hermitian system operator ``Q``. The bath enters only through its
correlation function, written as a sum of damped exponentials,

```math
C(t) = \langle B(t) B(0) \rangle = \sum_{k=1}^{K} c_k\, e^{-\nu_k t}.
```

Each exponential becomes one axis of a tower of auxiliary density operators (ADOs) ``\rho_{\mathbf n}``, indexed
by a multi-index ``\mathbf n = (n_1, \dots, n_K)`` and truncated at a total tier ``\sum_k n_k \le L``. The
physical reduced state is the tier-0 member ``\rho_{\mathbf 0}``. The ADOs obey

```math
\dot\rho_{\mathbf n} = -\Big(i\mathcal{L}_S + \sum_k n_k \nu_k\Big)\rho_{\mathbf n}
  - i\sum_k \Phi\,\rho_{\mathbf n + e_k}
  - i\sum_k n_k\,\Theta_k\,\rho_{\mathbf n - e_k},
```

with ``\mathcal{L}_S`` the system Liouvillian, ``\Phi = [Q, \cdot]`` the raising coupling, and
``\Theta_k = c_k^{+}\,Q\rho - c_k^{-}\,\rho Q`` the lowering coupling. This stacked set of equations is one
large sparse generator on the combined vector, stepped by the same matrix-free Krylov propagator as the rest of
RSD.

### Baths

A bath is defined by its correlation expansion, built from a [`BosonicBath`](@ref). Two are available:

- [`LorentzianBath`](@ref) is a single damped harmonic mode of frequency ``\Omega``, damping ``\kappa``, and
  coupling ``g``. At zero temperature its correlation function is the single exponential
  ``C(t) = g^2 e^{-(\kappa/2 + i\Omega)t}``. This is exactly the influence of one Lindblad-damped mode, the
  Garraway pseudomode, which makes it the engine's exact-validation reference.
- [`DrudeLorentzBath`](@ref) is the overdamped thermal bath with spectral density
  ``J(\omega) = 2\lambda\gamma\omega/(\omega^2 + \gamma^2)``, set by a reorganization energy ``\lambda`` and a
  Drude cutoff ``\gamma``. At temperature ``T`` its correlation function expands into a Drude pole plus
  `n_matsubara` Matsubara terms; more terms converge the low-temperature real part.

Each axis carries a forward coefficient and a backward coefficient (`cp` and `cm`), so a complex exponent
represents its forward and backward correlations independently. A detuned Lorentzian, for instance, decomposes
into a conjugate pair of exponents.

### Workflow

Build a generator from a basis, a Hamiltonian, a coupling operator, and a bath, then propagate it or solve its
stationary state.

```julia
using RestrictedSpinDynamics

basis = restricted_basis(1, 1)
H     = hamiltonian(zeeman(1, [1.0]))          # system Hamiltonian
Q     = spin_op(1, 1, :x)                      # system-bath coupling operator
bath  = LorentzianBath(coupling = 0.3, frequency = 1.0, damping = 1.0)

gen = heom_generator(basis, H, Q, bath; tier = 6)
res = heom_propagate(gen, state(basis, polarized(1, :z)), 0.0:0.2:20.0;
                     observables = ["Iz" => spin_op(1, 1, :z)])
# res.traces["Iz"] is Re<Iz>(t)

css   = heom_steady_state(gen)                 # the stationary reduced state
iz_ss = real(expect(basis, css, spin_op(1, 1, :z)))
```

[`heom_propagate`](@ref) returns the usual `(; ts, traces)` with each observable read off the physical block;
[`heom_steady_state`](@ref) solves the stationary hierarchy directly, which reaches the long-time limit without
a slow transient.

### Convergence and Validation

The two truncations are the ADO `tier` and, for a thermal bath, `n_matsubara`. Raise each until the observable
stops moving; the result is converged when both are saturated. The correctness anchor is the pseudomode
identity: a single [`LorentzianBath`](@ref) run through HEOM reproduces the dense solve of one spin coupled to
one Lindblad-damped mode, to machine precision at matched truncation. The Drude bath is checked against its
analytic correlation function and against the weak-coupling Redfield limit.

### Scaling to Larger Systems

The hierarchy cost is the ADO count times the system-block size. Three knobs keep it tractable:

- `assemble = false` returns a matrix-free [`HEOMMatrixFree`](@ref) that applies the stacked generator as an
  action and never materializes it, so the stored data is the handful of per-block pieces, far smaller than
  the assembled generator.
- `importance_threshold` prunes ADOs whose weight ``\prod_k (|c_k|/|\nu_k|)^{n_k}`` falls below it, which
  drops the axes a weak or fast bath barely populates.
- `ado_grade`, a function from tier level to a maximum grade, truncates each ADO's own basis more aggressively
  with tier, a convergent compression specific to the grade-truncated representation.

Several independent baths (a local bath per spin, for example) are passed as a list of `(Q, bath)` pairs to the
same builder.

### Fermionic Baths

An *odd-coupling* bath, where the system exchanges a single fermion with the environment (electron transport,
a resonant level, the Anderson impurity), needs the fermionic hierarchy: the ADO occupations are `0/1` (Pauli
exclusion) and the inter-tier couplings carry Grassmann anticommutation signs. [`heom_generator`](@ref)
builds it. The system couples through an odd-parity Jordan-Wigner string (`jordan_wigner(fdestroy(i), N)`
rather than a Hermitian `Q`), and the bath is a [`FermionicLorentzianBath`](@ref) (a resonant level, exact as
two exponentials) or a [`FermionicDrudeBath`](@ref) (a finite-temperature continuum lead, with `n_matsubara`
fermionic Matsubara terms). The bath is specified by its inverse temperature `beta` and chemical potential `mu`.

```julia
using RestrictedSpinDynamics

b    = restricted_basis(1, 1)                                   # a single fermionic level
Q    = jordan_wigner(fdestroy(1), 1)                            # odd-parity system operator
H    = PauliDict(k => 1.0 * v for (k, v) in jordan_wigner(fnumber(1), 1))   # ε d†d
bath = FermionicLorentzianBath(coupling = 0.3, frequency = 1.0, damping = 0.8)

gen  = heom_generator(b, H, Q, bath; beta = 1.5, mu = 0.0, tier = 2)
css  = heom_steady_state(gen)                                   # relaxes to the bath Fermi function
nss  = real(expect(b, css, jordan_wigner(fnumber(1), 1)))       # ≈ 1/(1 + e^{β(Ω-μ)})
```

An interacting impurity (two spin species with a Coulomb `U n↑n↓`, one bath per species) is built by passing a
list of `(Q, bath)` couplings, one odd-parity operator per species. The generator is exact for any system
Hamiltonian, so the interaction enters only through `H`.

### Relation to Dedicated HEOM Solvers

RSD runs the hierarchy on the system in its grade-truncated Pauli-string basis, whose dimension is polynomial
in the spin count ``N`` at fixed grade. A full-Liouville-space HEOM carries ``4^N`` numbers per ADO, so RSD
reaches multi-spin problems that approach would not, and `ado_grade` compresses each ADO further. The tradeoff
is scope: the HEOM surface here is experimental and covers Lorentzian and Drude-Lorentz baths, including the
conduction-electron (Korringa/Knight) bath through the even, bilinear spin coupling [`electron_bath`](@ref).
The odd-coupling (electron-transport) fermionic hierarchy carries the Grassmann bookkeeping but currently
covers only the single-Lorentzian resonant level. For a mature, feature-complete standalone solver with
fermionic baths and richer spectral decompositions, use
[HierarchicalEOM.jl](https://github.com/qutip/HierarchicalEOM.jl) ([Huang et al.](@ref ref-heomjl)).

## See Also

- [Nakajima-Zwanzig Formalism](@ref) for the projection family (the reduce side).
- [Relaxation Backends](@ref) for the stochastic-Liouville, post-Markovian, and Redfield routes.
- [Bosonic Modes and Spin-Boson Systems](@ref) for the bosonic algebra and moment hierarchy.
- [Hierarchical Equations of Motion (HEOM)](@ref) for the per-symbol HEOM reference.
