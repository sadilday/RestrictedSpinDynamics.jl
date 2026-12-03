# Operators & Observables

Operators are represented as [`PauliDict`](@ref)s (a map from Pauli string to coefficient, convention
`I_a = σ_a / 2`). This is the **spin-1/2** representation; for spin > 1/2 the operators are
spherical-tensor `TensorDict`s built with a `radix` argument, covered on the [Higher-Spin](@ref) page.
The Hamiltonian named-term composer is on the [Hamiltonian Terms](@ref) page; the composable
initial-state layer is on [States & Spin Systems](@ref).

The engine is N-polymorphic: the **basis dimension** sets the limit, not the spin count. For
`N ≤ 64` a Pauli string is the fast UInt64 `(x, z)` bit tableau; past that, operators transparently dispatch to the
sparse grade-scaled labels (`SparsePauliLabel`, `SparseLadderLabel`, `SparseSpinTensorLabel`), and an
oversized problem is rejected by the `max_dim` budget (`BasisTooLargeError`) rather than a hard
`N ≤ 64` cap.

## Operators & Algebra

The Pauli-string primitives and their algebra: single-spin and collective operators, and the coefficient-
space arithmetic used to compose and commute them. [`spin_op`](@ref), [`spin_pm`](@ref), and
[`total_spin_op`](@ref) also carry higher-spin methods (a trailing `radix` argument) that return
spherical-tensor operators; those are documented on the [Higher-Spin](@ref) page.

```@docs
PauliDict
spin_op
spin_pm
pauli_label
dense_operator
collective_pm
field_component
op_mult
op_add
op_scale
op_comm
dipolar_constant
dd_cross_correlation
```

## Observables & State Construction

Expectation values and measures, the two-spin ZQ projectors/orders, and the uncorrelated product-state
builder. [`expect`](@ref) and [`purity`](@ref) dispatch on the basis, so they also read out
higher-spin tensor and sparse `N > 64` bases; see the [Higher-Spin](@ref) page for the tensor case.

```@docs
expect
purity
spin_weight
total_spin_op
singlet_coeffs
singlet_op
triplet0_op
singlet_order_op
near_equivalence
product_state_coeffs
```

## Model Contracts (external backends)

A model contract is a backend-neutral handoff of an RSD spin model to an outside solver. [`spin_contract`](@ref)
re-expresses a `PauliDict` Hamiltonian and `(PauliDict, rate)` jumps as a [`SpinContract`](@ref) of ``N``
spin-1/2 (each term `coeff * ∏ σ_axis`, a [`SpinTerm`](@ref)); [`to_quantumcumulants`](@ref) renders that
contract into QuantumCumulants.jl operators through a package extension, so QuantumCumulants stays a weak
dependency. It is the discrete-variable analogue of a continuous-variable `ModelContract` (that one plus a
bosonic mode).

The motivating use is cross-validation: write the model once, propagate it with RSD's grade-truncated engine,
and independently with QuantumCumulants' second-quantized cumulant closure, then compare where the two
overlap. One spec, two engines: the same check RSD's earliest versions used to pin correspondence with
QuantumCumulants.jl.

### The round-trip

`to_quantumcumulants` is only a stub until QuantumCumulants is loaded alongside RSD, at which point the
extension supplies the real method. Build the contract, render it, and hand the operators to `meanfield`:

```julia
using RestrictedSpinDynamics, QuantumCumulants

N     = 2
H     = hamiltonian(zeeman(N, [1.0, 1.0]), jcoupling(N, 1, 2, 5.0))   # a PauliDict
jumps = [(spin_pm(N, k, -1), 0.05) for k in 1:N]                      # σ⁻ decay on each spin, rate 0.05

contract = spin_contract(H, jumps, N)          # backend-neutral SpinContract (N spin-1/2)
qc = to_quantumcumulants(contract)             # -> (; h, H, J, rates, σ) QuantumCumulants operators
eqs = meanfield([qc.σ(2, 1, 1)], qc.H, qc.J; rates = qc.rates)        # second-quantized cumulant equations
```

The returned named tuple carries the Hilbert space `h`, the Hamiltonian `H`, the collapse operators `J` with
their `rates`, and the transition constructor `σ(α, β, k)`, ready for `meanfield(ops, H, J; rates = rates)`.
Mind the state-labeling convention: QuantumCumulants uses `1 = ground, 2 = excited`, opposite RSD's `|e> = 1`,
so `σz = σ22 - σ11` and the excited-to-ground lowering is `σ(2, 1, k)`. `spin_contract` itself needs no extra
packages; only the `to_quantumcumulants` render step requires `using RestrictedSpinDynamics, QuantumCumulants`.

### Adding a coil mode: the continuous-variable contract

A [`ModelContract`](@ref) is a `SpinContract` plus one bosonic coil mode: the Tavis-Cummings cell of a spin
ensemble radiating into a cavity/coil field (the RASER). [`model_contract`](@ref) builds it two ways: from an
explicit spin model plus coil keywords (`coil_omega`, the per-spin `coupling` ``g_k``, and the coil loss
`cavity_loss` ``\kappa``), or *derived* from an existing spin-boson ([`spinboson_hamiltonian`](@ref)) model by
parsing it into the neutral pieces, so one source of truth feeds both RSD's grade engine and the external
closure. The [`BosonMapping`](@ref) axis picks how the collective spin is represented downstream:
[`TwoLevel`](@ref) keeps the spins as emitters (the cumulant-closure path), while [`HolsteinPrimakoff`](@ref),
[`DysonMaleev`](@ref), [`Villain`](@ref), and [`Schwinger`](@ref) bosonize it under different trade-offs.

```julia
using RestrictedSpinDynamics, QuantumCumulants

N        = 2
H        = hamiltonian(zeeman(N, [0.0, 0.0]))                 # resonant spins (coil frame)
jumps    = [(spin_pm(N, k, -1), 0.1) for k in 1:N]            # σ⁻ decay on each spin
contract = model_contract(N, H, jumps;
                          coil_omega = 0.0, coupling = 0.3, cavity_loss = 1.0, mapping = TwoLevel())

qc  = to_quantumcumulants(contract)                           # -> (; h, H, J, rates, a, σ): now carries the coil `a`
eqs = meanfield([qc.a, qc.σ(2, 1, 1)], qc.H, qc.J; rates = qc.rates)   # coil + spin mean-field equations
```

The rendered tuple now carries the coil operator `a` alongside the spin transition `σ`, so `meanfield` closes
over both. The dense exact-Fock twin of this same cell (for small ``N`` and low occupation, with no closure)
is the [Exact-Fock Engine](@ref); the grade-truncated moment picture is the [Bosonic and Spin-Boson
Systems](@ref "Bosonic Modes and Spin-Boson Systems") guide.

```@autodocs
Modules = [RestrictedSpinDynamics]
Pages = ["integrations.jl"]
Private = false
```
