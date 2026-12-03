# External-program integrations: backend-neutral handoff of RSD models to outside solvers.
#
# `spin_contract` is the discrete-variable (spin) analogue of a continuous-variable `ModelContract`: it
# re-expresses a spin model (a `PauliDict` Hamiltonian and `(PauliDict, rate)` jumps) as `N` spin-1/2
# with each term `coeff * ∏_site σ_axis`, a backend-neutral spec that an external solver
# (QuantumCumulants spin cumulants, QuTiP, ...) can consume. One model spec feeds several backends, the
# bridge for cross-checking RSD's grade-truncated engine against an independent closure. This introduces
# no dependency on any external package; the renderer that consumes this lives with the target backend.

"""
    SpinTerm(coeff, paulis)

One term `coeff * ∏ σ_axis(site)` of a spin operator. `paulis` is `[(site, axis), ...]` with
`axis ∈ (:X, :Y, :Z)`; identity sites are omitted.
"""
struct SpinTerm
    coeff::ComplexF64
    paulis::Vector{Tuple{Int,Symbol}}
end

"""
    SpinContract(N, hamiltonian, jumps)

Backend-neutral spin model: `N` spin-1/2, a `hamiltonian` (vector of [`SpinTerm`](@ref)), and `jumps`
as `(operator::Vector{SpinTerm}, rate)` pairs. Built by [`spin_contract`](@ref); the discrete-variable
analogue of a continuous-variable `ModelContract`, which is this plus a bosonic mode.
"""
struct SpinContract
    N::Int
    hamiltonian::Vector{SpinTerm}
    jumps::Vector{Tuple{Vector{SpinTerm},Float64}}
end

const _SPIN_CONTRACT_AXIS = (:X, :Y, :Z)     # getsite values 1, 2, 3 (0 = identity)

function _spin_contract_terms(op::PauliDict, N::Int)
    ts = SpinTerm[]
    for (pl, c) in op
        paulis = Tuple{Int,Symbol}[]
        for k in 1:N
            v = getsite(pl, k)
            v == 0 || push!(paulis, (k, _SPIN_CONTRACT_AXIS[v]))
        end
        push!(ts, SpinTerm(ComplexF64(c), paulis))
    end
    sort!(ts; by = t -> length(t.paulis))     # low correlation order first
    return ts
end

"""
    spin_contract(N, H, jumps) -> SpinContract

Translate a spin model (`H::PauliDict`, `jumps = [(PauliDict, rate), ...]`) into the backend-neutral
[`SpinContract`](@ref): `N` spin-1/2, each term `coeff * ∏ σ_axis`. The single spec that RSD's own
engine and an external solver (for example QuantumCumulants spin cumulants) both read. The Cartesian
label convention `I=(0,0) X=(1,0) Y=(1,1) Z=(0,1)` decodes so that `(1,1)` is `σy` with its literal
coefficient (the `i^{xz}` phase is already in the Pauli string), matching `dense_operator`.

# Examples
```julia
H = spin_op(2, 1, :z)                                   # a PauliDict Hamiltonian
c = spin_contract(2, H, [(spin_pm(2, 1, -1), 0.1)])     # jump σ⁻ on spin 1 at rate 0.1
```
"""
spin_contract(N::Integer, H::PauliDict, jumps) =
    SpinContract(Int(N), _spin_contract_terms(H, Int(N)),
                 [(_spin_contract_terms(c, Int(N)), float(r)) for (c, r) in jumps])

# ---- Boson-mapping axis: how a backend represents the spin sector (a first-class approximation family). ----

"""
    BosonMapping

How a backend represents the collective spin when it bosonizes. Each mapping is a distinct approximation
family with its own validity domain: [`DysonMaleev`](@ref) stays bounded, [`HolsteinPrimakoff`](@ref) diverges
at its `√(2S-n)` branch point, [`HolsteinPrimakoffTaylor`](@ref) can exceed the physical ceiling,
[`Villain`](@ref) is HP's phase/number dual about the equator, and [`Schwinger`](@ref) is the exact two-boson
map. [`TwoLevel`](@ref) keeps the spins as two-level emitters.
"""
abstract type BosonMapping end

"""    TwoLevel() <: BosonMapping
Keep spins as two-level emitters, skipping spin bosonization (the cumulant-closure / grade-truncation path)."""
struct TwoLevel <: BosonMapping end

"""    DysonMaleev() <: BosonMapping
Dyson-Maleev collective-spin boson: exact, polynomial, non-Hermitian. Stays bounded at strong drive."""
struct DysonMaleev <: BosonMapping end

"""    HolsteinPrimakoff() <: BosonMapping
Holstein-Primakoff (exact): Hermitian `√(2S-a†a)`. Blows up past full deexcitation (the `√` branch point)."""
struct HolsteinPrimakoff <: BosonMapping end

"""    HolsteinPrimakoffTaylor(order) <: BosonMapping
Holstein-Primakoff with the root Taylor-truncated to `order` (polynomial); can exceed the physical ceiling
`u=1`. A distinct family from exact [`HolsteinPrimakoff`](@ref)."""
struct HolsteinPrimakoffTaylor <: BosonMapping
    order::Int
end

"""    Villain() <: BosonMapping
Villain (phase/number) collective-spin boson, the finite-Fourier-transform dual of [`HolsteinPrimakoff`](@ref):
`φ`-diagonal with `[φ, S_z] = i` (phase good, number bad), an equatorial expansion complementing HP's expansion
about a pole. HP owns the normal phase / small-`S_z` fluctuations and dies at criticality (its order-1 energy
error blows up `~ ω⁻³` as the Bogoliubov gap `ω` closes); Villain is the mirror image, built to survive the
equator / broken phase at `J_z/J ~ 0` with O(1) depletion. Pairs with HP as a domain decomposition, each used
where it owns the physics."""
struct Villain <: BosonMapping end

"""    Schwinger(constraint) <: BosonMapping
Schwinger two-boson collective spin (exact, Hermitian, bilinear): `S₊ = a†b`, `S₋ = b†a`, `S_z = (n_a - n_b)/2`,
with the constraint `n_a + n_b = 2S`. `constraint = :exact` enforces the constraint subspace (the `2S+1`
physical space, so it reproduces the exact spin with no artifact), while `:relaxed` averages it
(Schwinger-boson mean-field / Sp(N) large-`N`), a different expansion parameter (`1/N` versus the HP/DM `1/S`).
Condensing the `a`-mode and using the constraint reduces Schwinger to [`HolsteinPrimakoff`](@ref) exactly, so its
usable independence appears only in the relaxed-constraint / dynamical moment-closure setting on the enlarged
two-mode space, where static `1/S` energy extrapolation gives none."""
struct Schwinger <: BosonMapping
    constraint::Symbol
end

two_level() = TwoLevel()
dyson_maleev() = DysonMaleev()
holstein_primakoff() = HolsteinPrimakoff()
villain() = Villain()

"""    holstein_primakoff_taylor(; order = 2) -> HolsteinPrimakoffTaylor"""
function holstein_primakoff_taylor(; order::Int = 2)
    order ≥ 1 || throw(ArgumentError("HolsteinPrimakoffTaylor order must be ≥ 1 (got $order)"))
    return HolsteinPrimakoffTaylor(order)
end

"""    schwinger(; constraint = :relaxed) -> Schwinger"""
function schwinger(; constraint::Symbol = :relaxed)
    constraint in (:exact, :relaxed) ||
        throw(ArgumentError("Schwinger constraint must be :exact or :relaxed (got :$constraint)"))
    return Schwinger(constraint)
end

_boson_mapping(m::BosonMapping) = m
_boson_mapping(m::Symbol) =
    m === :none      ? TwoLevel() :
    m === :dm        ? DysonMaleev() :
    m === :hp        ? HolsteinPrimakoff() :
    m === :hp_taylor ? HolsteinPrimakoffTaylor(2) :
    m === :villain   ? Villain() :
    m === :schwinger ? Schwinger(:relaxed) :
    throw(ArgumentError("unknown boson mapping :$m " *
        "(expected :none/:dm/:hp/:hp_taylor/:villain/:schwinger or a BosonMapping)"))

"""
    ModelContract(spin, coil_omega, coupling, cavity_loss, mapping)


Backend-neutral continuous-variable model: a [`SpinContract`](@ref) plus one bosonic coil mode. `coil_omega` is
the coefficient of `a†a` in `H`; `coupling[k]` is the Tavis-Cummings coil<->spin-`k` strength `g_k` (`H` gains
`Σ_k g_k (a† σ_k⁻ + a σ_k⁺)`); `cavity_loss` is the `κ` of the coil jump `a`; `mapping::`[`BosonMapping`](@ref)
is the spin-representation family axis.

The contract is a neutral physics spec each backend consumes with its own closure. Conventions the backends
rely on:
- inter-spin `J` lives in `spin.hamiltonian` as ZZ `(k,:Z)(l,:Z)` and XY `(k,:X)(l,:X)+(k,:Y)(l,:Y)` SpinTerms,
  with no separate J field.
- a `σz` spin jump is pure dephasing `Γφ` (`D[σz]`).
- a single-spin detuning `δ_k` is the coefficient of the `(k,:Z)` SpinTerm; with `I_a = σ_a/2` a backend
  reading `σ²²-σ¹¹` must carry the factor-of-2 and the rotating-frame sign.
- QuantumCumulants uses `1=ground, 2=excited` (opposite RSD `|e⟩=1`); the renderer handles the flip.

Build with [`model_contract`](@ref).
"""
struct ModelContract
    spin::SpinContract
    coil_omega::Float64
    coupling::Vector{Float64}
    cavity_loss::Float64
    mapping::BosonMapping
end

"""
    model_contract(N, H, jumps; coil_omega = 0.0, coupling, cavity_loss, mapping = TwoLevel()) -> ModelContract
    model_contract(basis, H::SpinBosonDict, jumps; mapping = TwoLevel()) -> ModelContract


Build a [`ModelContract`](@ref). The first form takes an explicit spin model (`H::PauliDict`, `jumps`) + coil
keywords (`coupling` scalar or length-`N`; `0` = uncoupled). The second form derives the contract by parsing a
spin-boson RFD model (a `spinboson_hamiltonian` + `spinboson_relaxation` on `basis`) into its neutral pieces
(spin-H, `coil_omega`, per-spin `coupling`, `cavity_loss`, spin jumps), one source of truth for both the RSD
grade engine and the external backends. `mapping` accepts a [`BosonMapping`](@ref) or the symbols
`:none/:dm/:hp/:hp_taylor`.

The parse supports the single-coil Tavis-Cummings core and rejects loudly: `nmode>1`, Dicke/counter-rotating
coupling, multi-spin⊗boson coupling, kerr/squeeze/drive coil terms, thermal/two-photon/gain boson jumps.
`tc_coupling` round-trips to a uniform `coupling` vector (the keyword has no per-spin `g`).

# Examples
```julia
c = model_contract(1, hamiltonian(zeeman(1,[0.0])), [(spin_pm(1,1,+1),2.0),(spin_pm(1,1,-1),0.1)];
                   coil_omega = 0.0, coupling = 0.3, cavity_loss = 1.0)
```
"""
function model_contract(N::Integer, H::PauliDict, jumps;
                        coil_omega = 0.0, coupling, cavity_loss, mapping = TwoLevel())
    gv = coupling isa Number ? fill(float(coupling), Int(N)) : collect(float.(coupling))
    length(gv) == Int(N) || throw(ArgumentError("coupling must be a scalar or length N = $N"))
    return ModelContract(spin_contract(Int(N), H, jumps), float(coil_omega), gv,
                         float(cavity_loss), _boson_mapping(mapping))
end

# Derive-from-RFD: parse a spin-boson model into the neutral contract pieces via the label grade/weight tags.
function model_contract(basis::RestrictedBasis{<:AbstractIndex,SpinBosonLabel}, H::SpinBosonDict, jumps;
                        mapping = TwoLevel())
    nspin = basis.N
    nmode = isempty(basis.radix) ? 1 : basis.radix[1]
    nmode == 1 || throw(ArgumentError(
        "model_contract(basis, ...): derive-from-RFD supports a single coil mode (nmode=$nmode)"))
    coil_omega = 0.0
    spinladder = LadderDict()
    coupling = zeros(Float64, nspin)
    for (lab, c) in H
        lg = lgrade(lab.spin); bg = bgrade(lab.boson)
        if lg == 0 && bg == 0
            continue                                              # constant, drop
        elseif lg == 0                                            # pure-coil
            (bg == 2 && bweight(lab.boson) == 0) || throw(ArgumentError(
                "model_contract: unsupported coil term (only a†a); boson grade $bg weight $(bweight(lab.boson)) " *
                "- kerr/squeeze/drive not supported"))
            coil_omega += real(c)
        elseif bg == 0                                            # pure-spin (offsets + inter-spin J)
            spinladder[lab.spin] = get(spinladder, lab.spin, 0.0im) + c
        else                                                      # coupling (both grades > 0)
            sbweight(lab) == 0 || throw(ArgumentError(
                "model_contract: only Tavis-Cummings coupling (sbweight 0); got sbweight $(sbweight(lab)) " *
                "- Dicke/counter-rotating not supported"))
            lg == 1 || throw(ArgumentError("model_contract: multi-spin⊗boson coupling not supported (spin grade $lg)"))
            if bweight(lab.boson) == 1                            # the a†σ⁻ partner carries g_k; its conj aσ⁺ skipped
                k = findfirst(i -> lsite(lab.spin, i) != 0, 1:nspin)
                coupling[k] += real(c)
            elseif bweight(lab.boson) != -1
                throw(ArgumentError("model_contract: unsupported coupling boson weight $(bweight(lab.boson))"))
            end
        end
    end
    cavity_loss = 0.0
    spin_jumps = Tuple{PauliDict,Float64}[]
    for (Lj, rate) in jumps
        length(Lj) == 1 || throw(ArgumentError("model_contract: jump operators must be single monomials"))
        lab, coef = first(Lj)
        lg = lgrade(lab.spin); bg = bgrade(lab.boson)
        if lg == 0 && bg > 0                                      # boson jump
            (bg == 1 && bweight(lab.boson) == -1) || throw(ArgumentError(
                "model_contract: unsupported boson jump (only cavity loss a); thermal/two-photon/gain not supported"))
            cavity_loss += float(rate) * abs2(coef)
        elseif bg == 0 && lg > 0                                  # spin jump
            push!(spin_jumps, (ladder_to_pauli(LadderDict(lab.spin => coef), nspin), float(rate)))
        else
            throw(ArgumentError("model_contract: jump operator is neither pure-coil nor pure-spin"))
        end
    end
    Hspin = ladder_to_pauli(spinladder, nspin)
    return ModelContract(spin_contract(nspin, Hspin, spin_jumps), coil_omega, coupling,
                         cavity_loss, _boson_mapping(mapping))
end

"""
    to_quantumcumulants(contract) -> (; h, H, J, rates, [a,] σ)

Render a [`SpinContract`](@ref) into QuantumCumulants.jl operators, ready for `meanfield`. The spin-only
method ships with RSD as a package extension, so QuantumCumulants is only a weak dependency and
`using RestrictedSpinDynamics` alone stays lean. Call it with `using RestrictedSpinDynamics, QuantumCumulants`.
"""
to_quantumcumulants(x) =
    error("to_quantumcumulants requires QuantumCumulants.jl: `using RestrictedSpinDynamics, QuantumCumulants`")

function _show_spin_term(io::IO, t::SpinTerm)
    show(io, t.coeff)
    isempty(t.paulis) && print(io, " I")
    for (k, ax) in t.paulis
        print(io, " σ", lowercase(string(ax)), k)
    end
end

function Base.show(io::IO, c::SpinContract)
    println(io, "SpinContract: ", c.N, " spin-1/2")
    println(io, "  H =")
    for t in c.hamiltonian
        print(io, "    "); _show_spin_term(io, t); println(io)
    end
    print(io, "  jumps:")
    for (ops, r) in c.jumps
        print(io, "\n    √", round(r; digits = 4), " · (")
        for (i, t) in enumerate(ops)
            i > 1 && print(io, " + ")
            _show_spin_term(io, t)
        end
        print(io, ")")
    end
end
