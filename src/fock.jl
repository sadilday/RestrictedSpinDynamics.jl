# Exact, matrix-free open-system dynamics on a truncated Fock space tensored with spin-1/2 sites:
# `Fock(ncut) ⊗ (spin-1/2)^N`. The dense, finite-dimensional *representation* of the bosonic/spin-boson
# algebra (basis/boson.jl, basis/spinboson.jl): it builds the full Lindbladian and acts on the density
# matrix without ever forming the d² × d² superoperator, so steady states and trajectories stay tractable
# for small spin+mode systems. This is the exact reference the grade-truncated moment generators
# (boson_moment_generator / spinboson_moment_generator in liouvillian.jl) are validated against.
#
# Factor ordering is kron(Fock, spin_1, ..., spin_N). Spin convention: |e> = index 1 (excited),
# |g> = index 2 (ground), so sigma_minus = |g><e|. Absorbed from the former lib/FockDynamics subpackage
# (v0.9.2 first-class integration); the symbolic FockLabel/MixedLabel layer it carried was a duplicate of
# boson.jl/spinboson.jl and was dropped.

using KrylovKit: eigsolve, exponentiate

# ---------------------------------------------------------------------------
# space
# ---------------------------------------------------------------------------
"""
    FockSpinSpace(ncut, N)
    FockSpinSpace(ncuts::AbstractVector, N)

The Hilbert space `Fock(ncuts[1]) ⊗ … ⊗ Fock(ncuts[M]) ⊗ (spin-1/2)^N`: `M` bosonic modes (factor
positions `1..M`, cutoffs `ncuts`) followed by `N` spins (positions `M+k`). `dims` is
`[ncuts.+1 …; N twos]`. `ncut` aliases the first mode's cutoff for single-mode use. The dense exact-Fock
scaffold; the finite-dimensional representation of the [`BosonLabel`](@ref)/[`SpinBosonLabel`](@ref) algebra.

"""
struct FockSpinSpace
    ncut::Int             # first mode cutoff (= ncuts[1]); single-mode convenience
    N::Int
    ncuts::Vector{Int}    # per-mode Fock cutoffs
    dims::Vector{Int}
end
FockSpinSpace(ncut::Integer, N::Integer) =
    FockSpinSpace(Int(ncut), Int(N), [Int(ncut)], vcat(ncut + 1, fill(2, N)))
FockSpinSpace(ncuts::AbstractVector{<:Integer}, N::Integer) =
    FockSpinSpace(Int(ncuts[1]), Int(N), Int.(collect(ncuts)), vcat(collect(ncuts) .+ 1, fill(2, N)))

"Number of bosonic modes in a [`FockSpinSpace`](@ref)."
nmodes(s::FockSpinSpace) = length(s.ncuts)

"Total Hilbert-space dimension `∏(ncuts.+1) · 2^N` of a [`FockSpinSpace`](@ref)."
dim(s::FockSpinSpace) = prod(s.dims)

"Embed a factor operator `op` at position `p` (mode `m` → `m`, spin `k` → `nmodes+k`) with identities elsewhere."
function embed(s::FockSpinSpace, op::AbstractMatrix, p::Integer)
    mats = Any[spdiagm(0 => ones(ComplexF64, d)) for d in s.dims]
    mats[p] = sparse(ComplexF64.(op))
    return reduce(kron, mats)
end

# ---------------------------------------------------------------------------
# operators (dense exact-Fock; the embed scaffold handles per-mode cutoffs + spins,
# a strict generalization of dense_operator(::BosonDict) which assumes uniform ncut / no spins)
# ---------------------------------------------------------------------------
"Bosonic annihilation `a` on mode `m` (default 1) of a [`FockSpinSpace`](@ref): `a|n> = √n |n-1>`."
destroy(s::FockSpinSpace, m::Integer = 1) = embed(s, spdiagm(1 => sqrt.(ComplexF64.(1:s.ncuts[m]))), m)
"Bosonic creation `a†` on mode `m`."
create(s::FockSpinSpace, m::Integer = 1) = sparse(destroy(s, m)')
"Number operator `a†a` on mode `m`."
number(s::FockSpinSpace, m::Integer = 1) = create(s, m) * destroy(s, m)

const _FOCK_SM  = ComplexF64[0 0; 1 0]   # |g><e| = sigma-
const _FOCK_SP  = ComplexF64[0 1; 0 0]   # |e><g| = sigma+
const _FOCK_SEE = ComplexF64[1 0; 0 0]   # |e><e|
const _FOCK_SZ  = ComplexF64[1 0; 0 -1]  # sigma_z (|e> = +1)

"Lowering operator on spin `k` (factor position `nmodes+k`)."
sigma_minus(s::FockSpinSpace, k::Integer) = embed(s, _FOCK_SM, nmodes(s) + k)
"Raising operator on spin `k`."
sigma_plus(s::FockSpinSpace, k::Integer) = embed(s, _FOCK_SP, nmodes(s) + k)
"Excited-state projector `|e><e|` on spin `k`."
sigma_excited(s::FockSpinSpace, k::Integer) = embed(s, _FOCK_SEE, nmodes(s) + k)
"Pauli `sigma_z` on spin `k` (`|e>` = +1)."
sigma_z(s::FockSpinSpace, k::Integer) = embed(s, _FOCK_SZ, nmodes(s) + k)

"Collective lowering `S⁻ = Σ_k sigma_minus(k)`."
collective_minus(s::FockSpinSpace) = sum(sigma_minus(s, k) for k in 1:s.N)
"Collective raising `S⁺ = Σ_k sigma_plus(k)`."
collective_plus(s::FockSpinSpace) = sum(sigma_plus(s, k) for k in 1:s.N)

# ---------------------------------------------------------------------------
# symbolic -> dense render on this space (the single render seam; `FockSpinSpace` is the exact finite
# representation of the BosonLabel/SpinBosonLabel algebra). Boson⊗spin ordering = the factor layout of `s`
# (modes first, spins last), so a rendered operator composes directly with `destroy(s)`/`sigma_*(s)`. These
# extend the `dense_operator` generic (operators.jl) and generalize its uniform-cutoff `(N; ncut)` methods to
# per-mode cutoffs + spins.
# ---------------------------------------------------------------------------

"Render a [`BosonDict`](@ref) onto the Fock space `s` (per-mode cutoffs; identity on any spins)."
function dense_operator(op::BosonDict, s::FockSpinSpace)
    D = dim(s)
    M = spzeros(ComplexF64, D, D)
    for (label, c) in op
        term = spdiagm(0 => ones(ComplexF64, D))
        for k in 1:nmodes(s)
            m, n = bget(label, k)
            (m == 0 && n == 0) && continue
            term = term * create(s, k)^m * destroy(s, k)^n     # a†ₖ^m aₖ^n (modes commute)
        end
        M += c * term
    end
    return M
end

"Render a [`SpinBosonDict`](@ref) onto `s`: the boson factor (per-mode cutoffs) and the spin ladder factor."
function dense_operator(op::SpinBosonDict, s::FockSpinSpace)
    D = dim(s); md = prod(s.ncuts .+ 1)                        # total bosonic-mode dimension
    Imode = spdiagm(0 => ones(ComplexF64, md))
    M = spzeros(ComplexF64, D, D)
    for (label, c) in op
        bterm = spdiagm(0 => ones(ComplexF64, D))
        for k in 1:nmodes(s)
            m, n = bget(label.boson, k)
            (m == 0 && n == 0) && continue
            bterm = bterm * create(s, k)^m * destroy(s, k)^n
        end
        spin = dense_operator(ladder_to_pauli(LadderDict(label.spin => 1.0 + 0im), s.N), s.N)
        M += c * (bterm * kron(Imode, sparse(spin)))           # modes ⊗ spin
    end
    return M
end

# ---------------------------------------------------------------------------
# Lindbladian
# ---------------------------------------------------------------------------
"""
    lindblad_action(H, jumps, ρ) -> Matrix

Matrix-free GKSL action `𝓛[ρ] = -i[H, ρ] + Σ_c rate (c ρ c† - ½{c†c, ρ})`. `jumps` is a list of
`(c, rate)` pairs. No `d² × d²` superoperator is formed.
"""
function lindblad_action(H, jumps, ρ)
    out = -im * (H * ρ - ρ * H)
    for (c, rate) in jumps
        cd = c'
        cdc = cd * c
        out += rate * (c * ρ * cd - 0.5 * (cdc * ρ + ρ * cdc))
    end
    return out
end

"""
    liouvillian_dense(H, jumps, d) -> Matrix

The dense `d² × d²` Liouvillian superoperator (column-stacking `vec`), for the small-system reference and
the correctness gate. Use [`lindblad_action`](@ref) for anything real.
"""
function liouvillian_dense(H, jumps, d::Integer)
    Id = Matrix{ComplexF64}(I, d, d)
    Hd = Matrix(H)
    L = -im * (kron(Id, Hd) - kron(transpose(Hd), Id))
    for (c, rate) in jumps
        C = Matrix(c)
        CdC = C' * C
        L += rate * (kron(conj(C), C) - 0.5 * (kron(Id, CdC) + kron(transpose(CdC), Id)))
    end
    return L
end

# ---------------------------------------------------------------------------
# steady state & propagation (FockSpinSpace methods of the shared generics)
# ---------------------------------------------------------------------------
"""
    steady_state(s::FockSpinSpace, H, jumps; ρ0=nothing, howmany=1, tol=1e-10, krylovdim=60, maxiter=400)
      -> (; ρ, resid, λ, gap)

Steady state as the eigenvector of the Lindbladian nearest zero (largest real part), via matrix-free
`KrylovKit.eigsolve`; Hermitized and trace-normalized. `resid = ‖𝓛[ρ]‖` is the convergence check.
`ρ0` warm-starts the Krylov iteration. Near threshold the gap collapses, so a nearby guess (e.g. the
previous sweep point via [`resize_density`](@ref)) is much faster. `howmany=2` returns `gap = -Re λ₁`,
the slowest nonzero decay rate (the threshold diagnostic); `howmany=1` gives `gap = NaN`.

"""
function steady_state(s::FockSpinSpace, H, jumps; ρ0 = nothing, howmany = 1,
                      tol = 1e-10, krylovdim = 60, maxiter = 400)
    d = dim(s)
    guess = ρ0 === nothing ? Matrix{ComplexF64}(I, d, d) ./ d : Matrix{ComplexF64}(ρ0)
    f = ρ -> lindblad_action(H, jumps, ρ)
    vals, vecs, _ = eigsolve(f, guess, howmany, :LR; ishermitian = false, tol = tol,
                             krylovdim = krylovdim, maxiter = maxiter)
    ρ = (vecs[1] + vecs[1]') / 2
    abs(tr(ρ)) < 1e-12 && error("steady_state: steady eigenvector has ~zero trace")
    ρ = ρ / tr(ρ)
    gap = (howmany >= 2 && length(vals) >= 2) ? -real(vals[2]) : NaN
    return (; ρ, resid = norm(lindblad_action(H, jumps, ρ)), λ = vals[1], gap)
end

"""
    resize_density(ρ, N, ncut_from, ncut_to) -> Matrix

Re-embed a density matrix between Fock cutoffs (same `N` spins): copy the shared low-Fock block, zero-pad
(or drop) the new levels, renormalize. Warm-starts the steady-state solve across an adaptive cutoff change.
"""
function resize_density(ρ, N::Integer, ncut_from::Integer, ncut_to::Integer)
    dS = 2^N
    out = zeros(ComplexF64, (ncut_to + 1) * dS, (ncut_to + 1) * dS)
    b = (min(ncut_from, ncut_to) + 1) * dS
    @views out[1:b, 1:b] .= ρ[1:b, 1:b]
    t = tr(out)
    abs(t) > 1e-12 && (out ./= t)
    return out
end

"""
    propagate(s::FockSpinSpace, H, jumps, ρ0, ts; observables=[]) -> (; ts, traces, final)

Matrix-free time evolution of `ρ0` over `ts` (`KrylovKit.exponentiate` between samples). `observables` is
a list of `name => operator`; `traces[name]` is `Re⟨op⟩(t)`. The dense exact-Fock twin of the moment/vector
[`propagate`](@ref).

"""
function propagate(s::FockSpinSpace, H, jumps, ρ0, ts; observables = Pair[])
    observables = _obs_pairs(observables)
    f = ρ -> lindblad_action(H, jumps, ρ)
    ρ = Matrix{ComplexF64}(ρ0)
    traces = Dict(string(name) => Float64[] for (name, _) in observables)
    tgrid = collect(float.(ts))
    for i in eachindex(tgrid)
        i > 1 && (ρ = first(exponentiate(f, tgrid[i] - tgrid[i-1], ρ; ishermitian = false)))
        for (name, op) in observables
            push!(traces[string(name)], real(tr(op * ρ)))
        end
    end
    return (; ts = tgrid, traces, final = ρ)
end

"Dense exact-Fock expectation `Re tr(op ρ)` (basis-first convention, like `expect(basis, c, op)`)."
expect(s::FockSpinSpace, ρ, op) = real(tr(op * ρ))

# ---------------------------------------------------------------------------
# Symbolic-first entry points: accept a BosonDict/SpinBosonDict Hamiltonian, jump operators, and observables
# and render them on `s` via `dense_operator`, so the public workflow is build-symbolic -> solve (no bare
# matrix operators needed). The AbstractMatrix methods above remain for power users.
# ---------------------------------------------------------------------------
const _FockSymbolic = Union{BosonDict,SpinBosonDict}
_fock_render(s::FockSpinSpace, op::_FockSymbolic) = dense_operator(op, s)
_fock_render(::FockSpinSpace, op::AbstractMatrix) = op
_fock_render_jumps(s::FockSpinSpace, jumps) = [(_fock_render(s, L), float(r)) for (L, r) in jumps]

steady_state(s::FockSpinSpace, H::_FockSymbolic, jumps; kwargs...) =
    steady_state(s, dense_operator(H, s), _fock_render_jumps(s, jumps); kwargs...)

function propagate(s::FockSpinSpace, H::_FockSymbolic, jumps, ρ0, ts; observables = Pair[])
    observables = _obs_pairs(observables)
    obs = Pair[name => _fock_render(s, op) for (name, op) in observables]
    return propagate(s, dense_operator(H, s), _fock_render_jumps(s, jumps), ρ0, ts; observables = obs)
end

expect(s::FockSpinSpace, ρ, op::_FockSymbolic) = real(tr(dense_operator(op, s) * ρ))

"""
    liouvillian_gap(s::FockSpinSpace, H, jumps; ρ0=nothing, tol=1e-7, krylovdim=60, maxiter=200) -> Float64

The Liouvillian gap `-Re λ₁`: the decay rate of the slowest nonzero mode (`howmany=2` eigensolve). Collapses
at the lasing/instability threshold (critical slowing down). Seed `ρ0` with a *non-steady* vector so `λ₁` is represented.
Returns `NaN` if the second eigenvalue does not converge within the budget.

"""
function liouvillian_gap(s::FockSpinSpace, H, jumps; ρ0 = nothing, tol = 1e-7, krylovdim = 60, maxiter = 200)
    d = dim(s)
    guess = ρ0 === nothing ? Matrix{ComplexF64}(I, d, d) ./ d : Matrix{ComplexF64}(ρ0)
    f = ρ -> lindblad_action(H, jumps, ρ)
    vals, _, _ = eigsolve(f, guess, 2, :LR; ishermitian = false, tol = tol,
                          krylovdim = krylovdim, maxiter = maxiter)
    return length(vals) < 2 ? NaN : -real(vals[2])
end

# ---------------------------------------------------------------------------
# majorization diagnostics (dense companion): the spectrum-level mixedness order.
# A unital channel moves a state down this order, so majorization-monotonicity is a
# parameter-free gate for a unital dissipator, and a Lorenz-curve crossing is a
# witness when the dynamics is non-unital or non-CP-divisible (information backflow).
# ---------------------------------------------------------------------------
"""
    lorenz_curve(ρ) -> Vector{Float64}

Majorization (Lorenz) curve of a density matrix: the running partial sums of its eigenvalues sorted in
descending order, `L[k] = Σ_{j≤k} λ↓[j]`. Concave and increasing, ending at `tr(ρ)`; a pure state gives
the saturated corner `(1, 1, …)` and the maximally mixed state the straight diagonal `k/d`. This is the
object [`majorizes`](@ref) compares pointwise. Dense companion only (it needs the full spectrum).

"""
function lorenz_curve(ρ::AbstractMatrix)
    λ = eigvals(Hermitian((ρ + ρ') / 2))         # real spectrum of the Hermitian part (guards tiny skew)
    return cumsum(sort!(real.(λ); rev = true))
end

"""
    majorizes(ρ, σ; atol = 1e-9) -> Bool

Does `ρ` majorize `σ` (`ρ ≻ σ`)? True iff every partial sum of the descending eigenvalues of `ρ` dominates
`σ`'s and the two traces agree. For density matrices of equal dimension this is the mixedness order: `ρ ≻ σ`
reads "`ρ` is the less-mixed, more-ordered state", and then every Schur-concave function (the von Neumann
entropy and all Rényi/Tsallis entropies) ranks them `S(ρ) ≤ S(σ)` at once. A unital quantum channel moves a
state down this order, so a unital dissipator drives `ρ(t)` monotonically down it, and the unitary orbit is
the majorization-equal shell. A Lorenz-curve crossing (neither state majorizes the other) along a CPTP
evolution flags non-unital or non-CP-divisible dynamics. Majorization is a partial order, so incomparable
states return `false` both ways. Dense companion only.

"""
function majorizes(ρ::AbstractMatrix, σ::AbstractMatrix; atol::Real = 1e-9)
    size(ρ) == size(σ) ||
        throw(DimensionMismatch("majorizes needs equal-dimension density matrices"))
    Lρ, Lσ = lorenz_curve(ρ), lorenz_curve(σ)
    abs(Lρ[end] - Lσ[end]) <= atol || return false       # unequal trace is not a majorization pair
    return all(Lρ .>= Lσ .- atol)
end

"""
    reachable_expectation_bound(ρ0, O; direction = :max) -> Float64

The a-priori ceiling (or floor) on `⟨O⟩ = Tr(O σ)` over every state `σ` reachable from `ρ0` under coherent
control plus unital relaxation, i.e. over the majorization cone `{σ : ρ0 ≻ σ}` ([`majorizes`](@ref)). By the
rearrangement / Ky-Fan inequality the extreme value sits on the unitary orbit of `ρ0`, so it is fixed by the
two spectra alone, before any pulse is designed:

```math
\\max_{ρ0 ≻ σ} \\mathrm{Tr}(O σ) = \\sum_i λ^↓_i(ρ0)\\, μ^↓_i(O),
```

with `λ`, `μ` the eigenvalues of `ρ0` and `O`. `direction = :min` anti-sorts for the floor. A unital channel
only mixes `ρ0` further down the cone, which cannot push a linear functional past its unitary-orbit extremum,
so this bounds state preparation and polarization transfer (SABRE/SLIC): no control sequence reaches an `⟨O⟩`
outside `[floor, ceiling]`, and an optimizer reporting one is wrong. Dense companion only (it needs the
spectra). See [`reachable_labels`](@ref) for the complementary operator-support reachability.

"""
function reachable_expectation_bound(ρ0::AbstractMatrix, O::AbstractMatrix; direction::Symbol = :max)
    size(ρ0) == size(O) ||
        throw(DimensionMismatch("reachable_expectation_bound needs ρ0 and O of equal dimension"))
    λ = sort(real.(eigvals(Hermitian((ρ0 + ρ0') / 2))); rev = true)
    μ = sort(real.(eigvals(Hermitian((O + O') / 2))); rev = true)
    direction === :max && return sum(λ .* μ)             # sorted-with-sorted: the Ky-Fan maximum
    direction === :min && return sum(λ .* reverse(μ))    # sorted-against-sorted: the minimum
    throw(ArgumentError("direction must be :max or :min (got $direction)"))
end

"Restricted-basis convenience: renders the coefficient vector `c0` and the `PauliDict` observable `O` to the
dense companion (exponential in `N`, small systems) and returns the reachability bound."
function reachable_expectation_bound(basis::RestrictedBasis{<:AbstractIndex,PauliLabel}, c0::AbstractVector,
                                     O::PauliDict; direction::Symbol = :max)
    ρ0 = dense_operator(PauliDict(p => c0[i] for (i, p) in enumerate(basis.labels)), basis.N)
    return reachable_expectation_bound(ρ0, dense_operator(O, basis.N); direction = direction)
end

# ---------------------------------------------------------------------------
# Thermomajorization (dense companion): the non-unital generalization. With a system
# Hamiltonian H and inverse temperature β the free operations are the Gibbs-preserving
# (thermal) maps, whose fixed point is the Gibbs state γ = e^{-βH}/Z (not the maximally
# mixed state). The order is tested by the β-ordered, Gibbs-rescaled Lorenz curve, and
# the ordinary majorization cone is the β → 0 limit. This is the resource frame for a
# pump / athermality (hyperpolarization, RASER above threshold): the pump injects
# athermality, pushing the state up the order against relaxation's drift toward γ. The
# treatment here is energy-incoherent (populations in the H eigenbasis); coherence is a
# separate resource (asymmetry) and is out of scope.
# ---------------------------------------------------------------------------

"Normalized Gibbs weights `g_i = e^{-βE_i}/Z` for the eigenvalues `E` of `H`."
function _gibbs_weights(E::AbstractVector, β::Real)
    w = exp.(-β .* (real.(E) .- minimum(real, E)))       # shift for numerical stability (Z cancels)
    return w ./ sum(w)
end

"Energy-eigenbasis populations `p_i = ⟨E_i|ρ|E_i⟩` of `ρ` under the Hamiltonian `H` (its coherences dropped)."
function _energy_populations(ρ::AbstractMatrix, Hvecs::AbstractMatrix)
    return real.(diag(Hvecs' * ρ * Hvecs))
end

"β-ordered Gibbs-rescaled Lorenz curve through `(Σ g, Σ p)` sorted by decreasing `p_i/g_i`."
function _thermo_curve(p::AbstractVector, g::AbstractVector)
    perm = sortperm(p ./ g; rev = true)                  # the β-order
    x = vcat(0.0, cumsum(g[perm]))
    y = vcat(0.0, cumsum(p[perm]))
    return x, y
end

"Linear interpolation of the piecewise-linear curve `(xs, ys)` at `xq`."
function _pl_interp(xs::AbstractVector, ys::AbstractVector, xq::Real)
    xq <= xs[1] && return ys[1]
    xq >= xs[end] && return ys[end]
    k = searchsortedlast(xs, xq)
    t = (xq - xs[k]) / (xs[k+1] - xs[k])
    return ys[k] + t * (ys[k+1] - ys[k])
end

"""
    gibbs_state(H, β) -> Matrix

The Gibbs (thermal) state `γ = e^{-βH} / Tr e^{-βH}` at inverse temperature `β`, the fixed point of every
thermal operation and the bottom of the [`thermomajorizes`](@ref) order. `β → 0` gives the maximally mixed
state, `β → ∞` the ground-state projector.

"""
function gibbs_state(H::AbstractMatrix, β::Real)
    F = eigen(Hermitian((H + H') / 2))
    g = _gibbs_weights(F.values, β)
    return F.vectors * Diagonal(ComplexF64.(g)) * F.vectors'
end

"""
    thermomajorization_curve(ρ, H, β) -> (; x, y)

The β-ordered, Gibbs-rescaled Lorenz curve of `ρ` under Hamiltonian `H`: the piecewise-linear concave curve
through `(Σ_{k≤j} g, Σ_{k≤j} p)` with the energy populations `p` and Gibbs weights `g` sorted by decreasing
`p_i/g_i`. The object [`thermomajorizes`](@ref) compares. At `β → 0` the Gibbs weights are uniform and this
reduces to the ordinary [`lorenz_curve`](@ref). Energy-incoherent (coherences in the `H` eigenbasis are dropped).

"""
function thermomajorization_curve(ρ::AbstractMatrix, H::AbstractMatrix, β::Real)
    F = eigen(Hermitian((H + H') / 2))
    x, y = _thermo_curve(_energy_populations(ρ, F.vectors), _gibbs_weights(F.values, β))
    return (; x = x, y = y)
end

"""
    thermomajorizes(ρ, σ, H, β; atol = 1e-9) -> Bool

Does `ρ` thermo-majorize `σ` (`ρ ≻_T σ`) at inverse temperature `β` under Hamiltonian `H`? True iff `ρ`'s
Gibbs-rescaled Lorenz curve ([`thermomajorization_curve`](@ref)) lies above `σ`'s everywhere, which is exactly
the condition that a Gibbs-preserving (thermal) operation can take `ρ` to `σ`. The Gibbs state `γ` is the
bottom (`ρ ≻_T γ` always), athermality is the resource that sits above it, and every monotone (the free energy
[`free_energy`](@ref), the relative entropy [`athermality`](@ref), the whole α-free-energy family) orders with
it. `β → 0` recovers ordinary [`majorizes`](@ref). Energy-incoherent; a partial order, so incomparable states
return `false` both ways. Dense companion only.

"""
function thermomajorizes(ρ::AbstractMatrix, σ::AbstractMatrix, H::AbstractMatrix, β::Real; atol::Real = 1e-9)
    F = eigen(Hermitian((H + H') / 2))
    g = _gibbs_weights(F.values, β)
    xρ, yρ = _thermo_curve(_energy_populations(ρ, F.vectors), g)
    xσ, yσ = _thermo_curve(_energy_populations(σ, F.vectors), g)
    xs = sort!(unique(vcat(xρ, xσ)))
    return all(_pl_interp(xρ, yρ, x) >= _pl_interp(xσ, yσ, x) - atol for x in xs)
end

"""
    free_energy(ρ, H, β) -> Float64

The (energy-incoherent) nonequilibrium free energy `F = ⟨H⟩ - T·S` at `T = 1/β`, with `⟨H⟩ = Σ p_i E_i` and
`S = -Σ p_i log p_i` the energy-population entropy. It decreases monotonically under thermal operations toward
`F(γ) = -T log Z`, and `F(ρ) - F(γ) = T · `[`athermality`](@ref)`(ρ, H, β)`; the first of the family of
free-energy second laws that order with [`thermomajorizes`](@ref).

"""
function free_energy(ρ::AbstractMatrix, H::AbstractMatrix, β::Real)
    F = eigen(Hermitian((H + H') / 2))
    p = _energy_populations(ρ, F.vectors)
    E = real.(F.values)
    S = -sum(x -> x > 1e-15 ? x * log(x) : 0.0, p)
    return sum(p .* E) - S / β
end

"""
    athermality(ρ, H, β) -> Float64

The athermality of `ρ`: the relative entropy of its energy populations to the Gibbs weights,
`D(p‖g) = Σ_i p_i log(p_i/g_i) ≥ 0`, zero iff `ρ = γ`. It is the resource measure for thermal operations (a
data-processing monotone under any Gibbs-preserving map) and equals `β·(F(ρ) - F(γ))`. A hyperpolarized state
is a large-athermality resource far above the thermal Gibbs state.

"""
function athermality(ρ::AbstractMatrix, H::AbstractMatrix, β::Real)
    F = eigen(Hermitian((H + H') / 2))
    p = _energy_populations(ρ, F.vectors)
    g = _gibbs_weights(F.values, β)
    return sum(p[i] > 1e-15 ? p[i] * log(p[i] / g[i]) : 0.0 for i in eachindex(p))
end

# Restricted-basis conveniences: render the coefficient vector(s) and the PauliDict Hamiltonian to the dense
# companion (exponential in N, small systems) and call the dense thermomajorization quantities. The natural
# hyperpolarization entry point: a polarized state's coefficient vector plus the Zeeman Hamiltonian.
_dense_state(basis::RestrictedBasis{<:AbstractIndex,PauliLabel}, c::AbstractVector) =
    dense_operator(PauliDict(p => c[i] for (i, p) in enumerate(basis.labels)), basis.N)

athermality(basis::RestrictedBasis{<:AbstractIndex,PauliLabel}, c::AbstractVector, H::PauliDict, β::Real) =
    athermality(_dense_state(basis, c), dense_operator(H, basis.N), β)

free_energy(basis::RestrictedBasis{<:AbstractIndex,PauliLabel}, c::AbstractVector, H::PauliDict, β::Real) =
    free_energy(_dense_state(basis, c), dense_operator(H, basis.N), β)

thermomajorizes(basis::RestrictedBasis{<:AbstractIndex,PauliLabel}, cρ::AbstractVector, cσ::AbstractVector,
                H::PauliDict, β::Real; atol::Real = 1e-9) =
    thermomajorizes(_dense_state(basis, cρ), _dense_state(basis, cσ), dense_operator(H, basis.N), β; atol = atol)

# ---------------------------------------------------------------------------
# photon statistics & adaptive Fock truncation
# ---------------------------------------------------------------------------
"Photon-number variance `Var(n) = ⟨n²⟩ - ⟨n⟩²`, with `n = a†a`."
function number_variance(s::FockSpinSpace, ρ)
    n = number(s)
    nb = real(tr(n * ρ))
    return real(tr(n * n * ρ)) - nb^2
end

"""
    fano_factor(s, ρ) -> Float64

Fano factor `F = Var(n)/⟨n⟩`: `F = 1` Poissonian (coherent), `F > 1` super-Poissonian, `F < 1`
sub-Poissonian (non-classical). `NaN` when `⟨n⟩ ≈ 0`. `F = 1 + ⟨n⟩ (g2(0) - 1)`.
"""
function fano_factor(s::FockSpinSpace, ρ)
    nb = real(tr(number(s) * ρ))
    nb < 1e-14 && return NaN
    return number_variance(s, ρ) / nb
end

"Mandel Q parameter `Q = F - 1 = (Var(n) - ⟨n⟩)/⟨n⟩`."
mandel_q(s::FockSpinSpace, ρ) = fano_factor(s, ρ) - 1

"""
    photon_distribution(s, ρ) -> Vector{Float64}

The photon-number distribution `P(n) = Σ_spin ⟨n, spin| ρ |n, spin⟩`, length `ncut+1` (single-mode).
"""
function photon_distribution(s::FockSpinSpace, ρ)
    nmodes(s) == 1 || throw(ArgumentError("photon_distribution is single-mode only (got $(nmodes(s)) modes)"))
    dS = prod(@view s.dims[2:end])           # 2^N (= 1 for a bare mode)
    P = zeros(Float64, s.ncut + 1)
    for f in 0:s.ncut, k in 1:dS
        idx = f * dS + k                     # kron(Fock, spin) index
        P[f + 1] += real(ρ[idx, idx])
    end
    return P
end

"Population of the top Fock level `P(ncut)`, the mode-truncation leakage certificate."
top_population(s::FockSpinSpace, ρ) = photon_distribution(s, ρ)[end]

"""
    reduced_mode(s, ρ) -> Matrix

The mode's reduced density matrix `(ncut+1)²`, tracing out the spins (single-mode).
"""
function reduced_mode(s::FockSpinSpace, ρ)
    nmodes(s) == 1 || throw(ArgumentError("reduced_mode is single-mode only (got $(nmodes(s)) modes)"))
    dS = prod(@view s.dims[2:end]); nc = s.ncut
    ρm = zeros(ComplexF64, nc + 1, nc + 1)
    for f in 0:nc, f2 in 0:nc, k in 1:dS
        ρm[f + 1, f2 + 1] += ρ[f * dS + k, f2 * dS + k]     # kron(Fock, spin) indexing
    end
    return ρm
end

"""
    wigner(ρ, res, ims) -> Matrix{Float64}

Wigner function `W(α) = (2/π) Tr[ρ D(α) Π D(-α)]`, `Π = (-1)^{a†a}`, on the grid `(res, ims)` of `Re α, Im α`
for a mode density matrix `ρ` (trace out spins first with [`reduced_mode`](@ref)). Normalized so
`∫ W d²α = 1`; negativity signals nonclassicality. Keep `max|α|² ≪ ncut` or the truncated `D` corrupts the
grid edges.
"""
function wigner(ρ::AbstractMatrix, res, ims)
    nc = size(ρ, 1) - 1
    a = Matrix(destroy(FockSpinSpace(nc, 0))); ad = a'
    Π = Diagonal(ComplexF64[(-1.0)^n for n in 0:nc])
    W = Matrix{Float64}(undef, length(ims), length(res))
    for (j, x) in enumerate(res), (i, y) in enumerate(ims)
        D = exp(complex(x, y) * ad - complex(x, -y) * a)       # D(α), α = x + i y
        W[i, j] = real((2 / π) * tr(D' * ρ * D * Π))
    end
    return W
end

"""
    adaptive_ncut(N, build; ncut0=8, ncut_max=256, tol=1e-8, k=6, warm=nothing, gap=true, krylovdim=60, verbose=false)
      -> (; ρ, ncut, nbar, fano, gap, top_pop, resid, converged, space)

Steady state with an automatically sized Fock cutoff. `build(s::FockSpinSpace) -> (H, jumps)` supplies the
model at a given cutoff. A cheap probe at `ncut0` sizes the headroom `ncut ≈ ⟨n⟩ + k √(F⟨n⟩)`; the cutoff
grows (×1.5) until `top_population` < `tol`. Every solve warm-starts from the previous (resized); pass
`warm = (; ρ, ncut)` to carry robustness through critical slowing down. `converged=false` means the
certificate was still above `tol` at `ncut_max`.

"""
function adaptive_ncut(N::Integer, build; ncut0 = 8, ncut_max = 256, tol = 1e-8, k = 6,
                       warm = nothing, gap = true, krylovdim = 60, verbose = false)
    warmρ(ncut) = warm === nothing ? nothing : resize_density(warm.ρ, N, warm.ncut, ncut)
    s = FockSpinSpace(ncut0, N); H, jumps = build(s)
    ss = steady_state(s, H, jumps; ρ0 = warmρ(ncut0), krylovdim = krylovdim)
    nb = expect(s, ss.ρ, number(s))
    F  = nb > 1e-10 ? fano_factor(s, ss.ρ) : 1.0
    isfinite(F) || (F = 1.0)
    best_ρ, best_ncut = ss.ρ, ncut0
    ncut = clamp(ceil(Int, nb + k * sqrt(max(F, 1.0) * max(nb, 0.0))) + 2, ncut0, ncut_max)   # nb may round <0 near vacuum
    while true
        s = FockSpinSpace(ncut, N); H, jumps = build(s)
        seed = warm === nothing ? resize_density(best_ρ, N, best_ncut, ncut) : warmρ(ncut)
        ss = steady_state(s, H, jumps; ρ0 = seed, krylovdim = krylovdim)
        tp = top_population(s, ss.ρ)
        verbose && @info "adaptive_ncut" ncut nbar = expect(s, ss.ρ, number(s)) top_pop = tp
        if tp < tol || ncut >= ncut_max
            gval = gap ? liouvillian_gap(s, H, jumps; ρ0 = warmρ(ncut), krylovdim = krylovdim) : NaN
            return (; ρ = ss.ρ, ncut, nbar = expect(s, ss.ρ, number(s)), fano = fano_factor(s, ss.ρ),
                      gap = gval, top_pop = tp, resid = ss.resid, converged = tp < tol, space = s)
        end
        best_ρ, best_ncut = ss.ρ, ncut
        ncut = min(ncut_max, max(ncut + 4, ceil(Int, ncut * 1.5)))
    end
end

# ---------------------------------------------------------------------------
# quadratures & squeezing
# ---------------------------------------------------------------------------
"""
    quadrature(s, θ=0) -> Matrix

The generalized quadrature `X_θ = (a e^{-iθ} + a† e^{iθ}) / √2`; `X = quadrature(s,0)`, `P = quadrature(s, π/2)`.
Vacuum variance `1/2`, `[X, P] = i`.
"""
quadrature(s::FockSpinSpace, θ::Real = 0.0) = (destroy(s) .* cis(-θ) .+ create(s) .* cis(θ)) ./ sqrt(2)

"Variance `⟨X_θ²⟩ - ⟨X_θ⟩²` of the quadrature at angle `θ`."
function quadrature_variance(s::FockSpinSpace, ρ, θ::Real = 0.0)
    X = quadrature(s, θ)
    return real(tr(X * X * ρ)) - real(tr(X * ρ))^2
end

# minimum-variance quadrature from first/second moments: var_min = 1/2 + ⟨Δa†Δa⟩ - |⟨(Δa)²⟩|
function _squeezing_from(ea, eaa, en)
    v2 = eaa - ea^2                        # ⟨(Δa)²⟩
    dad = en - abs2(ea)                    # ⟨Δa† Δa⟩
    var_min = 0.5 + dad - abs(v2)
    θ_min = (angle(v2) - π) / 2            # minimizing angle (mod π)
    dB = -10 * log10(max(2 * var_min, eps()))
    return (; theta_min = θ_min, var_min, dB, squeezed = var_min < 0.5 - 1e-9)
end

"""
    squeezing(s, ρ) -> (; theta_min, var_min, dB, squeezed)

The minimum-variance quadrature of the mode. `var_min = 1/2 + (⟨a†a⟩ - |⟨a⟩|²) - |⟨a²⟩ - ⟨a⟩²|`; `squeezed`
iff `var_min < 1/2`. Reads only ⟨a⟩, ⟨a†a⟩, ⟨a²⟩, so the same measure is available from the moment hierarchy.
"""
function squeezing(s::FockSpinSpace, ρ)
    a = destroy(s); ad = create(s)
    return _squeezing_from(tr(a * ρ), tr(a * a * ρ), real(tr(ad * a * ρ)))
end

# ---------------------------------------------------------------------------
# weak U(1) (excitation-number) coherence-sector reduction
# When every term conserves or shifts N_exc = a†a + Σ|e><e| by a definite amount (Tavis-Cummings + a,
# σ∓, σ± jumps), 𝓛 block-diagonalizes by coherence order Δ = N_exc(ket) - N_exc(bra); steady state in Δ=0.
# The CV analogue of RSD's coherence-order / symmetry adaptation; shrinks the steady solve to the Δ=0 block.
# ---------------------------------------------------------------------------
"""
    excitation_numbers(s) -> Vector{Int}

The excitation number `N_exc = (photon number) + (# excited spins)` of each basis state of `s`
(`|e>` = index 1 per spin). Single-mode.
"""
function excitation_numbers(s::FockSpinSpace)
    nmodes(s) == 1 || throw(ArgumentError("excitation_numbers is single-mode only (got $(nmodes(s)) modes)"))
    dS = 2^s.N
    return [(idx - 1) ÷ dS + (s.N - count_ones((idx - 1) % dS)) for idx in 1:dim(s)]
end

"""
    coherence_pairs(s; coh=0) -> Vector{Tuple{Int,Int}}

Density-matrix index pairs `(i,j)` in the coherence sector `Δ = coh` (`N_exc(i) - N_exc(j) = coh`).
`coh=0` is the sector the steady state occupies.
"""
function coherence_pairs(s::FockSpinSpace; coh::Int = 0)
    exc = excitation_numbers(s); d = dim(s)
    pairs = Tuple{Int,Int}[]
    for j in 1:d, i in 1:d
        exc[i] - exc[j] == coh && push!(pairs, (i, j))
    end
    return pairs
end

"""
    build_sector_liouvillian(s, H, jumps; coh=0) -> (; M, pairs, leak)

The Lindbladian restricted to the coherence sector `Δ = coh`, as a sparse matrix `M` over the vectorized
sector elements `pairs`. `leak` is the norm of `𝓛` mapping *out* of the sector (~0 iff the weak U(1)
symmetry holds, making the restriction exact).

"""
function build_sector_liouvillian(s::FockSpinSpace, H, jumps; coh::Int = 0)
    d = dim(s); pairs = coherence_pairs(s; coh = coh); n = length(pairs)
    Is = Int[]; Js = Int[]; Vs = ComplexF64[]; leak2 = 0.0
    E = zeros(ComplexF64, d, d)
    for (col, (i, j)) in enumerate(pairs)
        fill!(E, 0); E[i, j] = 1
        LE = lindblad_action(H, jumps, E)
        kept = 0.0
        for (row, (i2, j2)) in enumerate(pairs)
            v = LE[i2, j2]
            if v != 0
                push!(Is, row); push!(Js, col); push!(Vs, v); kept += abs2(v)
            end
        end
        leak2 = max(leak2, sum(abs2, LE) - kept)
    end
    return (; M = sparse(Is, Js, Vs, n, n), pairs, leak = sqrt(max(leak2, 0.0)))
end

"""
    steady_state_sector(s, H, jumps; coh=0, tol=1e-10, krylovdim=60, maxiter=400)
      -> (; ρ, dim_sector, leak, resid, λ)

Steady state solved inside the coherence sector `Δ = coh` (default 0) via `eigsolve` on the reduced
[`build_sector_liouvillian`](@ref). Exact for an excitation-conserving model, on the (smaller) sector
dimension in place of the full `d²`. Check `leak` (~0 ⇒ symmetry holds) and `resid`.

"""
function steady_state_sector(s::FockSpinSpace, H, jumps; coh::Int = 0,
                             tol = 1e-10, krylovdim = 60, maxiter = 400)
    d = dim(s)
    sec = build_sector_liouvillian(s, H, jumps; coh = coh)
    M, pairs = sec.M, sec.pairs
    v0 = ComplexF64[i == j ? 1.0 / d : 0.0 for (i, j) in pairs]       # I/d restricted to Δ=0
    all(iszero, v0) && (v0 = normalize!(ones(ComplexF64, length(pairs))))
    vals, vecs, _ = eigsolve(x -> M * x, v0, 1, :LR; ishermitian = false,
                             tol = tol, krylovdim = krylovdim, maxiter = maxiter)
    ρ = zeros(ComplexF64, d, d)
    for (k, (i, j)) in enumerate(pairs); ρ[i, j] = vecs[1][k]; end
    ρ = (ρ + ρ') / 2
    abs(tr(ρ)) < 1e-12 && error("steady_state_sector: sector steady vector has ~zero trace")
    ρ ./= tr(ρ)
    return (; ρ, dim_sector = length(pairs), leak = sec.leak,
              resid = norm(lindblad_action(H, jumps, ρ)), λ = vals[1])
end

# ---------------------------------------------------------------------------
# dense bosonic / spin density matrices (ρ0 seeds for the exact engine)
# the analytic-moment seeds for the grade-truncated moment hierarchy live in liouvillian.jl
# ---------------------------------------------------------------------------
_mode_a(ncut::Integer) = Matrix(destroy(FockSpinSpace(ncut, 0)))   # bare-mode annihilation, (ncut+1)²

"Fock state `|n><n|` on a mode truncated at `ncut`."
function fock_dm(ncut::Integer, n::Integer)
    0 <= n <= ncut || throw(ArgumentError("fock_dm: need 0 <= n <= ncut"))
    ρ = zeros(ComplexF64, ncut + 1, ncut + 1); ρ[n + 1, n + 1] = 1
    ρ
end

"Coherent state `|α><α|`, truncated at `ncut` and renormalized."
function coherent_dm(ncut::Integer, α::Number)
    c = zeros(ComplexF64, ncut + 1); c[1] = 1
    for n in 1:ncut
        c[n + 1] = c[n] * α / sqrt(n)         # ∝ α^n / √(n!)
    end
    c ./= norm(c)
    c * c'
end

"Thermal (Bose-Einstein) state with mean occupation `nbar`, truncated and renormalized."
function thermal_dm(ncut::Integer, nbar::Real)
    nbar >= 0 || throw(ArgumentError("thermal_dm: nbar >= 0"))
    p = ComplexF64[nbar^n / (nbar + 1)^(n + 1) for n in 0:ncut]
    p ./= sum(p)
    Matrix(Diagonal(p))
end

"Squeezed vacuum `S(ξ)|0><0|S(ξ)†`, `S(ξ) = exp((ξ̄ a² - ξ a†²)/2)`, `ξ = r e^{iθ}`."
function squeezed_dm(ncut::Integer, ξ::Number)
    a = _mode_a(ncut); ad = a'
    S = exp((conj(ξ) * a * a - ξ * ad * ad) / 2)
    ψ = S[:, 1]; ψ ./= norm(ψ)               # S|0>, renormalized after truncation
    ψ * ψ'
end

"All-excited spin density `|e…e><e…e|` for `N` spins (`|e>` = index 1)."
spin_excited_dm(N::Integer) = (v = zeros(ComplexF64, 2^N); v[1] = 1; v * v')
"Maximally mixed spin density `I / 2^N`."
spin_mixed_dm(N::Integer) = Matrix{ComplexF64}(I, 2^N, 2^N) ./ 2^N

"Full initial state on `s` as a product `kron(boson_dm, spin_dm)` (mode ⊗ spins)."
function fock_spin_state(s::FockSpinSpace, boson_dm::AbstractMatrix, spin_dm::AbstractMatrix)
    size(boson_dm, 1) == s.ncut + 1 || throw(DimensionMismatch("boson_dm must be (ncut+1)²"))
    size(spin_dm, 1) == 2^s.N || throw(DimensionMismatch("spin_dm must be 2^N × 2^N"))
    kron(ComplexF64.(boson_dm), ComplexF64.(spin_dm))
end
