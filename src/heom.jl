# Hierarchical Equations of Motion (HEOM): numerically-exact open-system dynamics of a spin system coupled to
# a bosonic bath. The non-perturbative sibling of the Nakajima-Zwanzig memory_kernel.jl and the
# time-convolutionless tcl.jl. The system is the restricted Pauli basis (ρ = Σ c_α P_α); the bath enters only
# through its correlation function decomposed into damped exponentials C(t) = Σ_k c_k e^{-ν_k t}, and the
# physical ρ is propagated together with a tower of auxiliary density operators (ADOs) truncated at a total
# tier. A single-pole LorentzianBath is exactly one Lindblad-damped harmonic mode (the Garraway pseudomode),
# the engine's exact-validation reference. Supports one or more baths (a local bath per spin), the finite-T
# Drude-Lorentz/Matsubara bath, HEOM steady states, and Shi-Chen ADO rescaling. The conduction-electron
# (Korringa/Knight) bath is handled here through the even, bilinear spin coupling `electron_bath` (its bath
# operator obeys bosonic statistics), so HEOM is not limited to literal bosons. The odd-coupling (c/c†,
# electron-transport) fermionic case, with Grassmann/parity bookkeeping, is implemented separately below as the
# fermionic HEOM (heom_generator dispatched on FermionicLorentzianBath), validated against the exact resonant-level.
# All experimental.

using ExponentialUtilities: expv

# ---------------------------------------------------------------------------
# bath: correlation-function decomposition C(t) = Σ_k cp_k e^{-ν_k t} (forward), Σ_k cm_k e^{-ν_k t} (backward)
# ---------------------------------------------------------------------------
"""
    BosonicBath

Abstract supertype of a bosonic bath specified by its correlation function. HEOM consumes a bath only through
`decompose`, which returns the sum-of-exponentials coefficients of `C(t) = ⟨B(t)B(0)⟩`.
"""
abstract type BosonicBath end

"""
    LorentzianBath(; coupling, frequency = 0.0, damping)

A single-pole (one damped harmonic mode) bath: system-bath coupling strength `g = coupling`, mode frequency
`Ω = frequency`, and mode damping `κ = damping`. At zero temperature its correlation function is the single
complex exponential `C(t) = g² exp(-(κ/2 + iΩ) t)`, exactly the influence of one Lindblad-damped bosonic
mode (the Garraway pseudomode), so HEOM with this bath reproduces that mode's reduced dynamics. The minimal
exact-validation bath; multi-exponential thermal baths (Drude-Lorentz + Matsubara) are a later addition.
"""
Base.@kwdef struct LorentzianBath <: BosonicBath
    coupling::Float64
    frequency::Float64 = 0.0
    damping::Float64
end

"""
    DrudeLorentzBath(; reorganization, cutoff)

An overdamped (Drude-Lorentz) thermal bath with spectral density `J(ω) = 2λγω/(ω² + γ²)`: reorganization
energy `λ = reorganization` (coupling strength) and Drude cutoff `γ = cutoff` (inverse bath correlation
time). The workhorse HEOM bath. Its finite-temperature correlation function decomposes into a Drude pole plus
`n_matsubara` Matsubara terms via `decompose(bath; beta, n_matsubara)`, where more terms converge the
low-temperature real part. Needs finite `beta` (the Matsubara expansion); the `beta = Inf` (T=0) limit is a later addition.
"""
Base.@kwdef struct DrudeLorentzBath <: BosonicBath
    reorganization::Float64
    cutoff::Float64
end

"""
    electron_bath(; coupling, cutoff) -> DrudeLorentzBath

A conduction-electron (Korringa/Knight) bath for HEOM: the Ohmic spin susceptibility of a Fermi sea seen by a
nuclear spin through the hyperfine `A·I·S_e`, as a [`DrudeLorentzBath`](@ref) with reorganization
`λ = coupling` and Drude cutoff `γ = cutoff`. The hyperfine coupling is bilinear (even parity), so the bath
obeys bosonic statistics and runs through the ordinary [`heom_generator`](@ref) with an even spin coupling
operator `Q` (a transverse `Ix`/`Iy` for the T1 channel, `Iz` for pure dephasing). At low frequency `J(ω) ∝ ω`,
so the Markovian limit is the Korringa law `1/T1 ∝ T` ([`korringa_relaxation`](@ref)), and HEOM adds the
non-Markovian corrections for a slow or structured electron bath. The odd-coupling (electron-transport)
fermionic bath, with Grassmann/parity bookkeeping, is a separate planned variant.

# Examples
```jldoctest
julia> electron_bath(coupling = 0.1, cutoff = 1.5) isa DrudeLorentzBath
true
```
"""
electron_bath(; coupling, cutoff) = DrudeLorentzBath(reorganization = float(coupling), cutoff = float(cutoff))

"""
    decompose(bath::BosonicBath; beta = Inf, n_matsubara = 0) -> (; cp, cm, nu)

The exponential expansion of the bath correlation function at inverse temperature `beta` (units ħ = k_B = 1), returned
as three length-`K` vectors: `nu` the (complex) exponents, `cp` the forward coefficients, `cm` the backward
coefficients. The forward correlation is `C(t) = ⟨B(t)B(0)⟩ = Σ_k cp_k e^{-nu_k t}`; the backward correlation
`⟨B(0)B(t)⟩ = Σ_k cm_k e^{-nu_k t}`. HEOM uses the pair in the lowering operator
`Θ_k = cp_k·Q·ρ − cm_k·ρ·Q`, so each exponential axis carries both sides independently (needed when `nu_k` is
complex, where the forward exponent `nu` and the backward exponent `conj(nu)` differ).

For [`LorentzianBath`](@ref) at zero temperature: a resonant mode (`Ω = 0`) gives one real axis `nu = κ/2`,
`cp = cm = g²`; a detuned mode (`Ω ≠ 0`) gives the conjugate pair `nu = κ/2 ± iΩ` with the forward weight
`g²` on `κ/2 + iΩ` and the backward weight `g²` on `κ/2 − iΩ` (`beta`/`n_matsubara` are ignored; the one-pole
bath is defined at T = 0).
"""
function decompose(bath::LorentzianBath; beta::Real = Inf, n_matsubara::Int = 0)
    g2 = ComplexF64(bath.coupling^2)
    if iszero(bath.frequency)
        return (cp = ComplexF64[g2], cm = ComplexF64[g2], nu = ComplexF64[bath.damping / 2])
    end
    ν = bath.damping / 2 + im * bath.frequency
    return (cp = ComplexF64[g2, 0], cm = ComplexF64[0, g2], nu = ComplexF64[ν, conj(ν)])
end

function decompose(bath::DrudeLorentzBath; beta::Real, n_matsubara::Int = 0)
    (isfinite(beta) && beta > 0) || throw(ArgumentError("DrudeLorentzBath decompose needs finite beta > 0 (Matsubara expansion); the T=0 limit is a later addition"))
    n_matsubara >= 0 || throw(ArgumentError("n_matsubara must be ≥ 0 (got $n_matsubara)"))
    T = 1 / beta
    λ, γ = bath.reorganization, bath.cutoff
    # Drude pole: ν_0 = γ, c_0 = λγ(coth(γ/2T) - i). All ν real, so cp_k = c_k, cm_k = conj(c_k).
    c0 = λ * γ * (coth(γ / (2T)) - im)
    cp = ComplexF64[c0]; cm = ComplexF64[conj(c0)]; nu = ComplexF64[γ]
    for k in 1:n_matsubara                                       # Matsubara poles ν_k = 2πkT (real coeff)
        νk = 2π * k * T
        ck = 4λ * γ * T * νk / (νk^2 - γ^2)
        push!(cp, ck); push!(cm, ck); push!(nu, νk)
    end
    return (cp = cp, cm = cm, nu = nu)
end

# ---------------------------------------------------------------------------
# ADO hierarchy: the multi-indices n = (n_1..n_K) with Σ n_k ≤ tier + the ±e_k neighbour maps.
# Physical ρ is the all-zero index at position 1; ADO count = binomial(K + tier, tier).
# ---------------------------------------------------------------------------
# all length-K nonnegative integer compositions summing to exactly L (weak compositions), lexicographic
function _weak_compositions(K::Int, L::Int)
    K == 1 && return [[L]]
    out = Vector{Int}[]
    for first in 0:L, rest in _weak_compositions(K - 1, L - first)
        push!(out, vcat(first, rest))
    end
    return out
end

"""
    HEOMHierarchy(K, tier)

The index set of auxiliary density operators for a `K`-exponential bath truncated at total tier `tier`
(`Σ_k n_k ≤ tier`). `indices` lists the multi-indices tier-major (the physical ρ is the all-zero index at
position 1); `up[a,k]`/`down[a,k]` give the linear index of the `n ± e_k` neighbour of ADO `a`, or `0` when
that neighbour is outside the truncated set. The number of ADOs is `binomial(K + tier, tier)`.
"""
struct HEOMHierarchy
    K::Int
    tier::Int
    indices::Vector{Vector{Int}}
    up::Matrix{Int}      # (nado, K): linear index of n+e_k, or 0
    down::Matrix{Int}    # (nado, K): linear index of n-e_k, or 0
end

function HEOMHierarchy(K::Int, tier::Int)
    K >= 1 || throw(ArgumentError("HEOMHierarchy: need K ≥ 1 exponentials (got $K)"))
    tier >= 0 || throw(ArgumentError("HEOMHierarchy: tier must be ≥ 0 (got $tier)"))
    indices = Vector{Int}[]
    for L in 0:tier                           # tier-major: Σn = 0, then 1, ... (identity first)
        append!(indices, _weak_compositions(K, L))
    end
    pos = Dict(n => a for (a, n) in enumerate(indices))
    na = length(indices)
    up = zeros(Int, na, K); down = zeros(Int, na, K)
    for (a, n) in enumerate(indices)
        for k in 1:K
            nu = copy(n); nu[k] += 1
            up[a, k] = get(pos, nu, 0)
            if n[k] > 0
                nd = copy(n); nd[k] -= 1
                down[a, k] = get(pos, nd, 0)
            end
        end
    end
    return HEOMHierarchy(K, tier, indices, up, down)
end

"Number of auxiliary density operators (ADOs) in the hierarchy."
nado(h::HEOMHierarchy) = length(h.indices)

# Restrict a hierarchy to the ADOs flagged `keep` (importance truncation), remapping the ±e_k neighbour maps
# to the kept set (a dropped neighbour becomes 0, i.e. the coupling to it is truncated away). Preserves order,
# so the physical ADO (keep[1] = true) stays at index 1.
function _filter_hierarchy(h::HEOMHierarchy, keep::AbstractVector{Bool})
    kept = findall(keep)
    remap = Dict(old => new for (new, old) in enumerate(kept))
    nk = length(kept)
    up = zeros(Int, nk, h.K); down = zeros(Int, nk, h.K)
    for (new, old) in enumerate(kept), k in 1:h.K
        u = h.up[old, k];   up[new, k]   = u == 0 ? 0 : get(remap, u, 0)
        d = h.down[old, k]; down[new, k] = d == 0 ? 0 : get(remap, d, 0)
    end
    return HEOMHierarchy(h.K, h.tier, h.indices[kept], up, down)
end

# ---------------------------------------------------------------------------
# generator: the full HEOM superoperator over the stacked ADO vector [c_0; c_1; ...]. Per ADO a with
# multi-index n:
#   diagonal (a,a):          L_S - (Σ_k n_k ν_k) I   (L_S = build_liouvillian = -i[H,·] + D)
#   raising  (a, up(a,k)):   coef_up[a,k]·Φ_{b(k)}   (Φ_b = [Q_b,·] = left_super - right_super)
#   lowering (a, down(a,k)): coef_down[a,k]·Θ_k      (Θ_k = cp_k·left_super(Q_b) - cm_k·right_super(Q_b))
# The physical reduced density operator is the tier-0 block c_0. Two forms share the same pieces (`_heom_pieces`):
# HEOMGenerator stores the whole thing as one sparse matrix (direct steady-state solves, small-to-moderate
# hierarchies); HEOMMatrixFree never materialises it and gives the matvec on the fly (large hierarchies).
# ---------------------------------------------------------------------------
abstract type AbstractHEOMGenerator end

"""
    HEOMGenerator

The assembled HEOM generator: a sparse superoperator `G` on the stacked ADO coefficient vector, plus the
`hierarchy`, the per-ADO system-block size `nsys` (= `length(basis)`), and the system `basis`. Built by
[`heom_generator`](@ref); evolved by [`heom_propagate`](@ref) or solved by [`heom_steady_state`](@ref). The
stacked dimension is `nado(hierarchy)·nsys`.
"""
struct HEOMGenerator <: AbstractHEOMGenerator
    basis::RestrictedBasis
    hierarchy::HEOMHierarchy
    G::SparseMatrixCSC{ComplexF64,Int}
    nsys::Int
end

"""
    HEOMMatrixFree

The matrix-free HEOM generator: the per-block pieces (`LS`, the per-bath `Φ`, the per-axis `Θ`) and the
hierarchy coupling coefficients, with the full stacked generator applied as a matvec and never assembled.
Built by [`heom_generator`](@ref)`(...; assemble = false)` for hierarchies too large to store explicitly, and
evolved by [`heom_propagate`](@ref) (which needs only the action). Memory is `O(nsys² + nado·K)` instead of
the assembled `O(nado·nsys·nnz)`.
"""
struct HEOMMatrixFree <: AbstractHEOMGenerator
    basis::RestrictedBasis
    hierarchy::HEOMHierarchy
    nsys::Int                                    # physical (full) block size
    LS::SparseMatrixCSC{ComplexF64,Int}
    Φ::Vector{SparseMatrixCSC{ComplexF64,Int}}   # per bath
    Θ::Vector{SparseMatrixCSC{ComplexF64,Int}}   # per axis
    axcoup::Vector{Int}                          # axis -> bath
    damp::Vector{ComplexF64}                      # per ADO: Σ_k n_k ν_k
    coef_up::Matrix{ComplexF64}                   # (nado, K): raising coefficient
    coef_down::Matrix{ComplexF64}                 # (nado, K): lowering coefficient
    blocksizes::Vector{Int}                       # per-ADO coefficient-block size (grade truncation)
    offsets::Vector{Int}                          # per-ADO start offset in the stacked vector
end

_heom_dim(op::HEOMMatrixFree) = op.offsets[end] + op.blocksizes[end]
Base.size(op::HEOMMatrixFree) = (_heom_dim(op), _heom_dim(op))
Base.size(op::HEOMMatrixFree, ::Integer) = _heom_dim(op)
Base.eltype(::HEOMMatrixFree) = ComplexF64

# ya[1:maxr] += coef · S[1:maxr, 1:maxc] · xb[1:maxc]: a prefix-submatrix matvec. Full blocks (maxr=maxc=nfull)
# take the fast sparse mul! path; grade-truncated blocks use the bounded loop.
@inline function _blockmv!(ya, S, xb, coef, maxr, maxc, nfull, tmp)
    if maxr == nfull && maxc == nfull
        mul!(tmp, S, xb)
        @inbounds for r in 1:nfull; ya[r] += coef * tmp[r]; end
    else
        rows = rowvals(S); vals = nonzeros(S)
        @inbounds for col in 1:maxc
            xc = xb[col]; iszero(xc) && continue
            cv = coef * xc
            for q in nzrange(S, col)
                r = rows[q]; r > maxr && continue
                ya[r] += cv * vals[q]
            end
        end
    end
end

# y = G·x, computed block-by-block from the pieces (no assembled G). Matches the assembled generator exactly.
function LinearAlgebra.mul!(y::AbstractVector, op::HEOMMatrixFree, x::AbstractVector)
    h = op.hierarchy; na = nado(h); K = h.K
    off = op.offsets; bs = op.blocksizes; nfull = op.nsys
    fill!(y, 0)
    tmp = Vector{ComplexF64}(undef, nfull)
    @inbounds for a in 1:na
        ba = bs[a]; oa = off[a]
        xa = view(x, oa+1:oa+ba); ya = view(y, oa+1:oa+ba)
        _blockmv!(ya, op.LS, xa, 1.0 + 0im, ba, ba, nfull, tmp)   # diagonal L_S block
        da = op.damp[a]
        for r in 1:ba; ya[r] -= da * xa[r]; end                  # - damp_a x_a
        for k in 1:K
            b = h.up[a, k]
            if b != 0
                _blockmv!(ya, op.Φ[op.axcoup[k]], view(x, off[b]+1:off[b]+bs[b]), op.coef_up[a, k], ba, bs[b], nfull, tmp)
            end
            d = h.down[a, k]
            if d != 0
                _blockmv!(ya, op.Θ[k], view(x, off[d]+1:off[d]+bs[d]), op.coef_down[a, k], ba, bs[d], nfull, tmp)
            end
        end
    end
    return y
end

_heom_operator(gen::HEOMGenerator) = gen.G
_heom_operator(op::HEOMMatrixFree) = op

# Shared setup for both generator forms: decompose every bath, build the hierarchy and the per-block pieces
# (LS, Φ per bath, Θ per axis), and precompute the per-ADO damping + rescaled raising/lowering coefficients.
function _heom_pieces(basis, H, couplings, beta; tier, n_matsubara, rescale, importance_threshold, ado_grade, jumps)
    cp = ComplexF64[]; cm = ComplexF64[]; ν = ComplexF64[]; axcoup = Int[]
    for (b, (Q, bath)) in enumerate(couplings)
        dec = decompose(bath; beta = beta, n_matsubara = n_matsubara)
        append!(cp, dec.cp); append!(cm, dec.cm); append!(ν, dec.nu)
        append!(axcoup, fill(b, length(dec.nu)))
    end
    K = length(ν)
    K >= 1 || throw(ArgumentError("heom_generator: need at least one bath exponential"))
    # Shi-Chen rescaling ρ̃_n = ρ_n/∏√(n_k! s_k^{n_k}): raising ×√((n_k+1)s_k), lowering n_k→√(n_k/s_k). The
    # physical block (n=0) is unchanged (N_0 = 1), so every observable matches the unscaled hierarchy.
    sk = [max(abs(cp[k]), abs(cm[k])) for k in 1:K]
    any(iszero, sk) && (sk = [s == 0 ? 1.0 : s for s in sk])
    h = HEOMHierarchy(K, tier)
    if importance_threshold > 0                                  # static importance truncation
        # per-axis coupling-to-decay weight w_k = |c_k|/|ν_k|; ADO weight I(n) = ∏_k w_k^{n_k} (I(0) = 1).
        # Drop ADOs below the threshold; strongly-weighted slow axes dominate, weak/fast ones truncate early.
        w = [max(abs(cp[k]), abs(cm[k])) / abs(ν[k]) for k in 1:K]
        keep = [prod(w[k]^n[k] for k in 1:K; init = 1.0) >= importance_threshold for n in h.indices]
        keep[1] = true                                           # always keep the physical ADO
        h = _filter_hierarchy(h, keep)
    end
    na = nado(h)
    LS = build_liouvillian(basis, H; jumps = jumps, check_sector = false)   # -i[H,·] + D
    Lq = [left_super(basis, Q) for (Q, _) in couplings]
    Rq = [right_super(basis, Q) for (Q, _) in couplings]
    Φ  = [Lq[b] - Rq[b] for b in eachindex(couplings)]
    Θ  = [cp[k] .* Lq[axcoup[k]] .- cm[k] .* Rq[axcoup[k]] for k in 1:K]
    damp = [isempty(h.indices[a]) ? 0.0 + 0im : sum(h.indices[a][k] * ν[k] for k in 1:K) for a in 1:na]
    coef_up = zeros(ComplexF64, na, K); coef_down = zeros(ComplexF64, na, K)
    for a in 1:na, k in 1:K
        nk = h.indices[a][k]
        coef_up[a, k]   = rescale ? -im * sqrt((nk + 1) * sk[k]) : -im
        coef_down[a, k] = rescale ? -im * sqrt(nk / sk[k]) : -im * nk
    end
    # per-ADO grade-truncated block sizes. The basis is grade-major, so grade ≤ g is a prefix: ADO a at tier
    # level L uses the first blocksizes[a] = (# labels with grade ≤ ado_grade(L)) coefficients, and every
    # coupling is a prefix submatrix of the full superop. The physical ADO (L=0) always keeps the full basis.
    nsys = length(basis)
    if ado_grade === nothing
        blocksizes = fill(nsys, na)
    else
        grades = [grade(l, basis.N) for l in basis.labels]
        issorted(grades) || throw(ArgumentError("ado_grade truncation needs a grade-major basis"))
        szlevel = Dict{Int,Int}()
        blocksizes = [get!(szlevel, sum(h.indices[a])) do
                          L = sum(h.indices[a])
                          g = L == 0 ? basis.kmax : min(basis.kmax, ado_grade(L))
                          count(x -> x <= g, grades)
                      end for a in 1:na]
    end
    offsets = cumsum([0; blocksizes[1:end-1]])
    return (; hierarchy = h, nsys, LS, Φ, Θ, axcoup, damp, coef_up, coef_down, blocksizes, offsets)
end

# assemble the stacked sparse generator from the pieces (COO-triplet splat of each block)
function _assemble_heom(p)
    h = p.hierarchy; na = nado(h); K = h.K
    off = p.offsets; bs = p.blocksizes
    Ii = Int[]; Jj = Int[]; V = ComplexF64[]
    function addblock!(S, ro, co, scale, maxr, maxc)             # prefix submatrix S[1:maxr, 1:maxc]
        rows = rowvals(S); vals = nonzeros(S)
        for col in 1:min(size(S, 2), maxc), q in nzrange(S, col)
            r = rows[q]; r <= maxr || continue
            push!(Ii, ro + r); push!(Jj, co + col); push!(V, scale * vals[q])
        end
    end
    for a in 1:na
        addblock!(p.LS, off[a], off[a], 1.0, bs[a], bs[a])
        for r in 1:bs[a]; push!(Ii, off[a] + r); push!(Jj, off[a] + r); push!(V, -p.damp[a]); end
        for k in 1:K
            b = h.up[a, k];   b != 0 && addblock!(p.Φ[p.axcoup[k]], off[a], off[b], p.coef_up[a, k], bs[a], bs[b])
            d = h.down[a, k]; d != 0 && addblock!(p.Θ[k], off[a], off[d], p.coef_down[a, k], bs[a], bs[d])
        end
    end
    total = off[end] + bs[end]
    return sparse(Ii, Jj, V, total, total)
end

"""
    heom_generator(basis, H, Q, bath; beta = Inf, tier, n_matsubara = 0, rescale = true,
                   importance_threshold = 0.0, ado_grade = nothing, assemble = true, jumps = [])
    heom_generator(basis, H, couplings; beta = Inf, tier, n_matsubara = 0, rescale = true,
                   importance_threshold = 0.0, ado_grade = nothing, assemble = true, jumps = [])

Build the HEOM generator for a spin system (coherent Hamiltonian `H::PauliDict` on `basis`, with optional
Markovian `jumps` as `(PauliDict, rate)` tuples) coupled to one or more bosonic baths, truncated at ADO `tier`
(`Σ_k n_k ≤ tier`). The single-bath form couples through the Hermitian operator `Q::PauliDict` to
`bath::BosonicBath`; the multi-bath form takes `couplings`, a vector of `(Q, bath)` pairs (independent baths,
e.g. a local bath per spin), each with its own coupling operator. Every bath is decomposed into exponentials
via `decompose(bath; beta, n_matsubara)`; their axes concatenate into one hierarchy of `binomial(K + tier, tier)`
ADOs over the total axis count `K`. `rescale = true` (default) applies the Shi-Chen ADO rescaling, which keeps
the inter-tier couplings balanced at high tier without changing any observable. `importance_threshold > 0`
drops ADOs whose weight `∏_k (|c_k|/|ν_k|)^{n_k}` falls below it (static truncation: strongly-coupled slow
axes dominate, weak/fast axes truncate early), shrinking the hierarchy for a given accuracy. `ado_grade`, a
function `tier_level -> max_grade`, grade-truncates each ADO's basis (higher-tier ADOs carry fewer Pauli-string
grades; the physical ADO stays full-grade), a convergent compression that needs a grade-major basis.
`assemble = true` (default) returns a [`HEOMGenerator`](@ref) storing the explicit sparse generator;
`assemble = false` returns a
matrix-free [`HEOMMatrixFree`](@ref) that never materialises it, for hierarchies too large to store (evolve
either with [`heom_propagate`](@ref); [`heom_steady_state`](@ref) needs the assembled form). The
non-perturbative sibling of [`memory_kernel`](@ref)/[`tcl_generator`](@ref).
"""
function heom_generator(basis::RestrictedBasis, H::AbstractDict, couplings::AbstractVector{<:Tuple{<:Any,<:BosonicBath}};
                        beta::Real = Inf, tier::Int, n_matsubara::Int = 0, rescale::Bool = true,
                        importance_threshold::Real = 0.0, ado_grade = nothing, assemble::Bool = true,
                        jumps = Tuple{PauliDict,Float64}[])
    p = _heom_pieces(basis, H, couplings, beta; tier = tier, n_matsubara = n_matsubara, rescale = rescale,
                     importance_threshold = importance_threshold, ado_grade = ado_grade, jumps = jumps)
    na = nado(p.hierarchy); dim = p.offsets[end] + p.blocksizes[end]
    @info "HEOM: $(length(couplings)) bath(s), K=$(p.hierarchy.K) exponential(s), tier=$tier -> $na ADOs (stacked dim $dim)$(rescale ? ", rescaled" : "")$(ado_grade === nothing ? "" : ", grade-truncated")$(assemble ? "" : ", matrix-free")"
    assemble && return HEOMGenerator(basis, p.hierarchy, _assemble_heom(p), p.nsys)
    return HEOMMatrixFree(basis, p.hierarchy, p.nsys, p.LS, p.Φ, p.Θ, p.axcoup, p.damp, p.coef_up, p.coef_down,
                          p.blocksizes, p.offsets)
end

# single-bath convenience: one coupling operator Q to one bosonic bath
heom_generator(basis::RestrictedBasis, H::AbstractDict, Q::AbstractDict, bath::BosonicBath;
               beta::Real = Inf, tier::Int, n_matsubara::Int = 0, rescale::Bool = true, importance_threshold::Real = 0.0,
               ado_grade = nothing, assemble::Bool = true, jumps = Tuple{PauliDict,Float64}[]) =
    heom_generator(basis, H, [(Q, bath)]; beta = beta, tier = tier, n_matsubara = n_matsubara, rescale = rescale,
                   importance_threshold = importance_threshold, ado_grade = ado_grade, assemble = assemble, jumps = jumps)

# ---------------------------------------------------------------------------
# propagate: matrix-free Krylov evolution of the stacked hierarchy; observables read off the physical block.
# ---------------------------------------------------------------------------
"""
    heom_propagate(gen::HEOMGenerator, c0, ts; observables = Pair[], krylov_m = 30) -> (; ts, traces)

Evolve the physical system coefficient vector `c0` (over `gen.basis`, e.g. from [`state`](@ref)) under the
HEOM generator across the time grid `ts`, returning `traces[name] = Re⟨O⟩(t)` for each `name => O` in
`observables` (`O` a `PauliDict`). The auxiliary density operators start at zero (a factorized system ⊗ bath
initial state). Evolution is matrix-free (ExponentialUtilities `expv` on the stacked generator); observables
read the tier-0 block via [`expect`](@ref)`(gen.basis, ·, O)`.
"""
function heom_propagate(gen::AbstractHEOMGenerator, c0::AbstractVector, ts; observables = Pair[], krylov_m::Int = 30)
    observables = _obs_pairs(observables)
    nsys = gen.nsys
    length(c0) == nsys ||
        throw(DimensionMismatch("heom_propagate: c0 has length $(length(c0)), expected nsys = $nsys"))
    op = _heom_operator(gen)                                   # gen.G (assembled) or the matrix-free operator
    c = zeros(ComplexF64, size(op, 1))
    c[1:nsys] .= ComplexF64.(c0)                               # physical ρ in tier-0; ADOs zero
    traces = Dict{Any,Vector{Float64}}(name => zeros(Float64, length(ts)) for (name, _) in observables)
    for (j, t) in enumerate(ts)
        if j > 1
            h = float(ts[j] - ts[j - 1])
            c = expv(h, op, c; mode = :happy_breakdown, m = krylov_m, ishermitian = false)
        end
        phys = @view c[1:nsys]
        for (name, O) in observables
            traces[name][j] = real(expect(gen.basis, phys, O))
        end
    end
    return (; ts = collect(ts), traces)
end

"""
    heom_steady_state(gen::HEOMGenerator; trace = 1.0) -> physical coefficient vector

The stationary physical density operator of the HEOM hierarchy: the physical (tier-0) block `c_0` of the
stacked null vector `G c = 0`, with the physical trace fixed (the auxiliary density operators settle to their
bath-dressed stationary values). Solved by replacing the physical identity-coefficient row with the trace
functional and an unpreconditioned sparse LU (the [`steady_state`](@ref) idiom). Read observables off the
result with [`expect`](@ref)`(gen.basis, ·, O)`.
"""
heom_steady_state(::HEOMMatrixFree; kwargs...) =
    throw(ArgumentError("heom_steady_state needs the assembled generator (the direct LU solve); rebuild with assemble = true"))

function heom_steady_state(gen::HEOMGenerator; trace::Real = 1.0)
    basis = gen.basis
    id = lookup(basis, identity_label(basis))
    id == 0 && error("heom_steady_state: identity missing from basis (needs the grade-0 element)")
    A = copy(gen.G)
    A[id, :] .= 0                                  # physical trace functional replaces the (already-zero) id row
    A[id, id] = hilbert_dim(basis)
    b = zeros(ComplexF64, size(gen.G, 1))
    b[id] = trace
    c = A \ b
    scale = maximum(abs, nonzeros(gen.G))
    rel = iszero(scale) ? norm(gen.G * c) : norm(gen.G * c) / (scale * norm(c))
    rel > 1e-6 && @warn "heom_steady_state: large residual (relative $rel); the generator may have a non-unique fixed point" maxlog = 1
    return c[1:gen.nsys]
end

# ===========================================================================
# Fermionic HEOM (odd-coupling bath): the Grassmann/parity-signed hierarchy.
# For a fermionic bath the system couples through an odd-parity operator Q (a single
# c/c† Jordan-Wigner string, Q ≠ Q†), the ADO occupations are 0/1 (Pauli exclusion),
# and the inter-tier couplings carry anticommutation signs. Equations: Huang et al.,
# Commun. Phys. 6, 313 (2023), Eqs. (16)-(19). Validated against the exact resonant-level
# (fermionic pseudomode) to machine precision. EXPERIMENTAL.
# ===========================================================================

"""
    FermionicBath

Abstract supertype of a fermionic bath, consumed by the fermionic HEOM only through `decompose`, which returns
the particle/hole correlation exponentials. The odd-coupling sibling of [`BosonicBath`](@ref).

"""
abstract type FermionicBath end

"""
    FermionicLorentzianBath(; coupling, frequency, damping)

A single-Lorentzian fermionic (resonant-level) bath: hybridization `Γ(ω) = g²κ/((ω-Ω)²+(κ/2)²)` with coupling
`g = coupling`, level `Ω = frequency`, and width `κ = damping`. It is exactly the fermionic pseudomode (one
Lindblad-damped bath level with Fermi-weighted fill/empty channels), the fermionic analogue of
[`LorentzianBath`](@ref) and the engine's exact-validation reference.

# Examples
```jldoctest
julia> FermionicLorentzianBath(coupling = 0.3, frequency = 1.0, damping = 0.8) isa FermionicBath
true
```
"""
Base.@kwdef struct FermionicLorentzianBath <: FermionicBath
    coupling::Float64
    frequency::Float64 = 0.0
    damping::Float64
end

"""
    decompose(bath::FermionicBath; beta, mu) -> (; eta, etac, nu, sigma)

The fermionic bath correlation decomposition into exponentials, at inverse temperature `beta` and chemical
potential `mu`. Each axis `k` carries a particle/hole index `sigma[k] = ±1`, a complex exponent `nu[k]`, a
forward coefficient `eta[k]`, and the conjugate-axis coefficient `etac[k]` (the `(η_{k̄})^*` of Eq. 18 for the
grade-down spost term). For a single Lorentzian there are two axes (particle and hole), weighted by the Fermi
function `f = 1/(1 + e^{β(Ω-μ)})`.
"""
function decompose(bath::FermionicLorentzianBath; beta::Real, mu::Real, n_matsubara::Int = 0)
    g, Ω, κ = bath.coupling, bath.frequency, bath.damping
    f = 1 / (1 + exp(beta * (Ω - mu)))                     # single damped mode: exact as two exponentials
    eta  = ComplexF64[g^2 * f,       g^2 * (1 - f)]        # ν=+ particle, ν=- hole
    etac = ComplexF64[g^2 * (1 - f), g^2 * f]              # conjugate-axis coefficient
    nu   = ComplexF64[κ / 2 - im * Ω, κ / 2 + im * Ω]
    sigma = [1, -1]
    return (; eta, etac, nu, sigma)
end

"""
    FermionicDrudeBath(; coupling, level, width)

A finite-temperature fermionic bath with a Lorentzian hybridization `J(ω) = Γ W²/((ω-ε)² + W²)` (coupling
`Γ = coupling`, band centre `ε = level`, width `W = width`). Its particle/hole correlation functions expand
into a Drude (Lorentzian) pole plus `n_matsubara` fermionic Matsubara terms `ν_k = (2k+1)πT ∓ iμ`; more terms
converge the finite-temperature band. Unlike [`FermionicLorentzianBath`](@ref) (one damped mode, exact as two
exponentials), this models a continuum lead.

"""
Base.@kwdef struct FermionicDrudeBath <: FermionicBath
    coupling::Float64
    level::Float64 = 0.0
    width::Float64
end

function decompose(bath::FermionicDrudeBath; beta::Real, mu::Real, n_matsubara::Int = 10)
    n_matsubara >= 0 || throw(ArgumentError("n_matsubara must be >= 0 (got $n_matsubara)"))
    Γ, ε, W = bath.coupling, bath.level, bath.width
    T = 1 / beta
    f(ω) = 1 / (1 + exp(beta * (ω - mu)))
    J(ω) = Γ * W^2 / ((ω - ε)^2 + W^2)
    eta = ComplexF64[]; etac = ComplexF64[]; nu = ComplexF64[]; sigma = Int[]
    # the Drude (Lorentzian) pole pair, ν=+ particle / ν=- hole
    ep = ComplexF64(Γ * W / 2 * f(ε + im * W));  gp = ComplexF64(W - im * ε)
    eh = ComplexF64(Γ * W / 2 * (1 - f(ε - im * W)));  gh = ComplexF64(W + im * ε)
    append!(eta, (ep, eh)); append!(etac, (conj(eh), conj(ep))); append!(nu, (gp, gh)); append!(sigma, (1, -1))
    # fermionic Matsubara pairs at ν_k = (2k+1)πT ∓ iμ
    for k in 0:n_matsubara-1
        νk = (2k + 1) * π * T
        ekp = ComplexF64(-im * T * J(mu + im * νk))
        ekh = ComplexF64(-im * T * J(mu - im * νk))
        append!(eta, (ekp, ekh)); append!(etac, (conj(ekh), conj(ekp)))
        append!(nu, (ComplexF64(νk - im * mu), ComplexF64(νk + im * mu))); append!(sigma, (1, -1))
    end
    return (; eta, etac, nu, sigma)
end

# Adjoint of a PauliDict (Pauli strings are Hermitian, so the dagger conjugates the coefficients).
_pauli_dagger(d::PauliDict) = PauliDict(k => conj(v) for (k, v) in d)

# Concatenate the decomposition axes over the (Q, bath) couplings, tracking the per-axis coupling index so
# each axis uses its own odd-parity system operator (one per spin species / orbital for the Anderson impurity).
function _collect_fermion_axes(couplings, beta, mu, n_matsubara)
    eta = ComplexF64[]; etac = ComplexF64[]; nu = ComplexF64[]; sigma = Int[]; cidx = Int[]
    for (ci, (_, bth)) in enumerate(couplings)
        d = decompose(bth; beta = beta, mu = mu, n_matsubara = n_matsubara)
        append!(eta, d.eta); append!(etac, d.etac); append!(nu, d.nu); append!(sigma, d.sigma)
        append!(cidx, fill(ci, length(d.nu)))
    end
    return (; eta, etac, nu, sigma, cidx)
end

# The fermionic ADO hierarchy: occupation bitmasks (bit k = axis k occupied) with popcount ≤ tier, tier-major
# so the physical ρ is index 1.
function _fermion_hierarchy(K::Int, tier::Int)
    masks = UInt64[m for m in UInt64(0):(UInt64(1) << K - UInt64(1)) if count_ones(m) <= tier]
    sort!(masks; by = m -> (count_ones(m), m))
    return masks, Dict(masks[i] => i for i in eachindex(masks))
end

"""
    FermionicHEOMGenerator

The assembled fermionic HEOM generator on the stacked `nado · nsys` space (physical ρ in the first `nsys`
block). Evolved by [`heom_propagate`](@ref) and solved by [`heom_steady_state`](@ref).

"""
struct FermionicHEOMGenerator <: AbstractHEOMGenerator
    G::SparseMatrixCSC{ComplexF64,Int}
    basis::RestrictedBasis
    nsys::Int
end
_heom_operator(gen::FermionicHEOMGenerator) = gen.G
Base.size(gen::FermionicHEOMGenerator, args...) = size(gen.G, args...)

"""
    heom_generator(basis, H, Q, bath::FermionicBath; beta, mu = 0, tier = 2, n_matsubara = 10, jumps = []) -> FermionicHEOMGenerator
    heom_generator(basis, H, couplings; beta, mu, ...) -> FermionicHEOMGenerator

Build the fermionic HEOM generator for a spin/fermion system (Hamiltonian `H`); dispatches on the bath being a
[`FermionicBath`](@ref) (the bosonic [`BosonicBath`](@ref) method builds the bosonic hierarchy). The odd-coupling bath enters
through one or more odd-parity system operators (Jordan-Wigner `c`/`c†` strings, e.g.
`jordan_wigner(fdestroy(i), N)`): pass a single `Q` with its `bath` (or a vector of baths sharing `Q`), or a
vector of `(Q, bath)` `couplings` for several coupling operators, one per spin species / orbital (the Anderson
impurity). Each bath decomposes into particle/hole exponentials (`decompose`); the ADOs have 0/1 occupation,
and the grade-raising/lowering couplings carry the Grassmann `(-1)^{...}` parity signs. `tier` truncates at
`Σ n_k ≤ tier`.

# Examples
```jldoctest
julia> b = restricted_basis(1, 1);

julia> Q = jordan_wigner(fdestroy(1), 1);                               # odd-parity system operator

julia> H = PauliDict(k => 1.0 * v for (k, v) in jordan_wigner(fnumber(1), 1));

julia> bath = FermionicLorentzianBath(coupling = 0.3, frequency = 1.0, damping = 0.8);

julia> gen = heom_generator(b, H, Q, bath; beta = 1.5, mu = 0.0, tier = 2);

julia> round(real(expect(b, heom_steady_state(gen), jordan_wigner(fnumber(1), 1))), digits = 4)   # -> Fermi function
0.1824
```
"""
function heom_generator(basis::RestrictedBasis, H::PauliDict, couplings::AbstractVector{<:Tuple{<:Any,<:FermionicBath}};
                        beta::Real, mu::Real = 0.0, tier::Int = 2, n_matsubara::Int = 10,
                        jumps = Tuple{PauliDict,Float64}[])
    dec = _collect_fermion_axes(couplings, beta, mu, n_matsubara)
    K = length(dec.nu)
    Qs = PauliDict[Q for (Q, _) in couplings]; Qds = PauliDict[_pauli_dagger(Q) for Q in Qs]
    dA = [dec.sigma[k] == 1 ? Qs[dec.cidx[k]] : Qds[dec.cidx[k]] for k in 1:K]   # d^{ν̄} for grade-up
    dC = [dec.sigma[k] == 1 ? Qds[dec.cidx[k]] : Qs[dec.cidx[k]] for k in 1:K]   # d^{ν}  for grade-down
    LA = [left_super(basis, dA[k]) for k in 1:K]; RA = [right_super(basis, dA[k]) for k in 1:K]
    LC = [left_super(basis, dC[k]) for k in 1:K]; RC = [right_super(basis, dC[k]) for k in 1:K]
    LS = build_liouvillian(basis, H; jumps = jumps, check_sector = false)
    masks, index = _fermion_hierarchy(K, tier)
    nado = length(masks); nsys = length(basis)
    Id = sparse(I, nsys, nsys)
    G = spzeros(ComplexF64, nado * nsys, nado * nsys)
    rng(i) = ((i - 1) * nsys + 1):(i * nsys)
    for (ai, m) in enumerate(masks)
        tc = count_ones(m)
        pf = iseven(tc) ? 1 : -1                           # (-1)^{tier} of this ADO
        damp = sum(ComplexF64[(m >> (k - 1)) & 1 == 1 ? dec.nu[k] : 0 for k in 1:K])
        G[rng(ai), rng(ai)] .+= LS .- damp .* Id
        for k in 1:K
            bit = UInt64(1) << (k - 1)
            s = iseven(count_ones(m & (bit - UInt64(1)))) ? 1 : -1   # (-1)^{Σ_{<k} n}
            if m & bit == 0                                # grade up: receive from m + e_k
                mp = m | bit; haskey(index, mp) || continue
                G[rng(ai), rng(index[mp])] .+= (-im * s) .* (LA[k] .- pf .* RA[k])
            else                                           # grade down: receive from m - e_k
                G[rng(ai), rng(index[m & ~bit])] .+=
                    (-im * s) .* (dec.eta[k] .* LC[k] .+ (pf * dec.etac[k]) .* RC[k])
            end
        end
    end
    return FermionicHEOMGenerator(G, basis, nsys)
end

# convenience: a single coupling operator with one fermionic bath, or a vector of baths sharing the operator
heom_generator(basis::RestrictedBasis, H::PauliDict, Q::PauliDict, bath::FermionicBath; kwargs...) =
    heom_generator(basis, H, [(Q, bath)]; kwargs...)
heom_generator(basis::RestrictedBasis, H::PauliDict, Q::PauliDict, baths::AbstractVector{<:FermionicBath}; kwargs...) =
    heom_generator(basis, H, [(Q, bth) for bth in baths]; kwargs...)

# Steady state of the fermionic hierarchy (the HEOMGenerator idiom, specialized to the fermionic generator).
function heom_steady_state(gen::FermionicHEOMGenerator; trace::Real = 1.0)
    basis = gen.basis
    id = lookup(basis, identity_label(basis))
    id == 0 && error("heom_steady_state: identity missing from basis (needs the grade-0 element)")
    A = copy(gen.G)
    A[id, :] .= 0
    A[id, id] = hilbert_dim(basis)
    b = zeros(ComplexF64, size(gen.G, 1)); b[id] = trace
    c = A \ b
    return c[1:gen.nsys]
end
