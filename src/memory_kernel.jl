# Non-Markovian Nakajima-Zwanzig memory-kernel propagation by rational / pseudomode embedding.

using SparseArrays: sparse, SparseMatrixCSC
using LinearAlgebra: eigen, inv, I, cond, svd, Diagonal, Hermitian, eigvals, norm
using ExponentialUtilities: expv

"""
    MemoryKernel

A non-Markovian Nakajima-Zwanzig memory-kernel model on a kept sub-basis: the enlarged local generator `M` on
the stacked `[ρ_P; σ_1…σ_K; p_1…p_K]`: per retained pole of `Q𝓛Q`, one `ρ_P`-driven memory block `σ_j` (the
kernel) and one scalar inhomogeneity mode `p_j` (the initial-complement term). Carries the kept `basis`, `M`,
the block size `nP`, the `poles`, the complement `qbasis`, and `Uq` (`K x nQ`, mapping `ρ_Q(0)` to the seeds
`p_j(0)`). Build with [`memory_kernel`](@ref), step with [`propagate`](@ref); `ρ_P` is the first block.

"""
struct MemoryKernel
    basis::RestrictedBasis
    M::SparseMatrixCSC{ComplexF64,Int}
    nP::Int
    poles::Vector{ComplexF64}
    qbasis::RestrictedBasis
    Uq::Matrix{ComplexF64}
    error_bound::Float64        # 2 Σ_{j>N} σ_j (Hankel) for reduce=:balanced; NaN for the pole embedding
end

# retained-pole indices: all, or the K of largest integrated weight ||R_j|| / |Re λ_j| (residue magnitude over
# decay rate, the area each mode contributes), closed under conjugation so the reduced dynamics stays real (the
# real Q𝓛Q has a conjugate-symmetric spectrum).
function _select_poles(λ, weight, npoles)
    npoles === :all && return collect(1:length(λ))
    K = min(Int(npoles), length(λ))
    sel = Set(sortperm(weight; rev = true)[1:K])
    for j in collect(sel)
        cj = findfirst(k -> abs(λ[k] - conj(λ[j])) < 1e-9 * (abs(λ[j]) + 1), eachindex(λ))
        cj === nothing || push!(sel, cj)
    end
    return sort(collect(sel))
end

# continuous Lyapunov  A X + X A† = -W  (A diagonalizable), via the eigenbasis
function _lyapc(A, W)
    F = eigen(Matrix(A)); V = F.vectors; λ = F.values; Vi = inv(V)
    tol = 1e-9 * max(maximum(abs, λ), 1.0)
    maximum(real, λ) < -tol || throw(ArgumentError(
        "memory_kernel: the reduced generator QℒQ is not Hurwitz (least-damped Re λ = " *
        "$(round(maximum(real, λ); sigdigits = 3)) ≥ 0) - an undamped / marginal mode in the eliminated " *
        "complement, so the stationary memory covariance (the continuous Lyapunov solve A X + X A† = -W) has " *
        "no unique bounded solution. Keep that mode in the kept space."))
    G = Vi * W * Vi'
    Z = similar(G, ComplexF64)
    for j in axes(G, 2), i in axes(G, 1)
        Z[i, j] = -G[i, j] / (λ[i] + conj(λ[j]))
    end
    X = V * Z * V'
    return (X + X') / 2
end

# Hermitian PSD factor: L with L L† = X
_psd_factor(X) = (E = eigen(Hermitian(Matrix(X))); E.vectors * Diagonal(sqrt.(max.(real.(E.values), 0.0))))

# minimal order N whose balanced-truncation error bound 2 Σ_{j>N} σ_j (over the Hankel values σ) meets tol.
function _order_from_tol(σ, tol)
    for N in 1:length(σ)
        2 * sum(@view σ[N+1:end]) <= tol && return N
    end
    return length(σ)
end

# Balanced-residualization reduced memory (singular-perturbation balanced truncation): the memory
# K(τ) = P𝓛Q e^{Q𝓛Q τ} Q𝓛P is the impulse response of (A,B,C) = (Q𝓛Q, Q𝓛P, P𝓛Q); residualization keeps the
# N largest Hankel modes, is DC-matched (feedthrough D_r = the Markovian shift, folded into P𝓛P + D_r), stable,
# and obeys ‖Σ - Σ_N‖_∞ ≤ 2 Σ_{j>N} σ_j. The order is `order` directly, or the minimal N meeting `tol`.
# Returns the enlarged generator [[P𝓛P+D_r, C_r],[B_r, A_r]].
function _balanced_memory(kept, LPP, LPQ, LQP, LQQ, nP, qbasis; order = nothing, tol = nothing)
    A = LQQ; B = LQP; C = LPQ
    Pc = _lyapc(A, B * B'); Qo = _lyapc(A', C' * C)
    Lc = _psd_factor(Pc); Lo = _psd_factor(Qo)
    Fs = svd(Lo' * Lc); σ = Fs.S
    reff = max(count(>(1e-9 * σ[1]), σ), 1)                 # numerically-significant (minimal) order
    N = order === nothing ? _order_from_tol(σ, tol) : order
    Nr = clamp(N, 1, reff)
    si = 1 ./ sqrt.(σ[1:reff])
    Tl = Diagonal(si) * Fs.U[:, 1:reff]' * Lo'
    Tr = Lc * Fs.V[:, 1:reff] * Diagonal(si)
    Ab = Tl * A * Tr; Bb = Tl * B; Cb = C * Tr             # balanced realization (reff × reff)
    kp = 1:Nr; rs = Nr+1:reff
    A11 = Ab[kp, kp]; A12 = Ab[kp, rs]; A21 = Ab[rs, kp]; A22 = Ab[rs, rs]
    B1 = Bb[kp, :]; B2 = Bb[rs, :]; C1 = Cb[:, kp]; C2 = Cb[:, rs]
    iA = isempty(rs) ? zeros(ComplexF64, 0, 0) : inv(A22)
    Ar = A11 - A12 * iA * A21; Br = B1 - A12 * iA * B2      # residualized (DC-matched)
    Cr = C1 - C2 * iA * A21;   Dr = -C2 * iA * B2
    (Nr < reff && maximum(real, eigvals(Matrix(Ar))) > 1e-8) &&
        @warn "memory_kernel(reduce=:balanced): reduced memory unstable (ill-conditioned balancing); raise order" maxlog = 1
    M = [LPP + Dr  Cr; Br  Ar]
    return MemoryKernel(kept, sparse(ComplexF64.(M)), nP, ComplexF64[], qbasis,
                        zeros(ComplexF64, 0, 0), 2 * sum(σ[Nr+1:end]))
end

"""
    memory_kernel(basis, L, kept; rank = :all, method = :poles, tol = nothing) -> MemoryKernel

Build the (exact or reduced) non-Markovian Nakajima-Zwanzig memory-kernel propagator on the `kept`
sub-basis, eliminating the complement `Q` into auxiliary memory modes. The Laplace kernel
`K̃(s) = P𝓛Q (s - Q𝓛Q)⁻¹ Q𝓛P` is rational with poles at the eigenvalues `λ_j` of `Q𝓛Q` and residues
`R_j = (P𝓛Q v_j)(uⱼᵀ Q𝓛P)` (right `v_j` / left `uⱼ` eigenvectors), so `K(τ) = Σ_j R_j e^{λ_j τ}`. Each
retained pole embeds as one auxiliary block to give the local generator

    ρ̇_P = P𝓛P ρ_P + Σ_j R_j σ_j ,    σ̇_j = ρ_P + λ_j σ_j    (σ_j(0) = 0),

which [`propagate`](@ref) advances with the ordinary `expv` stepper. An initially populated complement
(`ρ_Q(0) ≠ 0`) is carried by a second scalar source-free mode `p_j` per pole (the Nakajima-Zwanzig
inhomogeneity; Breuer & Petruccione, Ch. 9), activated by passing `complement0` to [`propagate`](@ref).
The identity (trace) mode must be kept. [`effective_liouvillian`](@ref) is the single-term (`s = 0`)
Markovian limit of this model.

# Reduction

`rank = :all` (default) is exact: every pole is embedded and the propagation on `P` is reproduced for any
`ρ_Q(0)`. The embedding dimension `nP·(1 + nQ)` is as large as the complement, so reduce for a tractable model.

`rank = N` with `method = :poles` keeps the `N` dominant poles, ranked by integrated weight
`‖R_j‖ / |Re λ_j|` (residue magnitude over decay rate, the area each mode contributes). The retained set is
completed to conjugate pairs, since the real `Q𝓛Q` has a conjugate-symmetric spectrum, so the embedded
generator is real and Hermiticity-preserving; the realized order is `N` or `N+1`.

`rank = N` with `method = :balanced` keeps the `N` dominant Hankel modes by balanced residualization of the
realization `(Q𝓛Q, Q𝓛P, P𝓛Q)`. It is DC-matched (the Markovian shift `Σ(0)` folds into the effective `P𝓛P`),
stable, and real through the real Gramians, with the bound `‖Σ - Σ_N‖_∞ ≤ 2 Σ_{j>N} σ_j` on the Hankel
singular values reported in `error_bound`. Passing `tol = ε` instead selects the minimal `N` meeting that
bound. The Hankel spectrum decays fast only for near-Markovian (short-memory) dynamics; a strongly
non-Markovian memory stays high-order. `complement0` is not supported for a balanced model (it assumes
`ρ_Q(0) = 0`).

Both reductions keep the reduced generator real, hence Hermiticity-preserving; neither guarantees complete
positivity, so a reduced `ρ_P` propagator need not be a valid Lindbladian.

# Examples
```jldoctest
julia> b = restricted_basis(2, 2);

julia> L = build_liouvillian(b, hamiltonian(jcoupling(2, 1, 2, 5.0)); jumps = decay(2, 1:2, 0.7));

julia> mk = memory_kernel(b, L, restricted_basis(2, 1));

julia> (length(mk.basis), mk.nP, length(mk.poles))
(7, 7, 9)
```
"""
function memory_kernel(basis::RestrictedBasis, L::AbstractMatrix, kept::RestrictedBasis;
                       rank::Union{Symbol,Int} = :all, method::Symbol = :poles,
                       tol::Union{Nothing,Real} = nothing)
    n = size(L, 1)
    length(basis) == n || throw(DimensionMismatch("L is $(size(L)), expected $n x $n for the basis"))
    method in (:poles, :balanced) || throw(ArgumentError("method must be :poles or :balanced"))
    (rank isa Symbol && rank !== :all) && throw(ArgumentError("rank must be :all or an integer"))
    (rank isa Int && rank < 1) && throw(ArgumentError("rank must be >= 1"))
    if method === :poles
        tol === nothing ||
            throw(ArgumentError("tol applies only to method = :balanced; set the pole count with rank"))
    else
        (rank === :all && tol === nothing) &&
            throw(ArgumentError("method = :balanced needs a target: rank = N or tol = ε"))
        (rank isa Int && tol !== nothing) &&
            throw(ArgumentError("give either rank = N or tol = ε for :balanced, not both"))
    end
    Pidx = Int[lookup(basis, p) for p in kept.labels]
    all(>(0), Pidx) || throw(ArgumentError("kept is not a sub-basis of basis (a kept label is absent)"))
    idA = lookup(basis, identity_label(basis))
    (idA == 0 || idA in Pidx) ||
        throw(ArgumentError("the identity (trace) mode must be kept; it does not decay, so Q𝓛Q would be singular"))
    Qidx = setdiff(1:n, Pidx)
    nP = length(Pidx)
    qbasis = RestrictedBasis(basis.N, basis.kmax, basis.labels[Qidx], _build_index(basis.labels[Qidx], :auto), basis.sector)
    Ls = sparse(ComplexF64.(L))
    LPP = Matrix(Ls[Pidx, Pidx])
    isempty(Qidx) && return MemoryKernel(kept, sparse(LPP), nP, ComplexF64[], qbasis, zeros(ComplexF64, 0, 0), NaN)
    LPQ = Matrix(Ls[Pidx, Qidx]); LQP = Matrix(Ls[Qidx, Pidx]); LQQ = Matrix(Ls[Qidx, Qidx])
    if method === :balanced
        return _balanced_memory(kept, LPP, LPQ, LQP, LQQ, nP, qbasis;
                                order = rank isa Int ? rank : nothing, tol = tol)
    end
    F = eigen(LQQ)
    λ = F.values; Vr = F.vectors; Vi = inv(Vr)
    cond(Vr) > 1e10 &&
        @warn "memory_kernel: Q𝓛Q eigenvectors ill-conditioned (cond $(round(cond(Vr); sigdigits = 3))); reduced accuracy" maxlog = 1
    weight = [norm(LPQ * Vr[:, j]) * norm(transpose(LQP) * Vi[j, :]) / max(abs(real(λ[j])), eps())
              for j in eachindex(λ)]                   # integrated per-pole kernel contribution ||R_j|| / |Re λ_j|
    sel = _select_poles(λ, weight, rank === :all ? :all : rank)
    K = length(sel)
    dim = nP * (1 + K) + K                        # [ρ_P; σ_1..σ_K; p_1..p_K]  (p = inhomogeneity scalars)
    Z = zeros(ComplexF64, dim, dim)
    pr = 1:nP
    pstart = nP * (1 + K)                         # offset of the scalar p-block
    Z[pr, pr] = LPP
    Id = Matrix{ComplexF64}(I, nP, nP)
    for (jb, j) in enumerate(sel)
        br = jb * nP + 1 : (jb + 1) * nP
        a = LPQ * Vr[:, j]                       # P𝓛Q v_j        (nP)
        c = transpose(LQP) * Vi[j, :]            # (uⱼᵀ Q𝓛P)ᵀ    (nP)
        Z[pr, br] = a * transpose(c)             # residue R_j = a cᵀ  (nP×nP)  (kernel feedback)
        Z[br, pr] = Id                           # σ̇_j += ρ_P
        Z[br, br] = λ[j] * Id                    # σ̇_j += λ_j σ_j
        Z[pr, pstart + jb] = a                   # ρ̇_P += (P𝓛Q v_j) p_j   (inhomogeneity feed)
        Z[pstart + jb, pstart + jb] = λ[j]       # ṗ_j = λ_j p_j          (source-free decay)
    end
    return MemoryKernel(kept, sparse(Z), nP, λ[sel], qbasis, Matrix(Vi[sel, :]), NaN)   # Uq[jb,:] = uⱼᵀ
end

"""
    propagate(model::MemoryKernel, c0, ts; observables, complement0=nothing, krylov_m=30) -> (; ts, traces)

Propagate the non-Markovian [`MemoryKernel`](@ref) model from a reduced initial state `c0` over the kept
sub-basis, reading `observables` on the physical `ρ_P` (first block). The memory blocks start at zero;
`complement0` (an initial state over `model.qbasis`, built the same way as `c0`) seeds the inhomogeneity modes
`p_j(0) = (Uq·complement0)_j` to carry an initially populated complement (`ρ_Q(0) ≠ 0`); omit it (default
`nothing`) for the `ρ_Q(0) = 0` case. Matrix-free Krylov `expv` on the enlarged local generator.

# Examples
```jldoctest
julia> b = restricted_basis(2, 2);

julia> L = build_liouvillian(b, hamiltonian(jcoupling(2, 1, 2, 5.0)); jumps = decay(2, 1:2, 0.7));

julia> kept = restricted_basis(2, 1);

julia> mk = memory_kernel(b, L, kept);

julia> res = propagate(mk, state(kept, polarized(1:2, :z)), 0.0:0.5:1.0; observables = ["Iz" => spin_op(2, 2, 3)]);

julia> length(res.ts)
3
```
"""
function propagate(model::MemoryKernel, c0, ts; observables, complement0 = nothing, krylov_m = 30)
    observables = _obs_pairs(observables)
    nP = model.nP
    length(c0) == nP ||
        throw(DimensionMismatch("c0 must be over the kept basis (length $nP, got $(length(c0)))"))
    K = length(model.poles)
    naux = size(model.M, 1) - nP                  # pole embedding: nP*K + K ; balanced: the reduced order N
    p0 = if complement0 === nothing
        zeros(ComplexF64, K)
    else
        length(complement0) == size(model.Uq, 2) ||
            throw(DimensionMismatch("complement0 must be over model.qbasis (length $(size(model.Uq,2)), got $(length(complement0)))"))
        model.Uq * ComplexF64.(complement0)
    end
    c = ComplexF64.(vcat(collect(c0), zeros(ComplexF64, naux - K), p0))   # σ/memory blocks start at 0, then the K inhomogeneity seeds
    tgrid = collect(ts)
    traces = Dict(name => Vector{ComplexF64}(undef, length(tgrid)) for (name, _) in observables)
    function record!(idx)
        ph = view(c, 1:nP)
        for (name, op) in observables
            traces[name][idx] = expect(model.basis, ph, op)
        end
    end
    record!(1)
    for i in 2:length(tgrid)
        h = tgrid[i] - tgrid[i-1]
        c = expv(h, model.M, c; mode = :happy_breakdown, m = krylov_m, ishermitian = false)
        record!(i)
    end
    return (; ts = tgrid, traces = traces)
end
