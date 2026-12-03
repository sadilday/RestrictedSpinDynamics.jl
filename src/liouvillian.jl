# Sparse assembly of the restricted Liouvillian 𝓛 on coefficient vectors (ρ = Σ_α c_α P_α), grade ≤ kmax.

using SparseArrays

# Accumulate -i[H, P_α] (= Σ_β h_β [P_β, P_α]) into column α. Generic over the single-term Pauli reps
# (PauliLabel for N ≤ 64, SparsePauliLabel for N > 64); both close pauli_comm/pauli_mult on one string.
function _coherent_column!(I, J, V, basis, H::AbstractDict, α, pα)
    N = basis.N
    for (pβ, hβ) in H
        r, coeff = pauli_comm(pβ, pα, N)   # [P_β, P_α] = coeff·P_r
        coeff == 0 && continue
        γ, ph = lookup_sym(basis, r)       # symmetry-adapted: orbit row + phase χ(h_r), sparse coalesces to the orbit average
        γ == 0 && continue                 # grade > kmax / wrong sector: projected out
        push!(I, γ); push!(J, α); push!(V, -im * hβ * coeff * ph)
    end
end

# triple product P_μ P_α P_ν  = phase · P_result
@inline function _triple(pμ, pα, pν, N)
    s, ph1 = pauli_mult(pμ, pα, N)
    r, ph2 = pauli_mult(s, pν, N)
    return r, ph1 * ph2
end

# accumulate the anticommutator part -½{L†L, P_α} of one jump into column α. This is the conditional
# (no-jump) drift of the dissipator on its own: the generator of the subnormalized state between jumps
# (see `no_jump_liouvillian`). The full dissipator is this plus the L P_α L† recycling term below.
function _nojump_column!(I, J, V, basis, L::AbstractDict, rate, α, pα)
    N = basis.N
    for (pμ, lμ) in L, (pν, lν) in L       # -½{L†L, P_α}
        c = conj(lμ) * lν                  # L†L term = conj(lμ) lν P_μ P_ν
        s, ph1 = pauli_mult(pμ, pν, N)     # s = P_μ P_ν
        r1, ph2 = pauli_mult(s, pα, N)     # -½ (L†L) P_α
        γ1, χ1 = lookup_sym(basis, r1)
        γ1 != 0 && (push!(I, γ1); push!(J, α); push!(V, -0.5 * rate * c * ph1 * ph2 * χ1))
        r2, ph3 = pauli_mult(pα, s, N)     # -½ P_α (L†L)
        γ2, χ2 = lookup_sym(basis, r2)
        γ2 != 0 && (push!(I, γ2); push!(J, α); push!(V, -0.5 * rate * c * ph1 * ph3 * χ2))
    end
end

# accumulate r_j · D[L_j] P_α  into column α, for one jump (as dict) and rate
function _dissipator_column!(I, J, V, basis, L::AbstractDict, rate, α, pα)
    N = basis.N
    for (pμ, lμ) in L, (pν, lν) in L       # L P_α L†  =  Σ_{μ,ν} l_μ l_ν* P_μ P_α P_ν
        r, ph = _triple(pμ, pα, pν, N)
        γ, χ = lookup_sym(basis, r)
        γ == 0 && continue
        push!(I, γ); push!(J, α); push!(V, rate * lμ * conj(lν) * ph * χ)
    end
    _nojump_column!(I, J, V, basis, L, rate, α, pα)   # -½{L†L, P_α}
end

"""
    orbit_dissipator(basis, L1, rate, class) -> sparse superoperator

The permutation-symmetric sum `Σ_{s∈class} rate·D[L_s]` of an identical single-site jump `L1` (built on **site
1**, e.g. `spin_pm(N,1,+1)` or `spin_op(N,1,3)`) translated across `class`, assembled in O(dim·|class| + dim·canon)
instead of the O(|class|·dim·canon) of handing `build_liouvillian` `|class|` separate jumps, the fix for the
large-N assembly blowup (the per-site canon cost scaled as O(N²) on the sparse N>64 path).

Requires a symmetry-adapted `basis` (`basis.sym`, a [`SpinClasses`](@ref) over the identical spins). Per column
it groups the class sites by their local operator in that string: sites sharing a local operator map a jump to
the same orbit, so the `|class|` jumps collapse to ≤4 `canon`/[`lookup_sym`](@ref) lookups (one per
I/X/Y/Z group), weighted by the group size. Exact; it matches the many-jump `build_liouvillian` to machine
precision (the gate); the speedup (flat in N, vs O(N²)) is the point. Add the result to the rest of the
Liouvillian: `L = build_liouvillian(basis, H; jumps=non_identical) + orbit_dissipator(basis, spin_pm(N,1,+1), w, 1:N)`.
"""
function orbit_dissipator(basis::RestrictedBasis, L1::AbstractDict, rate::Real, class::AbstractVector{<:Integer})
    basis.sym === nothing && throw(ArgumentError(
        "orbit_dissipator needs a symmetry-adapted basis (SpinClasses over the identical spins)"))
    xlate(p, s) = setsite(setsite(p, 1, 0), s, getsite(p, 1))   # move the site-1 support of L1 to site s
    Lsite = Dict(s => Dict(xlate(p, s) => c for (p, c) in L1) for s in class)
    Iv = Int[]; Jv = Int[]; Vv = ComplexF64[]
    counts = Dict{Int,Int}(); rep = Dict{Int,Int}()
    for α in 1:length(basis)
        pα = basis.labels[α]
        empty!(counts); empty!(rep)
        for s in class                                          # group class sites by local operator in pα
            v = getsite(pα, s)
            counts[v] = get(counts, v, 0) + 1
            haskey(rep, v) || (rep[v] = s)
        end
        for (v, cnt) in counts                                  # ≤4 groups -> ≤4 canon lookups, size-weighted
            _dissipator_column!(Iv, Jv, Vv, basis, Lsite[rep[v]], rate * cnt, α, pα)
        end
    end
    return sparse(Iv, Jv, Vv, length(basis), length(basis))
end

"""
    check_sector_closure(basis, H, jumps)

Verify the dynamics (`H` + `jumps`) preserve `basis.sector`, so restricting to it stays exact. No-op for an
unsectored basis; throws `ArgumentError` on a leak.

- Parity sector (`:even`/`:odd`): every `H` term has even coherence-order parity (a transverse/pulse term
  is odd), and each jump has uniform parity across its terms.
- Weight sector (`sector::Int`): tighter: `H` conserves total `S_z` (`[J_z, H] = 0`) and each jump is a
  definite-weight eigenoperator.
- Symmetry-adapted basis (`basis.sym`): `H` is invariant under the site-permutation group and the jump SET is
  permuted onto itself (per-site jumps over a class are fine), checked in addition to any coherence-order sector.

# Examples
```jldoctest
julia> check_sector_closure(restricted_basis(2, 2), zeeman(2, [1.0, 2.0])) === nothing
true
```
"""
function check_sector_closure(basis::RestrictedBasis, H::AbstractDict{<:SinglePauli,ComplexF64},
                              jumps = Tuple{PauliDict,Float64}[])
    if basis.sym !== nothing
        is_invariant(basis.sym, H) || throw(ArgumentError(
            "Hamiltonian is not invariant under the basis symmetry group: it distinguishes spins " *
            "the symmetry adaptation treats as equivalent, so the orbit-average restriction would " *
            "silently lose physics. Use an unsymmetrized basis, split the spins into finer classes, " *
            "or build_liouvillian(...; check_sector=false) if you accept the projection."))
        # the orbit-row assembly needs only the TOTAL dissipator to commute with the group, so a jump set that the
        # group permutes onto itself (per-site dephasing/decay over a class) is fine; a set that is symmetric only
        # after mixing degenerate members (e.g. Kossakowski eigen-jumps) needs check_sector=false + a numerical check
        is_invariant(basis.sym, collect(jumps)) || throw(ArgumentError(
            "the jump set is not invariant under the basis symmetry group (no generator permutes it onto itself), " *
            "so its dissipator may leak out of the symmetry sector. Use an unsymmetrized basis, or " *
            "check_sector=false if the summed dissipator is invariant (verify numerically)."))
    end
    basis.sector === nothing && return nothing
    N = basis.N
    if basis.sector isa Integer
        # weight sector: exact iff H conserves total S_z ([J_z,H]=0) and each jump has a definite spin weight.
        Jz = total_spin_op(N, 3)
        any(abs(c) > 1e-9 for (_, c) in op_comm(Jz, H, N)) && throw(ArgumentError(
            "Hamiltonian does not conserve total S_z ([J_z, H] ≠ 0): it mixes coherence-order (weight) " *
            "sectors, so the weight-$(basis.sector) restriction would silently lose physics. Use an " *
            "unsectored basis, or build_liouvillian(...; check_sector=false) if you accept the projection."))
        for (L, _) in jumps
            try
                spin_weight(L, N)          # throws if L is not a definite-weight eigenoperator
            catch
                throw(ArgumentError("a jump operator has no definite spin weight, so its dissipator " *
                    "leaks across weight sectors. Use an unsectored basis for this jump."))
            end
        end
    elseif basis.sector in (:even, :odd)
        for p in keys(H)
            order_parity(p) == 1 && throw(ArgumentError(
                "Hamiltonian has an odd-coherence-order (transverse / S_z-violating) term; it leaks " *
                "out of the $(basis.sector)-parity sector, so the restricted Liouvillian would silently " *
                "lose physics. Use an unsectored basis (parity=nothing), or build_liouvillian(...; " *
                "check_sector=false) if you understand the projection."))
        end
        for (L, _) in jumps
            allequal(order_parity(p) for p in keys(L)) || throw(ArgumentError(
                "a jump operator mixes even/odd coherence-order terms, so its dissipator leaks out of " *
                "the $(basis.sector)-parity sector. Use an unsectored basis for this jump."))
        end
    else
        throw(ArgumentError("unknown basis sector $(basis.sector)"))
    end
    return nothing
end

# Sector closure for the higher-spin tensor basis (TensorDict H/jumps): symmetry + weight, as in the Pauli method.
function check_sector_closure(basis::RestrictedBasis{<:AbstractIndex,SpinTensorLabel{B}},
                              H::TensorDict{B}, jumps = Tuple{TensorDict{B},Float64}[]) where {B}
    if basis.sym !== nothing
        is_invariant(basis.sym, H) || throw(ArgumentError(
            "Hamiltonian is not invariant under the basis symmetry group: it distinguishes spins the " *
            "symmetry adaptation treats as equivalent, so the orbit-average restriction would silently " *
            "lose physics. Use an unsymmetrized basis or build_liouvillian(...; check_sector=false)."))
        # the orbit-row assembly needs only the TOTAL dissipator to commute with the group, so a jump set that the
        # group permutes onto itself (per-site dephasing/decay over a class) is fine; a set that is symmetric only
        # after mixing degenerate members (e.g. Kossakowski eigen-jumps) needs check_sector=false + a numerical check
        is_invariant(basis.sym, collect(jumps)) || throw(ArgumentError(
            "the jump set is not invariant under the basis symmetry group (no generator permutes it onto itself), " *
            "so its dissipator may leak out of the symmetry sector. Use an unsymmetrized basis, or " *
            "check_sector=false if the summed dissipator is invariant (verify numerically)."))
    end
    if basis.sector isa Integer
        tabs = _site_tables(basis.radix)
        all(st_weight(p, tabs) == 0 for p in keys(H)) || throw(ArgumentError(
            "Hamiltonian does not conserve total S_z (a term has nonzero coherence weight), so the " *
            "weight-$(basis.sector) restriction would silently lose physics. Use an unsectored basis, " *
            "or build_liouvillian(...; check_sector=false)."))
        for (L, _) in jumps
            length(Set(st_weight(p, tabs) for p in keys(L))) <= 1 || throw(ArgumentError(
                "a jump operator has no definite spin weight, so its dissipator leaks across weight " *
                "sectors. Use an unsectored basis for this jump, or build_liouvillian(...; check_sector=false)."))
        end
    end
    return nothing
end

# sparse() sums duplicate (I, J) entries. Jump lists whose dissipators cancel analytically (e.g. a reset channel
# built from |e_k><j| jumps, D(rho) = rho_target Tr(rho) - rho) leave ~1e-17 residue in those sums, which would
# otherwise be carried through every matvec and every per-step generator sum of the feedback stepper (a 3-spin reset
# assembled to 2048 stored entries of which 81 are real). Drop entries below rtol x the largest |entry|: relative,
# so a physical rate is only dropped if it sits 14 orders of magnitude below the fastest term in the same operator.
function _sparse_clean(I, J, V, n; rtol = 1e-14)
    L = sparse(I, J, V, n, n)
    nnz(L) == 0 && return L
    return droptol!(L, rtol * maximum(abs, nonzeros(L)))
end

"""
    build_liouvillian(basis, H; jumps = [], check_sector = true) -> SparseMatrixCSC

Assemble the restricted Liouvillian `𝓛 = -i[H, ·] + Σ_j r_j D[L_j]` (`D[L]ρ = LρL† - ½{L†L, ρ}`) as a
sparse superoperator on the coefficient vector, each column projected to grade ≤ kmax (the drop that makes
𝓛 non-normal). `H` is a Pauli dict, `jumps` a vector of `(L::PauliDict, rate::Real)`; dispatch picks the
representation from the basis (Pauli, ladder weight-sector, or spherical-tensor). When `basis` is sectored,
`check_sector` (default `true`) verifies the dynamics stay in it via [`check_sector_closure`](@ref).

# Examples
```jldoctest
julia> basis = restricted_basis(4, 2);

julia> H = hamiltonian(zeeman(4, zeros(4)), jcoupling(4, 1, 2, 5.0));

julia> L = build_liouvillian(basis, H; jumps = dissipator(decay(4, 1:4, 1.0)));

julia> size(L)          # a sparse superoperator on the coefficient vector
(67, 67)
```
"""
function build_liouvillian(basis::RestrictedBasis{<:AbstractIndex,P}, H::AbstractDict{P,ComplexF64};
                           jumps = Tuple{PauliDict,Float64}[],
                           relaxation::Union{Nothing,RelaxationModel} = nothing,
                           check_sector::Bool = true,
                           _nchunks::Union{Nothing,Int} = nothing) where {P<:SinglePauli}
    relaxation === nothing || (jumps = vcat(collect(jumps), relaxation_jumps(relaxation, basis.N)))
    check_sector && check_sector_closure(basis, H, jumps)
    n = length(basis)
    N = basis.N
    # L†L depends only on the jump: reduce it once (|L†L| terms instead of |L|^2 products per column), and
    # compact each column's duplicates before appending, so peak memory tracks nnz(𝓛) rather than
    # Σ_jumps |L|^2 · dim (the many-term-jump blowup, e.g. cross-correlated dipolar networks).
    prep = map(jumps) do (L, rate)
        LtL = Dict{P,ComplexF64}()
        for (pμ, lμ) in L, (pν, lν) in L
            sμν, ph = pauli_mult(pμ, pν, N)
            LtL[sμν] = get(LtL, sμν, 0.0 + 0im) + conj(lμ) * lν * ph
        end
        filter!(kv -> abs(kv[2]) > 0, LtL)
        (L, float(rate), LtL)
    end
    # Column assembly is embarrassingly parallel: each column owns its scratch, per-column summation order
    # is fixed by the push sequence, and `sparse` sorts the triplets, so the chunked build is identical to
    # the serial one. `_nchunks` forces a chunk count (tests); default = serial on 1 thread.
    nchunks = _nchunks !== nothing ? min(n, max(1, _nchunks)) :
              Threads.nthreads() == 1 ? 1 : min(n, 4 * Threads.nthreads())
    if nchunks <= 1
        I = Int[]; J = Int[]; V = ComplexF64[]
        _liouvillian_columns!(I, J, V, basis, H, prep, 1:n)
        return _sparse_clean(I, J, V, n)
    end
    bounds = round.(Int, range(0, n; length = nchunks + 1))
    Is = Vector{Vector{Int}}(undef, nchunks)
    Js = Vector{Vector{Int}}(undef, nchunks)
    Vs = Vector{Vector{ComplexF64}}(undef, nchunks)
    @sync for c in 1:nchunks
        Threads.@spawn begin
            Ii = Int[]; Jj = Int[]; Vv = ComplexF64[]
            _liouvillian_columns!(Ii, Jj, Vv, basis, H, prep, (bounds[c] + 1):bounds[c + 1])
            Is[c] = Ii; Js[c] = Jj; Vs[c] = Vv
        end
    end
    return _sparse_clean(reduce(vcat, Is), reduce(vcat, Js), reduce(vcat, Vs), n)
end

# Chunk-threaded triplet assembly shared by the ladder and tensor `build_liouvillian` methods:
# `body(I, J, V, cols)` fills triplets for a column range; columns are independent and each column's
# values are computed identically on any thread, so the chunked build equals the serial one (sparse()
# sorts the triplets). Serial on 1 thread.
function _assemble_columns_threaded(body, n; finish = _sparse_clean, nchunks = nothing)
    nchunks = nchunks === nothing ? (Threads.nthreads() == 1 ? 1 : min(n, 4 * Threads.nthreads())) :
              min(n, max(1, nchunks))
    if nchunks <= 1
        I = Int[]; J = Int[]; V = ComplexF64[]
        body(I, J, V, 1:n)
        return finish(I, J, V, n)
    end
    rs = _chunk_ranges(n, nchunks)
    Is = Vector{Vector{Int}}(undef, length(rs))
    Js = Vector{Vector{Int}}(undef, length(rs))
    Vs = Vector{Vector{ComplexF64}}(undef, length(rs))
    @sync for (c, r) in enumerate(rs)
        Threads.@spawn begin
            Ii = Int[]; Jj = Int[]; Vv = ComplexF64[]
            body(Ii, Jj, Vv, r)
            Is[c] = Ii; Js[c] = Jj; Vs[c] = Vv
        end
    end
    return finish(reduce(vcat, Is), reduce(vcat, Js), reduce(vcat, Vs), n)
end

# The per-column body of the Pauli `build_liouvillian`, over a column range (thread-chunk or 1:n).
function _liouvillian_columns!(I, J, V, basis, H, prep, cols)
    N = basis.N
    Ic = Int[]; Jc = Int[]; Vc = ComplexF64[]
    acc = Dict{Int,ComplexF64}()
    for α in cols
        pα = basis.labels[α]
        empty!(Ic); empty!(Jc); empty!(Vc)
        _coherent_column!(Ic, Jc, Vc, basis, H, α, pα)
        for (L, rate, LtL) in prep
            for (pμ, lμ) in L, (pν, lν) in L       # L P_α L†
                r, ph = _triple(pμ, pα, pν, N)
                γ, χ = lookup_sym(basis, r)
                γ == 0 && continue
                push!(Ic, γ); push!(Vc, rate * lμ * conj(lν) * ph * χ)
            end
            for (sq, cq) in LtL                       # -½{L†L, P_α}
                r1, ph1 = pauli_mult(sq, pα, N)
                γ1, χ1 = lookup_sym(basis, r1)
                γ1 != 0 && (push!(Ic, γ1); push!(Vc, -0.5 * rate * cq * ph1 * χ1))
                r2, ph2 = pauli_mult(pα, sq, N)
                γ2, χ2 = lookup_sym(basis, r2)
                γ2 != 0 && (push!(Ic, γ2); push!(Vc, -0.5 * rate * cq * ph2 * χ2))
            end
        end
        empty!(acc)
        for k in eachindex(Ic); acc[Ic[k]] = get(acc, Ic[k], 0.0 + 0im) + Vc[k]; end
        for (γ, v) in acc
            v == 0 && continue
            push!(I, γ); push!(J, α); push!(V, v)
        end
    end
    return nothing
end

# One-sided multiplication superoperators: column α holds the expansion of Q·P_α (left) or P_α·Q (right),
# routed through lookup_sym for grade projection + symmetry. The building blocks of the HEOM Θ_k lowering
# operators (Θ_k = cp_k·left_super(Q) − cm_k·right_super(Q)); the recycling LρL† is a left∘right.
function _onesided_column!(I, J, V, basis, Q::AbstractDict, α, pα, left::Bool)
    N = basis.N
    for (pμ, qμ) in Q
        r, ph = left ? pauli_mult(pμ, pα, N) : pauli_mult(pα, pμ, N)   # Q·P_α  or  P_α·Q
        γ, χ = lookup_sym(basis, r)
        γ == 0 && continue                                            # grade > kmax / wrong sector: projected
        push!(I, γ); push!(J, α); push!(V, qμ * ph * χ)
    end
end

"""
    left_super(basis, Q; check_sector = false) -> superoperator

The left-multiplication superoperator `ρ ↦ Q·ρ` on the coefficient vector (`ρ = Σ_α c_α P_α`), a sparse
matrix of side `length(basis)`. Its companion [`right_super`](@ref) gives `ρ ↦ ρ·Q`; together they build the
HEOM lowering operators `Θ_k = cp_k·left_super(Q) − cm_k·right_super(Q)`. One-sided multiplication can
move between weight/parity sectors (the out-of-sector part is projected away), so `check_sector` defaults to
`false`; pass `true` to assert `[Q,·]` closes in the basis sector.
"""
function left_super(basis::RestrictedBasis, Q::AbstractDict; check_sector::Bool = false)
    check_sector && check_sector_closure(basis, Q, Tuple{PauliDict,Float64}[])
    n = length(basis)
    I = Int[]; J = Int[]; V = ComplexF64[]
    for (α, pα) in enumerate(basis.labels)
        _onesided_column!(I, J, V, basis, Q, α, pα, true)
    end
    return sparse(I, J, V, n, n)
end

"""
    right_super(basis, Q; check_sector = false) -> superoperator

The right-multiplication superoperator `ρ ↦ ρ·Q` on the coefficient vector. See [`left_super`](@ref).
"""
function right_super(basis::RestrictedBasis, Q::AbstractDict; check_sector::Bool = false)
    check_sector && check_sector_closure(basis, Q, Tuple{PauliDict,Float64}[])
    n = length(basis)
    I = Int[]; J = Int[]; V = ComplexF64[]
    for (α, pα) in enumerate(basis.labels)
        _onesided_column!(I, J, V, basis, Q, α, pα, false)
    end
    return sparse(I, J, V, n, n)
end

# higher-spin spherical-tensor assembly (TensorDict H selects this method); each product is a SUM of strings
# (from the per-d TensorTable), so the column loop accumulates over the dict.
function build_liouvillian(basis::RestrictedBasis{<:AbstractIndex,P}, H::AbstractDict;
                           jumps = Tuple{AbstractDict,Float64}[], check_sector::Bool = true,
                           _nchunks::Union{Nothing,Int} = nothing) where {P<:AnyTensor}
    isempty(basis.radix) && throw(ArgumentError(
        "build_liouvillian: a tensor basis must carry a radix (build it with spin_tensor_basis / restricted_basis(...; radix))"))
    # the tableau tensor path verifies the sector; the N > 64 sparse tensor label defers that check.
    check_sector && !(P <: SparseSpinTensorLabel) && check_sector_closure(basis, H, jumps)
    N = basis.N
    tabs = _site_tables(basis.radix)                    # per-site tables (mixed radix ready)
    # L† and L†L depend only on the jump, not the column, so they can be reused.
    jumps_prep = [(Lop, top_dag(Lop, N, tabs), top_mult(top_dag(Lop, N, tabs), Lop, N, tabs), float(rate))
                  for (Lop, rate) in jumps]
    n = length(basis)
    return _assemble_columns_threaded(n; nchunks = _nchunks) do I, J, V, cols
        for α in cols
            pα = basis.labels[α]
            one = Dict(pα => 1.0 + 0im)                 # TensorDict{B} or SparseTensorDict{C} per the label
            for (r, c) in top_comm(H, one, N, tabs)     # -i[H, pα]
                γ, ph = lookup_sym(basis, r); γ == 0 && continue
                push!(I, γ); push!(J, α); push!(V, -im * c * ph)
            end
            for (Lop, Ldg, LtL, rate) in jumps_prep     # Σ_j rate_j (L pα L† − ½{L†L, pα})
                for (r, c) in top_mult(top_mult(Lop, one, N, tabs), Ldg, N, tabs)
                    γ, ph = lookup_sym(basis, r); γ == 0 && continue
                    push!(I, γ); push!(J, α); push!(V, rate * c * ph)
                end
                for (r, c) in top_acomm(LtL, one, N, tabs)
                    γ, ph = lookup_sym(basis, r); γ == 0 && continue
                    push!(I, γ); push!(J, α); push!(V, -0.5 * rate * c * ph)
                end
            end
        end
    end
end

# ladder (weight-sector) assembly; each product is a SUM of strings (LadderDict), so the column loop accumulates over the dict.
function build_liouvillian(basis::RestrictedBasis{<:AbstractIndex,P}, H::AbstractDict{<:SinglePauli,ComplexF64};
                           jumps = Tuple{PauliDict,Float64}[],
                           relaxation::Union{Nothing,RelaxationModel} = nothing,
                           check_sector::Bool = true,
                           _nchunks::Union{Nothing,Int} = nothing) where {P<:AnyLadder}
    relaxation === nothing || (jumps = vcat(collect(jumps), relaxation_jumps(relaxation, basis.N)))
    # sector-closure verification (op_comm on the Pauli H) is the tableau path; for N > 64 the sparse
    # ladder label defers that check (assembly correctness is covered by the cross-encoding gate).
    check_sector && !(P <: SparseLadderLabel) && check_sector_closure(basis, H, jumps)
    N = basis.N
    Hl = pauli_to_ladder(H, N)
    jumps_l = [(pauli_to_ladder(L, N), float(rate)) for (L, rate) in jumps]
    # L† and L†L depend only on the jump, so build them once per jump, not inside the column loop.
    jumps_prep = [(Lop, lop_dag(Lop), lop_mult(lop_dag(Lop), Lop, N), rate) for (Lop, rate) in jumps_l]
    n = length(basis)
    return _assemble_columns_threaded(n; nchunks = _nchunks) do I, J, V, cols
        for α in cols
            pα = basis.labels[α]
            one = Dict(pα => 1.0 + 0im)         # LadderDict or SparseLadderDict per the basis label
            comm = lop_comm(Hl, one, N)         # -i[H, pα]
            for (r, c) in comm
                γ, ph = lookup_sym(basis, r); γ == 0 && continue
                push!(I, γ); push!(J, α); push!(V, -im * c * ph)
            end
            # Σ_j rate_j D[L_j] pα = L pα L† − ½{L†L, pα}
            for (Lop, Ldg, LtL, rate) in jumps_prep
                t1  = lop_mult(lop_mult(Lop, one, N), Ldg, N)   # L pα L†
                anti = lop_acomm(LtL, one, N)                    # {L†L, pα}
                for (r, c) in t1
                    γ, ph = lookup_sym(basis, r); γ == 0 && continue
                    push!(I, γ); push!(J, α); push!(V, rate * c * ph)
                end
                for (r, c) in anti
                    γ, ph = lookup_sym(basis, r); γ == 0 && continue
                    push!(I, γ); push!(J, α); push!(V, -0.5 * rate * c * ph)
                end
            end
        end
    end
end

"""
    boson_moment_generator(basis, H; jumps) -> SparseMatrixCSC{ComplexF64}

Adjoint (Heisenberg) moment generator `G` for a bosonic [`restricted_basis`](@ref) (`boson = true`):
`dm/dt = G m`, where `m_α = ⟨basis.labels[α]⟩` is the vector of monomial moments. For each monomial
`O_α` it assembles the adjoint Lindbladian

    𝓛†O_α = i[H, O_α] + Σⱼ rateⱼ ( Lⱼ† O_α Lⱼ − ½ {Lⱼ†Lⱼ, O_α} )

and decomposes it back onto the basis. Monomials of grade > `kmax` are dropped on lookup, a semi-convergent
truncation. [`build_liouvillian`](@ref) instead performs an exact density-matrix truncation for the finite,
self-dual spin bases. `H` and each jump `Lⱼ` are
[`BosonDict`](@ref)s; `jumps` is a vector of `(L, rate)`.
"""
function boson_moment_generator(basis::RestrictedBasis{<:AbstractIndex,BosonLabel},
                                H::AbstractDict{BosonLabel,ComplexF64};
                                jumps = Tuple{BosonDict,Float64}[])
    N = basis.N
    Hb = BosonDict(H)
    jumps_prep = [(BosonDict(L), bop_dag(BosonDict(L)),
                   bop_mult(bop_dag(BosonDict(L)), BosonDict(L), N), float(rate)) for (L, rate) in jumps]
    n = length(basis)
    return _assemble_columns_threaded(n; finish = (I, J, V, nn) -> sparse(I, J, V, nn, nn)) do I, J, V, rows
    for α in rows
        Oα = basis.labels[α]
        one = BosonDict(Oα => 1.0 + 0im)
        for (r, c) in bop_comm(Hb, one, N)                 # i[H, O]
            γ = lookup(basis, r); γ == 0 && continue
            push!(I, α); push!(J, γ); push!(V, im * c)
        end
        for (Lop, Ldg, LtL, rate) in jumps_prep
            for (r, c) in bop_mult(bop_mult(Ldg, one, N), Lop, N)   # L† O L
                γ = lookup(basis, r); γ == 0 && continue
                push!(I, α); push!(J, γ); push!(V, rate * c)
            end
            for (r, c) in bop_acomm(LtL, one, N)                    # {L†L, O}
                γ = lookup(basis, r); γ == 0 && continue
                push!(I, α); push!(J, γ); push!(V, -0.5 * rate * c)
            end
        end
    end
    end
end

"""
    spinboson_moment_generator(basis, H; jumps) -> SparseMatrixCSC{ComplexF64}

Adjoint (Heisenberg) moment generator `G` for a mixed spin-boson [`restricted_basis`](@ref)
(`spinboson = true`): `dm/dt = G m`, `m_α = ⟨basis.labels[α]⟩` over mixed monomials
`(spin ladder) ⊗ a†^m a^n`. Same adjoint-Lindbladian assembly as [`boson_moment_generator`](@ref), using
the mixed product (`ladder_mult × boson_mult`) with the basis's spin count (`basis.N`) and mode count
(`basis.radix[1]`). `H` and each jump are [`SpinBosonDict`](@ref)s (build them with `sb_sigma_*`,
`sb_create`/`sb_destroy`, and `sbop_mult` for the Tavis-Cummings coupling `a†σ⁻ + aσ⁺`). Grade > `kmax`
drops on lookup, a semi-convergent truncation; the excitation sector `sbweight` is conserved by the coherent part, so a
number-conserving `H` yields a generator block-diagonal in `sbweight`.
"""
function spinboson_moment_generator(basis::RestrictedBasis{<:AbstractIndex,SpinBosonLabel},
                                    H::AbstractDict{SpinBosonLabel,ComplexF64};
                                    jumps = Tuple{SpinBosonDict,Float64}[])
    ns = basis.N
    nm = isempty(basis.radix) ? 1 : basis.radix[1]
    Hb = SpinBosonDict(H)
    jumps_prep = [(SpinBosonDict(L), sbop_dag(SpinBosonDict(L)),
                   sbop_mult(sbop_dag(SpinBosonDict(L)), SpinBosonDict(L), ns, nm), float(rate)) for (L, rate) in jumps]
    n = length(basis)
    return _assemble_columns_threaded(n; finish = (I, J, V, nn) -> sparse(I, J, V, nn, nn)) do I, J, V, rows
        for α in rows
            Oα = basis.labels[α]
            one = SpinBosonDict(Oα => 1.0 + 0im)
            for (r, c) in sbop_comm(Hb, one, ns, nm)                     # i[H, O]
                γ = lookup(basis, r); γ == 0 && continue
                push!(I, α); push!(J, γ); push!(V, im * c)
            end
            for (Lop, Ldg, LtL, rate) in jumps_prep
                for (r, c) in sbop_mult(sbop_mult(Ldg, one, ns, nm), Lop, ns, nm)   # L† O L
                    γ = lookup(basis, r); γ == 0 && continue
                    push!(I, α); push!(J, γ); push!(V, rate * c)
                end
                for (r, c) in sbop_acomm(LtL, one, ns, nm)                          # {L†L, O}
                    γ = lookup(basis, r); γ == 0 && continue
                    push!(I, α); push!(J, γ); push!(V, -0.5 * rate * c)
                end
            end
        end
    end
end

"""
    moment_expect(basis, m, O) -> ComplexF64

Expectation of an observable `O` (a [`BosonDict`](@ref) / [`SpinBosonDict`](@ref), matching the basis label
type) against a moment vector `m` from a moment generator: `⟨O⟩ = Σ coeff · m[lookup(basis, monomial)]`.
Monomials of `O` outside the grade-truncated `basis` are dropped (consistent with the semi-convergent truncation). The
moment-picture companion of [`expect`](@ref); compose `O` with `bop_mult` / `sbop_mult` (e.g.
`a†a†aa` for `g₂`, or `p†p` for a [`polariton_op`](@ref) number).
"""
function moment_expect(basis::RestrictedBasis, m::AbstractVector, O::AbstractDict)
    s = zero(ComplexF64)
    for (p, c) in O
        i = lookup(basis, p)
        i == 0 && continue
        s += c * m[i]
    end
    return s
end

# `expect` on a moment basis IS `moment_expect` - this lets `propagate`'s observable hook feed a bosonic /
# spin-boson moment vector the same `name => operator` way as a spin density vector (the state is a moment
# vector, the readout is the linear contraction above).
# O is typed to the basis's own operator dict (a boson basis contracts a BosonDict, a spin-boson basis a
# SpinBosonDict) - that is all `lookup` can resolve, and it keeps this moment-picture `expect` from overlapping
# the Pauli density-picture `expect(basis, c, ::PauliDict)` in operators.jl (which stays the path for spin obs).
expect(basis::RestrictedBasis{<:AbstractIndex,BosonLabel}, m::AbstractVector, O::BosonDict) =
    moment_expect(basis, m, O)
expect(basis::RestrictedBasis{<:AbstractIndex,SpinBosonLabel}, m::AbstractVector, O::SpinBosonDict) =
    moment_expect(basis, m, O)

# Moment-picture observable hooks for the control/adjoint layer. The state is a moment vector
# (m_α = ⟨monomial_α⟩), so the covector is the raw coefficient at lookup(monomial), with no 2^N trace factor,
# no grade-dependent σ± normalization, no dagger. That normalization belongs to the spin density-coefficient
# picture (operators.jl `_obs_gather`, ρ = Σ c_α P_α) and must not carry through here. With these, `expect`,
# `_obs_covector`, and hence MaximizeExpectation/OperatingPoint work on a spin-boson basis unchanged
# (⟨O⟩ = o·m, matching `moment_expect`).
function _obs_gather(basis::RestrictedBasis{<:AbstractIndex,SpinBosonLabel},
                     op::AbstractDict{SpinBosonLabel,ComplexF64})
    idxs = Int[]; cfs = ComplexF64[]
    for (p, c) in op
        i = lookup(basis, p); i == 0 && continue
        push!(idxs, i); push!(cfs, c)
    end
    return idxs, cfs
end
function expect(basis::RestrictedBasis{<:AbstractIndex,SpinBosonLabel}, c::AbstractVector,
                op::AbstractDict{SpinBosonLabel,ComplexF64})
    v = zero(ComplexF64)
    idxs, cfs = _obs_gather(basis, op)
    @inbounds for k in eachindex(idxs); v += cfs[k] * c[idxs[k]]; end
    return v
end
# boson-only (pure CV) twin (-> v0.9.2): same raw moment covector over a BosonDict.
function _obs_gather(basis::RestrictedBasis{<:AbstractIndex,BosonLabel},
                     op::AbstractDict{BosonLabel,ComplexF64})
    idxs = Int[]; cfs = ComplexF64[]
    for (p, c) in op
        i = lookup(basis, p); i == 0 && continue
        push!(idxs, i); push!(cfs, c)
    end
    return idxs, cfs
end
function expect(basis::RestrictedBasis{<:AbstractIndex,BosonLabel}, c::AbstractVector,
                op::AbstractDict{BosonLabel,ComplexF64})
    v = zero(ComplexF64)
    idxs, cfs = _obs_gather(basis, op)
    @inbounds for k in eachindex(idxs); v += cfs[k] * c[idxs[k]]; end
    return v
end

"""
    normal_modes(basis, G; weight = -1, squeezing = false) -> (; values, frequencies, linewidths, vectors, labels)

Dissipative normal modes of a bosonic moment generator `G`: the eigen-decomposition of its first-moment
(grade-1) drift block. For coupled modes these are the hybridized normal modes: for a cavity plus a
Holstein-Primakoff-bosonized collective spin, the polaritons. Each eigenvalue `λ = -Γ/2 - iω` gives a
mode's frequency `ω = -imag(λ)` and linewidth `Γ = -2·real(λ)`, the inherited loss and inter-mode
cross-damping made explicit; the eigenvectors are the Bogoliubov / Hopfield compositions over the bare
operators in `labels`.

- `squeezing = false` (default): the passive (particle-conserving, beam-splitter) transform on the single
  `weight` sector (default `-1`, the annihilation operators `a`).
- `squeezing = true`: the active (Bogoliubov-de-Gennes) transform on the doubled `±1` block `{a, a†}`, for
  counter-rotating / squeeze (`a†²`, `a²`) dynamics that mixes the sectors. Modes come in particle-hole `±`
  pairs and the eigenvectors are the full `(u, v)` Bogoliubov coefficients; the frequency softens toward a
  parametric instability.

Boson generators only: for spin-boson polaritons, bosonize the collective spin into a mode
(Holstein-Primakoff, valid at low excitation) and pass the multi-mode boson generator, since the native
hard-core-spin grade-1 block routes its coupling through `⟨σz⟩` at grade 2.

"""
function normal_modes(basis::RestrictedBasis{<:AbstractIndex,BosonLabel}, G; weight::Int = -1,
                      squeezing::Bool = false)
    keep = squeezing ? (p -> bgrade(p) == 1 && abs(bweight(p)) == 1) :
                       (p -> bgrade(p) == 1 && bweight(p) == weight)
    idx = [α for (α, p) in enumerate(basis.labels) if keep(p)]
    isempty(idx) && error("normal_modes: no grade-1 monomials in the requested sector")
    F = eigen(Matrix(G[idx, idx]))
    return (; values = F.values, frequencies = -imag.(F.values), linewidths = -2 .* real.(F.values),
            vectors = F.vectors, labels = basis.labels[idx])
end

# ---------------------------------------------------------------------------
# analytic moment seeds for the grade-truncated moment hierarchy
# Closed-form normal-ordered moments <a†^p a^q> of standard bosonic states, seeding a moment vector over
# a SpinBosonLabel (or BosonLabel) basis directly - no dense-then-trace round-trip and its truncation tail.
# The dense density-matrix twins (coherent_dm/thermal_dm/...) live in fock.jl.
# ---------------------------------------------------------------------------
"Normal-ordered moment `<a†^p a^q> = ᾱ^p α^q` of a coherent state `|α>`."
coherent_moment(α::Number, p::Integer, q::Integer) = conj(α)^p * α^q
"`<a†^p a^q> = δ_pq · n!/(n-p)!` of a Fock state `|n>`."
fock_moment(n::Integer, p::Integer, q::Integer) =
    (p == q && p <= n) ? ComplexF64(prod((n - p + 1):n)) : 0.0im
"`<a†^p a^q> = δ_pq · p! n̄^p` of a thermal state with mean `n̄`."
thermal_moment(nbar::Real, p::Integer, q::Integer) =
    p == q ? ComplexF64(prod(1:p)) * nbar^p : 0.0im

"Closure `(p,q) -> <a†^p a^q>` for a coherent state `|α>`."
coherent_moments(α::Number) = (p, q) -> coherent_moment(α, p, q)
"Closure `(p,q) -> <a†^p a^q>` for a Fock state `|n>`."
fock_moments(n::Integer) = (p, q) -> fock_moment(n, p, q)
"Closure `(p,q) -> <a†^p a^q>` for a thermal state with mean `n̄`."
thermal_moments(nbar::Real) = (p, q) -> thermal_moment(nbar, p, q)

# Gaussian (Wick) moment of an ordered a†^p a^q product from the two-point functions μ = <a²>, ν = <a†a>
# (zero-mean). Contractions (a†,a†)=μ̄, (a,a)=μ, (a†,a)=ν; creation sits left of annihilation.
function _wick(types, μ, ν)
    n = length(types)
    n == 0 && return 1.0 + 0im
    isodd(n) && return 0.0im
    s = 0.0im
    @inbounds for j in 2:n
        tp = types[1] === :c ? (types[j] === :c ? conj(μ) : ν) : μ
        s += tp * _wick(vcat(types[2:j-1], types[j+1:n]), μ, ν)
    end
    return s
end

"""
    squeezed_moment(ξ, p, q) -> ComplexF64

`<a†^p a^q>` for the squeezed vacuum `S(ξ)|0>`, `ξ = r e^{iθ}`, via Gaussian Wick from `<a†a> = sinh²r` and
`<a²> = -e^{iθ} cosh r sinh r`. Zero-mean, so only `p+q` even contributes.
"""
function squeezed_moment(ξ::Number, p::Integer, q::Integer)
    r = abs(ξ); θ = angle(ξ)
    ν = sinh(r)^2
    μ = -cis(θ) * cosh(r) * sinh(r)
    return _wick(vcat(fill(:c, p), fill(:a, q)), μ, ν)
end
"Closure `(p,q) -> <a†^p a^q>` for the squeezed vacuum `S(ξ)|0>`."
squeezed_moments(ξ::Number) = (p, q) -> squeezed_moment(ξ, p, q)

"Spin expectation `l::LadderLabel -> <l>` for the all-excited state `|e…e>`: 1 on a diagonal (I/Z-only) string, else 0."
spin_expect_excited() = l::LadderLabel -> (l.t == 0 ? 1.0 + 0im : 0.0im)
"Spin expectation `l::LadderLabel -> <l>` for the maximally mixed state `I/2^N`: 1 on identity, else 0."
spin_expect_mixed() = l::LadderLabel -> (l == LADDER_ID ? 1.0 + 0im : 0.0im)

"""
    product_moments(basis; boson, spin) -> Vector{ComplexF64}

Moment vector `m_i = <basis.labels[i]>` for a product state (single bosonic mode ⊗ spins) over a
`SpinBosonLabel` basis: `boson(p,q)` is `<a†^p a^q>` (e.g. [`coherent_moments`](@ref)`(α)`), `spin(l)` is the
ladder-string expectation (e.g. [`spin_expect_excited`](@ref)`()`). For a product state
`<(ladder) ⊗ a†^p a^q> = spin(ladder) · boson(p,q)`. Single-mode (reads mode 1 of each `BosonLabel`).
"""
function product_moments(basis::RestrictedBasis{<:AbstractIndex,SpinBosonLabel}; boson, spin)
    m = zeros(ComplexF64, length(basis))
    for (i, ml) in enumerate(basis.labels)
        p, q = bget(ml.boson, 1)
        m[i] = spin(ml.spin) * boson(p, q)
    end
    return m
end

# ---------------------------------------------------------------------------
# rank-1 readout covectors over the moment layout: ⟨readout⟩ = real(o ⋅ m). Build the observable dict and
# delegate to `_obs_covector` (one source of the moment-layout invariant). The output map of a downstream
# estimator (in the separate RaserControl repo).
# ---------------------------------------------------------------------------
"""
    field_quadrature_readout(basis, H; mode=1, phase=0.0, inductive=true) -> Vector{ComplexF64}

Rank-1 field-quadrature readout covector over a `SpinBosonLabel` moment basis: the cavity quadrature
`X_φ = (e^{-iφ} a + e^{iφ} a†)/√2` on `mode`. With `inductive=true` a pickup-coil/EMF readout measures the
induced voltage `∝ dΦ/dt`, so the observable is `i[H, X_φ]`; `inductive=false` is the bare quadrature.
Returns a rank-1 row `o` with `⟨readout⟩ = real(o ⋅ m)`, in the same moment layout as [`moment_expect`](@ref)
/ [`spinboson_moment_generator`](@ref).

"""
function field_quadrature_readout(basis::RestrictedBasis{<:AbstractIndex,SpinBosonLabel}, H;
                                  mode::Int = 1, phase::Real = 0.0, inductive::Bool = true)
    Xφ = SpinBosonDict()
    for (k, v) in sb_destroy(mode); _addto!(Xφ, k, v * cis(-phase) / sqrt(2)); end
    for (k, v) in sb_create(mode);  _addto!(Xφ, k, v * cis(phase) / sqrt(2));  end
    O = Xφ
    if inductive
        ns = basis.N; nm = isempty(basis.radix) ? 1 : basis.radix[1]
        O = SpinBosonDict()
        for (k, v) in sbop_comm(SpinBosonDict(H), Xφ, ns, nm); _addto!(O, k, im * v); end   # i[H, X_φ]
    end
    return _obs_covector(basis, O)
end

"""
    collective_spin_readout(basis, spins, axis) -> Vector{ComplexF64}

Rank-1 collective-spin (OPM) readout covector over a `SpinBosonLabel` moment basis: the transverse
projection `Σ_{k∈spins} J_axis^{(k)}`, with `axis=:x → (σ⁺+σ⁻)/2`, `:y → i(σ⁻-σ⁺)/2`. The
optically-pumped-magnetometer analogue of the inductive field readout; returns a rank-1 row in the moment
layout.

"""
function collective_spin_readout(basis::RestrictedBasis{<:AbstractIndex,SpinBosonLabel}, spins, axis::Symbol)
    O = SpinBosonDict()
    for k in spins
        if axis === :x
            for (l, v) in sb_sigma_plus(k);  _addto!(O, l, v / 2); end
            for (l, v) in sb_sigma_minus(k); _addto!(O, l, v / 2); end
        elseif axis === :y
            for (l, v) in sb_sigma_minus(k); _addto!(O, l, im * v / 2); end
            for (l, v) in sb_sigma_plus(k);  _addto!(O, l, -im * v / 2); end
        else
            throw(ArgumentError("collective_spin_readout: axis must be :x or :y (got $axis)"))
        end
    end
    return _obs_covector(basis, O)
end

# ------------------------------------------------------------------------------------------------------
# In-place assembly of 𝓛 = L_base + Σ_j g[j]·Ds[j] on a precomputed union sparsity pattern. The
# time-dependent steppers (propagate_timedep, :euler/:heun feedback, GRAPE, the fit sensitivity Jacobian)
# refill one buffer per step instead of allocating a fresh SparseMatrixCSC each time. Per-entry addition
# order matches the legacy `L + g1*D1 + g2*D2 + ...` chain, so the assembled values are identical.

struct _AssemblyPlan
    n::Int
    colptr::Vector{Int}                 # union pattern, shared (read-only) by every buffer of this plan
    rowval::Vector{Int}
    base::Vector{ComplexF64}            # L_base scattered onto the union pattern
    pos::Vector{Vector{Int}}            # pos[j][k] = nzval slot of Ds[j]'s k-th stored entry
    val::Vector{Vector{ComplexF64}}     # Ds[j]'s stored values, aligned with pos[j]
end

_can_plan(L_base, Ds) = L_base isa SparseMatrixCSC && all(D -> D isa SparseMatrixCSC, Ds)

function _assembly_plan(L_base::SparseMatrixCSC, Ds)
    n = size(L_base, 1)
    Ii = Int[]; Jj = Int[]
    for A in Iterators.flatten(((L_base,), Ds))
        rows = rowvals(A)
        for col in 1:n, p in nzrange(A, col)
            push!(Ii, rows[p]); push!(Jj, col)
        end
    end
    pat = sparse(Ii, Jj, ones(length(Ii)), n, n)      # duplicate coords merge -> structural union
    colptr = copy(SparseArrays.getcolptr(pat)); rowval = copy(rowvals(pat))
    slot(i, col) = begin                              # nzval index of entry (i, col) in the union pattern
        r = colptr[col]:(colptr[col+1] - 1)
        r[searchsortedfirst(view(rowval, r), i)]
    end
    base = zeros(ComplexF64, length(rowval))
    rb = rowvals(L_base); vb = nonzeros(L_base)
    for col in 1:n, p in nzrange(L_base, col)
        base[slot(rb[p], col)] = ComplexF64(vb[p])
    end
    pos = Vector{Vector{Int}}(); val = Vector{Vector{ComplexF64}}()
    for D in Ds
        pj = Int[]; vj = ComplexF64[]
        rd = rowvals(D); vd = nonzeros(D)
        for col in 1:n, p in nzrange(D, col)
            push!(pj, slot(rd[p], col)); push!(vj, ComplexF64(vd[p]))
        end
        push!(pos, pj); push!(val, vj)
    end
    return _AssemblyPlan(n, colptr, rowval, base, pos, val)
end

# A fresh buffer for the plan: shares the (never-mutated) colptr/rowval, owns its nzval.
_plan_buffer(p::_AssemblyPlan) = SparseMatrixCSC(p.n, p.n, p.colptr, p.rowval, copy(p.base))

# Refill `A` (a `_plan_buffer` of `p`) with L_base + Σ_j g[j]·Ds[j], in place.
function _assemble!(A::SparseMatrixCSC, p::_AssemblyPlan, g::AbstractVector)
    nz = nonzeros(A)
    copyto!(nz, p.base)
    @inbounds for j in eachindex(g)
        gj = g[j]
        gj == 0 && continue
        pj = p.pos[j]; vj = p.val[j]
        for k in eachindex(pj)
            nz[pj[k]] += gj * vj[k]
        end
    end
    return A
end

# ------------------------------------------------------------------------------------------------------
# Minimal threading utilities shared by the compute loops (liouvillian assembly, ensemble, sweeps).

# Ordered chunk ranges covering 1:n (for hand-rolled threaded loops over independent indices).
function _chunk_ranges(n, nchunks)
    bounds = round.(Int, range(0, n; length = min(n, nchunks) + 1))
    return [(bounds[c] + 1):bounds[c+1] for c in 1:length(bounds)-1 if bounds[c] < bounds[c+1]]
end

# Run `f(i)` for `i in 1:n` across ordered task chunks. Each index must be independent (disjoint writes),
# so the result is identical to the serial loop regardless of scheduling. Serial when Julia has 1 thread.
# NOTE: the closure boxes its captures, so keep this off per-step hot loops (write the loop inline there).
function _foreach_chunked(f, n; minchunk = 2)
    nt = Threads.nthreads()
    if nt == 1 || n < minchunk
        for i in 1:n
            f(i)
        end
        return nothing
    end
    @sync for r in _chunk_ranges(n, 4 * nt)
        Threads.@spawn for i in r
            f(i)
        end
    end
    return nothing
end

# Pin BLAS to one thread inside a Julia-threaded region (avoids oversubscription), restoring afterwards.
function _with_blas1(f)
    nb = BLAS.get_num_threads()
    (Threads.nthreads() == 1 || nb == 1) && return f()
    BLAS.set_num_threads(1)
    try
        return f()
    finally
        BLAS.set_num_threads(nb)
    end
end
