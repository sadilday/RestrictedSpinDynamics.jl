# Fermionic (Jordan-Wigner) algebra: the anticommuting companion to the bosonic ladder. A normal-ordered
# monomial `∏_{i∈created} c†_i · ∏_{j∈annihilated} c_j` is packed as two site bit-masks (occupation 0/1 per
# site, Pauli exclusion), the symplectic twin of a PauliLabel. The product is anticommuting with Jordan-Wigner
# signs. `jordan_wigner` maps a FermionDict to a PauliDict, after which the whole spin-1/2 engine
# (hamiltonian/build_liouvillian/propagate) runs it unchanged; "fermions" is a thin algebra and transform
# layer over that engine. N ≤ 64 modes.
#
# Scope: the stable fermionic algebra surface, covering construction, Jordan-Wigner render, and free-fermion
# validation, all routed onto the existing spin engine. The names and semantics here are stable. Fermion baths
# are implemented separately as experimental HEOM: the conduction-electron (Korringa/Knight) bath (even spin
# coupling) via `korringa_relaxation`/`knight` and the HEOM `electron_bath`, and the odd-coupling
# (electron-transport) fermionic bath via the fermionic `heom_generator`. A native fermionic grade-truncated
# basis (rather than this JW→Pauli route) is the one planned later-release extension; existing names persist.

"""
    FermionLabel(created::UInt64, annihilated::UInt64)

A normal-ordered fermionic monomial `∏_{i∈created} c†_i · ∏_{j∈annihilated} c_j` (creations left, each block
ascending in site), packed as two 64-bit occupation masks: bit `i-1` of `created` marks `c†_i`, bit `i-1` of
`annihilated` marks `c_j`. `isbits`, hashable, and ordered, so it indexes a basis exactly like a
[`PauliLabel`](@ref). Pauli exclusion (`c†c†=0`, `cc=0`) means each site appears at most once per block.

"""
struct FermionLabel
    created::UInt64
    annihilated::UInt64
end

"The identity fermionic monomial (empty product), the unit of [`fermion_mult`](@ref)."
const FERMION_ID = FermionLabel(UInt64(0), UInt64(0))

"A fermionic operator `Σ coeff · monomial` as coefficients over [`FermionLabel`](@ref)s."
const FermionDict = Dict{FermionLabel,ComplexF64}

"Total ladder count `#c† + #c` of a [`FermionLabel`](@ref) (the correlation order truncated on)."
fgrade(p::FermionLabel) = count_ones(p.created) + count_ones(p.annihilated)

"Net fermion number `#c† − #c` of a [`FermionLabel`](@ref) (the U(1) charge; conserved by number-conserving H)."
fweight(p::FermionLabel) = count_ones(p.created) - count_ones(p.annihilated)

# ascending site list (1-based) of a mask
_fsites(mask::UInt64) = [i for i in 1:64 if (mask >> (i - 1)) & one(UInt64) == one(UInt64)]
# operator sequence of a normal-ordered label: creations (ascending) then annihilations (ascending)
_fseq(p::FermionLabel) = vcat([(i, true) for i in _fsites(p.created)], [(j, false) for j in _fsites(p.annihilated)])

# Normal-order an operator sequence `ops` (each entry `(site, dagger::Bool)`), accumulating the resulting
# normal-ordered monomials into `out` with the running `coeff`. Applies {c_i, c†_j} = δ_ij and the
# anticommutation signs, and the exclusion c†c†=cc=0. Recurses on the first out-of-order adjacent pair.
function _fnormal_order!(out::FermionDict, coeff::ComplexF64, ops::Vector{Tuple{Int,Bool}})
    @inbounds for k in 1:length(ops)-1
        (s1, d1) = ops[k]
        (s2, d2) = ops[k+1]
        if d1 == d2                              # same kind: must be ascending, distinct
            s1 == s2 && return                   # c†c† or cc on one site = 0
            if s1 > s2                           # wrong order: anticommute, sign -1
                sw = copy(ops); sw[k], sw[k+1] = ops[k+1], ops[k]
                return _fnormal_order!(out, -coeff, sw)
            end
        elseif !d1 && d2                         # c_{s1} c†_{s2} = δ - c†_{s2} c_{s1}  (the only inversion type)
            s1 == s2 && _fnormal_order!(out, coeff, vcat(ops[1:k-1], ops[k+2:end]))   # contraction δ term
            sw = vcat(ops[1:k-1], Tuple{Int,Bool}[(s2, true), (s1, false)], ops[k+2:end])
            return _fnormal_order!(out, -coeff, sw)                                    # swapped term, sign -1
        end
        # (d1 && !d2) or same-kind ascending: already ordered, continue
    end
    cr = UInt64(0); an = UInt64(0)
    for (s, d) in ops
        bit = one(UInt64) << (s - 1)
        d ? (cr |= bit) : (an |= bit)
    end
    _addto!(out, FermionLabel(cr, an), coeff)
    return
end

"""
    fermion_mult(p::FermionLabel, q::FermionLabel, N) -> FermionDict

Anticommuting product `p·q` re-expressed in normal order: a *sum* of monomials, because
`c_i c†_i = 1 − c†_i c_i` contracts (grade-lowering) and reorderings carry Jordan-Wigner signs. The fermionic
twin of [`boson_mult`](@ref) (`N` bounds the mode count).

# Examples
```jldoctest
julia> length(fermion_mult(FermionLabel(0, 1), FermionLabel(1, 0), 1))   # c c† = 1 − c†c
2
```
"""
function fermion_mult(p::FermionLabel, q::FermionLabel, N::Int)
    out = FermionDict()
    _fnormal_order!(out, ComplexF64(1), vcat(_fseq(p), _fseq(q)))
    return out
end

"Operator product `A·B` of two [`FermionDict`](@ref)s, summing [`fermion_mult`](@ref) over every monomial pair."
function fop_mult(A::FermionDict, B::FermionDict, N::Int)
    out = FermionDict()
    for (pa, ca) in A, (pb, cb) in B
        for (r, cr) in fermion_mult(pa, pb, N)
            _addto!(out, r, ca * cb * cr)
        end
    end
    return out
end

"Commutator `[A, B] = A·B − B·A` of two [`FermionDict`](@ref)s."
function fop_comm(A::FermionDict, B::FermionDict, N::Int)
    out = fop_mult(A, B, N)
    for (r, c) in fop_mult(B, A, N)
        _addto!(out, r, -c)
    end
    return out
end

"Commutator of two [`FermionLabel`](@ref)s, as a [`FermionDict`](@ref)."
fermion_comm(p::FermionLabel, q::FermionLabel, N::Int) =
    fop_comm(FermionDict(p => 1.0 + 0im), FermionDict(q => 1.0 + 0im), N)

# dagger of a single normal-ordered monomial: reverse the sequence, flip each c†<->c, re-normal-order (±1·monomial)
function _fdag(p::FermionLabel)
    out = FermionDict()
    seq = reverse(Tuple{Int,Bool}[(s, !d) for (s, d) in _fseq(p)])
    _fnormal_order!(out, ComplexF64(1), seq)
    return out
end

"Hermitian conjugate `A†` of a [`FermionDict`](@ref) (`c†↔c`, conjugate coefficients)."
function fop_dag(A::FermionDict)
    out = FermionDict()
    for (p, c) in A, (r, cr) in _fdag(p)
        _addto!(out, r, conj(c) * cr)
    end
    return out
end

"`c†_i` as a one-term [`FermionDict`](@ref) (creation on site `i`)."
fcreate(i::Int) = FermionDict(FermionLabel(one(UInt64) << (i - 1), UInt64(0)) => 1.0 + 0im)
"`c_i` as a one-term [`FermionDict`](@ref) (annihilation on site `i`)."
fdestroy(i::Int) = FermionDict(FermionLabel(UInt64(0), one(UInt64) << (i - 1)) => 1.0 + 0im)
"`n_i = c†_i c_i` (the occupation operator) as a one-term [`FermionDict`](@ref)."
fnumber(i::Int) = FermionDict(FermionLabel(one(UInt64) << (i - 1), one(UInt64) << (i - 1)) => 1.0 + 0im)

# Jordan-Wigner factor for one operator on site i: c†_i = (∏_{k<i} Z_k) σ⁺_i, c_i = (∏_{k<i} Z_k) σ⁻_i,
# as a LadderDict (Z-string on the lower sites, σ± on site i).
function _jw_factor(i::Int, dagger::Bool)
    p = LADDER_ID
    for k in 1:i-1
        p = lset(p, k, 3)                    # Z on site k
    end
    p = lset(p, i, dagger ? 1 : 2)           # σ⁺ (1) for c†, σ⁻ (2) for c
    return LadderDict(p => 1.0 + 0im)
end

"""
    jordan_wigner(op::FermionDict, N) -> PauliDict

Map a fermionic operator to its Jordan-Wigner image on `N` spin-1/2 sites: `c_j = (∏_{k<j} Z_k) σ⁻_j`,
`c†_j = (∏_{k<j} Z_k) σ⁺_j`. The returned [`PauliDict`](@ref) feeds the full spin-1/2 engine unchanged
([`hamiltonian`](@ref), [`build_liouvillian`](@ref), [`propagate`](@ref)), so a lattice-fermion model
(hopping, Hubbard) runs on the grade-truncated machinery.

"""
function jordan_wigner(op::FermionDict, N::Int)
    out = PauliDict()
    for (lab, c) in op
        L = LadderDict(LADDER_ID => 1.0 + 0im)                     # build the ladder image of this monomial
        for i in _fsites(lab.created)
            L = lop_mult(L, _jw_factor(i, true), N)
        end
        for j in _fsites(lab.annihilated)
            L = lop_mult(L, _jw_factor(j, false), N)
        end
        for (pl, pc) in ladder_to_pauli(L, N)
            _addto!(out, pl, c * pc)
        end
    end
    return out
end

"""
    hopping(N, i, j, t) -> FermionDict

The Hermitian hopping term `t(c†_i c_j + c†_j c_i)` (`i ≠ j`) on `N` sites, a named composer term for a
lattice-fermion [`fermion_hamiltonian`](@ref) (fed through [`jordan_wigner`](@ref) to the spin engine).

"""
function hopping(N::Int, i::Int, j::Int, t::Number)
    i == j && throw(ArgumentError("hopping: sites must differ (got i = j = $i); use a chemical potential for n_i"))
    (1 <= i <= N && 1 <= j <= N) || throw(ArgumentError("hopping: sites must lie in 1:N = 1:$N (got i = $i, j = $j)"))
    bi = one(UInt64) << (i - 1); bj = one(UInt64) << (j - 1)
    return FermionDict(FermionLabel(bi, bj) => ComplexF64(t), FermionLabel(bj, bi) => ComplexF64(t))
end

"""
    density_interaction(N, i, j, U) -> FermionDict

The density-density interaction `U n_i n_j` (`i ≠ j`) on `N` sites, normal-ordered via [`fermion_mult`](@ref)
(the `c†_i c†_j c_j c_i` form with its Jordan-Wigner sign). The Hubbard/`t`-`V` interaction term.

"""
function density_interaction(N::Int, i::Int, j::Int, U::Number)
    i == j && throw(ArgumentError("density_interaction: sites must differ (got i = j = $i); n_i² = n_i is a chemical potential"))
    (1 <= i <= N && 1 <= j <= N) || throw(ArgumentError("density_interaction: sites must lie in 1:N = 1:$N (got i = $i, j = $j)"))
    nn = fop_mult(fnumber(i), fnumber(j), N)
    return FermionDict(k => ComplexF64(U) * v for (k, v) in nn)
end

"""
    fermion_hamiltonian(N; hoppings = [], interactions = [], chemical_potential = 0) -> FermionDict

Assemble a lattice-fermion Hamiltonian from named terms: `hoppings` a list of `(i, j, t)`, `interactions` a
list of `(i, j, U)`, and `chemical_potential` a scalar `μ` or length-`N` vector (the `−μ Σ_i n_i` onsite term).
The all-in-one builder (`xxx_hamiltonian` grammar); map it with [`jordan_wigner`](@ref) to run on the spin
engine. Hand-built `FermionDict` terms also sum through the generic [`hamiltonian`](@ref) composer.

"""
function fermion_hamiltonian(N::Int; hoppings = Tuple{Int,Int,Float64}[],
                             interactions = Tuple{Int,Int,Float64}[], chemical_potential = 0.0)
    H = FermionDict()
    for (i, j, t) in hoppings
        for (k, v) in hopping(N, i, j, t); _addto!(H, k, v); end
    end
    for (i, j, U) in interactions
        for (k, v) in density_interaction(N, i, j, U); _addto!(H, k, v); end
    end
    μ = chemical_potential isa Number ? fill(float(chemical_potential), N) : collect(float.(chemical_potential))
    for i in 1:N
        iszero(μ[i]) || _addto!(H, FermionLabel(one(UInt64) << (i - 1), one(UInt64) << (i - 1)), ComplexF64(-μ[i]))
    end
    return H
end
