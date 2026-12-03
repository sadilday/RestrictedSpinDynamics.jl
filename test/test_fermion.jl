# Fermionic Jordan-Wigner layer gate (src/basis/fermion.jl): the anticommuting c/c† algebra (CAR relations,
# Pauli exclusion), the Jordan-Wigner homomorphism onto Pauli strings, and the headline FREE-FERMION exactness
# gate - a tight-binding chain's many-body spectrum (sums of the analytic single-particle energies) reproduced
# by the dense JW-mapped Hamiltonian. The fermionic analogue of the AA'X exact gate.

using RestrictedSpinDynamics
using Test
using LinearAlgebra

const RSD = RestrictedSpinDynamics

# empty-dict test: a dict is "zero" if all coefficients are ~0
_fzero(d; atol = 1e-12) = all(abs(v) < atol for v in values(d))
# equality by magnitude: `mergewith(-, a, b)` gives a[k]-b[k] on shared keys and ±value on singletons, so the
# magnitude check detects a == b regardless of the singleton sign
_fmatch(a, b; atol = 1e-12) = _fzero(mergewith(-, a, b); atol = atol)

@testset "fermion Jordan-Wigner layer" begin
    @testset "canonical anticommutation relations (CAR)" begin
        # {c_i, c†_i} = 1
        aa = RSD.fop_mult(fdestroy(1), fcreate(1), 2)
        for (r, c) in RSD.fop_mult(fcreate(1), fdestroy(1), 2); RSD._addto!(aa, r, c); end
        @test _fmatch(aa, Dict(FERMION_ID => 1.0 + 0im))
        # {c_1, c†_2} = 0  (different sites)
        ab = RSD.fop_mult(fdestroy(1), fcreate(2), 2)
        for (r, c) in RSD.fop_mult(fcreate(2), fdestroy(1), 2); RSD._addto!(ab, r, c); end
        @test _fzero(ab)
        # {c_1, c_2} = 0
        cc = RSD.fop_mult(fdestroy(1), fdestroy(2), 2)
        for (r, c) in RSD.fop_mult(fdestroy(2), fdestroy(1), 2); RSD._addto!(cc, r, c); end
        @test _fzero(cc)
    end

    @testset "Pauli exclusion and number idempotence" begin
        @test _fzero(RSD.fop_mult(fcreate(1), fcreate(1), 1))     # c†c† = 0
        @test _fzero(RSD.fop_mult(fdestroy(1), fdestroy(1), 1))   # cc = 0
        @test _fmatch(RSD.fop_mult(fnumber(1), fnumber(1), 1), fnumber(1))   # n² = n
        @test fgrade(FermionLabel(0b11, 0b01)) == 3 && fweight(FermionLabel(0b11, 0b01)) == 1
    end

    @testset "dagger involution" begin
        A = RSD.fop_mult(fcreate(1), fdestroy(2), 2)              # c†_1 c_2
        @test _fmatch(RSD.fop_dag(A), RSD.fop_mult(fcreate(2), fdestroy(1), 2))   # (c†_1 c_2)† = c†_2 c_1
        @test _fmatch(RSD.fop_dag(RSD.fop_dag(A)), A)
    end

    @testset "Jordan-Wigner is an algebra homomorphism" begin
        N = 3
        A = RSD.fop_mult(fcreate(1), fdestroy(3), N)             # c†_1 c_3 (crosses a Z-string)
        B = fnumber(2)
        lhs = jordan_wigner(RSD.fop_mult(A, B, N), N)
        rhs = RSD.op_mult(jordan_wigner(A, N), jordan_wigner(B, N), N)
        @test _fzero(mergewith(-, lhs, rhs))                                  # JW(A·B) = JW(A)·JW(B)
        # n_i maps to the projector (I - Z_i)/2 or (I + Z_i)/2 - at any rate a diagonal 0/1 matrix
        nmat = real(diag(dense_operator(fnumber(2), N)))
        @test all(x -> isapprox(x, 0.0; atol = 1e-9) || isapprox(x, 1.0; atol = 1e-9), nmat)
        @test sum(nmat) ≈ 2^(N - 1)                              # site 2 occupied in half the basis states
    end

    @testset "FREE-FERMION exactness gate: tight-binding chain spectrum" begin
        # H = -t Σ (c†_i c_{i+1} + h.c.) on an open N-chain. Single-particle energies ε_k = -2t cos(kπ/(N+1)),
        # many-body spectrum = all subset sums. The dense JW-mapped H must reproduce it exactly.
        N, t = 5, 1.0
        H = fermion_hamiltonian(N; hoppings = [(i, i + 1, -t) for i in 1:N-1])
        Hmat = Matrix(dense_operator(jordan_wigner(H, N), N))
        @test Hmat ≈ Hmat'                                        # Hermitian
        got = sort(real(eigvals(Hermitian(Hmat))))
        ε = [-2t * cos(k * π / (N + 1)) for k in 1:N]            # analytic single-particle energies
        want = sort([sum(ε[k] for k in 1:N if (occ >> (k - 1)) & 1 == 1; init = 0.0) for occ in 0:(2^N - 1)])
        @test got ≈ want atol = 1e-8                              # exact free-fermion many-body spectrum
    end

    @testset "hamiltonian composer + density interaction" begin
        N = 2
        H = hamiltonian(hopping(N, 1, 2, 1.0), density_interaction(N, 1, 2, 4.0))   # FermionDict via the one composer
        @test H isa FermionDict
        # U n_1 n_2 is diagonal with eigenvalue U only on the doubly-occupied state
        D = real(diag(dense_operator(density_interaction(N, 1, 2, 4.0), N)))
        @test count(x -> isapprox(x, 4.0; atol = 1e-9), D) == 1   # exactly |11>
        @test count(x -> abs(x) < 1e-9, D) == 3
    end

    @testset "fermion_hamiltonian interactions + chemical potential" begin
        N = 2
        # H = -t(c†_1 c_2 + h.c.) + U n_1 n_2 - μ(n_1 + n_2): exercises all three kwargs together
        t, U, μ = 1.0, 4.0, 0.5
        H = fermion_hamiltonian(N; hoppings = [(1, 2, -t)], interactions = [(1, 2, U)],
                                chemical_potential = μ)
        @test H isa FermionDict
        Hmat = Matrix(dense_operator(jordan_wigner(H, N), N))
        @test Hmat ≈ Hmat'                                         # Hermitian
        # Diagonal entries in occupation basis: |00>=0, |01>/|10>=-μ, |11>=U-2μ (hopping is off-diagonal)
        diagvals = sort(real(diag(Hmat)))
        @test diagvals ≈ sort([0.0, -μ, -μ, U - 2μ]) atol = 1e-9
    end
end
