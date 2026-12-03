# Dense exact-Fock engine gate (src/fock.jl, absorbed from the former lib/FockDynamics). Covers the dense
# Hilbert-space operators, the matrix-free Lindbladian vs the dense superoperator, steady states / gap /
# warm-start, photon statistics + adaptive cutoff, multi-mode, dense states + their analytic moments
# (cross-checked through the W1 dense_operator render), quadratures/squeezing, Wigner, the U(1)
# coherence-sector reduction, the dense dissipator channels, and the dense pulse sequence.

using RestrictedSpinDynamics
using Test
using LinearAlgebra, SparseArrays

using RestrictedSpinDynamics: FockSpinSpace, dim, nmodes, embed, destroy, create, number,
    sigma_minus, sigma_plus, sigma_excited, sigma_z, collective_minus, collective_plus,
    lindblad_action, liouvillian_dense, steady_state, liouvillian_gap, resize_density, propagate,
    propagate_sequence, expect, number_variance, fano_factor, mandel_q, photon_distribution,
    top_population, reduced_mode, wigner, adaptive_ncut, quadrature, squeezing,
    excitation_numbers, build_sector_liouvillian, steady_state_sector,
    fock_dm, coherent_dm, thermal_dm, squeezed_dm, spin_excited_dm, spin_mixed_dm, fock_spin_state,
    coherent_moment, thermal_moment, fock_moment, squeezed_moment, coherent_moments,
    product_moments, spin_expect_excited, spin_expect_mixed,
    BosonDict, BOSON_ID, bset, sb_number, sb_destroy, moment_expect,
    majorizes, lorenz_curve, reachable_expectation_bound,
    thermomajorizes, thermomajorization_curve, free_energy, athermality, gibbs_state

# a†^p a^q as a dense Fock matrix via the W1 render seam (replaces the former dense(FockLabel,ncut))
_adag_a(p, q, ncut) = dense_operator(BosonDict(bset(BOSON_ID, 1, p, q) => 1.0 + 0im), 1; ncut = ncut)

@testset "fock dense engine" begin

    @testset "bosonic algebra (dense)" begin
        s = FockSpinSpace(6, 0)
        a, ad, n = destroy(s), create(s), number(s)
        @test Matrix(n) ≈ Matrix(ad * a)
        @test diag(Matrix(n)) ≈ ComplexF64.(0:6)
        comm = Matrix(a * ad - ad * a)
        @test comm[1:6, 1:6] ≈ Matrix{ComplexF64}(I, 6, 6)
        @test comm[7, 7] ≈ -6                                   # truncation defect at the top
    end

    @testset "spin operators" begin
        s = FockSpinSpace(1, 2)
        @test Matrix(sigma_plus(s, 1)) ≈ Matrix(sigma_minus(s, 1)')
        @test Matrix(sigma_excited(s, 2)) ≈ Matrix((I(dim(s)) + sigma_z(s, 2)) / 2)
        @test Matrix(collective_minus(s)) ≈ Matrix(sigma_minus(s, 1) + sigma_minus(s, 2))
    end

    @testset "Lindbladian: matrix-free == dense superoperator" begin
        s = FockSpinSpace(4, 1); a, ad = destroy(s), create(s)
        Sm, Sp = collective_minus(s), collective_plus(s)
        g = 0.3
        H = g * (ad * Sm + a * Sp)
        jumps = [(a, 1.0), (sigma_minus(s, 1), 0.1), (sigma_plus(s, 1), 2.0)]
        d = dim(s)
        X = randn(ComplexF64, d, d); ρ = (X + X') / 2; ρ = ρ / tr(ρ)
        @test norm(vec(lindblad_action(H, jumps, ρ)) - liouvillian_dense(H, jumps, d) * vec(ρ)) < 1e-9
        ss = steady_state(s, H, jumps)
        @test ss.resid < 1e-8
        L = liouvillian_dense(H, jumps, d); vals, vecs = eigen(L)
        ρd = reshape(vecs[:, argmin(abs.(vals))], d, d); ρd = (ρd + ρd') / 2; ρd ./= tr(ρd)
        @test norm(Matrix(ss.ρ) - ρd) < 1e-8
        @test expect(s, ss.ρ, ad * a) ≈ real(tr(ad * a * ss.ρ)) > 0
    end

    @testset "propagation decays to the steady state" begin
        s = FockSpinSpace(4, 1); a, ad = destroy(s), create(s)
        H = 0.3 * (ad * collective_minus(s) + a * collective_plus(s))
        jumps = [(a, 1.0), (sigma_minus(s, 1), 0.1), (sigma_plus(s, 1), 2.0)]
        ρ0 = Matrix{ComplexF64}(I, dim(s), dim(s)) / dim(s)
        ss = steady_state(s, H, jumps)
        r = propagate(s, H, jumps, ρ0, 0.0:2.0:20.0; observables = ["n" => ad * a])
        @test length(r.traces["n"]) == length(r.ts)
        @test abs(r.traces["n"][end] - expect(s, ss.ρ, ad * a)) < 1e-2
    end

    @testset "photon statistics + adaptive ncut" begin
        N = 2
        build = s -> begin
            a, ad = destroy(s), create(s)
            H = 0.3 * (ad * collective_minus(s) + a * collective_plus(s))
            jumps = [(a, 1.0)]
            for k in 1:N; push!(jumps, (sigma_plus(s, k), 1.0)); push!(jumps, (sigma_minus(s, k), 0.1)); end
            (H, jumps)
        end
        s = FockSpinSpace(20, N); H, jumps = build(s)
        ρ = steady_state(s, H, jumps).ρ
        P = photon_distribution(s, ρ)
        @test sum(P) ≈ 1 atol = 1e-8
        @test all(P .>= -1e-10)
        @test top_population(s, ρ) ≈ P[end]
        a, ad = destroy(s), create(s); nb = expect(s, ρ, ad * a)
        g2 = real(expect(s, ρ, ad * ad * a * a)) / nb^2
        @test fano_factor(s, ρ) ≈ 1 + nb * (g2 - 1)
        @test mandel_q(s, ρ) ≈ fano_factor(s, ρ) - 1
        r = adaptive_ncut(N, build; ncut0 = 6, tol = 1e-9)
        @test r.converged && r.top_pop < 1e-9
        @test isapprox(r.nbar, nb; rtol = 1e-4) && r.ncut <= 20
    end

    @testset "warm start + Liouvillian gap + resize" begin
        N = 1; s = FockSpinSpace(10, N); a, ad = destroy(s), create(s)
        H = 0.25 * (ad * collective_minus(s) + a * collective_plus(s))
        jumps = [(a, 1.0), (sigma_plus(s, 1), 0.5), (sigma_minus(s, 1), 0.1)]
        cold = steady_state(s, H, jumps; howmany = 2)
        @test cold.resid < 1e-8 && cold.gap > 0 && isfinite(cold.gap)
        warm = steady_state(s, H, jumps; ρ0 = cold.ρ)
        @test norm(Matrix(warm.ρ) - Matrix(cold.ρ)) < 1e-7
        @test isapprox(liouvillian_gap(s, H, jumps), cold.gap; rtol = 1e-4)
        big = resize_density(cold.ρ, N, 10, 16)
        @test size(big, 1) == 17 * 2^N && isapprox(tr(big), 1; atol = 1e-8)
        @test norm(Matrix(resize_density(big, N, 16, 10)) - Matrix(cold.ρ)) < 1e-8
    end

    @testset "multi-mode Fock space" begin
        s = FockSpinSpace([4, 6], 1)
        @test nmodes(s) == 2 && dim(s) == 5 * 7 * 2
        a1, a2 = destroy(s, 1), destroy(s, 2)
        @test iszero(Matrix(a1 * a2 - a2 * a1))
        Ntot = number(s, 1) + number(s, 2); Hbs = a1' * a2 + a2' * a1
        @test norm(Matrix(Hbs * Ntot - Ntot * Hbs)) < 1e-12
        nc, ε1, ε2, κ = 12, 0.6, 0.9, 1.0
        s2 = FockSpinSpace([nc, nc], 0); b1, b2 = destroy(s2, 1), destroy(s2, 2)
        ss2 = steady_state(s2, ε1 * (b1' + b1) + ε2 * (b2' + b2), [(b1, κ), (b2, κ)])
        sref = FockSpinSpace(nc, 0); c = destroy(sref)
        r1 = steady_state(sref, ε1 * (c' + c), [(c, κ)]); r2 = steady_state(sref, ε2 * (c' + c), [(c, κ)])
        @test expect(s2, ss2.ρ, number(s2, 1)) ≈ expect(sref, r1.ρ, c' * c) rtol = 1e-4
        @test expect(s2, ss2.ρ, number(s2, 2)) ≈ expect(sref, r2.ρ, c' * c) rtol = 1e-4
    end

    @testset "dense states + analytic moments (via dense_operator render)" begin
        ncut = 24; s0 = FockSpinSpace(ncut, 0); α = 1.2
        for ρ in (fock_dm(ncut, 3), coherent_dm(ncut, α), thermal_dm(ncut, 0.8), squeezed_dm(ncut, 0.5))
            @test tr(ρ) ≈ 1 atol = 1e-8
            @test ρ ≈ ρ'
            @test minimum(real, eigvals(Hermitian(Matrix(ρ)))) > -1e-9
        end
        @test expect(s0, coherent_dm(ncut, α), create(s0) * destroy(s0)) ≈ abs2(α) atol = 1e-6
        @test fano_factor(s0, coherent_dm(ncut, α)) ≈ 1 atol = 1e-4
        @test fano_factor(s0, thermal_dm(ncut, 0.8)) ≈ 1.8 atol = 1e-4
        @test number_variance(s0, fock_dm(ncut, 3)) ≈ 0 atol = 1e-9
        # analytic moments == tr(a†^p a^q ρ) with a†^p a^q from the W1 render seam
        for (p, q) in ((0, 1), (1, 1), (0, 2), (2, 2))
            @test coherent_moment(α, p, q) ≈ tr(_adag_a(p, q, ncut) * coherent_dm(ncut, α)) atol = 1e-6
        end
        @test thermal_moment(0.8, 1, 1) ≈ tr(_adag_a(1, 1, ncut) * thermal_dm(ncut, 0.8)) atol = 1e-6
        @test fock_moment(3, 2, 2) ≈ tr(_adag_a(2, 2, ncut) * fock_dm(ncut, 3)) atol = 1e-9
        for ξ in (0.5, 0.4 + 0.3im), (p, q) in ((1, 1), (0, 2), (2, 0), (2, 2), (1, 3))
            @test squeezed_moment(ξ, p, q) ≈ tr(_adag_a(p, q, ncut) * squeezed_dm(ncut, ξ)) atol = 1e-6
        end
    end

    @testset "product_moments seeds the moment hierarchy (coherent/thermal/squeezed)" begin
        b = restricted_basis(1, 2; spinboson = true, nmode = 1); α = 1.3 + 0.4im
        mc = product_moments(b; boson = coherent_moments(α), spin = spin_expect_mixed())
        @test moment_expect(b, mc, sb_number(1)) ≈ abs2(α) atol = 1e-9
        @test moment_expect(b, mc, sb_destroy(1)) ≈ α atol = 1e-9
        # excited spin factor: ⟨a†a⟩ unchanged (boson ⊗ excited)
        me = product_moments(b; boson = coherent_moments(α), spin = spin_expect_excited())
        @test moment_expect(b, me, sb_number(1)) ≈ abs2(α) atol = 1e-9
    end

    @testset "quadratures + squeezing (dense)" begin
        ncut = 30; s = FockSpinSpace(ncut, 0)
        X = Matrix(quadrature(s, 0.0)); P = Matrix(quadrature(s, π / 2)); bnd = 1:(ncut - 2)
        @test (X * P - P * X)[bnd, bnd] ≈ Matrix(im * I(ncut + 1))[bnd, bnd]
        sq0 = squeezing(s, coherent_dm(ncut, 0.8))
        @test sq0.var_min ≈ 0.5 atol = 1e-4
        @test sq0.dB ≈ 0 atol = 1e-3
        @test !sq0.squeezed
        r = 0.6; sq = squeezing(s, squeezed_dm(ncut, r))
        @test sq.squeezed
        @test sq.var_min ≈ 0.5 * exp(-2r) rtol = 1e-3
        @test sq.dB ≈ 8.6859 * r rtol = 1e-2
    end

    @testset "Wigner / phase space" begin
        nc = 30; res = range(-2.5, 2.5; length = 25); ims = range(-2.5, 2.5; length = 25)
        dA = step(res) * step(ims)
        Wv = wigner(fock_dm(nc, 0), res, ims)
        @test isapprox(sum(Wv) * dA, 1; rtol = 2e-2)
        @test isapprox(Wv[13, 13], 2 / π; rtol = 1e-2)
        @test minimum(Wv) > -1e-6
        W1 = wigner(fock_dm(nc, 1), res, ims)
        @test W1[13, 13] < 0                                        # Fock |1> negativity
        @test isapprox(sum(W1) * dA, 1; rtol = 2e-2)
        s = FockSpinSpace(nc, 1)
        @test reduced_mode(s, fock_spin_state(s, coherent_dm(nc, 0.7), spin_mixed_dm(1))) ≈ coherent_dm(nc, 0.7)
    end

    @testset "U(1) coherence-sector steady state" begin
        N = 2; ncut = 8; s = FockSpinSpace(ncut, N); a, ad = destroy(s), create(s)
        Sm, Sp = collective_minus(s), collective_plus(s)
        Htc = 0.3 * (ad * Sm + a * Sp)                              # Tavis-Cummings (RWA): conserves N_exc
        jd = [(a, 1.0), (sigma_minus(s, 1), 0.1), (sigma_plus(s, 1), 2.0)]
        exc = excitation_numbers(s)
        @test exc[1] == N && minimum(exc) == 0 && maximum(exc) == ncut + N
        full = steady_state(s, Htc, jd); sec = steady_state_sector(s, Htc, jd)
        @test sec.leak < 1e-6 && sec.dim_sector < dim(s)^2
        @test norm(Matrix(sec.ρ) - Matrix(full.ρ)) < 1e-7
        Hcr = Htc + 0.3 * (ad * Sp + a * Sm)                        # counter-rotating: breaks weak U(1)
        @test build_sector_liouvillian(s, Hcr, jd).leak > 1e-3
    end

    @testset "dense thermal / dephasing channels (inline jumps)" begin
        ncut = 40; s = FockSpinSpace(ncut, 0); nbar = 1.5
        thermal = [(destroy(s), 1.0 * (nbar + 1)), (create(s), 1.0 * nbar)]    # L = a: κ(n̄+1); L = a†: κ n̄
        ss = steady_state(s, spzeros(ComplexF64, ncut + 1, ncut + 1), thermal)
        @test expect(s, ss.ρ, create(s) * destroy(s)) ≈ nbar rtol = 1e-3     # detailed balance → n̄
        @test fano_factor(s, ss.ρ) ≈ 1 + nbar rtol = 1e-2
        sd = FockSpinSpace(12, 0); a, ad = destroy(sd), create(sd)
        r = propagate(sd, spzeros(ComplexF64, 13, 13), [(ad * a, 1.0)],       # pure dephasing L = a†a
                      coherent_dm(12, 1.0), [0.0, 12.0]; observables = ["n" => ad * a])
        @test r.traces["n"][end] ≈ expect(sd, coherent_dm(12, 1.0), ad * a) rtol = 1e-6   # ⟨n⟩ conserved
        @test abs(tr(a * r.final)) < 1e-2                                                 # ⟨a⟩ dephased away
    end

    @testset "pulse sequence (dense)" begin
        s = FockSpinSpace(6, 1); a, ad = destroy(s), create(s)
        H1 = 0.3 * (ad * collective_minus(s) + a * collective_plus(s)); j1 = [(a, 1.0), (sigma_plus(s, 1), 0.5)]
        H2 = 0.1 * (ad * a); j2 = [(a, 0.8)]
        ρ0 = Matrix{ComplexF64}(I, dim(s), dim(s)) / dim(s)
        r0 = propagate(s, H1, j1, ρ0, [0.0, 2.0]).final
        @test propagate_sequence(s, [(H1, j1, 2.0)], ρ0).final ≈ r0
        step1 = propagate(s, H1, j1, ρ0, [0.0, 1.0]).final
        step2 = propagate(s, H2, j2, step1, [0.0, 1.5]).final
        @test propagate_sequence(s, [(H1, j1, 1.0), (H2, j2, 1.5)], ρ0).final ≈ step2
        r = propagate_sequence(s, [(H1, j1, 1.0), (H2, j2, 1.0)], ρ0; observables = ["n" => ad * a], samples = 3)
        @test length(r.traces["n"]) == 7 && length(r.ts) == 7
    end

    @testset "symbolic-first engine (dict H/jumps/observable rendered internally)" begin
        s = FockSpinSpace(8, 1)
        # symbolic build: the public v1.0.0 workflow (no bare matrix operators)
        Hs = spinboson_hamiltonian(1; detuning = 0.2, tc_coupling = 0.3)
        js = spinboson_relaxation(1; cavity_loss = 1.0, spin_pump = 0.4, spin_decay = 0.1)
        sym = steady_state(s, Hs, js)
        # equivalent matrix build via the internal kernel - must give the SAME stationary state (validates that
        # the dense_operator(::SpinBosonDict, s) render matches the engine's sigma_*/destroy convention)
        a, ad = destroy(s), create(s); Sm, Sp = collective_minus(s), collective_plus(s)
        Hm = 0.2 * ad * a + 0.3 * (ad * Sm + a * Sp)
        jm = [(a, 1.0), (sigma_plus(s, 1), 0.4), (sigma_minus(s, 1), 0.1)]
        mat = steady_state(s, Hm, jm)
        @test sym.ρ ≈ mat.ρ rtol = 1e-5
        @test expect(s, sym.ρ, bnumber(1)) ≈ expect(s, sym.ρ, ad * a) rtol = 1e-9   # symbolic vs matrix observable
        # propagate also accepts symbolic H/jumps/observables
        ρ0 = coherent_dm(8, 0.0)  # vacuum ⊗ (spin set below via fock_spin_state)
        ρ0 = fock_spin_state(s, coherent_dm(8, 0.0), spin_mixed_dm(1))
        pr = propagate(s, Hs, js, ρ0, [0.0, 5.0]; observables = ["n" => bnumber(1)])
        @test pr.traces["n"][end] ≈ expect(s, pr.final, bnumber(1)) rtol = 1e-6
    end

    @testset "majorization monotonicity under a unital channel" begin
        # Majorization is the spectrum-level mixedness order on the dense companion. A unital
        # dissipator drives the state monotonically DOWN it toward maximally mixed; a coherent map
        # preserves the spectrum (majorization-equal, the unitary orbit); a non-unital channel breaks
        # the monotone descent. The gate is stronger than any single-entropy check because it pins
        # every Schur-concave function at once.
        s = FockSpinSpace(0, 2)                          # 1-dim mode x 2 spins -> a clean 4-level space
        d = dim(s); @test d == 4
        X = ComplexF64[0 1; 1 0]; Y = ComplexF64[0 -im; im 0]; Z = ComplexF64[1 0; 0 -1]
        sm = ComplexF64[0 0; 1 0]                        # σ⁻: excited (index 1) -> ground, a non-unital jump
        emb(P, p) = Matrix{ComplexF64}(embed(s, P, p))
        march(H, jumps, ρ0, dt, n) = begin
            ρs = [Matrix{ComplexF64}(ρ0)]
            for _ in 1:n; push!(ρs, propagate(s, H, jumps, ρs[end], [0.0, dt]).final); end
            ρs
        end
        vn(ρ) = (λ = real.(eigvals(Hermitian((ρ + ρ') / 2)));
                 -sum(x -> x > 1e-12 ? x * log(x) : 0.0, λ))   # von Neumann entropy (independent cross-check)
        none = Tuple{Matrix{ComplexF64},Float64}[]

        # Unital: per-site depolarizing (Hermitian jumps -> [L,L†]=0) plus a coherent part (also unital).
        depol = [(emb(P, 1 + k), 0.5) for k in 1:2 for P in (X, Y, Z)]
        H = 0.8 * emb(Z, 2) + 0.5 * emb(X, 3)
        ψ = normalize(ComplexF64[1, 0.5, 0.3, 0.2]); ρ0 = ψ * ψ'   # a pure, structured start: spectrum (1,0,0,0)
        ρs = march(H, depol, ρ0, 0.35, 12)

        # Monotone descent: each state majorizes the next (ρ(t) ≻ ρ(t+dt)), strictly at the first step.
        @test all(majorizes(ρs[k], ρs[k + 1]) for k in 1:length(ρs) - 1)
        @test majorizes(ρs[1], ρs[2]) && !majorizes(ρs[2], ρs[1])      # moved down, not isospectral
        # Consistency with Schur-concavity: the von Neumann entropy rises monotonically.
        Ss = vn.(ρs)
        @test all(Ss[k] <= Ss[k + 1] + 1e-9 for k in 1:length(Ss) - 1)
        @test Ss[end] ≈ log(d) atol = 1e-3                            # saturates at the maximally mixed value
        # Fixed point is maximally mixed: a flat Lorenz curve k/d.
        @test ρs[end] ≈ Matrix{ComplexF64}(I, d, d) / d atol = 1e-3
        @test lorenz_curve(ρs[end]) ≈ (1:d) ./ d atol = 1e-3

        # Coherent only: the spectrum is invariant, so each state and the start majorize each other
        # (the unitary orbit is the majorization-equal shell). Start from a genuinely mixed,
        # nondegenerate state so this is not trivially true for a pure state.
        ρmix = ρs[2]
        @test (1 - real(tr(ρmix^2))) > 1e-2                            # genuinely mixed
        ρc = march(H, none, ρmix, 0.3, 4)
        @test all(majorizes(ρc[k], ρmix) && majorizes(ρmix, ρc[k]) for k in eachindex(ρc))

        # Non-unital: amplitude damping from the maximally mixed state purifies toward |gg>, so the
        # descent reverses. The unital monotone fails and majorizes detects it (later ≻ earlier).
        damp = [(emb(sm, 1 + k), 0.6) for k in 1:2]
        ρd = march(zeros(ComplexF64, d, d), damp, Matrix{ComplexF64}(I, d, d) / d, 0.3, 6)
        @test !majorizes(ρd[1], ρd[2])
        @test majorizes(ρd[2], ρd[1])
    end

    @testset "reachability ceiling: Σλ↓·μ↓ over the majorization cone" begin
        # The a-priori bound on ⟨O⟩ reachable from ρ0 under coherent control + unital noise. Built on
        # genuinely positive-semidefinite states (a grade-truncated linear-regime state need not be PSD).
        d = 6
        # fixed (RNG-free) unitaries from the matrix exponential of fixed Hermitians
        herm(s) = (A = ComplexF64[cos(s * i + 2 * j) + im * sin(i - s * j) for i in 1:d, j in 1:d]; (A + A') / 2)
        Uof(s) = exp(im * herm(s))
        Λ = ComplexF64[0.30, 0.25, 0.20, 0.13, 0.08, 0.04]          # a nondegenerate PSD spectrum, trace 1
        ρ0 = Uof(0.7) * Diagonal(Λ) * Uof(0.7)'
        O = (M = Uof(1.3) * Diagonal(ComplexF64[2, 1, 0, 0, -1, -2]) * Uof(1.3)'; (M + M') / 2)
        @test minimum(real, eigvals(Hermitian((ρ0 + ρ0') / 2))) > 0  # ρ0 is a valid density matrix
        bmax = reachable_expectation_bound(ρ0, O)
        bmin = reachable_expectation_bound(ρ0, O; direction = :min)
        @test bmax > bmin

        # the explicit sorted-alignment unitary attains the ceiling, the anti-sorted one the floor
        Fr = eigen(Hermitian((ρ0 + ρ0') / 2)); Fo = eigen(Hermitian(O))
        pr = sortperm(Fr.values; rev = true); po = sortperm(Fo.values; rev = true)
        Umax = Fo.vectors[:, po] * Fr.vectors[:, pr]'               # ρ0's k-th eigvec -> O's k-th
        Umin = Fo.vectors[:, reverse(po)] * Fr.vectors[:, pr]'
        @test real(tr(O * Umax * ρ0 * Umax')) ≈ bmax atol = 1e-10
        @test real(tr(O * Umin * ρ0 * Umin')) ≈ bmin atol = 1e-10

        # no unitary leaves [floor, ceiling]; a unital-channel image stays inside AND is majorized by ρ0
        for s in range(0.2, 3.0; length = 25)
            v = real(tr(O * Uof(s) * ρ0 * Uof(s)'))
            @test bmin - 1e-9 <= v <= bmax + 1e-9
        end
        σ = sum(Uof(s) * ρ0 * Uof(s)' for s in range(0.1, 2.5; length = 12)) / 12   # unital image
        @test majorizes(ρ0, σ)
        @test bmin - 1e-9 <= real(tr(O * σ)) <= bmax + 1e-9

        # analytic anchors: a pure state reaches O's spectral extremes; the maximally mixed state reaches Tr(O)/d
        ψ = normalize(ComplexF64[1, -1, 2, 0.5, -0.3, 0.8])
        @test reachable_expectation_bound(ψ * ψ', O) ≈ maximum(real, eigvals(Hermitian(O))) atol = 1e-10
        @test reachable_expectation_bound(ψ * ψ', O; direction = :min) ≈ minimum(real, eigvals(Hermitian(O))) atol = 1e-10
        @test reachable_expectation_bound(Matrix{ComplexF64}(I, d, d) / d, O) ≈ real(tr(O)) / d atol = 1e-10

        # the restricted-basis convenience renders (c0, O) to the dense path and agrees with it (the two
        # code paths build the same ρ0, so the identity holds regardless of the state's PSD-ness)
        b = restricted_basis(3, 3)
        Oz = spin_op(3, 1, :z)
        c0 = state(b, polarized(3, :z))
        ρc = dense_operator(PauliDict(p => c0[i] for (i, p) in enumerate(b.labels)), 3)
        @test reachable_expectation_bound(b, c0, Oz) ≈ reachable_expectation_bound(ρc, dense_operator(PauliDict(Oz), 3)) atol = 1e-10
    end

    @testset "thermomajorization: Gibbs-rescaled cone + free-energy second law" begin
        # The non-unital generalization: the free operations are Gibbs-preserving maps with fixed point γ.
        # Energy-diagonal states so the treatment is exact (no energy coherences).
        d = 6
        H = Matrix{ComplexF64}(Diagonal(Float64[0.0, 1.0, 1.7, 2.5, 3.1, 4.0]))   # nondegenerate energies
        β = 1.3
        ρ = Matrix{ComplexF64}(Diagonal(Float64[0.40, 0.25, 0.15, 0.10, 0.06, 0.04]))
        τ = Matrix{ComplexF64}(Diagonal(Float64[0.30, 0.28, 0.18, 0.12, 0.08, 0.04]))
        γ = gibbs_state(H, β)
        @test isapprox(tr(γ), 1; atol = 1e-12) && norm(γ - γ') < 1e-12

        # β → 0 (infinite temperature) recovers ordinary majorization, and the curve reduces to lorenz_curve
        for (a, b) in ((ρ, τ), (τ, ρ), (ρ, γ))
            @test thermomajorizes(a, b, H, 1e-10) == majorizes(a, b)
        end
        @test thermomajorization_curve(ρ, H, 1e-10).y[2:end] ≈ lorenz_curve(ρ)   # same cumulative sorted populations

        # the Gibbs state is the bottom of the order; athermality is nonnegative and vanishes only there
        @test thermomajorizes(ρ, γ, H, β)
        @test !thermomajorizes(γ, ρ, H, β)
        @test athermality(γ, H, β) < 1e-10
        @test athermality(ρ, H, β) > 1e-6

        # a thermal operation (partial thermalization toward γ, a Gibbs-preserving map) respects the order
        # and drives every monotone down: athermality falls, free energy falls toward F(γ).
        for λ in (0.3, 0.7)
            σ = (1 - λ) * ρ + λ * γ
            @test thermomajorizes(ρ, σ, H, β)
            @test athermality(σ, H, β) <= athermality(ρ, H, β) + 1e-12
            @test free_energy(ρ, H, β) >= free_energy(σ, H, β) >= free_energy(γ, H, β) - 1e-9
        end

        # the free-energy / relative-entropy identity F(ρ) − F(γ) = T·D(ρ‖γ)
        @test free_energy(ρ, H, β) - free_energy(γ, H, β) ≈ athermality(ρ, H, β) / β atol = 1e-9
    end

    @testset "hyperpolarization: transfer ceiling + athermality resource" begin
        # True-hyperpolarization checks on genuine PSD spin states (`polarized(1:N, ...)`, full grades).
        N = 3; b = restricted_basis(N, N)

        # A source-polarized state: spin 1 fully z-polarized, the rest mixed (a SABRE/PHIP source analogue).
        c0 = state(b, polarized(1, :z; m = 0.5))
        @test isapprox(real(expect(b, c0, spin_op(N, 1, :z))), 0.5; atol = 1e-9)
        @test isapprox(real(expect(b, c0, spin_op(N, N, :z))), 0.0; atol = 1e-9)
        # coherent control can transfer ALL of the source polarization to the target spin (a SWAP), and no
        # more: the reachability ceiling equals the source polarization. This is the pulse-sequence transfer wall.
        @test reachable_expectation_bound(b, c0, spin_op(N, N, :z)) ≈ 0.5 atol = 1e-9
        @test reachable_expectation_bound(b, c0, spin_op(N, N, :z); direction = :min) ≈ -0.5 atol = 1e-9

        # A genuinely hyperpolarized product (all spins strongly z-polarized) is a large-athermality resource
        # relative to the lab-thermal (Gibbs) state, and sits above it in the thermomajorization order. The
        # Zeeman Hamiltonian is energy-diagonal in z, so the energy-incoherent treatment is exact here.
        β = 2.0
        Hz = hamiltonian(zeeman(N, [1.0, 1.0, 1.0]))
        Hzd = dense_operator(PauliDict(Hz), N)
        chp   = state(b, polarized(1:N, :z; m = 0.45))     # strongly hyperpolarized
        cweak = state(b, polarized(1:N, :z; m = 0.03))     # near-thermal (weak polarization)
        ρhp = dense_operator(PauliDict(p => chp[i] for (i, p) in enumerate(b.labels)), N)
        γ   = gibbs_state(Hzd, β)
        @test athermality(ρhp, Hzd, β) > athermality(dense_operator(PauliDict(p => cweak[i] for (i, p) in enumerate(b.labels)), N), Hzd, β) > 0
        @test thermomajorizes(ρhp, γ, Hzd, β)              # the resource sits above the thermal state
        @test free_energy(ρhp, Hzd, β) > free_energy(γ, Hzd, β)

        # the restricted-basis conveniences agree with the dense path
        @test athermality(b, chp, PauliDict(Hz), β) ≈ athermality(ρhp, Hzd, β) atol = 1e-10
        @test free_energy(b, chp, PauliDict(Hz), β) ≈ free_energy(ρhp, Hzd, β) atol = 1e-10
        @test thermomajorizes(b, chp, cweak, PauliDict(Hz), β) == thermomajorizes(ρhp, dense_operator(PauliDict(p => cweak[i] for (i, p) in enumerate(b.labels)), N), Hzd, β)
    end
end
