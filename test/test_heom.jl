# HEOM submodule gate (src/heom/): the hierarchical equations of motion for a spin system coupled to a bosonic
# bath. The headline gate is the EXACT pseudomode equivalence - a single-Lorentzian bath run through HEOM must
# reproduce, to machine precision, the dense exact-Fock solve of the same spin coupled to ONE Lindblad-damped
# harmonic mode (Garraway pseudomode). An equivalence, not an approximation, so it holds at matched truncation
# across all coupling axes and bath detunings. Plus algebra units for the one-sided superoperators, the bath
# decomposition, and the hierarchy bookkeeping.

using RestrictedSpinDynamics
using RestrictedSpinDynamics: op_mult, lookup
using Test
using LinearAlgebra

const RSD = RestrictedSpinDynamics

# dense-Fock pseudomode reference: 1 spin coupled to one Lindblad-damped mode (Ω, κ) via g·Q(a+a†), observe Iz
function _pseudomode_Iz(Ω, g, κ, ncut, Qp, Hs, Oz, ts)
    s   = RSD.FockSpinSpace(ncut, 1)
    Qd  = RSD.embed(s, dense_operator(Qp, 1), 2)                 # system op at the spin factor (pos nmodes+1)
    HS  = RSD.embed(s, dense_operator(Hs, 1), 2)
    a   = RSD.destroy(s); ad = RSD.create(s)
    H   = HS .+ Ω .* RSD.number(s) .+ g .* Qd * (a .+ ad)
    Ozd = RSD.embed(s, dense_operator(Oz, 1), 2)
    ρ0  = zeros(ComplexF64, RSD.dim(s), RSD.dim(s)); ρ0[1, 1] = 1.0   # |vacuum, excited⟩
    real.(RSD.propagate(s, H, [(a, κ)], ρ0, ts; observables = ["Iz" => Ozd]).traces["Iz"])
end

function _heom_Iz(Ω, g, κ, tier, Qp, Hs, Oz, ts)
    basis = restricted_basis(1, 1)
    bath  = LorentzianBath(coupling = g, frequency = Ω, damping = κ)
    gen   = heom_generator(basis, Hs, Qp, bath; tier = tier)
    heom_propagate(gen, state(basis, polarized(1, :z)), ts; observables = ["Iz" => Oz]).traces["Iz"]
end

@testset "HEOM (hierarchical equations of motion)" begin
    Hs = hamiltonian(zeeman(1, [1.0]))          # (ω0/2) σz
    Oz = spin_op(1, 1, :z)                       # Iz
    ts = collect(0.0:0.25:10.0)

    @testset "exact pseudomode gate: HEOM == damped-mode dense Fock" begin
        # equivalence holds for every coupling axis and detuning, to machine precision at matched truncation
        for (Ω, Q) in [(0.0, spin_op(1, 1, :x)),   # resonant, transverse: one real exponential
                       (0.8, spin_op(1, 1, :x)),   # detuned: conjugate-pair complex exponentials
                       (1.5, spin_op(1, 1, :z)),   # pure-dephasing coupling
                       (0.5, spin_op(1, 1, :y)),
                       (-1.2, spin_op(1, 1, :x))]  # negative detuning
            tF = _pseudomode_Iz(Ω, 0.35, 1.0, 12, Q, Hs, Oz, ts)
            tH = _heom_Iz(Ω, 0.35, 1.0, 12, Q, Hs, Oz, ts)
            @test maximum(abs, tF .- tH) < 1e-9
        end
    end

    @testset "matched-truncation equivalence is tier-exact" begin
        # HEOM tier L ⟷ pseudomode Fock cutoff L: agreement is already machine-precision at small L, not just
        # asymptotically. Check a strong-coupling case at two matched truncations.
        for L in (6, 10)
            tF = _pseudomode_Iz(0.8, 0.6, 1.0, L, spin_op(1, 1, :x), Hs, Oz, ts)
            tH = _heom_Iz(0.8, 0.6, 1.0, L, spin_op(1, 1, :x), Hs, Oz, ts)
            @test maximum(abs, tF .- tH) < 1e-8
        end
    end

    @testset "one-sided superoperators: left_super / right_super" begin
        N = 2
        basis = restricted_basis(N, N)
        Q = hamiltonian(zeeman(N, [1.0, 0.3]), jcoupling(N, 1, 2, 0.7))
        ρ = hamiltonian(zeeman(N, [0.4, 0.6]))
        cvec(d) = (c = zeros(ComplexF64, length(basis)); for (p, v) in d; i = lookup(basis, p); i == 0 || (c[i] += v); end; c)
        cρ = cvec(ρ)
        @test maximum(abs, left_super(basis, Q) * cρ  .- cvec(op_mult(Q, ρ, N))) < 1e-12   # Q·ρ
        @test maximum(abs, right_super(basis, Q) * cρ .- cvec(op_mult(ρ, Q, N))) < 1e-12   # ρ·Q
        # Φ = [Q,·] = left - right = im·commutator_super (which is -i[Q,·])
        Φ = left_super(basis, Q) - right_super(basis, Q)
        @test maximum(abs, Matrix(Φ) .- im .* Matrix(commutator_super(basis, Q; check_sector = false))) < 1e-12
    end

    @testset "bath decomposition reproduces the analytic correlation" begin
        g, κ, Ω = 0.5, 1.3, 0.0
        d0 = RSD.decompose(LorentzianBath(coupling = g, frequency = Ω, damping = κ))
        @test length(d0.nu) == 1                                  # resonant: one real axis
        @test d0.nu[1] ≈ κ / 2
        @test d0.cp[1] ≈ g^2 && d0.cm[1] ≈ g^2
        # forward correlation C(t) = Σ cp_k e^{-ν_k t} matches g² e^{-κt/2}
        Cana(t) = g^2 * exp(-κ / 2 * t)
        Cdec(t) = sum(d0.cp[k] * exp(-d0.nu[k] * t) for k in eachindex(d0.nu))
        @test all(abs(Cdec(t) - Cana(t)) < 1e-12 for t in 0:0.5:5)

        dΩ = RSD.decompose(LorentzianBath(coupling = g, frequency = 0.9, damping = κ))
        @test length(dΩ.nu) == 2                                  # detuned: conjugate pair
        @test dΩ.nu[1] ≈ κ / 2 + im * 0.9 && dΩ.nu[2] ≈ κ / 2 - im * 0.9
        CΩ(t) = sum(dΩ.cp[k] * exp(-dΩ.nu[k] * t) for k in eachindex(dΩ.nu))
        @test all(abs(CΩ(t) - g^2 * exp(-(κ / 2 + im * 0.9) * t)) < 1e-12 for t in 0:0.5:5)
    end

    @testset "multiple baths: two couplings == exact two-mode dense Fock" begin
        # one spin, two INDEPENDENT baths with different coupling operators (σx resonant = relaxation, σz
        # zero-frequency = dephasing: a T1+T2 model). Gated against the exact 2-mode dense-Fock pseudomode solve.
        Hs = hamiltonian(zeeman(1, [1.0]))
        g1, Ω1, κ1 = 0.25, 1.0, 1.0
        g2, Ω2, κ2 = 0.25, 0.0, 1.0
        ncut = 7
        ts = collect(0.0:0.3:8.0)
        s  = RSD.FockSpinSpace([ncut, ncut], 1)                       # 2 modes (pos 1,2) + spin (pos 3)
        a1 = RSD.destroy(s, 1); a2 = RSD.destroy(s, 2)
        Q1d = RSD.embed(s, dense_operator(spin_op(1, 1, :x), 1), 3)
        Q2d = RSD.embed(s, dense_operator(spin_op(1, 1, :z), 1), 3)
        H = RSD.embed(s, dense_operator(Hs, 1), 3) .+ Ω1 .* RSD.number(s, 1) .+ Ω2 .* RSD.number(s, 2) .+
            g1 .* Q1d * (a1 .+ RSD.create(s, 1)) .+ g2 .* Q2d * (a2 .+ RSD.create(s, 2))
        ρ0 = zeros(ComplexF64, RSD.dim(s), RSD.dim(s)); ρ0[1, 1] = 1.0
        Ozd = RSD.embed(s, dense_operator(spin_op(1, 1, :z), 1), 3)
        tF = real.(RSD.propagate(s, H, [(a1, κ1), (a2, κ2)], ρ0, ts; observables = ["Iz" => Ozd]).traces["Iz"])

        basis = restricted_basis(1, 1)
        couplings = [(spin_op(1, 1, :x), LorentzianBath(coupling = g1, frequency = Ω1, damping = κ1)),
                     (spin_op(1, 1, :z), LorentzianBath(coupling = g2, frequency = Ω2, damping = κ2))]
        gen = heom_generator(basis, Hs, couplings; tier = 7)
        tH = heom_propagate(gen, state(basis, polarized(1, :z)), ts; observables = ["Iz" => spin_op(1, 1, :z)]).traces["Iz"]
        @test maximum(abs, tF .- tH) < 1e-8
        # single-bath form is the one-coupling special case (delegates to the vector form)
        g3 = heom_generator(basis, Hs, spin_op(1, 1, :x), LorentzianBath(coupling = g1, frequency = Ω1, damping = κ1); tier = 7)
        g4 = heom_generator(basis, Hs, [(spin_op(1, 1, :x), LorentzianBath(coupling = g1, frequency = Ω1, damping = κ1))]; tier = 7)
        @test g3.G == g4.G
    end

    @testset "HEOM steady state == dense-Fock pseudomode steady state" begin
        # heom_steady_state solves G c = 0 (trace-fixed) directly; it must equal the independent dense-Fock
        # stationary state traced over the mode - the t→∞ limit without the (here slow) propagation.
        Hs = hamiltonian(zeeman(1, [1.0]))
        ncut = 12
        for (Ω, Q) in [(1.0, spin_op(1, 1, :x)), (0.5, spin_op(1, 1, :y)), (1.2, spin_op(1, 1, :x))]
            g, κ = 0.4, 1.0
            s  = RSD.FockSpinSpace(ncut, 1)
            Qd = RSD.embed(s, dense_operator(Q, 1), 2); HS = RSD.embed(s, dense_operator(Hs, 1), 2)
            a  = RSD.destroy(s); ad = RSD.create(s)
            H  = HS .+ Ω .* RSD.number(s) .+ g .* Qd * (a .+ ad)
            ρss = RSD.steady_state(s, H, [(a, κ)]).ρ
            basis = restricted_basis(1, 1)
            gen = heom_generator(basis, Hs, Q, LorentzianBath(coupling = g, frequency = Ω, damping = κ); tier = ncut)
            css = heom_steady_state(gen)
            for (O, lbl) in ((spin_op(1, 1, :z), :z), (spin_op(1, 1, :x), :x))
                heom = real(expect(basis, css, O))
                fock = real(tr(RSD.embed(s, dense_operator(O, 1), 2) * ρss))
                @test abs(heom - fock) < 1e-6                         # eigsolve-precision agreement
            end
        end
    end

    @testset "Drude-Lorentz bath: coefficients, correlation structure, Matsubara convergence" begin
        λ, γ, T = 0.3, 1.0, 0.8
        dl = DrudeLorentzBath(reorganization = λ, cutoff = γ)
        # exact analytic coefficients: Drude pole + Matsubara poles
        d = RSD.decompose(dl; beta = 1/T, n_matsubara = 4)
        @test length(d.nu) == 5                                       # 1 Drude + 4 Matsubara
        @test d.nu[1] ≈ γ                                             # Drude exponent
        @test real(d.cp[1]) ≈ λ * γ * coth(γ / (2T))                  # Re c_0 = λγ coth(γ/2T)
        @test imag(d.cp[1]) ≈ -λ * γ                                  # Im c_0 = -λγ
        @test d.cm[1] ≈ conj(d.cp[1])                                 # real ν ⇒ backward = conj(forward)
        for k in 1:4
            νk = 2π * k * T
            @test d.nu[k + 1] ≈ νk                                    # Matsubara exponents
            @test d.cp[k + 1] ≈ 4λ * γ * T * νk / (νk^2 - γ^2)        # real Matsubara coeff
            @test d.cm[k + 1] ≈ d.cp[k + 1]                           # real ⇒ cp = cm
        end

        Cdec(dd, t) = sum(dd.cp[k] * exp(-dd.nu[k] * t) for k in eachindex(dd.nu))
        # imaginary part is EXACT (Drude response only): Im C(t) = -λγ e^{-γt}
        @test all(abs(imag(Cdec(d, t)) - (-λ * γ * exp(-γ * t))) < 1e-12 for t in 0.2:0.3:4.0)
        # large-t real part → Drude pole λγ coth(γ/2T) e^{-γt} (Matsubara ν_k = 2πkT ≫ γ decay away)
        @test all(abs(real(Cdec(d, t)) - λ * γ * coth(γ / (2T)) * exp(-γ * t)) < 1e-4 for t in 2.0:0.5:4.0)
        # Matsubara self-convergence: the expansion is settled well before Nk = 60
        d60 = RSD.decompose(dl; beta = 1/T, n_matsubara = 60)
        d120 = RSD.decompose(dl; beta = 1/T, n_matsubara = 120)
        @test all(abs(Cdec(d120, t) - Cdec(d60, t)) < 1e-9 for t in 0.2:0.3:4.0)
        @test_throws ArgumentError RSD.decompose(dl; beta = Inf, n_matsubara = 4)   # needs finite beta
    end

    @testset "Drude-Lorentz HEOM propagation converges in tier and Matsubara depth" begin
        # the engine is exactly validated by the pseudomode gates above; here we confirm the full Drude
        # pipeline runs and its observable settles as the truncations grow (no external reference needed).
        basis = restricted_basis(1, 1)
        H = hamiltonian(zeeman(1, [1.0]))
        Q = spin_op(1, 1, :z)                                         # pure-dephasing coupling
        bath = DrudeLorentzBath(reorganization = 0.1, cutoff = 1.5)
        ts = collect(0.0:0.3:6.0)
        run(tier, Nk) = heom_propagate(
            heom_generator(basis, H, Q, bath; beta = 0.5, tier = tier, n_matsubara = Nk),
            state(basis, polarized(1, :x)), ts; observables = ["Ix" => spin_op(1, 1, :x)]).traces["Ix"]
        base = run(4, 3)
        @test maximum(abs, run(5, 3) .- base) < 1e-3                  # converged in tier
        @test maximum(abs, run(4, 5) .- base) < 1e-3                  # converged in Matsubara depth
    end

    @testset "ADO rescaling leaves observables invariant" begin
        # Shi-Chen rescaling (default on) is a similarity transform: the physical (tier-0) block is unchanged,
        # so every observable - propagated and steady-state - is identical to the unscaled hierarchy.
        basis = restricted_basis(1, 1)
        Hs = hamiltonian(zeeman(1, [1.0])); Oz = spin_op(1, 1, :z)
        bath = LorentzianBath(coupling = 0.8, frequency = 0.6, damping = 1.0)   # strong coupling
        ts = collect(0.0:0.3:8.0)
        gr = heom_generator(basis, Hs, spin_op(1, 1, :x), bath; tier = 8, rescale = true)
        gu = heom_generator(basis, Hs, spin_op(1, 1, :x), bath; tier = 8, rescale = false)
        c0 = state(basis, polarized(1, :z))
        tr_r = heom_propagate(gr, c0, ts; observables = ["Iz" => Oz]).traces["Iz"]
        tr_u = heom_propagate(gu, c0, ts; observables = ["Iz" => Oz]).traces["Iz"]
        @test maximum(abs, tr_r .- tr_u) < 1e-10                       # identical propagated observable
        @test abs(real(expect(basis, heom_steady_state(gr), Oz)) -
                  real(expect(basis, heom_steady_state(gu), Oz))) < 1e-10   # identical steady state
        @test gr.G != gu.G                                             # but the internal generator differs
    end

    @testset "importance truncation shrinks the hierarchy at fixed accuracy" begin
        basis = restricted_basis(1, 1)
        Hs = hamiltonian(zeeman(1, [1.0])); Oz = spin_op(1, 1, :z)
        ts = collect(0.0:0.3:8.0); c0 = state(basis, polarized(1, :z))
        bath = DrudeLorentzBath(reorganization = 0.15, cutoff = 1.5)                 # weak: many negligible ADOs
        full = heom_generator(basis, Hs, spin_op(1, 1, :z), bath; beta = 0.5, tier = 4, n_matsubara = 4)
        tfull = heom_propagate(full, c0, ts; observables = ["Iz" => Oz]).traces["Iz"]
        nfull = RSD.nado(full.hierarchy)
        trunc = heom_generator(basis, Hs, spin_op(1, 1, :z), bath; beta = 0.5, tier = 4, n_matsubara = 4, importance_threshold = 1e-4)
        ttrunc = heom_propagate(trunc, c0, ts; observables = ["Iz" => Oz]).traces["Iz"]
        @test RSD.nado(trunc.hierarchy) < nfull ÷ 3                   # much smaller hierarchy
        @test maximum(abs, ttrunc .- tfull) < 1e-6                    # same result (dropped ADOs negligible)
        # a near-zero threshold keeps (essentially) the whole hierarchy; the physical ADO is always kept
        g0 = heom_generator(basis, Hs, spin_op(1, 1, :z), bath; beta = 0.5, tier = 4, n_matsubara = 4, importance_threshold = 1e-14)
        @test RSD.nado(g0.hierarchy) >= nfull - 5
        @test g0.hierarchy.indices[1] == zeros(Int, g0.hierarchy.K)   # physical ADO at index 1
    end

    @testset "matrix-free generator matches the assembled form" begin
        # assemble = false never materialises G; its matvec and propagation must equal the assembled generator.
        basis = restricted_basis(1, 1)
        Hs = hamiltonian(zeeman(1, [1.0])); Oz = spin_op(1, 1, :z)
        ts = collect(0.0:0.3:8.0); c0 = state(basis, polarized(1, :z))
        bath = LorentzianBath(coupling = 0.5, frequency = 0.8, damping = 1.0)   # detuned: complex axes
        gA = heom_generator(basis, Hs, spin_op(1, 1, :x), bath; tier = 8, assemble = true)
        gF = heom_generator(basis, Hs, spin_op(1, 1, :x), bath; tier = 8, assemble = false)
        @test gF isa HEOMMatrixFree && size(gF) == size(gA.G)
        x = randn(ComplexF64, size(gA.G, 1)); y = similar(x)
        mul!(y, gF, x)
        @test maximum(abs, gA.G * x .- y) < 1e-12                     # matvec == assembled G·x
        tA = heom_propagate(gA, c0, ts; observables = ["Iz" => Oz]).traces["Iz"]
        tF = heom_propagate(gF, c0, ts; observables = ["Iz" => Oz]).traces["Iz"]
        @test maximum(abs, tA .- tF) < 1e-12                          # identical propagation
        # multi-bath, and the steady-state guard
        cpl = [(spin_op(1, 1, :x), LorentzianBath(coupling = 0.3, frequency = 1.0, damping = 1.0)),
               (spin_op(1, 1, :z), LorentzianBath(coupling = 0.3, frequency = 0.0, damping = 1.0))]
        uA = heom_propagate(heom_generator(basis, Hs, cpl; tier = 6, assemble = true), c0, ts; observables = ["Iz" => Oz]).traces["Iz"]
        uF = heom_propagate(heom_generator(basis, Hs, cpl; tier = 6, assemble = false), c0, ts; observables = ["Iz" => Oz]).traces["Iz"]
        @test maximum(abs, uA .- uF) < 1e-12
        @test_throws ArgumentError heom_steady_state(gF)              # needs the assembled form
    end

    @testset "grade-truncated ADOs: exact machinery + convergent compression" begin
        # each ADO lives in a grade-truncated prefix of the basis; higher-tier ADOs get a smaller grade. Needs
        # N ≥ 2 for grade headroom. The physical ADO always stays full-grade.
        basis = restricted_basis(2, 2)
        H = hamiltonian(zeeman(2, [1.0, 0.5]), jcoupling(2, 1, 2, 0.4))
        Q = spin_op(2, 1, :x); Oz = spin_op(2, 1, :z)
        bath = LorentzianBath(coupling = 0.4, frequency = 1.0, damping = 1.0)
        ts = collect(0.0:0.3:6.0); c0 = state(basis, polarized(1:2, :z))
        gu = heom_generator(basis, H, Q, bath; tier = 5)
        tfull = heom_propagate(gu, c0, ts; observables = ["Iz" => Oz]).traces["Iz"]
        # full-grade policy is exactly the uniform hierarchy (same dim, same result)
        gfull = heom_generator(basis, H, Q, bath; tier = 5, ado_grade = L -> 2)
        @test size(gfull.G, 1) == size(gu.G, 1)
        @test maximum(abs, heom_propagate(gfull, c0, ts; observables = ["Iz" => Oz]).traces["Iz"] .- tfull) < 1e-12
        # grade truncation compresses, and assembled == matrix-free exactly
        gt = heom_generator(basis, H, Q, bath; tier = 5, ado_grade = L -> max(1, 2 - L))
        gtF = heom_generator(basis, H, Q, bath; tier = 5, ado_grade = L -> max(1, 2 - L), assemble = false)
        @test size(gt.G, 1) < size(gu.G, 1) ÷ 2                       # real compression
        tt = heom_propagate(gt, c0, ts; observables = ["Iz" => Oz]).traces["Iz"]
        ttF = heom_propagate(gtF, c0, ts; observables = ["Iz" => Oz]).traces["Iz"]
        @test maximum(abs, tt .- ttF) < 1e-12                         # assembled == matrix-free
        # convergence: relaxing the policy (full grade up to higher tier) drops the error monotonically to 0
        errs = map((0, 1, 3)) do cut
            g = heom_generator(basis, H, Q, bath; tier = 5, ado_grade = L -> L <= cut ? 2 : 1)
            maximum(abs, heom_propagate(g, c0, ts; observables = ["Iz" => Oz]).traces["Iz"] .- tfull)
        end
        @test errs[1] > errs[2] > errs[3]                             # monotone convergence toward full
        @test errs[3] < 1e-6                                          # mild truncation is accurate
    end

    @testset "ADO hierarchy bookkeeping" begin
        h = RSD.HEOMHierarchy(1, 4)
        @test RSD.nado(h) == 5                                    # binomial(1+4, 4)
        @test h.indices[1] == [0]                                 # physical ρ is the all-zero index, position 1
        h2 = RSD.HEOMHierarchy(2, 3)
        @test RSD.nado(h2) == binomial(2 + 3, 3)                  # = 10
        # every up/down neighbour is consistent: down(up(a,k),k) == a where up exists
        for a in 1:RSD.nado(h2), k in 1:2
            b = h2.up[a, k]
            b == 0 || @test h2.down[b, k] == a
        end
        @test_throws ArgumentError RSD.HEOMHierarchy(0, 3)        # need K ≥ 1
    end

    @testset "electron (Korringa) bath: even spin coupling, Korringa-law scaling" begin
        # The conduction-electron bath couples through a bilinear (even) spin density, so it reuses the
        # bosonic HEOM path unchanged. It is a DrudeLorentzBath (Ohmic spin susceptibility).
        @test electron_bath(coupling = 0.1, cutoff = 1.5) isa DrudeLorentzBath

        # Korringa law at the bath level: the Drude-pole coupling strength is linear in temperature
        # (coth(γ/2T) → 2T/γ at high T), so the bath-driven rate ∝ T, i.e. 1/T1 ∝ T.
        cp1(T) = real(RSD.decompose(electron_bath(coupling = 0.2, cutoff = 5.0); beta = 1/T, n_matsubara = 0).cp[1])
        @test isapprox(cp1(200.0) / cp1(100.0), 2.0; rtol = 1e-2)

        # HEOM runs end-to-end through the even spin coupling and converges in tier; higher T relaxes faster.
        b = restricted_basis(1, 1); H = hamiltonian(zeeman(1, [1.0])); Qz = spin_op(1, 1, :z)
        ts = collect(0.0:0.3:6.0)
        runT(T, tier) = heom_propagate(
            heom_generator(b, H, Qz, electron_bath(coupling = 0.1, cutoff = 1.5); beta = 1/T, tier = tier, n_matsubara = 3),
            state(b, polarized(1, :x)), ts; observables = ["Ix" => spin_op(1, 1, :x)]).traces["Ix"]
        base = runT(2.0, 4)
        @test maximum(abs, runT(2.0, 5) .- base) < 1e-3                         # tier-converged
        @test abs(runT(4.0, 4)[end]) < abs(base[end])                          # Korringa: faster dephasing at higher T
    end

    @testset "fermionic HEOM: exact resonant-level (pseudomode) gate" begin
        # The odd-coupling (Grassmann) fermionic HEOM. The single-Lorentzian fermionic bath is exactly the
        # fermionic pseudomode: a system fermion d coupled to one Lindblad-damped bath level c with
        # Fermi-weighted fill/empty channels. We build that exact 2-fermion reference via the JW layer + the
        # dense engine, and require the fermionic HEOM to reproduce the reduced system dynamics.
        fc, fd, fn, fm = RSD.fcreate, RSD.fdestroy, RSD.fnumber, RSD.fop_mult
        εd, Ω, g, κ, β, μ = 1.0, 1.0, 0.3, 0.8, 1.5, 0.0
        f = 1 / (1 + exp(β * (Ω - μ)))
        b = restricted_basis(1, 1)
        nd = RSD.jordan_wigner(fn(1), 1)                       # system number operator (PauliDict)
        H  = PauliDict(k => εd * v for (k, v) in nd)
        Q  = RSD.jordan_wigner(fd(1), 1)                       # odd-parity system annihilation operator
        bath = RSD.FermionicLorentzianBath(coupling = g, frequency = Ω, damping = κ)
        gen = RSD.heom_generator(b, H, Q, bath; beta = β, mu = μ, tier = 2)

        # exact 2-fermion pseudomode (bath level c in its thermal state), dense reference
        jw2(x) = dense_operator(RSD.jordan_wigner(x, 2), 2)
        H2 = εd * jw2(fn(1)) + Ω * jw2(fn(2)) + g * (jw2(fm(fc(1), fd(2), 2)) + jw2(fm(fc(2), fd(1), 2)))
        J2 = [(jw2(fd(2)), κ * (1 - f)), (jw2(fc(2)), κ * f)]
        Id4 = Matrix{ComplexF64}(I, 4, 4)
        Lio = -im * (kron(Id4, H2) - kron(permutedims(H2), Id4))
        for (L, r) in J2
            Lio .+= r * (kron(conj(L), L) - 0.5 * (kron(Id4, L'L) + kron(permutedims(L'L), Id4)))
        end
        nd1 = dense_operator(nd, 1); I2 = Matrix{ComplexF64}(I, 2, 2)
        ρ0f = kron(I2 - nd1, (1 - f) * (I2 - nd1) + f * nd1)   # d empty ⊗ c thermal
        exact(t) = real(tr(jw2(fn(1)) * reshape(exp(t * Lio) * vec(ρ0f), 4, 4)))

        # steady state: the system relaxes to the bath Fermi function, exactly
        @test real(expect(b, RSD.heom_steady_state(gen), nd)) ≈ f atol = 1e-9

        # full reduced trajectory matches the exact pseudomode to machine precision (matched truncation)
        G = Matrix(gen.G); nsys = length(b)
        c0 = state(b, polarized(1, :z; m = -0.5))              # the d-empty system state
        @test real(expect(b, c0, nd)) < 1e-9
        v0 = zeros(ComplexF64, size(G, 1)); v0[1:nsys] .= c0
        heom(t) = real(expect(b, (exp(t * G) * v0)[1:nsys], nd))
        @test maximum(abs(heom(t) - exact(t)) for t in 0.0:0.75:12.0) < 1e-10
    end

    @testset "fermionic HEOM: multi-pole (K=4) exact gate + finite-T Matsubara bath" begin
        fc, fd, fn, fm = RSD.fcreate, RSD.fdestroy, RSD.fnumber, RSD.fop_mult
        εd, β, μ = 0.5, 1.2, 0.3
        f(Ω) = 1 / (1 + exp(β * (Ω - μ)))
        b = restricted_basis(1, 1)
        nd = RSD.jordan_wigner(fn(1), 1); H = PauliDict(k => εd * v for (k, v) in nd); Q = RSD.jordan_wigner(fd(1), 1)

        # Two fermionic pseudomodes (a vector of baths -> K=4 axes) must reproduce the exact 3-fermion solve,
        # which exercises the multi-axis Grassmann parity signs the Matsubara bath relies on.
        m1 = (Ω = 1.0, κ = 0.8, g = 0.3); m2 = (Ω = -0.7, κ = 1.2, g = 0.25)
        baths = [RSD.FermionicLorentzianBath(coupling = m.g, frequency = m.Ω, damping = m.κ) for m in (m1, m2)]
        gen = RSD.heom_generator(b, H, Q, baths; beta = β, mu = μ, tier = 4)

        jw3(x) = dense_operator(RSD.jordan_wigner(x, 3), 3)
        H3 = εd * jw3(fn(1)) + m1.Ω * jw3(fn(2)) + m2.Ω * jw3(fn(3)) +
             m1.g * (jw3(fm(fc(1), fd(2), 3)) + jw3(fm(fc(2), fd(1), 3))) +
             m2.g * (jw3(fm(fc(1), fd(3), 3)) + jw3(fm(fc(3), fd(1), 3)))
        J3 = [(jw3(fd(2)), m1.κ * (1 - f(m1.Ω))), (jw3(fc(2)), m1.κ * f(m1.Ω)),
              (jw3(fd(3)), m2.κ * (1 - f(m2.Ω))), (jw3(fc(3)), m2.κ * f(m2.Ω))]
        Id8 = Matrix{ComplexF64}(I, 8, 8)
        Lio = -im * (kron(Id8, H3) - kron(permutedims(H3), Id8))
        for (L, r) in J3; Lio .+= r * (kron(conj(L), L) - 0.5 * (kron(Id8, L'L) + kron(permutedims(L'L), Id8))); end
        nd1 = dense_operator(nd, 1); I2 = Matrix{ComplexF64}(I, 2, 2); th(Ω) = (1 - f(Ω)) * (I2 - nd1) + f(Ω) * nd1
        ρ0 = kron(kron(I2 - nd1, th(m1.Ω)), th(m2.Ω))
        exact3(t) = real(tr(jw3(fn(1)) * reshape(exp(t * Lio) * vec(ρ0), 8, 8)))
        G = Matrix(gen.G); nsys = length(b)
        v0 = zeros(ComplexF64, size(G, 1)); v0[1:nsys] .= state(b, polarized(1, :z; m = -0.5))
        heom3(t) = real(expect(b, (exp(t * G) * v0)[1:nsys], nd))
        @test maximum(abs(heom3(t) - exact3(t)) for t in 0.0:0.75:12.0) < 1e-10

        # Finite-T Drude bath: the Matsubara expansion reconstructs the analytic correlation (particle axis),
        # converging with n_matsubara, and the HEOM steady state converges in Matsubara depth.
        Γ, εB, W = 1.0, 0.5, 2.0
        J(ω) = Γ * W^2 / ((ω - εB)^2 + W^2)
        Cnum = let ωs = range(-120.0, 120.0; length = 120001)
            t -> sum(J(ω) * f(ω) * exp(im * ω * t) for ω in ωs) * step(ωs) / (2π)
        end
        Cdec(t, nmat) = let d = RSD.decompose(RSD.FermionicDrudeBath(coupling = Γ, level = εB, width = W); beta = β, mu = μ, n_matsubara = nmat)
            sum(d.sigma[k] == 1 ? d.eta[k] * exp(-d.nu[k] * t) : 0.0im for k in eachindex(d.nu))
        end
        err(nmat) = maximum(abs(Cdec(t, nmat) - Cnum(t)) for t in 0.2:0.4:2.6)
        @test err(12) < err(2)                                        # Matsubara convergence of the correlation
        @test err(16) < 2e-3                                          # reconstructs C⁺(t) to the quadrature floor
        @test length(RSD.decompose(RSD.FermionicDrudeBath(coupling = Γ, level = εB, width = W); beta = β, mu = μ, n_matsubara = 5).nu) == 2 * (1 + 5)

        ndss(nmat) = real(expect(b, RSD.heom_steady_state(
            RSD.heom_generator(b, H, Q, RSD.FermionicDrudeBath(coupling = 0.5, level = 0.5, width = 2.0);
                                       beta = β, mu = μ, tier = 2, n_matsubara = nmat)), nd))
        @test abs(ndss(8) - ndss(5)) < 1e-3                           # HEOM steady state converged in Matsubara depth
    end

    @testset "fermionic HEOM: interacting Anderson impurity (multi-coupling) exact gate" begin
        # The single-impurity Anderson model: two impurity spin species with Coulomb U n↑n↓ (interacting, so
        # H_sys is non-quadratic), each coupled to its own fermionic bath. The fermionic HEOM is exact for any
        # system Hamiltonian, so a single-Lorentzian (pseudomode) bath per spin must reproduce the exact
        # 4-fermion solve. This exercises multiple coupling operators (per-axis Q) plus the U interaction.
        fc, fd, fn, fm = RSD.fcreate, RSD.fdestroy, RSD.fnumber, RSD.fop_mult
        εd, U, β, μ = -0.3, 1.0, 1.2, 0.0
        m = (Ω = 0.4, κ = 0.9, g = 0.3); f = 1 / (1 + exp(β * (m.Ω - μ)))
        b = restricted_basis(2, 2)
        jwb(x) = RSD.jordan_wigner(x, 2)
        nup = jwb(fn(1)); ndn = jwb(fn(2))
        H = PauliDict()
        for d in (nup, ndn), (k, v) in d; H[k] = get(H, k, 0.0im) + εd * v; end
        for (k, v) in RSD.jordan_wigner(fm(fn(1), fn(2), 2), 2); H[k] = get(H, k, 0.0im) + U * v; end   # U n↑n↓
        bth = RSD.FermionicLorentzianBath(coupling = m.g, frequency = m.Ω, damping = m.κ)
        couplings = [(jwb(fd(1)), bth), (jwb(fd(2)), bth)]                                   # one bath per spin
        gen = RSD.heom_generator(b, H, couplings; beta = β, mu = μ, tier = 4)

        # exact 4-fermion solve: imp↑=1, imp↓=2, bath↑=3, bath↓=4
        jw4(x) = dense_operator(RSD.jordan_wigner(x, 4), 4)
        H4 = εd * (jw4(fn(1)) + jw4(fn(2))) + U * jw4(fm(fn(1), fn(2), 4)) + m.Ω * (jw4(fn(3)) + jw4(fn(4))) +
             m.g * (jw4(fm(fc(1), fd(3), 4)) + jw4(fm(fc(3), fd(1), 4))) +
             m.g * (jw4(fm(fc(2), fd(4), 4)) + jw4(fm(fc(4), fd(2), 4)))
        J4 = [(jw4(fd(3)), m.κ * (1 - f)), (jw4(fc(3)), m.κ * f), (jw4(fd(4)), m.κ * (1 - f)), (jw4(fc(4)), m.κ * f)]
        IdD = Matrix{ComplexF64}(I, 16, 16)
        Lio = -im * (kron(IdD, H4) - kron(permutedims(H4), IdD))
        for (L, r) in J4; Lio .+= r * (kron(conj(L), L) - 0.5 * (kron(IdD, L'L) + kron(permutedims(L'L), IdD))); end
        nd1 = dense_operator(RSD.jordan_wigner(fn(1), 1), 1); I2 = Matrix{ComplexF64}(I, 2, 2)
        th = (1 - f) * (I2 - nd1) + f * nd1
        ρ0 = kron(kron(kron(I2 - nd1, I2 - nd1), th), th)                                    # impurity empty ⊗ baths thermal
        exact(t) = real(tr(jw4(fn(1)) * reshape(exp(t * Lio) * vec(ρ0), 16, 16)))

        G = Matrix(gen.G); nsys = length(b)
        c0 = state(b, polarized(1, :z; m = -0.5), polarized(2, :z; m = -0.5))               # both impurity spins empty
        @test real(expect(b, c0, nup)) < 1e-9 && real(expect(b, c0, ndn)) < 1e-9
        v0 = zeros(ComplexF64, size(G, 1)); v0[1:nsys] .= c0
        heom(t) = real(expect(b, (exp(t * G) * v0)[1:nsys], nup))
        @test maximum(abs(heom(t) - exact(t)) for t in 0.0:0.75:10.0) < 1e-9
    end

    @testset "physicality: the reduced state stays a valid density matrix" begin
        # The physical system state is the tier-0 ADO - the first `length(basis)` entries of the HEOM vector.
        # Rendered dense it must remain a density operator along the whole trajectory: unit trace, Hermitian,
        # and positive semidefinite. HEOM is an exact partial trace of a completely-positive (pseudomode)
        # evolution, so the reduced block is physical to machine precision; a Matsubara-truncated bath stays
        # physical to tolerance. This is the direct solver-level check behind the exact-reference gates above.
        rho(b, v) = dense_operator(PauliDict(p => v[i] for (i, p) in enumerate(b.labels)), b.N)
        function physical(b, G, c0, ts; atrace = 1e-11, aherm = 1e-11, apsd = 1e-9)
            nsys = length(b); v = zeros(ComplexF64, size(G, 1)); v[1:nsys] .= c0
            E = exp((ts[2] - ts[1]) * G)                               # uniform grid from 0: one matrix exp
            tr_ok = herm_ok = psd_ok = true
            for k in eachindex(ts)
                k > 1 && (v = E * v)
                ρ = rho(b, v[1:nsys])
                tr_ok   &= abs(tr(ρ) - 1) < atrace
                herm_ok &= norm(ρ - ρ') < aherm
                psd_ok  &= minimum(real, eigvals(Hermitian((ρ + ρ') / 2))) > -apsd
            end
            (tr_ok, herm_ok, psd_ok)
        end
        ts = collect(0.0:0.6:9.0)

        # (1) bosonic single-Lorentzian bath == a Lindblad-damped pseudomode (CP at any tier), so every
        # initial pure state stays a density matrix to machine precision.
        let Hs = hamiltonian(zeeman(1, [1.0])), Q = spin_op(1, 1, :x), b = restricted_basis(1, 1)
            G = Matrix(heom_generator(b, Hs, Q, LorentzianBath(coupling = 0.3, frequency = 1.0, damping = 0.8); tier = 8).G)
            for ψ in (polarized(1, :x), polarized(1, :y), polarized(1, :z))
                @test all(physical(b, G, state(b, ψ), ts))
            end
        end

        # (2) fermionic resonant level (odd Grassmann coupling), matched truncation: the reduced state of the
        # exact two-fermion pseudomode, physical to machine precision.
        let b = restricted_basis(1, 1)
            nd = RSD.jordan_wigner(RSD.fnumber(1), 1)
            H  = PauliDict(k => 1.0 * v for (k, v) in nd)
            Q  = RSD.jordan_wigner(RSD.fdestroy(1), 1)
            bath = RSD.FermionicLorentzianBath(coupling = 0.3, frequency = 1.0, damping = 0.8)
            G = Matrix(heom_generator(b, H, Q, bath; beta = 1.5, mu = 0.0, tier = 2).G)
            @test all(physical(b, G, state(b, polarized(1, :z; m = -0.5)), ts))
        end

        # (3) finite-T Drude bath (approximate path, Matsubara-truncated): trace and Hermiticity are exact by
        # construction; positivity holds once tier and Matsubara depth are converged.
        let Hs = hamiltonian(zeeman(1, [1.0])), Q = spin_op(1, 1, :z), b = restricted_basis(1, 1)
            G = Matrix(heom_generator(b, Hs, Q, DrudeLorentzBath(reorganization = 0.2, cutoff = 1.0); beta = 0.5, tier = 4, n_matsubara = 3).G)
            @test all(physical(b, G, state(b, polarized(1, :x)), ts))
        end
    end
end
