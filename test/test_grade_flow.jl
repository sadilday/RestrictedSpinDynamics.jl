# Grade-flow truncation diagnostics (src/truncation.jl): the grade light cone and its Poisson-channel
# decomposition. Gate A anchors the birth-death physics (stationary == Poisson) and the fixed-grid
# Poisson-mixture fitter; Gate B checks majorization monotonicity + the per-grade purity profile on an
# exact-companion-rendered unital trajectory; Gate C checks the generator-read horizon (J/gamma scaling)
# and the steady-state decomposition machinery.

using RestrictedSpinDynamics
using Test
using LinearAlgebra

@isdefined(_RSD_TESTUTILS) || include(joinpath(@__DIR__, "testutils.jl"))

using RestrictedSpinDynamics: grade_purity_profile, grade_flow_horizon, grade_flow_decompose,
    _poisson_pmf, majorizes, dense_operator, PauliDict

# render a restricted-basis coefficient vector to a dense (trace-1) density matrix
_rho(b, c) = dense_operator(PauliDict(p => c[i] for (i, p) in enumerate(b.labels)), b.N)

@testset verbose = true "grade flow" begin

    @testset "Gate A: birth-death physics + Poisson-mixture fitter" begin
        # A birth-death chain on grade (up-rate J, grade-weighted drain g*gamma) has an exact
        # Poisson(R = J/gamma) stationary occupation - the analytic anchor the light-cone picture rests on.
        J, gamma, gmax = 1.5, 1.0, 14
        Q = zeros(gmax + 1, gmax + 1)
        for g in 0:gmax
            g < gmax && (Q[g+2, g+1] += J;       Q[g+1, g+1] -= J)        # g -> g+1 at J
            g > 0    && (Q[g,   g+1] += g*gamma;  Q[g+1, g+1] -= g*gamma)  # g -> g-1 at g*gamma
        end
        p = abs.(nullspace(Q)[:, 1]); p ./= sum(p)
        R = J / gamma
        pois = Float64[_poisson_pmf(g, R) for g in 0:gmax]; pois ./= sum(pois)
        @test maximum(abs, p .- pois) < 1e-10                             # stationary == Poisson(R), exactly

        # The fixed-grid Poisson-mixture decomposition recovers the rate of a Poisson(R) profile and
        # tightens with the channel count (the n_matsubara-style convergence knob).
        prof = Float64[_poisson_pmf(g, R) for g in 0:gmax]
        d = grade_flow_decompose(prof; nchannels = 16, Rmax = 5.0)
        @test all(d.weight .>= 0)
        @test isapprox(sum(d.weight .* d.R) / sum(d.weight), R; rtol = 0.05)           # mean rate recovered
        @test d.resid < 0.05
        @test grade_flow_decompose(prof; nchannels = 3, Rmax = 5.0).resid > d.resid     # more channels -> lower residual
    end

    @testset "Gate B: majorization monotonicity + purity profile (unital, exact companion)" begin
        # Exact full-grade propagation (kmax = N) under unital dephasing (Hermitian sigma_z jumps).
        # Rendered to dense rho(t), the spectrum falls monotonically down the majorization cone.
        N = 3; b = restricted_basis(N, N)
        H = hamiltonian(jcoupling(N, 1, 2, 1.0), jcoupling(N, 2, 3, 1.0))
        jz = [(spin_op(N, k, :z), 0.8) for k in 1:N]                      # unital: [L, L†] = 0
        ck = propagate(b, H, state(b, polarized(N, :x)), collect(0.0:0.3:3.0);
                       jumps = jz, observables = Pair[], save_trajectory = true).trajectory
        rs = [_rho(b, c) for c in ck]
        @test all(isapprox(tr(r), 1; atol = 1e-9) && norm(r - r') < 1e-9 for r in rs)   # valid density matrices
        @test all(majorizes(rs[k], rs[k+1]) for k in 1:length(rs)-1)      # monotone down the mixedness cone

        ps = [grade_purity_profile(b, c).mass for c in ck]
        @test all(isapprox(sum(ps[k]), purity(b, ck[k]); rtol = 1e-10) for k in eachindex(ck))  # sums to purity = Tr(rho^2)
        tot = [sum(p) for p in ps]
        @test all(tot[k] >= tot[k+1] - 1e-9 for k in 1:length(tot)-1)     # purity is Schur-convex -> drains monotonically
        # the light cone fills: a transverse grade-1 state grows top-grade (grade N) correlations from zero,
        # so the per-grade mass is non-monotone (fills then drains) even while the total drains.
        @test ps[1][end] < 1e-9
        @test maximum(p[end] for p in ps) > 1e-6
    end

    @testset "Gate C: generator horizon reading + steady-state decomposition" begin
        # R = J/gamma read off the generator, with the expected scaling: the coherent g->g+1 band sets J,
        # the dissipator diagonal sets gamma. Doubling the coupling doubles J; quadrupling the decay
        # quadruples gamma; R tracks the ratio.
        N = 3; b = restricted_basis(N, N)
        Hc(Jc) = hamiltonian(jcoupling(N, 1, 2, Jc), jcoupling(N, 2, 3, Jc))
        h0 = grade_flow_horizon(b, Hc(1.0); jumps = decay(N, 1:N, 1.0))
        hJ = grade_flow_horizon(b, Hc(2.0); jumps = decay(N, 1:N, 1.0))
        hg = grade_flow_horizon(b, Hc(1.0); jumps = decay(N, 1:N, 4.0))
        @test h0.J > 0 && h0.gamma > 0 && isfinite(h0.R)
        @test isapprox(hJ.J / h0.J, 2.0; rtol = 0.1)                      # J doubles with coupling
        @test isapprox(hg.gamma / h0.gamma, 4.0; rtol = 0.15)            # gamma quadruples with decay
        @test isapprox(h0.R / hg.R, 4.0; rtol = 0.15)                    # R tracks J/gamma

        # The (basis, H; jumps) decomposition fits the stationary grade profile, stays nonnegative, and
        # tightens (or holds) with the channel count.
        d4  = grade_flow_decompose(b, Hc(1.0); jumps = decay(N, 1:N, 2.0), nchannels = 4,  Rmax = 4.0)
        d12 = grade_flow_decompose(b, Hc(1.0); jumps = decay(N, 1:N, 2.0), nchannels = 12, Rmax = 4.0)
        @test all(d12.weight .>= 0) && isfinite(d12.resid)
        @test d12.resid <= d4.resid + 1e-9
    end

    @testset "minimum_grade: composite cutoff (DLA floor ∩ support ∩ dissipation horizon)" begin
        # A cluster-local AX pair (1-2) among spectators closes at grade 2; with no dissipation the exact
        # floor binds, far below the full grade-N Liouville space.
        N = 4
        H = hamiltonian(zeeman(N, 2π .* [10.0, 40.0, 80.0, 130.0]), jcoupling(N, 1, 2, 2π * 8.0))
        b = restricted_basis(N, N); c0 = state(b, polarized(1, :z))
        m = minimum_grade(N, H, (b, c0))
        @test m.dla_floor == 2                              # the AX pair's algebra closes at grade 2
        @test m.reachable_grade <= m.dla_floor
        @test m.dissipation_horizon === nothing             # no jumps -> no dissipation cutoff
        @test m.kmax == m.reachable_grade && m.exact        # the exact floor binds (zero-error)

        # Strong dissipation on a coupled 3-chain truncates BELOW the exact floor; the cutoff is a convergence
        # estimate (exact = false), the open-system minimum grade the DLA floor alone would miss.
        N2 = 3; H2 = hamiltonian(jcoupling(N2, 1, 2, 1.0), jcoupling(N2, 2, 3, 1.0))
        b2 = restricted_basis(N2, N2); c2 = state(b2, polarized(1, :z))
        ms = minimum_grade(N2, H2, (b2, c2); jumps = decay(N2, 1:N2, 20.0))
        @test ms.dissipation_horizon < ms.dla_floor         # relaxation caps grade below the coherent floor
        @test ms.kmax == ms.dissipation_horizon && !ms.exact

        # Weak dissipation: the horizon is far above the floor, so the exact floor binds again.
        mw = minimum_grade(N2, H2, (b2, c2); jumps = decay(N2, 1:N2, 0.01))
        @test mw.kmax == mw.reachable_grade && mw.exact

        # the recommendation never exceeds any exact floor
        @test m.kmax <= m.dla_floor && ms.kmax <= ms.dla_floor && mw.kmax <= mw.dla_floor
    end

    @testset "minimum_grade: horizon closed form + N-agnosticism" begin
        # The dissipation horizon reported by minimum_grade is exactly ceil(R + sqrt(R)) with R = J/gamma
        # read off the generator (margin = 1) - the link between grade_flow_horizon and the recommendation.
        N = 4
        H = hamiltonian(jcoupling(N, 1, 2, 1.0), jcoupling(N, 2, 3, 1.0), jcoupling(N, 3, 4, 1.0))
        b = restricted_basis(N, N); c0 = state(b, polarized(1, :z))
        for γ in (2.0, 8.0, 40.0)
            j = decay(N, 1:N, γ)
            R = grade_flow_horizon(b, H; jumps = j).R
            @test minimum_grade(N, H, (b, c0); jumps = j).dissipation_horizon == Int(ceil(R + sqrt(R)))
        end

        # J (the coherent g->g+1 band) is set by the per-bond coupling, not the spin count, so for a chain
        # with fixed bonds J - and therefore R and the horizon at a matched gamma - is independent of N. The
        # dissipative cutoff is then size-blind: matched gamma gives the same kmax for a 4- and a 6-spin chain.
        Hiso(n) = hamiltonian((jcoupling(n, i, i + 1, 5.0) for i in 1:n-1)...)
        γ = 40.0
        hz(n) = grade_flow_horizon(restricted_basis(n, 3), Hiso(n); jumps = decay(n, 1:n, γ))
        @test isapprox(hz(4).J, hz(6).J; rtol = 1e-6)        # J independent of N (local coupling sets it)
        @test isapprox(hz(4).R, hz(6).R; rtol = 1e-6)        # hence R matches across sizes at matched gamma
        @test Int(ceil(hz(4).R + sqrt(hz(4).R))) < 4         # strong-dissipation regime: horizon below every floor
        mg(n) = (bn = restricted_basis(n, n);
                 minimum_grade(n, Hiso(n), (bn, state(bn, polarized(1, :z))); jumps = decay(n, 1:n, γ)))
        m4, m6 = mg(4), mg(6)
        @test m4.dissipation_horizon == m6.dissipation_horizon
        @test m4.kmax == m6.kmax && !m4.exact && !m6.exact   # the horizon binds identically, size-blind

        # The coherent DLA floor is the one N-dependent term, and structure sets it: a secular Ising (ZZ)
        # coupling closes its algebra at grade 2 for any N, while an isotropic Heisenberg chain closes at N.
        for n in (3, 4, 5)
            Hzz = hamiltonian((ising(n, i, i + 1, 5.0) for i in 1:n-1)...)
            Hhe = hamiltonian((jcoupling(n, i, i + 1, 5.0) for i in 1:n-1)...)
            bn = restricted_basis(n, n); cn = state(bn, polarized(1, :z))
            @test minimum_grade(n, Hzz, (bn, cn)).dla_floor == 2    # abelian ZZ: floor 2, every N
            @test minimum_grade(n, Hhe, (bn, cn)).dla_floor == n    # isotropic: floor grows with N
        end
    end

    @testset "operator growth: Lanczos coefficients + Krylov complexity (exact, vs dissipative saturation)" begin
        N = 3; b = restricted_basis(N, N)
        H = hamiltonian(zeeman(N, [2.0, -1.0, 0.5]), jcoupling(N, 1, 2, 1.5), jcoupling(N, 2, 3, 1.0))
        seed = spin_op(N, 1, :x)

        lz = lanczos_coefficients(b, H, seed)
        @test length(lz.a) > 1                                   # the seed operator grows
        @test maximum(abs, lz.a) < 1e-8                          # infinite-T: the Lanczos diagonal vanishes
        @test all(lz.b .> 0)                                     # real positive off-diagonals b_n
        @test norm(lz.Q' * lz.Q - I) < 1e-8                      # Lanczos vectors orthonormal
        @test_throws ArgumentError lanczos_coefficients(b, H, PauliDict())   # empty seed

        ts = range(0, 3; length = 40)
        kc = krylov_complexity(b, H, seed, ts)
        @test abs(kc.K[1]) < 1e-6                                # K(0) = 0
        @test maximum(real, kc.K) > 1.0                          # complexity grows along the chain
        @test maximum(abs, imag.(kc.K)) < 1e-8                   # real

        ko = krylov_complexity(b, H, seed, ts; jumps = decay(N, 1:N, 1.5))
        @test all(ko.d .>= 0)                                    # dissipative loss is nonnegative
        @test ko.d[end] > ko.d[1]                                # d_n grows with operator size
        @test real(ko.K[end]) < real(kc.K[end])                 # dissipation suppresses complexity
        @test real(ko.K[end]) > 0                                # ... saturating at a finite value, not decaying to 0
    end
end
