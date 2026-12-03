# Black-box (residual-function) fitting in the Inference submodule: the batched finite-difference Jacobian, the
# Levenberg-Marquardt residual fitter with transforms / bounds / priors and its Laplace uncertainty, balanced
# residual blocks, and the CMA-ES global stage. Headline gates: (1) fit_residual recovers a noisy 3-parameter model
# within its own Laplace error bars; (2) a degenerate model shows its flat direction in the identifiability
# spectrum; (3) cmaes reaches the Rosenbrock minimum deterministically, one mapper batch per generation.
using Test, RestrictedSpinDynamics, LinearAlgebra, Random
using RestrictedSpinDynamics.Inference
const INFB = RestrictedSpinDynamics.Inference

@testset verbose = true "fitting / black-box residual functions" begin
    rosen(θ) = [1 - θ[1], 10 * (θ[2] - θ[1]^2)]

    @testset "fd_jacobian: analytic, one batch per wave, mapper-invariant" begin
        θ = [0.7, -0.3]
        Jtrue = [-1.0 0.0; -20 * θ[1] 10.0]
        J = fd_jacobian(rosen, θ; step = 1e-6)
        @test maximum(abs.(J .- Jtrue)) < 1e-6
        calls = Ref(0); batch = Ref(0)
        counting(f, xs) = (calls[] += 1; batch[] = length(xs); map(f, xs))
        Jc = fd_jacobian(rosen, θ; step = 1e-6, mapper = counting)
        @test calls[] == 1 && batch[] == 2 * length(θ)        # the whole Jacobian is one parallel wave
        @test Jc == J
        # the shared kernel with default keywords keeps the old max(|θ|,1)-relative step
        @test INFB._fd_jac(rosen, θ) ≈ Jtrue atol = 1e-6
    end

    ts = collect(0:0.05:3)
    model(θ) = θ[1] .* exp.(-θ[2] .* ts) .+ θ[3]

    @testset "fit_residual: noisy recovery within its own Laplace error bars" begin
        θtrue = [2.0, 1.5, 0.1]; σ = 0.02
        y = model(θtrue) .+ σ .* randn(Xoshiro(7), length(ts))
        r = fit_residual(θ -> model(θ) .- y, [1.0, 0.8, 0.0]; transform = [:linear, :log, :linear],
                         step = 1e-4, iters = 50, uncertainty = true, names = ["A", "k", "c"])
        @test all(abs.(r.params .- θtrue) .< 3 .* r.uncertainty.stderr)
        @test isapprox(r.sigma, σ; rtol = 0.3)                # noise estimated from RSS/(n-k)
        @test INFB.nobs(r) == length(ts) + isodd(length(ts))   # packed real pairs: nobs ~ length(r)
        ic = info_criteria(r)
        @test isfinite(ic.aic) && ic.k == 3
        @test occursin("A", fit_report(r; names = ["A", "k", "c"]))
        @test uncertainty(r).stderr ≈ r.uncertainty.stderr    # the result-taking verb agrees
    end

    @testset "batched LM ladder: same accepted step as the sequential search" begin
        θ = [0.2, 0.9]; r0 = rosen(θ); J = fd_jacobian(rosen, θ; step = 1e-6)
        H = J' * J; g = J' * r0; c0 = 0.5 * sum(abs2, r0); cf = t -> 0.5 * sum(abs2, rosen(t))
        for λ in (1e-3, 1.0, 1e3)
            a = INFB._lm_step(θ, c0, g, H, cf, nothing, λ)
            b = INFB._lm_step_batched(θ, c0, g, H, cf, nothing, λ)
            @test a[1] ≈ b[1] && a[3] == b[3]
        end
        y = model([2.0, 1.5, 0.1])
        calls = Ref(0); cm(f, xs) = (calls[] += 1; map(f, xs))
        ra = fit_residual(θ -> model(θ) .- y, [1.0, 0.8, 0.0]; transform = [:linear, :log, :linear], step = 1e-4, iters = 15)
        rb = fit_residual(θ -> model(θ) .- y, [1.0, 0.8, 0.0]; transform = [:linear, :log, :linear], step = 1e-4, iters = 15,
                          mapper = cm)
        @test ra.params ≈ rb.params rtol = 1e-10               # batched trials change cost evaluations, not the path
        @test calls[] >= 2 * rb.meta.iters                      # one Jacobian batch + one trial batch per iteration
    end

    @testset "fit_residual: transforms keep parameters in their domain" begin
        y = model([2.0, 1.5, 0.1])
        r = fit_residual(θ -> model(θ) .- y, [1.0, 0.05, 0.5];
                         transform = [:linear, :log, :logit], bounds = [nothing, nothing, (-1.0, 1.0)],
                         step = 1e-4, iters = 60)
        @test r.params[2] > 0 && -1 < r.params[3] < 1
        @test r.params ≈ [2.0, 1.5, 0.1] atol = 1e-3
        T = [:linear, :log, :logit]; B = Any[nothing, nothing, (-1.0, 1.0)]
        θ = [3.0, 0.2, 0.4]
        @test INFB._to_θ(INFB._to_u(θ, T, B), T, B) ≈ θ
        @test_throws ArgumentError fit_residual(θ -> θ, [0.0]; transform = :logit)   # logit needs bounds
    end

    @testset "fit_residual: a prior-only fit returns the prior (mean, sd)" begin
        pr = GaussianPrior([0.3, -2.0]; sd = [0.1, 0.5])
        r = fit_residual(θ -> zeros(4), [1.0, 1.0]; prior = pr, step = 1e-4, iters = 20, σ = 1.0, uncertainty = true)
        @test r.params ≈ [0.3, -2.0] atol = 1e-6
        @test r.uncertainty.stderr ≈ [0.1, 0.5] rtol = 1e-6
    end

    @testset "uncertainty: a degenerate model exposes its flat direction" begin
        y = 1.0 .+ 2.0 .* ts                                  # only θ1 + θ2 is identifiable
        r = fit_residual(θ -> (θ[1] + θ[2]) .+ θ[3] .* ts .- y .+ 0.01 .* sin.(7 .* ts), [0.2, 0.2, 1.0];
                         step = 1e-4, iters = 30)
        u = uncertainty(r)
        vals = sort(u.identifiability.values)
        @test vals[1] < 1e-8 * vals[end]                       # one flat eigen-direction
        v = u.identifiability.vectors[:, argmin(u.identifiability.values)]
        @test abs(abs(v[1]) - abs(v[2])) < 1e-6 && abs(v[3]) < 1e-6   # the flat direction is θ1 - θ2
    end

    @testset "stack_residuals / block_rss: equal weighting per block" begin
        r, idx = stack_residuals(:short => fill(0.5, 10), :long => fill(0.5, 1000))
        b = block_rss(r, idx)
        @test b.short ≈ b.long ≈ 0.25
        r2, idx2 = stack_residuals(:a => fill(2.0, 3), :b => fill(2.0, 5); weights = (a = 2.0, b = 1.0))
        @test block_rss(r2, idx2).a ≈ 3.0 && block_rss(r2, idx2).b ≈ 20.0
        @test keys(idx) == (:short, :long) && length(r) == 1010
        # unpacking the residuals stored on a fit result
        fr = fit_residual(θ -> stack_residuals(:x => θ .- 1, :y => fill(θ[1] - 1, 7))[1], [0.0, 0.0]; step = 1e-4)
        @test sum(block_rss(fr, stack_residuals(:x => zeros(2), :y => zeros(7))[2])) < 1e-12
    end

    @testset "cmaes: global minimum, deterministic, one mapper call per generation" begin
        r = cmaes(rosen, [-1.0, 2.0]; maxgen = 400, sigma0 = 0.5, seed = 3)
        @test r.params ≈ [1.0, 1.0] atol = 1e-3
        @test r.meta.kind === :residual && r.cost < 1e-8
        r2 = cmaes(rosen, [-1.0, 2.0]; maxgen = 400, sigma0 = 0.5, seed = 3)
        @test r2.params == r.params                            # fixed seed -> identical run
        calls = Ref(0)
        cm(f, xs) = (calls[] += 1; map(f, xs))
        r3 = cmaes(θ -> sum(abs2, θ .- [0.5, -0.5, 2.0, 1.0, 0.0]), zeros(5); maxgen = 200, mapper = cm, seed = 1)
        @test r3.meta.kind === :scalar
        @test r3.params ≈ [0.5, -0.5, 2.0, 1.0, 0.0] atol = 1e-3
        @test calls[] == r3.meta.iters                         # each generation is one batch
        # bounded + log-transformed search stays in the domain
        r4 = cmaes(θ -> [θ[1] - 0.25, log(θ[2]) - log(30.0)], [0.9, 1.0];
                   bounds = [(0.0, 1.0), nothing], transform = [:linear, :log], maxgen = 200, seed = 2)
        @test 0 <= r4.params[1] <= 1 && r4.params[2] > 0
        @test r4.params ≈ [0.25, 30.0] rtol = 1e-3
        # a residual-mode cmaes result feeds the existing diagnostics
        @test isfinite(info_criteria(r).bic)
    end
end
