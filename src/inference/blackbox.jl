# Black-box (residual-function) fitting: fit ANY model given only `resfn(θ) -> Vector{Float64}` (a simulation plus
# a scoring step), for problems outside the structural `fit` (no measured FID, nonlinear feedback, parameters that
# are not generator coefficients, expensive evaluations). Built on the shared kernels: the LM core `_lm_residual`,
# the batched `_fd_jac`, `_clamp`, `_uncertainty_from_fisher`, and GaussianPrior. Every entry point returns the
# standard fit-result NamedTuple, so cost / loglik / info_criteria / fit_report / multistart / uncertainty apply.
#
# Residuals are stored packed in pairs, r[2i-1] + i·r[2i], so the complex-sample conventions of rss/nobs hold:
# nobs(result) = length(r) (rounded up to even).

using Random

# ---------------------------------------------------------------------------------------------------------------
# Parameter transforms: optimize in an unconstrained internal coordinate u, report θ.
#   :linear  u = θ                  (box bounds, if any, are enforced by clamping)
#   :log     u = log θ              (θ > 0; bounds, if any, clamp log θ)
#   :logit   u = log((θ-lo)/(hi-θ)) (θ in (lo, hi); needs bounds)
# ---------------------------------------------------------------------------------------------------------------
_tvec(transform, n) = transform === nothing ? fill(:linear, n) :
                      transform isa Symbol ? fill(transform, n) : Symbol[t for t in transform]
_bvec(bounds, n) = bounds === nothing ? Any[nothing for _ in 1:n] :
                   bounds isa Tuple ? Any[bounds for _ in 1:n] : Any[b for b in bounds]

function _to_u(θ, T, B)
    return [T[a] === :linear ? float(θ[a]) :
            T[a] === :log    ? log(float(θ[a])) :
            (θa = clamp(float(θ[a]), B[a][1] + 1e-12 * (B[a][2] - B[a][1]), B[a][2] - 1e-12 * (B[a][2] - B[a][1]));
             log((θa - B[a][1]) / (B[a][2] - θa))) for a in eachindex(θ)]
end
function _to_θ(u, T, B)
    return [T[a] === :linear ? u[a] :
            T[a] === :log    ? exp(u[a]) :
            B[a][1] + (B[a][2] - B[a][1]) / (1 + exp(-u[a])) for a in eachindex(u)]
end
# bounds in u coordinates (logit needs none), and the natural finite-difference / search scale per coordinate
function _u_bounds(T, B)
    return Any[T[a] === :logit || B[a] === nothing ? nothing :
               T[a] === :log ? (log(float(B[a][1])), log(float(B[a][2]))) : (float(B[a][1]), float(B[a][2]))
               for a in eachindex(T)]
end
function _u_scale(θ, T, B)
    return [T[a] === :linear ? (B[a] === nothing ? max(abs(float(θ[a])), 1.0) : float(B[a][2] - B[a][1])) : 1.0
            for a in eachindex(T)]
end
function _check_transforms(T, B)
    for a in eachindex(T)
        T[a] in (:linear, :log, :logit) || throw(ArgumentError("transform $(T[a]) for parameter $a: use :linear, :log or :logit"))
        T[a] === :logit && B[a] === nothing && throw(ArgumentError("transform :logit for parameter $a needs bounds"))
    end
end

_pack(r) = (n = length(r); ComplexF64[complex(r[2i - 1], 2i <= n ? r[2i] : 0.0) for i in 1:cld(n, 2)])
_unpack(c) = (out = Vector{Float64}(undef, 2length(c)); for (i, z) in enumerate(c); out[2i - 1] = real(z); out[2i] = imag(z); end; out)

"""
    fd_jacobian(resfn, θ; step = 0.02, scale = nothing, mapper = map) -> Matrix

Central finite-difference Jacobian of a residual function `resfn(θ) -> Vector` at `θ`. The step for parameter a is
`step * scale[a]` (default `scale = max(|θ_a|, 1)`, a relative step). All `2·length(θ)` evaluations are passed to
`mapper` as one batch, so `mapper = pmap` (Distributed) runs a whole Jacobian in one parallel wave. The default
2% step suits rough black-box objectives; for a smooth model use a smaller one.

# Examples
```jldoctest
julia> using RestrictedSpinDynamics.Inference

julia> J = fd_jacobian(θ -> [θ[1]^2, θ[1] * θ[2]], [3.0, 2.0]; step = 1e-6);

julia> round.(J; digits = 4)
2×2 Matrix{Float64}:
 6.0  0.0
 2.0  3.0
```
"""
fd_jacobian(resfn, θ; step::Real = 0.02, scale = nothing, mapper = map) =
    _fd_jac(resfn, Float64[float(x) for x in θ]; ε = step, scale = scale, mapper = mapper)

"""
    fit_residual(resfn, θ0; names = nothing, bounds = nothing, transform = nothing, prior = nothing,
                 iters = 30, step = 0.02, mapper = map, damping = 1e-2, tol = 0.0, patience = 4,
                 uncertainty = false, σ = nothing, verbose = false) -> fit-result NamedTuple

Black-box Levenberg-Marquardt fit of `θ` minimizing `½‖resfn(θ)/σ‖²`, for models outside the structural
[`fit`](@ref): `resfn(θ) -> Vector{Float64}` can wrap any simulation and scoring step (digitized data, feedback
models, non-generator parameters). It runs the same LM core as the separable [`fit`](@ref), with a batched
finite-difference Jacobian (pass `mapper = pmap` to evaluate each Jacobian wave in parallel; with a non-default
`mapper` the LM damping ladder is also evaluated as one batch, giving the same step as the sequential search).

- `bounds`: `(lo, hi)` for all or a per-parameter vector (`nothing` = unbounded).
- `transform`: `:linear` (default), `:log` (positive parameters, relative steps) or `:logit` (bounded; needs
  `bounds`), for all or per parameter. The optimizer works in the unconstrained coordinate; results are in θ.
- `prior::GaussianPrior` (θ coordinates): a MAP penalty, added as whitened residual rows. Pass residuals in noise
  units (or give `σ`) so the prior's weight relative to the data is meaningful.
- `step`: finite-difference step, relative to each coordinate's scale (bounds width for bounded linear
  parameters, |θ| otherwise, 1 in log/logit coordinates).
- `uncertainty = true`: attach the Laplace (Gauss-approximate) posterior via [`uncertainty`](@ref); `σ` unset
  estimates the noise as `√(RSS/(n − k))`.

Returns the standard fit-result NamedTuple; [`cost`](@ref), [`loglik`](@ref), [`info_criteria`](@ref),
[`fit_report`](@ref) (with `names`), [`multistart`](@ref) and [`uncertainty`](@ref) work on it. Residuals are
stored packed in complex pairs, so `nobs` = `length(resfn(θ))`, rounded up to even.

# Examples
```jldoctest
julia> using RestrictedSpinDynamics.Inference

julia> ts = 0:0.1:3; y = 2.0 .* exp.(-1.5 .* ts) .+ 0.1;

julia> r = fit_residual(θ -> θ[1] .* exp.(-θ[2] .* ts) .+ θ[3] .- y, [1.0, 1.0, 0.0];
                        transform = [:linear, :log, :linear], step = 1e-4, iters = 40);

julia> round.(r.params; digits = 3)
3-element Vector{Float64}:
 2.0
 1.5
 0.1
```
"""
function fit_residual(resfn, θ0; names = nothing, bounds = nothing, transform = nothing, prior = nothing,
                      iters::Int = 30, step::Real = 0.02, mapper = map, damping::Real = 1e-2, tol::Real = 0.0,
                      patience::Int = 4, uncertainty::Bool = false, σ = nothing, verbose::Bool = false)
    θ0 = Float64[float(x) for x in θ0]; n = length(θ0)
    T = _tvec(transform, n); B = _bvec(bounds, n); _check_transforms(T, B)
    prior = _as_prior(prior)
    σopt = σ === nothing ? 1.0 : float(σ)
    u0 = _to_u(θ0, T, B); ub = _u_bounds(T, B); us = _u_scale(θ0, T, B)
    datafn = u -> Float64[float(x) for x in resfn(_to_θ(u, T, B))] ./ σopt
    Lp = prior === nothing ? nothing : cholesky(Symmetric(_prior_precision(prior, n))).U
    stackfn = Lp === nothing ? datafn : (u -> vcat(datafn(u), Lp * (_to_θ(u, T, B) .- prior.mean)))
    u, history, _, rs = _lm_residual(stackfn, u0; bounds = ub, iters = iters, damping = damping,
                                 jacfn = (f, uv) -> _fd_jac(f, uv; ε = step, scale = us, mapper = mapper),
                                 tol = tol, patience = patience, verbose = verbose, label = "fit_residual",
                                 trialmapper = mapper === map ? nothing : mapper)
    θ = _to_θ(u, T, B)
    r = Lp === nothing ? rs : rs[1:end - n]                    # data rows at the optimum (cached; no re-evaluation)
    cost_ = 0.5 * sum(abs2, r)                                  # data misfit only (no prior), as in `fit`
    k = n; nobs_ = length(r)
    σhat = sqrt(sum(abs2, r) / max(nobs_ - k, 1))
    meta = (; kind = :residual, optimizer = :lm_fd, iters = length(history) - 1, resfn = resfn, names = names,
            transform = T, bounds = B, prior = prior, step = step, mapper = mapper, σ = σ, σopt = σopt)
    res = _make_result(θ, Any[], nothing, [_pack(r)], cost_, history, NaN, σhat * σopt, nothing, meta)
    uncertainty || return res
    return merge(res, (; uncertainty = _residual_uncertainty(res)))
end

# Laplace (Gauss-approximate) posterior of a residual fit at its optimum, in θ coordinates:
#   F = JᵀJ / s² + Λ_prior,  J = ∂(r/σopt)/∂θ (batched finite differences),  s² = 1 if σ was given, else RSS/(n − k).
function _residual_uncertainty(res; step = nothing)
    m = res.meta
    θ = res.params; n = length(θ)
    rf = m.resfn; so = m.σopt                                   # capture only these: the closure ships to workers
    datafn = θv -> Float64[float(x) for x in rf(θv)] ./ so
    sc = [m.transform[a] === :linear && m.bounds[a] !== nothing ? float(m.bounds[a][2] - m.bounds[a][1]) :
          max(abs(θ[a]), m.transform[a] === :linear ? 1.0 : 1e-12) for a in 1:n]
    J = _fd_jac(datafn, θ; ε = step === nothing ? m.step : step, scale = sc, mapper = m.mapper)
    r = _unpack(res.residuals[1])
    nobs_ = length(datafn(θ))
    # estimated noise variance; floored at eps() so an exact (noise-free) fit gives ~zero error bars, not Inf
    s2 = m.σ === nothing ? max(sum(abs2, r[1:nobs_]) / max(nobs_ - n, 1), eps()) : 1.0
    F = J' * J ./ s2
    m.prior === nothing || (F = F + _prior_precision(m.prior, n))
    return _uncertainty_from_fisher(F)
end

"""
    stack_residuals(blocks::Pair{Symbol}...; weights = :equal) -> (r, index)

Concatenate heterogeneous residual blocks (`:name => vector`) into one residual vector for [`fit_residual`](@ref)
or [`cmaes`](@ref). `weights = :equal` scales each block by `1/√nᵢ`, so every block counts once in the cost
whatever its length (a long spectral grid no longer swamps a short envelope); `:none` keeps raw residuals; a
NamedTuple of per-block σ divides each block by its σ. `index` is a NamedTuple of each block's row range, for
[`block_rss`](@ref).

Per-block σ keeps residuals in noise units (calibrated error bars and information criteria). `:equal` is a
modeling choice for blocks with unknown or structured errors: it rescales the effective noise, so fit it with
`σ = nothing` (noise estimated from the residuals) rather than `σ = 1`.

# Examples
```jldoctest
julia> using RestrictedSpinDynamics.Inference

julia> r, idx = stack_residuals(:short => fill(1.0, 4), :long => fill(1.0, 100));

julia> block_rss(r, idx)
(short = 1.0, long = 1.0)
```
"""
function stack_residuals(blocks::Pair{Symbol}...; weights = :equal)
    nms = Tuple(first(b) for b in blocks)
    vecs = [Float64[float(x) for x in last(b)] for b in blocks]
    w = weights === :equal ? [1 / sqrt(max(length(v), 1)) for v in vecs] :
        weights === :none  ? ones(length(vecs)) :
        [1 / float(getfield(weights, nm)) for nm in nms]
    r = reduce(vcat, (v .* wi for (v, wi) in zip(vecs, w)); init = Float64[])
    stops = cumsum(length.(vecs)); starts = stops .- length.(vecs) .+ 1
    return r, NamedTuple{nms}(Tuple(starts[i]:stops[i] for i in eachindex(vecs)))
end

"""
    block_rss(r_or_result, index) -> NamedTuple

Per-block residual sum of squares for the blocks of [`stack_residuals`](@ref): the contribution of each data set to
the cost. Accepts the stacked vector or a fit result (packed residuals are unpacked).
"""
function block_rss(x, index::NamedTuple)
    r = x isa AbstractVector{<:Real} ? x : _unpack(residuals(x)[1])
    return NamedTuple{keys(index)}(Tuple(sum(abs2, r[rg]) for rg in values(index)))
end

"""
    cmaes(f, θ0; bounds = nothing, transform = nothing, sigma0 = 0.3, popsize = nothing, maxgen = 50,
          mapper = map, seed = 0, tol = 1e-8, names = nothing, verbose = false) -> fit-result NamedTuple

Derivative-free global minimization by the covariance matrix adaptation evolution strategy (CMA-ES, (μ/μ_w, λ),
Hansen), for rough or multimodal black-box objectives where a Jacobian is unreliable; it is the global stage that
seeds [`fit_residual`](@ref). `f(θ)` returns a scalar cost or a residual vector (cost `½‖r‖²`; the result is then
a residual fit that [`uncertainty`](@ref) and [`info_criteria`](@ref) accept). Each generation's population is
evaluated as ONE `mapper` call (`pmap` for parallel workers).

The search runs in a normalized internal coordinate: `transform` as in [`fit_residual`](@ref), and bounded linear
parameters scaled by their bounds width, so `sigma0` is a fraction of the range (or log units for `:log`/`:logit`).
Box bounds are enforced by reflecting samples into the box (the update uses the repaired samples).
`popsize` defaults to `4 + ⌊3 ln n⌋`; stops after `maxgen` generations or when the step size falls below `tol`.
Deterministic for a fixed `seed`.

# Examples
```jldoctest
julia> using RestrictedSpinDynamics.Inference

julia> r = cmaes(θ -> [1 - θ[1], 10 * (θ[2] - θ[1]^2)], [-1.0, 2.0]; maxgen = 300, sigma0 = 0.5);

julia> round.(r.params; digits = 3)
2-element Vector{Float64}:
 1.0
 1.0
```
"""
function cmaes(f, θ0; bounds = nothing, transform = nothing, sigma0::Real = 0.3, popsize = nothing,
               maxgen::Int = 50, mapper = map, seed::Integer = 0, tol::Real = 1e-8, names = nothing,
               verbose::Bool = false)
    θ0 = Float64[float(x) for x in θ0]; n = length(θ0)
    T = _tvec(transform, n); B = _bvec(bounds, n); _check_transforms(T, B)
    us = _u_scale(θ0, T, B); ub = _u_bounds(T, B)
    # bounds in the normalized coordinate; samples are REFLECTED into the box and the update uses the repaired
    # sample (clamping instead would pile samples on the boundary, flatten the ranking and stall the mean there)
    vb = [ub[a] === nothing ? nothing : (ub[a][1] / us[a], ub[a][2] / us[a]) for a in 1:n]
    reflect(x, (lo, hi)) = (wd = hi - lo; y = mod(x - lo, 2wd); y > wd ? lo + 2wd - y : lo + y)   # (no `w`: it would rebind the CMA weights)
    repair(v) = [vb[a] === nothing ? v[a] : reflect(v[a], vb[a]) for a in 1:n]
    tox(v) = _to_θ(v .* us, T, B)                              # normalized internal v -> θ
    evalf(θ) = (y = f(θ); y isa Real ? (float(y), nothing) : (0.5 * sum(abs2, y), Float64[float(x) for x in y]))
    rng = Xoshiro(seed)
    λ = popsize === nothing ? 4 + floor(Int, 3 * log(n)) : Int(popsize); μ = λ ÷ 2
    w = log(μ + 0.5) .- log.(1:μ); w ./= sum(w); μeff = 1 / sum(abs2, w)
    cσ = (μeff + 2) / (n + μeff + 5); dσ = 1 + 2 * max(0, sqrt((μeff - 1) / (n + 1)) - 1) + cσ
    cc = (4 + μeff / n) / (n + 4 + 2μeff / n)
    c1 = 2 / ((n + 1.3)^2 + μeff); cμ = min(1 - c1, 2 * (μeff - 2 + 1 / μeff) / ((n + 2)^2 + μeff))
    chiN = sqrt(n) * (1 - 1 / (4n) + 1 / (21n^2))
    m = _to_u(θ0, T, B) ./ us; σ = float(sigma0)
    C = Matrix{Float64}(I, n, n); Bm = Matrix{Float64}(I, n, n); D = ones(n); pc = zeros(n); ps = zeros(n)
    best = (Inf, θ0, nothing); history = Float64[]; nevals = 0
    for g in 1:maxgen
        Z = randn(rng, n, λ); X = m .+ σ .* (Bm * (D .* Z))
        for k in 1:λ; X[:, k] = repair(X[:, k]); end
        Y = (X .- m) ./ σ                                       # steps of the repaired samples
        vals = mapper(evalf, [tox(X[:, k]) for k in 1:λ]); nevals += λ
        costs = first.(vals)
        idx = sortperm(costs)
        costs[idx[1]] < best[1] && (best = (costs[idx[1]], tox(X[:, idx[1]]), vals[idx[1]][2]))
        push!(history, best[1])
        Ysel = Y[:, idx[1:μ]]; yw = Ysel * w
        m = m .+ σ .* yw
        ps = (1 - cσ) .* ps .+ sqrt(cσ * (2 - cσ) * μeff) .* (Bm * ((Bm' * yw) ./ D))
        hσ = norm(ps) / sqrt(1 - (1 - cσ)^(2g)) < (1.4 + 2 / (n + 1)) * chiN
        pc = (1 - cc) .* pc .+ (hσ ? sqrt(cc * (2 - cc) * μeff) : 0.0) .* yw
        C = (1 - c1 - cμ) .* C .+ c1 .* (pc * pc' .+ (hσ ? 0.0 : cc * (2 - cc)) .* C) .+ cμ .* (Ysel * Diagonal(w) * Ysel')
        σ *= exp((cσ / dσ) * (norm(ps) / chiN - 1))
        ev = eigen(Symmetric(C)); D = sqrt.(max.(ev.values, 1e-20)); Bm = ev.vectors
        verbose && @info "cmaes" gen=g best=best[1] sigma=σ
        σ * maximum(D) < tol && break
    end
    θ = best[2]; rvec = best[3]
    resid = rvec === nothing ? [ComplexF64[]] : [_pack(rvec)]
    σhat = rvec === nothing ? NaN : sqrt(sum(abs2, rvec) / max(length(rvec) - n, 1))
    meta = (; kind = rvec === nothing ? :scalar : :residual, optimizer = :cmaes, iters = length(history),
            evals = nevals, resfn = f, names = names, transform = T, bounds = B, prior = nothing, step = 0.02,
            mapper = mapper, σ = nothing, σopt = 1.0, final_sigma = σ)
    return _make_result(θ, Any[], nothing, resid, best[1], history, NaN, σhat, nothing, meta)
end
