# Shared numerical kernels for the inference layer, factored out of the three formerly-duplicated copies: one
# Levenberg-Marquardt / Gauss-Newton step (minimization convention), one central finite-difference Jacobian, one
# eigen-robust Fisher->covariance inverse, and the SVD rank/condition report. The physics-aware forward-
# sensitivity Jacobian lives in fit.jl (it propagates ∂c/∂θ); everything here is pure linear algebra.

# Clamp θ against per-parameter bounds: nothing | (lo,hi) for all | Vector of (nothing | (lo,hi)).
function _clamp(θ, bounds)
    bounds === nothing && return θ
    out = copy(θ)
    for a in eachindex(out)
        b = bounds isa Tuple ? bounds : (a <= length(bounds) ? bounds[a] : nothing)
        b === nothing && continue
        out[a] = clamp(out[a], float(b[1]), float(b[2]))
    end
    return out
end

# One Levenberg-Marquardt inner step (MIN convention). `grad` = ∇cost, `H` = Gauss-Newton Hessian; grow λ until a
# trial point lowers `costfn`. Returns (θnew, λnew, improved). The joint fitter feeds the exact-adjoint gradient
# with the sensitivity-Jacobian Hessian; the separable fitter feeds the residual-Jacobian normal equations.
function _lm_step(θ, cost_cur, grad, H, costfn, bounds, λ;
                  grow = 4.0, shrink = 0.5, λmin = 1e-12, λmax = 1e10, tries = 8)
    Hs = Symmetric(Matrix(H))
    for _ in 1:tries
        Δ = -((Hs + λ * I) \ grad)
        θtry = _clamp(θ .+ Δ, bounds)
        if costfn(θtry) < cost_cur
            return θtry, max(λ * shrink, λmin), true
        else
            λ = min(λ * grow, λmax)
        end
    end
    return θ, λ, false
end

# Batched LM step: the same damping ladder as `_lm_step` (λ, grow·λ, grow²·λ, ...), but every trial point is
# evaluated in ONE `mapper` batch and the first improving rung is taken, so the accepted step is identical to the
# sequential `_lm_step`; only the number of cost evaluations changes (all rungs instead of up to the first success).
# For expensive black-box costs evaluated on parallel workers. With `valfn` (e.g. the residual vector) the batch
# evaluates valfn and `cost_of(θ, val)` gives each cost; the accepted rung's val is returned too, so the caller
# needn't re-evaluate it. Returns (θ, λ, improved, val_or_nothing).
function _lm_step_batched(θ, cost_cur, grad, H, costfn, bounds, λ; mapper = map, valfn = nothing,
                          cost_of = nothing, grow = 4.0, shrink = 0.5, λmin = 1e-12, λmax = 1e10, tries = 8)
    Hs = Symmetric(Matrix(H))
    λs = [min(λ * grow^k, λmax) for k in 0:tries - 1]
    trials = [_clamp(θ .+ (-((Hs + l * I) \ grad)), bounds) for l in λs]
    vals = valfn === nothing ? nothing : mapper(valfn, trials)
    costs = vals === nothing ? mapper(costfn, trials) : [cost_of(t, v) for (t, v) in zip(trials, vals)]
    k = findfirst(<(cost_cur), costs)
    k === nothing && return θ, λs[end], false, nothing
    return trials[k], max(λs[k] * shrink, λmin), true, vals === nothing ? nothing : vals[k]
end

# Central finite-difference Jacobian of a vector function `vecfn: θ -> Vector`. Serves the structural `:findiff`
# Fisher path, the separable residual Jacobian, and the black-box residual fitter from one implementation.
# Step per parameter: ε·scale[a], with the default scale max(|θ_a|, 1). All 2·nθ evaluations are built first and
# handed to `mapper` as ONE batch (default `map`; pass `pmap` to run a whole Jacobian wave on Distributed workers).
function _fd_jac(vecfn, θ; ε = 1e-5, scale = nothing, mapper = map)
    nθ = length(θ)
    h = [ε * (scale === nothing ? max(abs(θ[a]), 1.0) : float(scale isa Number ? scale : scale[a])) for a in 1:nθ]
    pts = Vector{typeof(copy(θ))}(undef, 2nθ)
    for a in 1:nθ
        θp = copy(θ); θp[a] += h[a]; θm = copy(θ); θm[a] -= h[a]
        pts[2a - 1] = θp; pts[2a] = θm
    end
    vals = mapper(vecfn, pts)
    J = zeros(length(vals[1]), nθ)
    for a in 1:nθ
        J[:, a] = (vals[2a - 1] .- vals[2a]) ./ (2h[a])
    end
    return J
end

# Levenberg-Marquardt on a real residual stack: the shared loop behind the separable (VARPRO) fit and the black-box
# `fit_residual`. Each iteration: r = stackfn(θ), J = jacfn(stackfn, θ), Gauss-Newton H = JᵀJ, grad = Jᵀr, then one
# `_lm_step`. An optional GaussianPrior adds its MAP ridge (H += Λ, grad += Λ(θ-μ), cost += ½(θ-μ)ᵀΛ(θ-μ)). Stops
# after `iters`, or after `patience` iterations whose cost change is <= tol. With `trialmapper` the damping ladder
# is evaluated as one batch (`_lm_step_batched`; same accepted step). A one-entry cache of the last stackfn value
# removes the repeated evaluations at the current point (start-of-iteration residual, the history cost), so with a
# trialmapper no serial evaluation happens inside the loop. Returns (θ, history, λ, r) with r = stackfn(θ).
function _lm_residual(stackfn, θ0; bounds = nothing, prior = nothing, iters::Int = 60, damping::Real = 1e-2,
                      jacfn = (f, θ) -> _fd_jac(f, θ), tol::Real = 0.0, patience::Int = typemax(Int),
                      verbose::Bool = false, label::String = "fit", trialmapper = nothing)
    θ = copy(θ0); λ = float(damping); nθ = length(θ)
    Λ = prior === nothing ? nothing : _prior_precision(prior, nθ)
    pcost(θv) = Λ === nothing ? 0.0 : 0.5 * dot(θv .- prior.mean, Λ * (θv .- prior.mean))
    last = Ref{Any}(nothing)                                 # (θ, stackfn(θ)) of the most recent evaluation
    cstack = θv -> begin
        c = last[]
        (c !== nothing && c[1] == θv) && return c[2]
        v = stackfn(θv); last[] = (copy(θv), v); return v
    end
    costfn = θv -> 0.5 * sum(abs2, cstack(θv)) + pcost(θv)
    history = Float64[costfn(θ)]; stall = 0
    for it in 1:iters
        r0 = cstack(θ)
        J = jacfn(stackfn, θ)
        H = J' * J; grad = J' * r0; cost_cur = 0.5 * sum(abs2, r0)
        if Λ !== nothing
            d = θ .- prior.mean
            H = H + Λ; grad = grad + Λ * d; cost_cur += 0.5 * dot(d, Λ * d)
        end
        if trialmapper === nothing
            θ, λ, _ = _lm_step(θ, cost_cur, grad, H, costfn, bounds, λ)
        else
            θ, λ, ok, rv = _lm_step_batched(θ, cost_cur, grad, H, costfn, bounds, λ; mapper = trialmapper,
                                            valfn = stackfn, cost_of = (t, v) -> 0.5 * sum(abs2, v) + pcost(t))
            ok && (last[] = (copy(θ), rv))
        end
        push!(history, costfn(θ))
        verbose && @info label iter=it cost=history[end] damping=λ
        if abs(history[end - 1] - history[end]) <= tol
            stall += 1; stall >= patience && break
        else
            stall = 0
        end
    end
    return θ, history, λ, cstack(θ)
end

# Eigen-robust inverse of a (possibly rank-deficient) symmetric Fisher/Gram: a flat direction's variance is
# capped at 1/tol instead of throwing, so an unidentifiable F yields a finite covariance with a blown-up
# (but bounded) flat-direction variance. Returns the covariance, the eigensystem, and the condition number.
function _fisher_cov(F; rtol = 1e-12)
    ev = eigen(Symmetric(Matrix(F))); λ = ev.values; V = ev.vectors
    tol = rtol * max(maximum(λ), eps())
    λinv = [l > tol ? 1 / l : 1 / tol for l in λ]
    cov = V * Diagonal(λinv) * V'
    return (; covariance = cov, values = λ, vectors = V, condition = maximum(λ) / max(minimum(λ), tol))
end

# Build the uncertainty NamedTuple from a Fisher matrix (optionally scaling the covariance by σ², for the VARPRO
# path whose residual is in σ-units). correlation is the normalized covariance.
function _uncertainty_from_fisher(F; covscale = 1.0)
    fc = _fisher_cov(F)
    cov = covscale .* fc.covariance
    nθ = size(cov, 1)
    corr = [cov[i, j] / sqrt(max(cov[i, i] * cov[j, j], eps())) for i in 1:nθ, j in 1:nθ]
    return (; stderr = sqrt.(max.(diag(cov), 0.0)), covariance = cov, correlation = corr,
            fisher = Matrix(F), condition = fc.condition,
            identifiability = (; values = fc.values, vectors = fc.vectors))
end

# SVD rank + condition number of a measurement map (for tomography informational completeness).
function _rank_condition(S; rtol = 1e-9)
    isempty(S) && return (; rank = 0, condition = Inf)
    tol = rtol * first(S); rk = count(>(tol), S)
    return (; rank = rk, condition = rk == 0 ? Inf : first(S) / S[rk])
end
