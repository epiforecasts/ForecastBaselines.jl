"""
    OptimisationInfo(converged::Bool, iterations::Int)

Whether the optimiser that fitted a model met its convergence criterion, and how many
iterations it took. Models fitted by numerical optimisation (ARMA, INARCH, ETS) record
it, and `has_converged` reports it.
"""
struct OptimisationInfo
    converged::Bool
    iterations::Int
end

# Record how the optimisation went, and warn when it stopped without converging. The
# warning is shown once per model type in a session, as fitting many series would
# otherwise repeat it, and one model's warning should not silence another's.
function optimisation_info(result, model_name::AbstractString)
    info = OptimisationInfo(Optim.converged(result), Optim.iterations(result))
    if !info.converged
        @warn "The $model_name fit stopped after $(info.iterations) iterations without " *
            "converging, so its parameters may not be the best fit. Use " *
            "`has_converged(fitted)` to check each fit; this warning is shown once per " *
            "model type." maxlog = 1 _id = Symbol(model_name, "_not_converged")
    end
    return info
end

"""
    has_converged(fitted::AbstractFittedModel) -> Union{Bool, Nothing}

Whether the optimiser that fitted `fitted` converged. Returns `nothing` for models that
are not fitted by numerical optimisation, or that were built without one.
"""
has_converged(fitted::AbstractFittedModel) = nothing

function _lbfgs_ad(
        obj, u0::AbstractVector, prep = nothing;
        iters::Int = 500, g_tol::Real = 1.0e-6
    )
    backend = AutoForwardDiff()
    p = isnothing(prep) ? prepare_gradient(obj, backend, u0) : prep
    cache_u = similar(u0)
    fill!(cache_u, NaN)
    cache_val = Ref(0.0)
    cache_g = similar(u0)
    function _eval!(u)
        if u != cache_u
            copyto!(cache_u, u)
            val, grad = value_and_gradient(obj, p, backend, u)
            cache_val[] = (isfinite(val) || val == -Inf) ? Float64(val) : 1.0e8
            if isfinite(val) && all(isfinite, grad)
                copyto!(cache_g, grad)
            else
                fill!(cache_g, 0.0)
            end
        end
        return nothing
    end
    f_obj(u) = (_eval!(u); cache_val[])
    g_obj!(G, u) = (_eval!(u); copyto!(G, cache_g); G)
    return try
        optimize(
            f_obj, g_obj!, u0, LBFGS(),
            Optim.Options(iterations = iters, g_tol = g_tol)
        )
    catch err
        err isa Union{AssertionError, DomainError} || rethrow()
        nothing
    end
end

function _optimise_ad(
        obj, u0::AbstractVector;
        lbfgs_iters::Int = 500, nm_iters::Int = 2000, g_tol::Real = 1.0e-6
    )
    res = _lbfgs_ad(obj, u0; iters = lbfgs_iters, g_tol = g_tol)
    if isnothing(res) || !Optim.converged(res) || !isfinite(Optim.minimum(res))
        start_nm = (!isnothing(res) && isfinite(Optim.minimum(res))) ? res.minimizer : u0
        nm_res = optimize(obj, start_nm, NelderMead(), Optim.Options(iterations = nm_iters))
        if isnothing(res) || !isfinite(Optim.minimum(res)) || Optim.minimum(nm_res) < Optim.minimum(res)
            res = nm_res
        end
    end
    return res
end
