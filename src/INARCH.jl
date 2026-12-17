"""
    INARCHModel(;p = 1, s = 0, k = 1, nb = false)

Integer-valued Autoregressive Conditional Heteroskedasticity model for count data.

Specialized model for non-negative integer-valued time series such as counts,
frequencies, or occurrence data. Captures autoregressive dynamics in the
conditional mean with optional seasonality and overdispersion.

# Fields
- `p::Int`: Autoregressive order (number of lagged counts)
- `s::Int`: Seasonal period (0 for no seasonality, default: 0)
- `k::Int`: Number of harmonic components for seasonality (default: 1)
- `nb::Bool`: Use negative binomial distribution instead of Poisson (default: false)

# Mathematical Model
λ_t = μ_t (β₀ + ∑_{i=1}^p α_i Y_{t-i}/μ_{t-i})

where:
- Y_t ~ Poisson(λ_t) or NegativeBinomial(λ_t, ϕ) if nb=true
- λ_t is the conditional mean (intensity)
- μ_t is the seasonal component, 1 when s = 0

# Seasonality Specification
When s > 0, the seasonal component is the exponential of a sum of harmonics:
log μ_t = ∑_{j=1}^k [γ_{2j-1} sin(2πjt/s) + γ_{2j} cos(2πjt/s)]
"""
struct INARCHModel <: AbstractBaselineModel
    p::Int
    s::Int
    k::Int
    nb::Bool
    function INARCHModel(; p = 1, s = 0, k = 1, nb = false)
        (s >= 0) || throw(ArgumentError("Seasonality must be a non-negative integer"))
        if s == 0
            k = 0
        end
        (k >= 0) || throw(ArgumentError("Number of harmonic waves must be a positive integer"))
        if k == 0
            s = 0
        end
        return new(p, s, k, nb)
    end
end

"""
    INARCHParameter(β₀, α, ϕ, γ)

Parameters for fitted INARCH model.

# Fields
- `β₀::Real`: Intercept
- `α::AbstractVector`: Autoregressive coefficients for lagged counts
- `ϕ::Real`: Overdispersion parameter (for negative binomial, Inf if Poisson)
- `γ::AbstractVector`: Seasonal harmonic coefficients (empty if no seasonality)

# Parameter Constraints
- β₀ > 0: Positive baseline intensity
- α_i ≥ 0: Non-negative autoregressive effects
- ∑α_i < 1: Stationarity condition
- ϕ > 0: Positive overdispersion (when nb=true)
"""
struct INARCHParameter{T <: Real, V <: AbstractVector{T}} <: AbstractModelParameters
    β0::T
    α::V
    ϕ::T
    γ::V
    function INARCHParameter(β0::Real, α, ϕ::Real, γ)
        α_vec = (α isa AbstractVector) ? α : [α]
        γ_vec = (γ isa AbstractVector) ? γ : [γ]
        T = float(promote_type(typeof(β0), eltype(α_vec), typeof(ϕ), eltype(γ_vec)))
        α_c = isempty(α_vec) ? similar(γ_vec, T, 0) : (eltype(α_vec) === T ? α_vec : T.(α_vec))
        γ_c = isempty(γ_vec) ? similar(α_c, T, 0) : (eltype(γ_vec) === T ? γ_vec : T.(γ_vec))
        V = promote_type(typeof(α_c), typeof(γ_c))
        return new{T, V}(T(β0), convert(V, α_c), T(ϕ), convert(V, γ_c))
    end
end

function Adapt.adapt_structure(to, p::INARCHParameter)
    return INARCHParameter(
        Adapt.adapt(to, p.β0),
        Adapt.adapt(to, p.α),
        Adapt.adapt(to, p.ϕ),
        Adapt.adapt(to, p.γ)
    )
end

"""
    INARCHEstimationSetting()

Estimation settings for INARCH model.

Empty struct as INARCH uses standard maximum likelihood estimation
with automatic constraint handling. Included for interface consistency.
"""
struct INARCHEstimationSetting <: AbstractEstimationSetting end

"""
    INARCHFitted

Container for fitted INARCH model.

# Fields
- `x::AbstractVector{<:Integer}`: Original integer time series data
- `model::INARCHModel`: Model specification
- `par::INARCHParameter`: Estimated parameters  
- `estimation_setting::INARCHEstimationSetting`: Settings used
- `temporal_info::TemporalInfo`: Temporal metadata
- `optimisation::Union{OptimisationInfo, Nothing}`: Convergence summary from the optimiser

Note: Data must be integer-valued for INARCH modeling.
"""
struct INARCHFitted{T <: Real, V <: AbstractVector{T}, VX <: AbstractVector{<:Integer}} <: AbstractFittedModel
    x::VX
    model::INARCHModel
    par::INARCHParameter{T, V}
    estimation_setting::INARCHEstimationSetting
    temporal_info::TemporalInfo
    optimisation::Union{OptimisationInfo, Nothing}
    function INARCHFitted(
            x::AbstractVector,
            model::INARCHModel,
            par::INARCHParameter{T, V},
            estimation_setting::INARCHEstimationSetting,
            temporal_info::TemporalInfo = TemporalInfo(),
            optimisation::Union{OptimisationInfo, Nothing} = nothing
        ) where {T <: Real, V <: AbstractVector{T}}
        x_int = eltype(x) <: Integer ? x : Int.(x)
        return new{T, V, typeof(x_int)}(
            x_int, model, par, estimation_setting, temporal_info, optimisation
        )
    end
end

# Evaluate harmonic seasonality μ_t = exp(∑ (γ_j sin(ω_j t) + γ_{k+j} cos(ω_j t))).
function _inarch_seas(
        γ::AbstractVector, t_range::AbstractUnitRange{Int}, s::Int, k::Int
    )
    T = eltype(γ) <: AbstractFloat ? eltype(γ) : Float64
    n = length(t_range)
    (s == 0 || k == 0) && return fill!(similar(γ, T, n), one(T))
    inv_s = 2π / s
    B_host = Matrix{T}(undef, n, 2 * k)
    @inbounds for (idx, t) in enumerate(t_range)
        for kk in 1:k
            ω = kk * inv_s * t
            B_host[idx, kk] = T(sin(ω))
            B_host[idx, k + kk] = T(cos(ω))
        end
    end
    B = γ isa Array ? B_host : copyto!(similar(γ, T, n, 2 * k), B_host)
    return exp.(B * γ)
end

# INARCH conditional intensity λ_t = μ_t (β0 + ∑ α_i x_{t-i} / μ_{t-i}) for t = p+1:T.
# Note that `Convolution` adds `add` after `gain`, so we multiply by `seas` outside.
function _inarch_intensity(
        β0::Real, α::AbstractVector, γ::AbstractVector,
        x::AbstractVector, s::Int, k::Int
    )
    T_len = length(x)
    p = length(α)
    if s == 0 || k == 0
        if p == 0
            T_el = float(promote_type(typeof(β0), eltype(α), eltype(x)))
            return fill!(similar(x, T_el, T_len), T_el(β0))
        end
        T_x = float(promote_type(eltype(α), eltype(x)))
        x_in = eltype(x) === T_x ? x : T_x.(x)
        return Convolution(α; lags = 1:p)(x_in; add = β0)[(p + 1):T_len]
    end
    seas = _inarch_seas(γ, 1:T_len, s, k)
    xScl = x ./ seas
    λ_full = p > 0 ? Convolution(α; lags = 1:p)(xScl; add = β0) .* seas : β0 .* seas
    return λ_full[(p + 1):T_len]
end

@inline function _inarch_loggamma_core(z::T) where {T <: Real}
    Tf = float(T)
    zm1 = Tf(z) - one(Tf)
    x = Tf(0.99999999999980993) +
        Tf(676.5203681218851) / (zm1 + Tf(1)) +
        Tf(-1259.1392167224028) / (zm1 + Tf(2)) +
        Tf(771.32342877765313) / (zm1 + Tf(3)) +
        Tf(-176.61502916214059) / (zm1 + Tf(4)) +
        Tf(12.507343278686905) / (zm1 + Tf(5)) +
        Tf(-0.13857109526572012) / (zm1 + Tf(6)) +
        Tf(9.9843695780195716e-6) / (zm1 + Tf(7)) +
        Tf(1.5056327351493116e-7) / (zm1 + Tf(8))
    t = zm1 + Tf(7.5)
    return Tf(0.9189385332046727) + (zm1 + Tf(0.5)) * log(t) - t + log(x)
end

@inline function _inarch_loggamma(z::T) where {T <: Real}
    Tf = float(T)
    zf = Tf(z)
    return zf < Tf(0.5) ? _inarch_loggamma_core(zf + one(Tf)) - log(zf) : _inarch_loggamma_core(zf)
end

# Use asymptotic expansion of log(Γ(x+ϕ)/(Γ(ϕ)ϕ^x)) at large ϕ to avoid Float64 cancellation.
@inline function _inarch_nb_logpmf(x::Tx, λ::Tl, ϕ::Tp) where {Tx <: Real, Tl <: Real, Tp <: Real}
    Tf = promote_type(float(Tx), float(Tl), float(Tp))
    xf, λf, ϕf = Tf(x), Tf(λ), Tf(ϕ)
    lg_x1 = _inarch_loggamma(xf + one(Tf))
    if ϕf > Tf(1.0e4) * (xf + one(Tf))
        invϕ = one(Tf) / ϕf
        xm1 = xf - one(Tf)
        c = xf * xm1 * invϕ * (Tf(0.5) - (Tf(2) * xf - one(Tf)) * invϕ / Tf(12) + xf * xm1 * invϕ * invϕ / Tf(12))
        return c - lg_x1 - ϕf * log1p(λf * invϕ) + xf * (log(λf) - log1p(λf * invϕ))
    end
    r = λf / ϕf
    return _inarch_loggamma(xf + ϕf) - _inarch_loggamma(ϕf) - lg_x1 -
        ϕf * log1p(r) + xf * (log(λf) - log(ϕf) - log1p(r))
end

# Explicit arithmetic NLL avoids Distributions struct broadcasting that drops tangents
# under Mooncake on device arrays.
function _inarch_nll(
        β0::Real, α::AbstractVector, ϕ::Real, γ::AbstractVector,
        x::AbstractVector, model::INARCHModel
    )
    λ = _inarch_intensity(β0, α, γ, x, model.s, model.k)
    El_x = float(eltype(x))
    x_sub = eltype(x) === El_x ? x[(model.p + 1):end] : El_x.(x[(model.p + 1):end])
    if model.nb
        ϕ_t = float(ϕ)
        return -sum(_inarch_nb_logpmf.(x_sub, λ, ϕ_t))
    end
    return sum(λ .- x_sub .* log.(λ) .+ _inarch_loggamma.(x_sub .+ one(El_x)))
end

# Smooth unconstrained -> constrained INARCH parameter map:
# β0 = softplus(u[1]) + 1e-8, α = softmax-with-slack (α_i > 0, ∑ α_i < 1), ϕ = exp(u_ϕ) + 1e-6.
function _inarch_unpack(u::AbstractVector, model::INARCHModel)
    p = model.p
    k = model.k
    nb = model.nb
    El = float(eltype(u))

    u1 = u[1]
    β0 = (u1 > El(30) ? u1 : log1p(exp(u1))) + El(1.0e-8)

    α = if p > 0
        u_a = u[2:(1 + p)]
        m_a = max(zero(El), maximum(u_a))
        exps = exp.(u_a .- m_a)
        exps ./ (exp(-m_a) + sum(exps))
    else
        El[]
    end

    ϕ = nb ? exp(u[2 + p]) + El(1.0e-6) : El(Inf)
    γ = k > 0 ? u[(2 + p + (nb ? 1 : 0)):end] : El[]
    return β0, α, ϕ, γ
end

"""
    fit_baseline(x::AbstractVector{Int}, model::INARCHModel;
                setting::Union{INARCHEstimationSetting, Nothing} = INARCHEstimationSetting(),
                temporal_info::TemporalInfo = TemporalInfo()) -> INARCHFitted
    fit_baseline(x::AbstractVector{Real}, model::INARCHModel; ...) -> INARCHFitted

Fit INARCH model using maximum likelihood estimation.

# Arguments
- `x::AbstractVector{Int}` or `AbstractVector{Real}`: Integer time series data
- `model::INARCHModel`: Model specification
- `setting`: Estimation settings (optional)
- `temporal_info`: Temporal metadata (optional)

# Returns
- `INARCHFitted`: Fitted model with estimated parameters

# Estimation Method
1. **Likelihood Construction**
2. **Parameter Constraints**: Smooth unconstrained parameterisation for positivity and stationarity
3. **Optimisation**: L-BFGS with automatic differentiation, falling back to Nelder-Mead
4. **Initialisation**: Method-of-moments starting values
"""
function fit_baseline(
        x::AbstractVector{<:Integer},
        model::INARCHModel;
        setting::Union{INARCHEstimationSetting, Nothing} = INARCHEstimationSetting(),
        temporal_info::TemporalInfo = TemporalInfo()
    )
    if isnothing(setting)
        setting = INARCHEstimationSetting()
    end

    p = model.p
    k = model.k
    nb = model.nb
    β0_init = max(mean(x) / 2, 0.1)
    u_β0 = β0_init > 30.0 ? β0_init : log(expm1(β0_init))
    u_α = p > 0 ? fill(-log(p), p) : Float64[]
    u_ϕ = nb ? [log(3.0)] : Float64[]
    u_γ = zeros(2 * k)
    u0 = vcat([u_β0], u_α, u_ϕ, u_γ)

    obj = function (u)
        β0, α, ϕ, γ = _inarch_unpack(u, model)
        return _inarch_nll(β0, α, ϕ, γ, x, model)
    end
    result = _optimise_ad(obj, u0)

    β0, α, ϕ, γ = _inarch_unpack(result.minimizer, model)
    par = INARCHParameter(β0, α, ϕ, γ)
    return INARCHFitted(x, model, par, setting, temporal_info, optimisation_info(result, "INARCH"))
end

function fit_baseline(
        x::AbstractVector{T1},
        model::INARCHModel;
        setting::Union{INARCHEstimationSetting, Nothing} = INARCHEstimationSetting(),
        temporal_info::TemporalInfo = TemporalInfo()
    ) where {T1 <: Real}
    if isnothing(setting)
        setting = INARCHEstimationSetting()
    end
    if all(isinteger, x)
        return fit_baseline(Int64.(x), model, setting = setting, temporal_info = temporal_info)
    else
        throw(ArgumentError("Time series must be integer."))
    end
end

has_converged(fitted::INARCHFitted) = isnothing(fitted.optimisation) ? nothing : fitted.optimisation.converged

"""
    point_forecast(fitted::INARCHFitted, horizon::Union{Vector{Int}, Int, UnitRange{Int}}) -> AbstractVector

Generate point forecasts from fitted INARCH model.

# Arguments
- `fitted::INARCHFitted`: Fitted INARCH model
- `horizon`: Forecast horizons

# Returns
- `AbstractVector`: Point forecasts (conditional expectations)

# Forecasting Method
Computes conditional expectations recursively:
λ_{T+h} = μ_{T+h} (β₀ + ∑_{i=1}^p α_i X̂_{T+h-i}/μ_{T+h-i})

where:
- Use historical data X_t for h ≤ i
- Use previous forecasts X̂_{T+h-i} for h > i
- μ_t is the seasonal component from the fitted harmonics
"""
function point_forecast(
        fitted::INARCHFitted,
        horizon::Union{Vector{Int}, Int, UnitRange{Int}}
    )
    if horizon isa Int
        horizon = collect(1:horizon)
    end
    if horizon isa UnitRange{Int}
        horizon = collect(horizon)
    end

    all(horizon .> 0) || throw(ArgumentError("Horizons must be non-negative."))
    length(horizon) > 0 || throw(ArgumentError("Valid forecast horizons must be provided."))

    x = fitted.x
    T = length(x)
    model = fitted.model
    p = model.p
    s = model.s
    k = model.k

    β0 = fitted.par.β0
    α = fitted.par.α
    γ = fitted.par.γ
    hMax = maximum(horizon)

    if s == 0 || k == 0
        T_el = float(promote_type(typeof(β0), eltype(α), eltype(x)))
        fc_point = if p > 0
            xOld = x[(T - p + 1):T]
            xOld_f = eltype(xOld) === T_el ? xOld : T_el.(xOld)
            Recurrence(α)(; history = xOld_f, add = fill!(similar(α, T_el, hMax), T_el(β0)))
        else
            fill!(similar(α, T_el, hMax), T_el(β0))
        end
        return fc_point[horizon]
    end

    seas_all = _inarch_seas(γ, (T + 1 - p):(T + hMax), s, k)
    fc_scaled = if p > 0
        xOld = x[(T - p + 1):T] ./ seas_all[1:p]
        add_vec = fill!(similar(xOld, hMax), β0)
        Recurrence(α)(; history = xOld, add = add_vec)
    else
        fill!(similar(seas_all, hMax), β0)
    end

    fc_point = fc_scaled .* seas_all[(p + 1):end]
    return fc_point[horizon]
end

@inline function _poisson_icdf_small(λ::T, u::T) where {T <: AbstractFloat}
    p = exp(-λ)
    cdf = p
    k = 0
    while u > cdf && k < 250
        k += 1
        p = p * λ / T(k)
        cdf += p
    end
    return T(k)
end

@inline function _sample_poisson(λ::T, u::T, z::T) where {T <: AbstractFloat}
    λ <= zero(T) && return zero(T)
    λ <= T(30) && return _poisson_icdf_small(λ, u)
    return max(zero(T), round(λ + sqrt(λ) * z + (z * z - one(T)) / T(6)))
end

struct _INARCHStep{S, U, Z, G, P}
    seas::S
    u::U
    z::Z
    g::G
    ϕ::P
end

function Adapt.adapt_structure(to, m::_INARCHStep)
    return _INARCHStep(
        Adapt.adapt(to, m.seas),
        Adapt.adapt(to, m.u),
        Adapt.adapt(to, m.z),
        Adapt.adapt(to, m.g),
        Adapt.adapt(to, m.ϕ)
    )
end

ComposableRecurrences.isstateless(::_INARCHStep) = true

@inline function ComposableRecurrences.step(::_INARCHStep, θ, v, s)
    T = typeof(v)
    λ_mean = clamp(v * θ.seas, zero(T), T(1.0e16))
    λ_eff = isnothing(θ.g) ? λ_mean : clamp(λ_mean * (θ.g / θ.ϕ), zero(T), T(1.0e16))
    return (_sample_poisson(λ_eff, θ.u, θ.z) / θ.seas, s)
end

# Run batched INARCH simulation on CPU or device arrays via a stateless CR.jl modifier.
function _inarch_simulate(
        α::AbstractVector, β0::Real, ϕ::Real, seas::AbstractVector,
        hist::AbstractMatrix, u_mat::AbstractMatrix, z_mat::AbstractMatrix,
        g_mat::Union{AbstractMatrix, Nothing}
    )
    T = eltype(hist)
    g_tv = isnothing(g_mat) ? nothing : TimeVarying(PerStratum(g_mat))
    mod = _INARCHStep(TimeVarying(seas), TimeVarying(PerStratum(u_mat)), TimeVarying(PerStratum(z_mat)), g_tv, T(ϕ))
    kern = isempty(α) ? fill!(similar(hist, T, 1), zero(T)) : T.(α)
    r = Recurrence(kern; modifiers = (mod,))
    traj_scl = r(; history = hist, add = fill!(similar(hist, T, size(u_mat)), T(β0)))
    return traj_scl .* seas'
end

"""
    interval_forecast(fitted::INARCHFitted, method::ModelTrajectoryInterval,
                     horizon::Union{Vector{Int}, Int, UnitRange{Int}} = [1],
                     levels::Vector{Float64} = [0.95];
                     alpha_precision::Int = 10,
                     include_median::Bool = true) -> (Vector{Float64}, Union{Vector{Float64}, Nothing}, Vector{ForecastInterval}, Union{Matrix{Int64}, Nothing})

Generate prediction intervals using INARCH trajectory simulation.

# Arguments
- `fitted::INARCHFitted`: Fitted INARCH model
- `method::ModelTrajectoryInterval`: Trajectory simulation method
- `horizon`: Forecast horizons
- Standard interval forecast arguments

# Returns
- Standard interval forecast tuple with integer trajectories

# Simulation Method
1. **Initialise**: Start from historical data and fitted parameters
2. **Recursive Simulation**: For each future period t:
   - Compute λ_t from autoregressive and seasonal components
   - Sample X_t ~ Poisson(λ_t) or NB(ϕ, p_t)
   - Use sampled value for future λ computations
3. **Repeat**: Generate multiple trajectory samples
4. **Quantiles**: Compute empirical quantiles across trajectories

# Note
No ParametricInterval implementation available.
"""
function interval_forecast(
        fitted::INARCHFitted,
        method::ModelTrajectoryInterval,
        horizon::Union{Vector{Int}, Int, UnitRange{Int}} = [1],
        levels::Vector{Float64} = [0.95];
        alpha_precision::Int = 10,
        include_median::Bool = true
    )
    rng = _make_rng(method.seed)

    if horizon isa Int
        horizon = collect(1:horizon)
    end
    if horizon isa UnitRange{Int}
        horizon = collect(horizon)
    end

    all(0 .< levels .< 1.0) || throw(ArgumentError("Levels must be between 0 and 1"))
    all(horizon .> 0) || throw(ArgumentError("Horizons must be positive"))
    length(horizon) > 0 || throw(ArgumentError("Valid forecast horizons must be provided."))

    fc_point = point_forecast(fitted, horizon)

    if include_median
        levels = [levels; 0.0]
    end
    levels = sort(levels)
    alpha = sort(unique(round.(vcat((l -> 0.5 .+ [-1, 1] .* l * 0.5).(levels)...), digits = alpha_precision)))

    x = fitted.x
    T_len = length(x)
    model = fitted.model
    p = model.p
    s = model.s
    k = model.k
    nb = model.nb

    β0 = Float64(fitted.par.β0)
    α = Float64.(fitted.par.α)
    ϕ = Float64(fitted.par.ϕ)
    γ = Float64.(fitted.par.γ)
    hMax = maximum(horizon)
    N = method.n_trajectories

    seas_all = _inarch_seas(γ, (T_len + 1 - p):(T_len + hMax), s, k)
    xOld = p > 0 ? (Float64.(x[(T_len - p + 1):T_len]) ./ seas_all[1:p]) : [0.0]
    seas = seas_all[(p + 1):end]

    hist = repeat(reshape(xOld, 1, length(xOld)), N, 1)
    u_mat = rand(rng, Float64, N, hMax)
    z_mat = randn(rng, Float64, N, hMax)
    g_mat = nb ? rand(rng, Gamma(ϕ, 1.0), N, hMax) : nothing

    traj_float = _inarch_simulate(α, β0, ϕ, seas, hist, u_mat, z_mat, g_mat)
    trajectories = round.(Int64, traj_float[:, horizon])

    fc_intervals = Vector{ForecastInterval}(undef, length(horizon))
    fc_median = include_median ? zeros(length(horizon)) : nothing
    if include_median
        i_median = findfirst(alpha .== 0.5)
    end

    for h in eachindex(horizon)
        all_quantiles = [quantile(trajectories[:, h], q) for q in alpha]
        ls = reverse(all_quantiles[alpha .< 0.5])
        us = all_quantiles[alpha .> 0.5]
        fc_intervals[h] = ForecastInterval(ls, us, levels[levels .> 0])

        if include_median
            fc_median[h] = all_quantiles[i_median]
        end
    end

    if !method.return_trajectories
        trajectories = nothing
    end

    return fc_point, fc_median, fc_intervals, trajectories
end
