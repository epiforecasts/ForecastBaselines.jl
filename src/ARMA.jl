##################
### ARMA(p, q) ###
##################

# Built-in deterministic mean functors that subtype `Function` so `model.μ isa Function`
# remains true while enabling static dispatch and scalar-indexing-free array evaluation.
struct _ARMAConstMean <: Function end
(::_ARMAConstMean)(θ, t) = θ[1]

struct _ARMATrendMean <: Function end
(::_ARMATrendMean)(θ, t) = θ[1] + θ[2] * t

struct _ARMASeasonalMean <: Function
    s::Float64
end
function (m::_ARMASeasonalMean)(θ, t)
    ω = (2π / m.s) * t
    return θ[1] + θ[2] * sin(ω) + θ[3] * cos(ω)
end

struct _ARMASeasonalTrendMean <: Function
    s::Float64
end
function (m::_ARMASeasonalTrendMean)(θ, t)
    ω = (2π / m.s) * t
    return θ[1] + θ[2] * sin(ω) + θ[3] * cos(ω) + θ[4] * t
end

function _arma_mean(::_ARMAConstMean, μ_pars::Vector, tseq::AbstractUnitRange{Int})
    return fill(float(μ_pars[1]), length(tseq))
end

function _arma_mean(::_ARMATrendMean, μ_pars::Vector, tseq::AbstractUnitRange{Int})
    T = float(eltype(μ_pars))
    μ1, μ2 = T(μ_pars[1]), T(μ_pars[2])
    out = Vector{T}(undef, length(tseq))
    @inbounds for (i, t) in enumerate(tseq)
        out[i] = μ1 + μ2 * t
    end
    return out
end

function _arma_mean(m::_ARMASeasonalMean, μ_pars::Vector, tseq::AbstractUnitRange{Int})
    T = float(eltype(μ_pars))
    μ1, μ2, μ3 = T(μ_pars[1]), T(μ_pars[2]), T(μ_pars[3])
    inv_s = 2π / m.s
    out = Vector{T}(undef, length(tseq))
    @inbounds for (i, t) in enumerate(tseq)
        ω = inv_s * t
        out[i] = μ1 + μ2 * sin(ω) + μ3 * cos(ω)
    end
    return out
end

function _arma_mean(m::_ARMASeasonalTrendMean, μ_pars::Vector, tseq::AbstractUnitRange{Int})
    T = float(eltype(μ_pars))
    μ1, μ2, μ3, μ4 = T(μ_pars[1]), T(μ_pars[2]), T(μ_pars[3]), T(μ_pars[4])
    inv_s = 2π / m.s
    out = Vector{T}(undef, length(tseq))
    @inbounds for (i, t) in enumerate(tseq)
        ω = inv_s * t
        out[i] = μ1 + μ2 * sin(ω) + μ3 * cos(ω) + μ4 * t
    end
    return out
end

# Generic AbstractVector / device-array methods (no scalar indexing on μ_pars).
function _arma_mean(::_ARMAConstMean, μ_pars::AbstractVector, tseq::AbstractUnitRange{Int})
    T = float(eltype(μ_pars))
    X = fill!(similar(μ_pars, T, length(tseq), 1), one(T))
    return X * μ_pars
end

function _arma_mean(::_ARMATrendMean, μ_pars::AbstractVector, tseq::AbstractUnitRange{Int})
    T = float(eltype(μ_pars))
    n = length(tseq)
    X_host = Matrix{T}(undef, n, 2)
    @inbounds for (i, t) in enumerate(tseq)
        X_host[i, 1] = one(T)
        X_host[i, 2] = T(t)
    end
    X = copyto!(similar(μ_pars, T, n, 2), X_host)
    return X * μ_pars
end

function _arma_mean(m::_ARMASeasonalMean, μ_pars::AbstractVector, tseq::AbstractUnitRange{Int})
    T = float(eltype(μ_pars))
    n = length(tseq)
    inv_s = 2π / m.s
    X_host = Matrix{T}(undef, n, 3)
    @inbounds for (i, t) in enumerate(tseq)
        ω = inv_s * t
        X_host[i, 1] = one(T)
        X_host[i, 2] = T(sin(ω))
        X_host[i, 3] = T(cos(ω))
    end
    X = copyto!(similar(μ_pars, T, n, 3), X_host)
    return X * μ_pars
end

function _arma_mean(m::_ARMASeasonalTrendMean, μ_pars::AbstractVector, tseq::AbstractUnitRange{Int})
    T = float(eltype(μ_pars))
    n = length(tseq)
    inv_s = 2π / m.s
    X_host = Matrix{T}(undef, n, 4)
    @inbounds for (i, t) in enumerate(tseq)
        ω = inv_s * t
        X_host[i, 1] = one(T)
        X_host[i, 2] = T(sin(ω))
        X_host[i, 3] = T(cos(ω))
        X_host[i, 4] = T(t)
    end
    X = copyto!(similar(μ_pars, T, n, 4), X_host)
    return X * μ_pars
end

function _arma_mean(μ_func::Function, μ_pars::AbstractVector, tseq::AbstractUnitRange{Int})
    T = float(eltype(μ_pars))
    out = Vector{T}(undef, length(tseq))
    @inbounds for (i, t) in enumerate(tseq)
        out[i] = T(μ_func(μ_pars, t))
    end
    return out
end

"""
    ARMAModel(p::Int, q::Int, μ::Function, μDim::Int)
    ARMAModel(; p::Int, q::Int, s::Int = 0, trend::Bool = false)

Autoregressive Moving Average model of order `(p, q)`.

The ARMA(p, q) model follows the specification:
`X_t - μ_t = ϵ_t + ∑_{i=1}^p α_i (X_{t-i} - μ_{t-i}) + ∑_{j=1}^q β_j ϵ_{t-j}`,
where `μ_t = μ(θ, t)` is a deterministic trend or seasonal function.

# Arguments
- `p::Int`: Autoregressive order (number of lagged observations).
- `q::Int`: Moving average order (number of lagged forecast errors).
- `μ::Function`: Mean function `μ(θ, t)` where `θ` are parameters and `t` is time.
- `μDim::Int`: Number of parameters in the mean function.

# Keyword Arguments
- `p::Int`: Autoregressive order.
- `q::Int`: Moving average order.
- `s::Int = 0`: Seasonal period (`0` for no seasonality).
- `trend::Bool = false`: Include a linear trend.
"""
struct ARMAModel{F <: Function} <: AbstractBaselineModel
    p::Int
    q::Int
    μ::F
    μDim::Int
    function ARMAModel(p::Int, q::Int, μ::F, μDim::Int) where {F <: Function}
        ((p >= 0) && (q >= 0)) || throw(ArgumentError("Model orders must be non-negative"))
        (μDim >= 0) || throw(ArgumentError("Number of trend parameters must be non-negative"))
        return new{F}(p, q, μ, μDim)
    end
end

function ARMAModel(; p::Int, q::Int, s::Int = 0, trend::Bool = false)
    return if s == 0
        if trend
            return ARMAModel(p, q, _ARMATrendMean(), 2)
        else
            return ARMAModel(p, q, _ARMAConstMean(), 1)
        end
    else
        if trend
            return ARMAModel(p, q, _ARMASeasonalTrendMean(Float64(s)), 4)
        else
            return ARMAModel(p, q, _ARMASeasonalMean(Float64(s)), 3)
        end
    end
end

"""
    ARMAParameter(α, β, μ, σ²)

Parameters for a fitted ARMA model.

# Fields
- `α::V`: Autoregressive coefficients `[α₁, α₂, ..., αₚ]`.
- `β::V`: Moving average coefficients `[β₁, β₂, ..., β_q]`.
- `μ::V`: Mean function parameters.
- `σ²::T`: Innovation variance (must be non-negative).
"""
struct ARMAParameter{T <: Real, V <: AbstractVector{T}} <: AbstractModelParameters
    α::V
    β::V
    μ::V
    σ²::T
    function ARMAParameter(
            α::AbstractVector, β::AbstractVector, μ::AbstractVector, σ²::Real
        )
        (σ² >= 0) || throw(ArgumentError("Variance cannot be negative"))
        T = float(promote_type(eltype(α), eltype(β), eltype(μ), typeof(σ²)))
        α_c = eltype(α) === T ? α : T.(α)
        β_c = eltype(β) === T ? β : T.(β)
        μ_c = eltype(μ) === T ? μ : T.(μ)
        V = promote_type(typeof(α_c), typeof(β_c), typeof(μ_c))
        return new{T, V}(convert(V, α_c), convert(V, β_c), convert(V, μ_c), T(σ²))
    end
end

function Adapt.adapt_structure(to, p::ARMAParameter)
    return ARMAParameter(
        Adapt.adapt(to, p.α),
        Adapt.adapt(to, p.β),
        Adapt.adapt(to, p.μ),
        Adapt.adapt(to, p.σ²)
    )
end

"""
    ARMAEstimationSetting(; ensure_stability::Bool = true)

Settings for ARMA model estimation.

# Fields
- `ensure_stability::Bool`: Constrain parameters to ensure stationarity and invertibility.
"""
struct ARMAEstimationSetting <: AbstractEstimationSetting
    ensure_stability::Bool
    function ARMAEstimationSetting(; ensure_stability::Bool = true)
        return new(ensure_stability)
    end
end

"""
    ARMAFitted

Container for a fitted ARMA model.

# Fields
- `x::VX`: Original time series data.
- `model::M`: Model specification.
- `par::ARMAParameter{T, V}`: Estimated parameters.
- `estimation_setting::ARMAEstimationSetting`: Estimation settings used.
- `temporal_info::TemporalInfo`: Temporal metadata.
- `optimisation::Union{OptimisationInfo, Nothing}`: Convergence details from fitting.
"""
struct ARMAFitted{M <: ARMAModel, T <: Real, V <: AbstractVector{T}, VX <: AbstractVector} <: AbstractFittedModel
    x::VX
    model::M
    par::ARMAParameter{T, V}
    estimation_setting::ARMAEstimationSetting
    temporal_info::TemporalInfo
    optimisation::Union{OptimisationInfo, Nothing}
    function ARMAFitted(
            x::AbstractVector, model::M, par::ARMAParameter{T, V},
            estimation_setting::ARMAEstimationSetting,
            temporal_info::TemporalInfo = TemporalInfo(),
            optimisation::Union{OptimisationInfo, Nothing} = nothing
        ) where {M <: ARMAModel, T <: Real, V <: AbstractVector{T}}
        x_store = eltype(x) <: AbstractFloat ? x : float.(x)
        return new{M, T, V, typeof(x_store)}(
            x_store, model, par, estimation_setting, temporal_info, optimisation
        )
    end
end

"""
    ARMAtoMA(α::AbstractVector, β::AbstractVector, iMax::Int = 100) -> AbstractVector

Convert ARMA(p, q) coefficients to the first `iMax` MA(∞) impulse-response weights
`[ψ₁, ψ₂, ..., ψ_{iMax}]` satisfying `ψ_j = β_j + ∑_{i=1}^p α_i ψ_{j-i}` with `ψ_0 = 1`.
"""
function ARMAtoMA(
        α::AbstractVector,
        β::AbstractVector,
        iMax::Int = 100
    )
    iMax >= 0 || throw(ArgumentError("iMax must be non-negative"))
    T = float(promote_type(eltype(α), eltype(β)))
    p = length(α)
    q = length(β)
    proto = p > 0 ? α : β
    iMax == 0 && return similar(proto, T, 0)

    n_copy = min(q, iMax)
    add_vec = if n_copy == iMax
        T.(β[1:iMax])
    elseif n_copy == 0
        fill!(similar(proto, T, iMax), zero(T))
    else
        vcat(T.(β[1:n_copy]), fill!(similar(proto, T, iMax - n_copy), zero(T)))
    end

    p == 0 && return add_vec

    hist = if p == 1
        fill!(similar(α, T, 1), one(T))
    else
        vcat(fill!(similar(α, T, p - 1), zero(T)), fill!(similar(α, T, 1), one(T)))
    end
    return Recurrence(T.(α))(; history = hist, add = add_vec)
end

function ARMAθ2par(θ::AbstractVector, model::ARMAModel)
    p = model.p
    q = model.q
    return ARMAParameter(θ[1:p], θ[(p + 1):(p + q)], θ[(p + q + 1):(end - 1)], θ[end])
end

function ARMApar2θ(par::ARMAParameter, model::ARMAModel)
    return vcat(par.α, par.β, par.μ, [par.σ²])
end

"""
    is_stationary(α::AbstractVector; tolerance::Float64 = 1e-10) -> Bool

Check whether all roots of the AR characteristic polynomial
`1 - α₁ z - α₂ z² - ... - αₚ zᵖ = 0` lie outside the unit circle.
"""
function is_stationary(α::AbstractVector; tolerance::Float64 = 1.0e-10)
    p = length(α)
    p == 0 && return true
    if p == 1
        return abs(α[1]) < 1 - tolerance
    end
    coeffs = [1.0; -Float64.(α)]
    roots = Polynomials.roots(Polynomials.Polynomial(coeffs))
    return all(abs.(roots) .> 1 + tolerance)
end

"""
    is_invertible(β::AbstractVector; tolerance::Float64 = 1e-10) -> Bool

Check whether all roots of the MA characteristic polynomial
`1 + β₁ z + β₂ z² + ... + β_q z^q = 0` lie outside the unit circle.
"""
function is_invertible(β::AbstractVector; tolerance::Float64 = 1.0e-10)
    q = length(β)
    q == 0 && return true
    if q == 1
        return abs(β[1]) < 1 - tolerance
    end
    coeffs = [1.0; Float64.(β)]
    roots = Polynomials.roots(Polynomials.Polynomial(coeffs))
    return all(abs.(roots) .> 1 + tolerance)
end

"""
    check_stability(α::AbstractVector, β::AbstractVector; tolerance = 1.0e-10) -> Bool

Check whether ARMA coefficients are both stationary ([`is_stationary`](@ref)) and
invertible ([`is_invertible`](@ref)).
"""
function check_stability(
        α::AbstractVector, β::AbstractVector;
        tolerance::Float64 = 1.0e-10
    )
    return is_stationary(α; tolerance = tolerance) && is_invertible(β; tolerance = tolerance)
end

# Two-stage ComposableRecurrences ARMA residual filter:
# Stage 1 (AR FIR): u_t = y_t - ∑ α_i y_{t-i} via `Convolution([1; -α])`
# Stage 2 (MA IIR): ϵ_t = u_t - ∑ β_j ϵ_{t-j} via `Recurrence(-β)` for t > M, with ϵ[1:M] = y[1:M].
function _arma_residuals(
        x::AbstractVector, model::ARMAModel,
        α::AbstractVector, β::AbstractVector, μ_pars::AbstractVector
    )
    T = length(x)
    p = model.p
    q = model.q
    M = max(p, q)

    m = _arma_mean(model.μ, μ_pars, 1:T)
    y = x .- m

    u = if p > 0
        ar_one = fill!(similar(α, 1), one(eltype(α)))
        Convolution(vcat(ar_one, -α))(y)
    else
        y
    end

    if M == 0
        return y, u
    end
    if M >= T
        return y, y
    end

    u_tail = u[(M + 1):T]
    ϵ_tail = if q > 0
        Recurrence(-β)(; history = y[(M - q + 1):M], add = u_tail)
    else
        u_tail
    end
    return y, vcat(y[1:M], ϵ_tail)
end

function _arma_nll(
        x::AbstractVector, model::ARMAModel,
        α::AbstractVector, β::AbstractVector, μ_pars::AbstractVector, σ²::Real
    )
    _, ϵ = _arma_residuals(x, model, α, β, μ_pars)
    T = length(x)
    El = float(promote_type(eltype(ϵ), typeof(σ²)))
    ss = sum(abs2.(ϵ))
    return El(0.5) * T * log(El(2π) * σ²) + ss / (2 * σ²)
end

# Functional Durbin-Levinson map (Barndorff-Nielsen & Schou 1973 / Jones 1980)
# from unconstrained u ∈ R^k to strictly stationary AR coefficients.
function _pacf_to_ar(u::AbstractVector)
    k = length(u)
    El = float(eltype(u))
    k == 0 && return El[]
    margin = El(1.0) - El(1.0e-6)
    r = margin .* tanh.(u)
    a = El[r[1]]
    for m in 2:k
        rm = r[m]
        a_next = Vector{El}(undef, m)
        @inbounds for j in 1:(m - 1)
            a_next[j] = a[j] - rm * a[m - j]
        end
        @inbounds a_next[m] = rm
        a = a_next
    end
    return a
end

function _arma_unpack_stable(u::AbstractVector, model::ARMAModel)
    p = model.p
    q = model.q
    μDim = model.μDim
    El = float(eltype(u))
    α = p > 0 ? _pacf_to_ar(u[1:p]) : El[]
    # Invertibility of 1 + ∑ β_j z^j matches stationarity of 1 - ∑ (-β_j) z^j.
    β = q > 0 ? -_pacf_to_ar(u[(p + 1):(p + q)]) : El[]
    μ = μDim > 0 ? u[(p + q + 1):(p + q + μDim)] : El[]
    σ² = exp(u[end]) + El(1.0e-12)
    return α, β, μ, σ²
end

function _arma_unpack_free(u::AbstractVector, model::ARMAModel)
    p = model.p
    q = model.q
    μDim = model.μDim
    El = float(eltype(u))
    α = p > 0 ? u[1:p] : El[]
    β = q > 0 ? u[(p + 1):(p + q)] : El[]
    μ = μDim > 0 ? u[(p + q + 1):(p + q + μDim)] : El[]
    σ² = exp(u[end]) + El(1.0e-12)
    return α, β, μ, σ²
end

# Initialise linear-in-parameters mean functions via least squares; fall back to
# [mean(x), 0, ..., 0] if the mean function is nonlinear or rank-deficient.
function _arma_init_mean(x::AbstractVector, model::ARMAModel)
    μDim = model.μDim
    μDim == 0 && return Float64[]
    T = length(x)
    xf = Float64.(x)
    default_μ = [mean(xf); zeros(μDim - 1)]
    default_sse = try
        sum(abs2, xf .- _arma_mean(model.μ, default_μ, 1:T))
    catch
        Inf
    end
    try
        z = zeros(μDim)
        m0 = _arma_mean(model.μ, z, 1:T)
        X = Matrix{Float64}(undef, T, μDim)
        for k in 1:μDim
            e = zeros(μDim)
            e[k] = 1.0
            X[:, k] = _arma_mean(model.μ, e, 1:T) .- m0
        end
        if all(isfinite, X)
            μ_ols = X \ (xf .- m0)
            if all(isfinite, μ_ols)
                ols_sse = sum(abs2, xf .- _arma_mean(model.μ, μ_ols, 1:T))
                if isfinite(ols_sse) && ols_sse < default_sse
                    return μ_ols
                end
            end
        end
    catch
    end
    return default_μ
end

"""
    fit_baseline(x::AbstractVector{<:Real}, model::ARMAModel;
                 setting::Union{ARMAEstimationSetting, Nothing} = ARMAEstimationSetting(),
                 temporal_info::TemporalInfo = TemporalInfo()) -> ARMAFitted

Fit an ARMA model by conditional maximum likelihood using smooth unconstrained
parameterisation and L-BFGS with automatic differentiation, falling back to
Nelder-Mead if L-BFGS does not converge.
"""
function fit_baseline(
        x::AbstractVector{T1},
        model::ARMAModel;
        setting::Union{ARMAEstimationSetting, Nothing} = ARMAEstimationSetting(),
        temporal_info::TemporalInfo = TemporalInfo()
    ) where {T1 <: Real}
    if isnothing(setting)
        setting = ARMAEstimationSetting()
    end
    M = max(model.p, model.q)
    length(x) > M || throw(
        ArgumentError("Input series length ($(length(x))) must exceed max(p, q) = $M")
    )

    xf = eltype(x) <: AbstractFloat ? x : float.(x)
    T = length(xf)
    μ0 = _arma_init_mean(xf, model)
    res0 = xf .- _arma_mean(model.μ, μ0, 1:T)
    σ²0 = max(var(res0), 1.0e-6)
    u0 = vcat(zeros(model.p + model.q), μ0, [log(σ²0)])

    unpack = setting.ensure_stability ? _arma_unpack_stable : _arma_unpack_free
    obj = function (u)
        α, β, μ, σ² = unpack(u, model)
        return _arma_nll(xf, model, α, β, μ, σ²)
    end

    backend = AutoForwardDiff()
    prep = DifferentiationInterface.prepare_gradient(obj, backend, u0)
    g! = function (G, u)
        DifferentiationInterface.gradient!(obj, G, prep, backend, u)
        return G
    end

    result = try
        optimize(obj, g!, u0, LBFGS(), Optim.Options(iterations = 500, g_tol = 1.0e-6))
    catch
        nothing
    end

    if isnothing(result) || !Optim.converged(result) || !isfinite(Optim.minimum(result))
        start_nm = (!isnothing(result) && isfinite(Optim.minimum(result))) ? result.minimizer : u0
        nm_res = optimize(obj, start_nm, NelderMead(), Optim.Options(iterations = 2000))
        if isnothing(result) || !isfinite(Optim.minimum(result)) || Optim.minimum(nm_res) < Optim.minimum(result)
            result = nm_res
        end
    end

    α, β, μ, σ² = unpack(result.minimizer, model)
    estPar = ARMAParameter(α, β, μ, σ²)
    return ARMAFitted(xf, model, estPar, setting, temporal_info, optimisation_info(result, "ARMA"))
end

has_converged(fitted::ARMAFitted) = isnothing(fitted.optimisation) ? nothing : fitted.optimisation.converged

"""
    point_forecast(fitted::ARMAFitted, horizon::Union{Vector{Int}, Int, UnitRange{Int}}) -> AbstractVector

Generate point forecasts from a fitted ARMA model by propagating the terminal
filtered state forward with `Convolution` and `Recurrence`.
"""
function point_forecast(
        fitted::ARMAFitted,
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

    α = fitted.par.α
    β = fitted.par.β
    p = length(α)
    q = length(β)
    T = length(fitted.x)
    hMax = maximum(horizon)

    y, ϵ = _arma_residuals(fitted.x, fitted.model, α, β, fitted.par.μ)
    El = eltype(y)

    ma = if q > 0
        z_h = fill!(similar(y, El, hMax), zero(El))
        Convolution(β; lags = 1:q)(z_h; history = ϵ[(T - q + 1):T])
    else
        fill!(similar(y, El, hMax), zero(El))
    end

    y_fut = if p > 0
        Recurrence(α)(; history = y[(T - p + 1):T], add = ma)
    else
        ma
    end

    m_fut = _arma_mean(fitted.model.μ, fitted.par.μ, (T + 1):(T + hMax))
    return (y_fut .+ m_fut)[horizon]
end

"""
    interval_forecast(fitted::ARMAFitted, method::ParametricInterval,
                      horizon = [1], levels = [0.95];
                      alpha_precision = 10, include_median = true)

Generate analytical Gaussian prediction intervals for an ARMA model from its
MA(∞) weights via [`ARMAtoMA`](@ref).
"""
function interval_forecast(
        fitted::ARMAFitted,
        method::ParametricInterval,
        horizon::Union{Vector{Int}, Int, UnitRange{Int}} = [1],
        levels::Vector{Float64} = [0.95];
        alpha_precision::Int = 10,
        include_median::Bool = true
    )
    if horizon isa Int
        horizon = collect(1:horizon)
    end
    if horizon isa UnitRange{Int}
        horizon = collect(horizon)
    end

    all(0.0 .< levels .< 1.0) || throw(ArgumentError("Levels must be between 0 and 1"))
    all(horizon .> 0) || throw(ArgumentError("Horizons must be positive"))

    fc_point = point_forecast(fitted, horizon)

    if include_median
        levels = [levels; 0.0]
    end
    levels = sort(levels)
    alpha = sort(unique(round.(vcat((l -> 0.5 .+ [-1, 1] .* l * 0.5).(levels)...), digits = alpha_precision)))

    ψ = ARMAtoMA(fitted.par.α, fitted.par.β, maximum(horizon) + 10)
    σ² = fitted.par.σ²
    pred_vars = zeros(length(horizon))

    for (i, h) in enumerate(horizon)
        if h == 1
            pred_vars[i] = σ²
        else
            pred_vars[i] = σ² * (1 + sum(abs2, @view ψ[1:(h - 1)]))
        end
    end

    fc_intervals = Vector{ForecastInterval}(undef, length(horizon))
    fc_median = include_median ? zeros(length(horizon)) : nothing
    if include_median
        i_median = findfirst(alpha .== 0.5)
    end

    z_quantiles = quantile.(Normal(0, 1), alpha)
    for i in eachindex(horizon)
        pred_sd = sqrt(pred_vars[i])
        all_quantiles = fc_point[i] .+ z_quantiles .* pred_sd

        if method.positivity_correction == :post_clip
            all_quantiles[all_quantiles .< 0] .= 0.0
        end

        ls = reverse(all_quantiles[alpha .< 0.5])
        us = all_quantiles[alpha .> 0.5]
        fc_intervals[i] = ForecastInterval(ls, us, levels[levels .> 0])

        if include_median
            fc_median[i] = all_quantiles[i_median]
        end
    end

    return fc_point, fc_median, fc_intervals, nothing
end

"""
    interval_forecast(fitted::ARMAFitted, method::ModelTrajectoryInterval,
                      horizon = [1], levels = [0.95];
                      alpha_precision = 10, include_median = true)

Generate prediction intervals by simulating batched ARMA trajectories from the
terminal filtered state using `Convolution` and `Recurrence`.
"""
function interval_forecast(
        fitted::ARMAFitted,
        method::ModelTrajectoryInterval,
        horizon::Union{Vector{Int}, Int, UnitRange{Int}} = [1],
        levels::Vector{Float64} = [0.95];
        alpha_precision::Int = 10,
        include_median::Bool = true
    )
    if horizon isa Int
        horizon = collect(1:horizon)
    end
    if horizon isa UnitRange{Int}
        horizon = collect(horizon)
    end

    all(0 .< levels .< 1.0) || throw(ArgumentError("Levels must be between 0 and 1"))
    all(horizon .> 0) || throw(ArgumentError("Horizons must be positive"))

    rng = _make_rng(method.seed)
    fc_point = point_forecast(fitted, horizon)

    if include_median
        levels = [levels; 0.0]
    end
    levels = sort(levels)
    alpha = sort(unique(round.(vcat((l -> 0.5 .+ [-1, 1] .* l * 0.5).(levels)...), digits = alpha_precision)))

    α = fitted.par.α
    β = fitted.par.β
    σ = sqrt(fitted.par.σ²)
    p = length(α)
    q = length(β)
    T = length(fitted.x)
    hMax = maximum(horizon)
    N = method.n_trajectories

    y, ϵ = _arma_residuals(fitted.x, fitted.model, α, β, fitted.par.μ)
    El = eltype(y)
    m_all = _arma_mean(fitted.model.μ, fitted.par.μ, (T + 1 - p):(T + hMax))
    m_fut = m_all[(p + 1):end]
    corr = method.positivity_correction

    if corr in (:none, :post_clip)
        E_host = σ > 0 ? randn(rng, El, N, hMax) .* σ : zeros(El, N, hMax)
        E = fitted.x isa Vector ? E_host : copyto!(similar(fitted.x, El, N, hMax), E_host)
        ma = if q > 0
            ma_one = fill!(similar(β, 1), one(eltype(β)))
            h_e = repeat(reshape(ϵ[(T - q + 1):T], 1, q), N, 1)
            Convolution(vcat(ma_one, β))(E; history = h_e)
        else
            E
        end
        y_fut = if p > 0
            h_y = repeat(reshape(y[(T - p + 1):T], 1, p), N, 1)
            Recurrence(α)(; history = h_y, add = ma)
        else
            ma
        end
        trajectories = y_fut .+ m_fut'
        if corr == :post_clip
            trajectories .= max.(trajectories, zero(El))
        end
    elseif corr == :zero_floor && q == 0
        # For AR(p), x_t = max(∑ α_i x_{t-i} + (m_t - ∑ α_i m_{t-i} + e_t), 0).
        E_host = σ > 0 ? randn(rng, El, N, hMax) .* σ : zeros(El, N, hMax)
        E = fitted.x isa Vector ? E_host : copyto!(similar(fitted.x, El, N, hMax), E_host)
        if p > 0
            ar_one = fill!(similar(α, 1), one(eltype(α)))
            m_drift = Convolution(vcat(ar_one, -α))(m_all)[(p + 1):end]
            h_x = repeat(reshape(fitted.x[(T - p + 1):T], 1, p), N, 1)
            trajectories = Recurrence(α; modifiers = (Transform(_relu),))(;
                history = h_x, add = E .+ m_drift'
            )
        else
            trajectories = max.(E .+ m_fut', zero(El))
        end
    else
        # State-dependent :truncate or coupled MA(q>0) :zero_floor starts from
        # terminal filtered state (y, ϵ) without refiltering 1:T.
        d_error = Normal(0.0, max(Float64(σ), 1.0e-12))
        y_mat = Matrix{Float64}(undef, N, hMax)
        e_mat = Matrix{Float64}(undef, N, hMax)
        trajectories = Matrix{Float64}(undef, N, hMax)
        trunc_flag = corr == :truncate
        zf_flag = corr == :zero_floor
        @inbounds for h in 1:hMax
            mh = Float64(m_fut[h])
            for i in 1:N
                yhat = 0.0
                for lag in 1:p
                    y_lag = h > lag ? y_mat[i, h - lag] : Float64(y[T + h - lag])
                    yhat += Float64(α[lag]) * y_lag
                end
                for lag in 1:q
                    e_lag = h > lag ? e_mat[i, h - lag] : Float64(ϵ[T + h - lag])
                    yhat += Float64(β[lag]) * e_lag
                end
                x_next = if σ > 0
                    makeStep(rng, yhat + mh, d_error, trunc_flag)
                else
                    yhat + mh
                end
                if zf_flag && x_next < 0.0
                    x_next = 0.0
                end
                yt = x_next - mh
                y_mat[i, h] = yt
                e_mat[i, h] = yt - yhat
                trajectories[i, h] = x_next
            end
        end
    end

    trajectories = trajectories[:, horizon]
    traj_q = trajectories isa Array ? trajectories : Array(trajectories)

    fc_intervals = Vector{ForecastInterval}(undef, length(horizon))
    fc_median = include_median ? zeros(length(horizon)) : nothing
    if include_median
        i_median = findfirst(alpha .== 0.5)
    end

    for i in eachindex(horizon)
        all_quantiles = [quantile(view(traj_q, :, i), q) for q in alpha]
        ls = reverse(all_quantiles[alpha .< 0.5])
        us = all_quantiles[alpha .> 0.5]
        fc_intervals[i] = ForecastInterval(ls, us, levels[levels .> 0])

        if include_median
            fc_median[i] = all_quantiles[i_median]
        end
    end

    if !method.return_trajectories
        trajectories = nothing
    end

    return fc_point, fc_median, fc_intervals, trajectories
end
