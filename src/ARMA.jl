##################
### ARMA(p, q) ###
##################

# Built-in deterministic mean functor that subtypes `Function` so `model.μ isa Function`
# remains true while enabling static dispatch and scalar-indexing-free array evaluation.
struct _ARMAMean{Seas, Trend} <: Function
    s::Float64
end

function (m::_ARMAMean{Seas, Trend})(θ, t) where {Seas, Trend}
    val = θ[1]
    k = 2
    if Seas
        ω = (2π / m.s) * t
        val = val + θ[k] * sin(ω) + θ[k + 1] * cos(ω)
        k += 2
    end
    if Trend
        val = val + θ[k] * t
    end
    return val
end

function _arma_design_matrix(
        m::_ARMAMean{Seas, Trend}, tseq::AbstractUnitRange{Int}, ::Type{Tf}
    ) where {Seas, Trend, Tf}
    n = length(tseq)
    ncols = 1 + (Seas ? 2 : 0) + (Trend ? 1 : 0)
    X = Matrix{Tf}(undef, n, ncols)
    inv_s = Seas ? 2π / m.s : 0.0
    @inbounds for (i, t) in enumerate(tseq)
        X[i, 1] = one(Tf)
        k = 2
        if Seas
            ω = inv_s * t
            X[i, k] = Tf(sin(ω))
            X[i, k + 1] = Tf(cos(ω))
            k += 2
        end
        if Trend
            X[i, k] = Tf(t)
        end
    end
    return X
end

function _arma_mean(m::_ARMAMean, μ_pars::AbstractVector, tseq::AbstractUnitRange{Int})
    Tf = eltype(μ_pars) <: AbstractFloat ? eltype(μ_pars) : Float64
    X_host = _arma_design_matrix(m, tseq, Tf)
    X = μ_pars isa Array ? X_host : copyto!(similar(μ_pars, Tf, size(X_host)...), X_host)
    return X * μ_pars
end

function _arma_mean(μ_func::Function, μ_pars::AbstractVector, tseq::AbstractUnitRange{Int})
    T = float(eltype(μ_pars))
    return T[μ_func(μ_pars, t) for t in tseq]
end

"""
    ARMAModel(p::Int, q::Int, μ::Function, μDim::Int)
    ARMAModel(;p::Int, q::Int, s::Int = 0, trend::Bool = false)

Autoregressive Moving Average model of order (p, q).

The ARMA(p, q) model follows the specification:
X_t - μ_t = ϵ_t + ∑_{i=1}^p α_i (X_{t-i} - μ_{t-i}) + ∑_{i=1}^q β_i ϵ_{t-i}

where μ_t = μ(t, θ) is a deterministic trend/seasonal function.

# Arguments
- `p::Int`: Autoregressive order (number of lagged observations)
- `q::Int`: Moving average order (number of lagged forecast errors)
- `μ::Function`: Mean function μ(θ, t) where θ are parameters and t is time
- `μDim::Int`: Number of parameters in the mean function

# Convenience Constructor Arguments
- `p::Int`: Autoregressive order
- `q::Int`: Moving average order  
- `s::Int = 0`: Seasonal period (0 for no seasonality)
- `trend::Bool = false`: Include linear trend

# Examples
```julia
# ARMA(2,1) with constant mean
model = ARMAModel(p=2, q=1)

# ARMA(1,1) with trend
model = ARMAModel(p=1, q=1, trend=true)

# ARMA(2,1) with seasonal period 12
model = ARMAModel(p=2, q=1, s=12)

# Custom mean function
μ_func = (θ, t) -> θ[1] + θ[2]*cos(2π*t/365)
model = ARMAModel(1, 1, μ_func, 2)
```

# Mean Function Specifications
- **Constant**: μ(θ, t) = θ[1]
- **Trend**: μ(θ, t) = θ[1] + θ[2]*t  
- **Seasonal**: μ(θ, t) = θ[1] + θ[2]*sin(2π*t/s) + θ[3]*cos(2π*t/s)
- **Seasonal + Trend**: μ(θ, t) = θ[1] + θ[2]*sin(2π*t/s) + θ[3]*cos(2π*t/s) + θ[4]*t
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
    seas = s > 0
    μDim = 1 + (seas ? 2 : 0) + (trend ? 1 : 0)
    return ARMAModel(p, q, _ARMAMean{seas, trend}(Float64(s)), μDim)
end

"""
    ARMAParameter(α, β, μ, σ²)

Parameters for fitted ARMA model.

# Fields
- `α::AbstractVector`: Autoregressive coefficients [α₁, α₂, ..., αₚ]
- `β::AbstractVector`: Moving average coefficients [β₁, β₂, ..., βₑ]  
- `μ::AbstractVector`: Mean function parameters
- `σ²::Real`: Innovation variance (must be non-negative)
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
    ARMAEstimationSetting(;ensure_stability::Bool = true)

Settings for ARMA model estimation.

# Fields
- `ensure_stability::Bool`: If true, constrains parameters to ensure stationarity and invertibility

When `ensure_stability = true`:
- AR parameters are constrained so all characteristic equation roots lie outside unit circle
- MA parameters are constrained so all characteristic equation roots lie outside unit circle
- This ensures the model is both stationary and invertible

When `ensure_stability = false`:
- No parameter constraints are imposed during estimation
- Model may be non-stationary or non-invertible
- Useful for exploratory analysis or when theory suggests non-stationarity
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
- `x::AbstractVector`: Original time series data
- `model::ARMAModel`: Model specification
- `par::ARMAParameter`: Estimated parameters
- `estimation_setting::ARMAEstimationSetting`: Estimation settings used
- `temporal_info::TemporalInfo`: Temporal metadata
- `optimisation::Union{OptimisationInfo, Nothing}`: Convergence summary from the optimiser

This struct contains all information needed for forecasting and analysis.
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

Convert ARMA(p,q) representation to MA(∞) representation.

# Arguments
- `α::AbstractVector`: AR coefficients [α₁, α₂, ..., αₚ]
- `β::AbstractVector`: MA coefficients [β₁, β₂, ..., βₑ]
- `iMax::Int = 100`: Maximum number of MA coefficients to compute

# Returns
- `AbstractVector`: MA(∞) coefficients [ψ₁, ψ₂, ..., ψ_{iMax}]

# Example
```julia
α = [0.5, -0.3]  # AR(2) coefficients
β = [0.2]        # MA(1) coefficient  
ψ = ARMAtoMA(α, β, 10)  # First 10 MA coefficients
```
"""
function ARMAtoMA(
        α::AbstractVector,
        β::AbstractVector,
        iMax::Int = 100
    )
    iMax >= 0 || throw(ArgumentError("iMax must be non-negative"))
    T = float(promote_type(eltype(α), eltype(β)))
    p, q = length(α), length(β)
    proto = p > 0 ? α : β
    add_vec = fill!(similar(proto, T, iMax), zero(T))
    n_copy = min(q, iMax)
    if n_copy > 0
        β_sub = view(β, 1:n_copy)
        copyto!(view(add_vec, 1:n_copy), eltype(β) === T ? β_sub : T.(β_sub))
    end
    (p == 0 || iMax == 0) && return add_vec
    hist = fill!(similar(α, T, p), zero(T))
    fill!(view(hist, p:p), one(T))
    return Recurrence(T.(α))(; history = hist, add = add_vec)
end

"""
    is_stationary(α::AbstractVector; tolerance::Float64 = 1e-10) -> Bool

Check if AR polynomial corresponds to a stationary process.

Tests whether all roots of the characteristic equation 1 - α₁z - α₂z² - ... - αₚzᵖ = 0
lie outside the unit circle.

# Arguments
- `α::AbstractVector`: AR coefficients
- `tolerance::Float64 = 1e-10`: Numerical tolerance for root magnitude checking

# Returns
- `Bool`: true if stationary, false otherwise
```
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

Check if MA polynomial corresponds to an invertible process.

Tests whether all roots of the characteristic equation 1 + β₁z + β₂z² + ... + βₑzᵍ = 0
lie outside the unit circle.

# Arguments
- `β::AbstractVector`: MA coefficients
- `tolerance::Float64 = 1e-10`: Numerical tolerance for root magnitude checking

# Returns
- `Bool`: true if invertible, false otherwise

# Example
```julia
β₁ = [0.3, -0.2]     # Typically invertible  
β₂ = [1.5, 0.1]      # Non-invertible
is_invertible(β₁)    # true
is_invertible(β₂)    # false
```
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

Whether ARMA coefficients give a model that is both stationary (autoregressive
coefficients `α`, see [`is_stationary`](@ref)) and invertible (moving-average
coefficients `β`, see [`is_invertible`](@ref)).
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

function _arma_unpack(u::AbstractVector, model::ARMAModel, stable::Bool)
    p = model.p
    q = model.q
    μDim = model.μDim
    El = float(eltype(u))
    u_ar = view(u, 1:p)
    u_ma = view(u, (p + 1):(p + q))
    α = p > 0 ? (stable ? _pacf_to_ar(u_ar) : u_ar) : El[]
    # Invertibility of 1 + ∑ β_j z^j matches stationarity of 1 - ∑ (-β_j) z^j.
    β = q > 0 ? (stable ? -_pacf_to_ar(u_ma) : u_ma) : El[]
    μ = μDim > 0 ? view(u, (p + q + 1):(p + q + μDim)) : El[]
    σ² = exp(u[end]) + El(1.0e-12)
    return α, β, μ, σ²
end

function _arma_init_mean(x::AbstractVector, model::ARMAModel)
    model.μDim == 0 && return Float64[]
    xf = Float64.(x)
    model.μ isa _ARMAMean && return _arma_design_matrix(model.μ, 1:length(xf), Float64) \ xf
    return [mean(xf); zeros(model.μDim - 1)]
end

"""
    fit_baseline(x::AbstractVector{T}, model::ARMAModel; 
                setting::Union{ARMAEstimationSetting, Nothing} = ARMAEstimationSetting(),
                temporal_info::TemporalInfo = TemporalInfo()) -> ARMAFitted

Fit ARMA model to time series data using maximum likelihood estimation.

# Arguments
- `x::AbstractVector{T}`: Time series data where T <: Real
- `model::ARMAModel`: ARMA model specification
- `setting::ARMAEstimationSetting`: Estimation settings (optional)
- `temporal_info::TemporalInfo`: Temporal metadata (optional)

# Returns
- `ARMAFitted`: Fitted model object containing estimated parameters and data

# Estimation Method
Uses conditional maximum likelihood estimation:
1. Computes residuals ϵ_t = X_t - μ_t - ∑αᵢ(X_{t-i} - μ_{t-i}) - ∑βⱼϵ_{t-j}
2. Maximises Gaussian likelihood L(θ) = ∏ᵢ φ(ϵᵢ; 0, σ²)
3. Optimisation via L-BFGS with automatic differentiation (falling back to
   Nelder-Mead in `Optim.jl`), starting from zero AR and MA coefficients,
   least-squares estimates for built-in mean functions, and sample variance for σ²

# Parameter Constraints
When `setting.ensure_stability = true`:
- AR parameters constrained for stationarity
- MA parameters constrained for invertibility
- Innovation variance σ² > 0

# Notes
- Uses conditional likelihood (assumes initial values are known)
- For short series, may be sensitive to starting values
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

    stable = setting.ensure_stability
    obj = function (u)
        α, β, μ, σ² = _arma_unpack(u, model, stable)
        return _arma_nll(xf, model, α, β, μ, σ²)
    end
    result = _optimise_ad(obj, u0)

    α, β, μ, σ² = _arma_unpack(result.minimizer, model, stable)
    estPar = ARMAParameter(collect(α), collect(β), collect(μ), σ²)
    return ARMAFitted(xf, model, estPar, setting, temporal_info, optimisation_info(result, "ARMA"))
end

has_converged(fitted::ARMAFitted) = isnothing(fitted.optimisation) ? nothing : fitted.optimisation.converged

"""
    point_forecast(fitted::ARMAFitted, horizon::Union{Vector{Int}, Int, UnitRange{Int}}) -> AbstractVector

Generate point forecasts from fitted ARMA model.

# Arguments
- `fitted::ARMAFitted`: Fitted ARMA model
- `horizon::Union{Vector{Int}, Int, UnitRange{Int}}`: Forecast horizons

# Returns
- `AbstractVector`: Point forecasts for specified horizons

# Forecasting Method
Uses optimal linear predictor:
X̂_{T+h|T} = μ_{T+h} + ∑_{i=1}^p α_i (X̂_{T+h-i|T} - μ_{T+h-i}) + ∑_{j=1}^q β_j ϵ̂_{T+h-j}

where:
- Past observations used for h ≤ i  
- Past forecasts used for h > i
- Forecast errors ϵ̂_t available for h ≤ j, zero for h > j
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
                     horizon::Union{Vector{Int}, Int, UnitRange{Int}} = [1],
                     levels::Vector{Float64} = [0.95];
                     alpha_precision::Int = 10,
                     include_median::Bool = true) -> (Vector{Float64}, Union{Vector{Float64}, Nothing}, Vector{ForecastInterval}, Nothing)

Generate parametric prediction intervals for ARMA model using analytical formulas.

# Arguments
- `fitted::ARMAFitted`: Fitted ARMA model
- `method::ParametricInterval`: Parametric interval method specification
- `horizon::Union{Vector{Int}, Int, UnitRange{Int}}`: Forecast horizons  
- `levels::Vector{Float64}`: Confidence levels (e.g., [0.8, 0.95])
- `alpha_precision::Int = 10`: Decimal precision for quantile probabilities
- `include_median::Bool = true`: Whether to include median forecasts

# Returns
- `Tuple` containing:
  - Point forecasts
  - Median forecasts (if requested)
  - Prediction intervals  
  - Trajectories (always `nothing` for parametric method)

# Mathematical Details
Uses the analytical prediction variance formula for ARMA models:

Var(X_{T+h} - X̂_{T+h|T}) = σ² × (1 + ψ₁² + ψ₂² + ... + ψ_{h-1}²)

where ψⱼ are the MA(∞) representation coefficients obtained from `ARMAtoMA()`.

The prediction intervals are:
X̂_{T+h|T} ± z_{α/2} × √Var(X_{T+h} - X̂_{T+h|T})

where z_{α/2} is the standard normal quantile.

# Positivity Correction
When `method.positivity_correction = :post_clip`:
- Negative interval bounds are set to zero after computation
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
                     horizon::Union{Vector{Int}, Int, UnitRange{Int}} = [1], 
                     levels::Vector{Float64} = [0.95];
                     alpha_precision::Int = 10,
                     include_median::Bool = true) -> (Vector{Float64}, Union{Vector{Float64}, Nothing}, Vector{ForecastInterval}, Union{AbstractMatrix, Nothing})

Generate prediction intervals by simulating ARMA model trajectories.

# Arguments
- `fitted::ARMAFitted`: Fitted ARMA model
- `method::ModelTrajectoryInterval`: Trajectory simulation method
- `horizon::Union{Vector{Int}, Int, UnitRange{Int}}`: Forecast horizons
- `levels::Vector{Float64}`: Confidence levels  
- `alpha_precision::Int = 10`: Decimal precision for quantile probabilities
- `include_median::Bool = true`: Whether to include median forecasts

# Returns
- `Tuple` containing:
  - Point forecasts (conditional expectations)
  - Median forecasts (from trajectory quantiles)
  - Prediction intervals (from trajectory quantiles)
  - Sample trajectories (if `method.return_trajectories = true`)

# Simulation Method
1. **Initialise**: Start from final model state with historical data
2. **Generate innovations**: Sample ϵ_t ~ N(0, σ²) for each future period  
3. **Propagate dynamics**: Apply ARMA recursion with random innovations
4. **Repeat**: Generate `method.n_trajectories` independent sample paths
5. **Quantiles**: Compute empirical quantiles across trajectories

# Positivity Correction Options
- `:none`: No correction applied
- `:truncate`: Truncate innovation distribution at boundary  
- `:zero_floor`: Set negative values to zero during simulation
- `:post_clip`: Clip final trajectory values to non-negative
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
