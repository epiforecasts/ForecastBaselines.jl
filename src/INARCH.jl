"""
    INARCHModel(; p = 1, s = 0, k = 1, nb = false)

Integer-valued Autoregressive Conditional Heteroskedasticity model for count data.

The conditional mean satisfies
`λ_t = μ_t (β₀ + ∑_{i=1}^p α_i Y_{t-i} / μ_{t-i})`,
with `Y_t ~ Poisson(λ_t)` or `NegativeBinomial(ϕ, ϕ / (ϕ + λ_t))` when `nb = true`,
and harmonic seasonality `log μ_t = ∑_{j=1}^k [γ_j sin(2π j t / s) + γ_{k+j} cos(2π j t / s)]`
when `s > 0` (`μ_t = 1` when `s = 0`).

# Fields
- `p::Int`: Autoregressive order (number of lagged counts).
- `s::Int`: Seasonal period (`0` for no seasonality).
- `k::Int`: Number of harmonic components.
- `nb::Bool`: Use a negative binomial conditional distribution instead of Poisson.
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
    INARCHParameter(β0, α, ϕ, γ)

Parameters for a fitted INARCH model.

# Fields
- `β0::T`: Baseline intensity intercept (`β0 > 0`).
- `α::V`: Non-negative autoregressive coefficients (`∑ α_i < 1`).
- `ϕ::T`: Negative binomial overdispersion parameter (`Inf` for Poisson).
- `γ::V`: Seasonal harmonic coefficients (empty when `s = 0`).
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

Estimation settings for an [`INARCHModel`](@ref).
"""
struct INARCHEstimationSetting <: AbstractEstimationSetting end

"""
    INARCHFitted

Container for a fitted INARCH model.

# Fields
- `x::VX`: Original integer count time series.
- `model::INARCHModel`: Model specification.
- `par::INARCHParameter{T, V}`: Estimated parameters.
- `estimation_setting::INARCHEstimationSetting`: Settings used.
- `temporal_info::TemporalInfo`: Temporal metadata.
- `optimisation::Union{OptimisationInfo, Nothing}`: Convergence details from fitting.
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
        γ::Vector, t_range::AbstractUnitRange{Int}, s::Int, k::Int
    )
    T = float(eltype(γ))
    n = length(t_range)
    if s == 0 || k == 0
        return ones(T, n)
    end
    inv_s = 2π / s
    seas = Vector{T}(undef, n)
    @inbounds for (idx, t) in enumerate(t_range)
        acc = zero(T)
        for kk in 1:k
            ω = kk * inv_s * t
            acc += γ[kk] * sin(ω) + γ[k + kk] * cos(ω)
        end
        seas[idx] = exp(acc)
    end
    return seas
end

function _inarch_seas(
        γ::AbstractVector, t_range::AbstractUnitRange{Int}, s::Int, k::Int
    )
    T = float(eltype(γ))
    n = length(t_range)
    if s == 0 || k == 0
        return fill!(similar(γ, T, n), one(T))
    end
    inv_s = 2π / s
    B_host = Matrix{T}(undef, n, 2 * k)
    @inbounds for (idx, t) in enumerate(t_range)
        for kk in 1:k
            ω = kk * inv_s * t
            B_host[idx, kk] = T(sin(ω))
            B_host[idx, k + kk] = T(cos(ω))
        end
    end
    B = copyto!(similar(γ, T, n, 2 * k), B_host)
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
    seas = if s == 0 || k == 0
        T_el = float(promote_type(typeof(β0), eltype(α), eltype(γ), eltype(x)))
        fill!(similar(x, T_el, T_len), one(T_el))
    else
        _inarch_seas(γ, 1:T_len, s, k)
    end
    xScl = x ./ seas
    λ_full = if p > 0
        Convolution(α; lags = 1:p)(xScl; add = β0) .* seas
    else
        β0 .* seas
    end
    return λ_full[(p + 1):T_len]
end

const _INARCH_LANCZOS_C0 = 0.99999999999980993
const _INARCH_LANCZOS_COEFFS = (
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7,
)

@inline function _inarch_lanczos_S(zm1::Tf) where {Tf}
    s = Tf(_INARCH_LANCZOS_C0)
    @inbounds for k in 1:8
        s += Tf(_INARCH_LANCZOS_COEFFS[k]) / (zm1 + Tf(k))
    end
    return s
end

@inline function _inarch_lanczos_S_diff(x::Tf, zm1::Tf) where {Tf}
    d = zero(Tf)
    @inbounds for k in 1:8
        fk = Tf(k)
        d += Tf(_INARCH_LANCZOS_COEFFS[k]) / ((zm1 + fk) * (zm1 + x + fk))
    end
    return -x * d
end

@inline function _inarch_loggamma_core(z::T) where {T <: Real}
    Tf = float(T)
    zm1 = Tf(z) - one(Tf)
    t = zm1 + Tf(7.5)
    return Tf(0.9189385332046727) + (zm1 + Tf(0.5)) * log(t) - t + log(_inarch_lanczos_S(zm1))
end

@inline function _inarch_loggamma(z::T) where {T <: Real}
    Tf = float(T)
    zf = Tf(z)
    return zf < Tf(0.5) ? _inarch_loggamma_core(zf + one(Tf)) - log(zf) : _inarch_loggamma_core(zf)
end

@inline function _inarch_log1p_minus_u(u::Tf) where {Tf}
    if abs(u) < Tf(0.02)
        u2 = u * u
        return -u2 * (
            Tf(0.5) - u * (
                Tf(1 / 3) - u * (
                    Tf(0.25) - u * (
                        Tf(0.2) - u * (
                            Tf(1 / 6) - u * (Tf(1 / 7) - u * Tf(0.125))
                        )
                    )
                )
            )
        )
    end
    return log1p(u) - u
end

# Compute log(Gamma(x + ϕ) / (Gamma(ϕ) * ϕ^x)) without large-ϕ cancellation
@inline function _inarch_nb_loggamma_norm(x::Tx, ϕ::Tp) where {Tx <: Real, Tp <: Real}
    Tf = promote_type(float(Tx), float(Tp))
    xf = Tf(x)
    ϕf = Tf(ϕ)
    if ϕf < one(Tf)
        return _inarch_loggamma(xf + ϕf) - _inarch_loggamma(ϕf) - xf * log(ϕf)
    end
    tϕ = ϕf + Tf(6.5)
    u = xf / tϕ
    log1p_u = log1p(u)
    term_main = tϕ * _inarch_log1p_minus_u(u) +
        (xf - Tf(7)) * log1p_u +
        xf * log1p(Tf(6.5) / ϕf)
    zm1 = ϕf - one(Tf)
    sϕ = _inarch_lanczos_S(zm1)
    ds = _inarch_lanczos_S_diff(xf, zm1)
    return term_main + log1p(ds / sϕ)
end

# Explicit arithmetic NLL avoids Distributions struct broadcasting that drops tangents
# under Mooncake on device arrays.
function _inarch_nll(
        β0::Real, α::AbstractVector, ϕ::Real, γ::AbstractVector,
        x::AbstractVector, model::INARCHModel
    )
    λ = _inarch_intensity(β0, α, γ, x, model.s, model.k)
    El_x = typeof(float(ForwardDiff.value(zero(eltype(λ)))))
    x_sub = eltype(x) === El_x ? x[(model.p + 1):end] : El_x.(x[(model.p + 1):end])
    if model.nb
        ϕ_t = float(ϕ)
        r = λ ./ ϕ_t
        return -sum(
            _inarch_nb_loggamma_norm.(x_sub, ϕ_t) .-
                _inarch_loggamma.(x_sub .+ one(El_x)) .-
                ϕ_t .* log1p.(r) .+
                x_sub .* (log.(λ) .- log1p.(r))
        )
    else
        return sum(λ .- x_sub .* log.(λ) .+ _inarch_loggamma.(x_sub .+ one(El_x)))
    end
end

function inarchTF(θ::AbstractVector, x::AbstractVector{<:Integer}, model::INARCHModel, returnPars::Bool = false)
    p = model.p
    nb = model.nb

    β0 = θ[1]
    α = θ[2:(1 + p)]
    ϕ = nb ? θ[2 + p] : Inf
    γ = θ[(2 + p + nb):end]
    if returnPars
        return INARCHParameter(β0, α, ϕ, γ)
    end
    if (β0 <= 0) | any(α .< 0) | any(α .> 1) | (sum(α) > 1) | (ϕ <= 0)
        return Inf
    end

    λ = _inarch_intensity(β0, α, γ, x, model.s, model.k)
    x_sub = @view x[(p + 1):end]

    if nb
        pp = ϕ ./ (ϕ .+ λ)
        if any(.!(0 .< pp .< 1))
            return Inf
        end
        return -sum(logpdf.(NegativeBinomial.(ϕ, pp), x_sub))
    else
        return -sum(logpdf.(Poisson.(λ), x_sub))
    end
end

# Smooth unconstrained -> constrained INARCH parameter map:
# β0 = softplus(u[1]) + 1e-8, α = softmax-with-slack (α_i > 0, ∑ α_i < 1), ϕ = exp(u_ϕ) + 1e-6.
function _inarch_unpack(u::AbstractVector, model::INARCHModel)
    p = model.p
    k = model.k
    nb = model.nb
    El = float(eltype(u))

    u1 = u[1]
    # Numerically stable softplus
    β0 = (u1 > El(30) ? u1 : log1p(exp(u1))) + El(1.0e-8)

    α = if p > 0
        u_a = u[2:(1 + p)]
        m_a = max(zero(El), maximum(u_a))
        exps = exp.(u_a .- m_a)
        denom = exp(-m_a) + sum(exps)
        exps ./ denom
    else
        El[]
    end

    ϕ = nb ? exp(u[2 + p]) + El(1.0e-6) : El(Inf)
    γ = k > 0 ? u[(2 + p + (nb ? 1 : 0)):end] : El[]
    return β0, α, ϕ, γ
end

"""
    fit_baseline(x::AbstractVector{<:Integer}, model::INARCHModel;
                 setting::Union{INARCHEstimationSetting, Nothing} = INARCHEstimationSetting(),
                 temporal_info::TemporalInfo = TemporalInfo()) -> INARCHFitted
    fit_baseline(x::AbstractVector{<:Real}, model::INARCHModel; ...) -> INARCHFitted

Fit an INARCH model by maximum likelihood using smooth unconstrained
parameterisation and L-BFGS with automatic differentiation, falling back to
Nelder-Mead if L-BFGS does not converge.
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

Generate conditional-mean point forecasts from a fitted INARCH model via
`Recurrence` on the deseasonalised scale.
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

    seas_all = if s == 0 || k == 0
        T_el = float(promote_type(typeof(β0), eltype(α), eltype(γ)))
        fill!(similar(α, T_el, hMax + p), one(T_el))
    else
        _inarch_seas(γ, (T + 1 - p):(T + hMax), s, k)
    end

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

# Stateless ComposableRecurrences modifiers for INARCH trajectory simulation.
# Mode lives in the type parameter only so every struct field is a valid CR.jl parameter.
struct _CPUQuantileMode end
struct _DeviceQuantileMode end

# Acklam rational approximation of the standard normal inverse CDF Φ⁻¹(u),
# purely algebraic so it compiles inside GPU kernels without C library calls.
@inline function _norminvcdf_device(u_raw::T) where {T <: AbstractFloat}
    u = clamp(u_raw, T(1.0e-7), one(T) - T(1.0e-7))
    p_low = T(0.02425)
    p_high = one(T) - p_low
    if u < p_low
        q = sqrt(-T(2) * log(u))
        num = (
            (
                (
                    (
                        (T(-7.784894002430293e-3) * q + T(-0.3223964580411365)) * q +
                            T(-2.400758277161838)
                    ) * q + T(-2.549732539343734)
                ) * q +
                    T(4.374664141464968)
            ) * q + T(2.938163982698783)
        )
        den = (
            (
                (
                    (T(7.784695709041462e-3) * q + T(0.3224671290700398)) * q +
                        T(2.445134137142996)
                ) * q + T(3.754408661907416)
            ) * q + one(T)
        )
        return num / den
    elseif u <= p_high
        q = u - T(0.5)
        r = q * q
        num = (
            (
                (
                    (
                        (T(-39.69683028665376) * r + T(220.9460984245205)) * r +
                            T(-275.9285104469687)
                    ) * r + T(138.357751867269)
                ) * r +
                    T(-30.66479806614716)
            ) * r + T(2.506628277459239)
        ) * q
        den = (
            (
                (
                    (
                        (T(-54.47609879822406) * r + T(161.5858368580409)) * r +
                            T(-155.6989798598866)
                    ) * r + T(66.80131188771972)
                ) * r +
                    T(-13.28068155288572)
            ) * r + one(T)
        )
        return num / den
    else
        q = sqrt(-T(2) * log(one(T) - u))
        num = -(
            (
                (
                    (
                        (T(-7.784894002430293e-3) * q + T(-0.3223964580411365)) * q +
                            T(-2.400758277161838)
                    ) * q + T(-2.549732539343734)
                ) * q +
                    T(4.374664141464968)
            ) * q + T(2.938163982698783)
        )
        den = (
            (
                (
                    (T(7.784695709041462e-3) * q + T(0.3224671290700398)) * q +
                        T(2.445134137142996)
                ) * q + T(3.754408661907416)
            ) * q + one(T)
        )
        return num / den
    end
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

@inline function _sample_poisson_u(::Type{_CPUQuantileMode}, λ::T, u::T) where {T <: AbstractFloat}
    λ <= zero(T) && return zero(T)
    if λ <= T(30)
        return _poisson_icdf_small(λ, u)
    end
    u_clamped = clamp(Float64(u), 1.0e-15, 1.0 - 1.0e-15)
    return T(quantile(Poisson(Float64(λ)), u_clamped))
end

@inline function _sample_poisson_u(::Type{_DeviceQuantileMode}, λ::T, u::T) where {T <: AbstractFloat}
    λ <= zero(T) && return zero(T)
    if λ <= T(30)
        return _poisson_icdf_small(λ, u)
    end
    z = _norminvcdf_device(u)
    y = λ + sqrt(λ) * z + (z * z - one(T)) / T(6)
    return max(zero(T), round(y))
end

struct _INARCHPoissonStep{M, S, U}
    seas::S
    u::U
end

function Adapt.adapt_structure(to, m::_INARCHPoissonStep)
    s_ad = Adapt.adapt(to, m.seas)
    u_ad = Adapt.adapt(to, m.u)
    return _INARCHPoissonStep{_DeviceQuantileMode, typeof(s_ad), typeof(u_ad)}(s_ad, u_ad)
end

ComposableRecurrences.isstateless(::_INARCHPoissonStep) = true

@inline function ComposableRecurrences.step(::_INARCHPoissonStep{M}, θ, v, s) where {M}
    T = typeof(v)
    λ = clamp(v * θ.seas, zero(T), T(1.0e16))
    y = _sample_poisson_u(M, λ, θ.u)
    return (y / θ.seas, s)
end

struct _INARCHNegBinStep{M, S, U, G, P}
    seas::S
    u::U
    g::G
    ϕ::P
end

function Adapt.adapt_structure(to, m::_INARCHNegBinStep)
    s_ad = Adapt.adapt(to, m.seas)
    u_ad = Adapt.adapt(to, m.u)
    g_ad = Adapt.adapt(to, m.g)
    ϕ_ad = Adapt.adapt(to, m.ϕ)
    return _INARCHNegBinStep{_DeviceQuantileMode, typeof(s_ad), typeof(u_ad), typeof(g_ad), typeof(ϕ_ad)}(
        s_ad, u_ad, g_ad, ϕ_ad
    )
end

ComposableRecurrences.isstateless(::_INARCHNegBinStep) = true

@inline function ComposableRecurrences.step(::_INARCHNegBinStep{M}, θ, v, s) where {M}
    T = typeof(v)
    λ_mean = clamp(v * θ.seas, zero(T), T(1.0e16))
    λ_eff = clamp(λ_mean * (θ.g / θ.ϕ), zero(T), T(1.0e16))
    y = _sample_poisson_u(M, λ_eff, θ.u)
    return (y / θ.seas, s)
end

# Run batched INARCH simulation on CPU or device arrays via a stateless CR.jl modifier.
function _inarch_simulate(
        α::AbstractVector, β0::Real, ϕ::Real, seas::AbstractVector,
        hist::AbstractMatrix, u_mat::AbstractMatrix, g_mat::Union{AbstractMatrix, Nothing}
    )
    T = eltype(hist)
    M = hist isa Array ? _CPUQuantileMode : _DeviceQuantileMode
    seas_tv = TimeVarying(seas)
    u_tv = TimeVarying(PerStratum(u_mat))
    mod = if isnothing(g_mat)
        _INARCHPoissonStep{M, typeof(seas_tv), typeof(u_tv)}(seas_tv, u_tv)
    else
        g_tv = TimeVarying(PerStratum(g_mat))
        _INARCHNegBinStep{M, typeof(seas_tv), typeof(u_tv), typeof(g_tv), T}(
            seas_tv, u_tv, g_tv, T(ϕ)
        )
    end
    kern = isempty(α) ? fill!(similar(hist, T, 1), zero(T)) : T.(α)
    r = Recurrence(kern; modifiers = (mod,))
    traj_scl = r(; history = hist, add = fill!(similar(hist, T, size(u_mat)), T(β0)))
    return traj_scl .* seas'
end

"""
    interval_forecast(fitted::INARCHFitted, method::ModelTrajectoryInterval,
                      horizon = [1], levels = [0.95];
                      alpha_precision = 10, include_median = true)

Generate prediction intervals using INARCH trajectory simulation via a stateless
`ComposableRecurrences` modifier with exact Poisson inverse-CDF and
Gamma-Poisson negative binomial sampling.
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
    g_mat = nb ? rand(rng, Gamma(ϕ, 1.0), N, hMax) : nothing

    traj_float = _inarch_simulate(α, β0, ϕ, seas, hist, u_mat, g_mat)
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
