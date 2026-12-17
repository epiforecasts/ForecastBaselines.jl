################################
### Error-Trend-Season model ###
################################

abstract type ErrorType end
abstract type TrendType end
abstract type SeasonType end

"""
    AError()

Additive error component of an [`ETSModel`](@ref).
"""
struct AError <: ErrorType end

"""
    MError()

Multiplicative error component of an [`ETSModel`](@ref).
"""
struct MError <: ErrorType end

"""
    NTrend()

No trend in an [`ETSModel`](@ref).
"""
struct NTrend <: TrendType end

"""
    ATrend()

Additive trend component of an [`ETSModel`](@ref).
"""
struct ATrend <: TrendType end

"""
    AdTrend()

Additive damped trend component of an [`ETSModel`](@ref).
"""
struct AdTrend <: TrendType end

"""
    MTrend()

Multiplicative trend component of an [`ETSModel`](@ref).
"""
struct MTrend <: TrendType end

"""
    MdTrend()

Multiplicative damped trend component of an [`ETSModel`](@ref).
"""
struct MdTrend <: TrendType end

"""
    NSeason()

No seasonality in an [`ETSModel`](@ref).
"""
struct NSeason <: SeasonType end

"""
    ASeason(s::Int)

Additive seasonal component of an [`ETSModel`](@ref), with period `s`.
"""
struct ASeason <: SeasonType
    s::Int
end

"""
    Mseason(s::Int)

Multiplicative seasonal component of an [`ETSModel`](@ref), with period `s`.
"""
struct Mseason <: SeasonType
    s::Int
end

"""
    ETSModel{T1, T2, T3}(error::T1, trend::T2, season::T3)
    ETSModel(; error::String = "A", trend::String = "N", season::String = "N", s::Int = 1)

Error-Trend-Season exponential smoothing model.

Implements all 30 variants of ETS models with different combinations of:
- **Error**: Additive ("A") or Multiplicative ("M")
- **Trend**: None ("N"), Additive ("A"), Multiplicative ("M"), or Damped versions ("Ad", "Md")
- **Season**: None ("N"), Additive ("A"), or Multiplicative ("M")

# Model Equations
The general innovations state-space formulation is:
- `x_t = w(z_{t-1}) + r(z_{t-1}) ϵ_t`
- `z_t = f(z_{t-1}) + g(z_{t-1}) ϵ_t`

where `z_t` holds the level, trend, and seasonal states.

# Arguments
- `error::String`: Error type ("A" or "M")
- `trend::String`: Trend type ("N", "A", "Ad", "M", "Md")
- `season::String`: Seasonal type ("N", "A", "M")
- `s::Int`: Seasonal period (ignored if `season == "N"`)

# Examples
```julia
# Simple exponential smoothing (A,N,N)
model = ETSModel(error = "A", trend = "N", season = "N")

# Holt's linear trend (A,A,N)
model = ETSModel(error = "A", trend = "A", season = "N")

# Holt-Winters additive (A,A,A)
model = ETSModel(error = "A", trend = "A", season = "A", s = 12)
```
"""
struct ETSModel{T1 <: ErrorType, T2 <: TrendType, T3 <: SeasonType} <: AbstractBaselineModel
    error::T1
    trend::T2
    season::T3
end

function ETSModel(;
        error::String = "A",
        trend::String = "N",
        season::String = "N",
        s::Int = 1
    )
    if error == "A"
        et = AError()
    elseif error == "M"
        et = MError()
    else
        throw(ArgumentError("error must be \"A\" or \"M\", got \"$error\""))
    end

    if trend == "A"
        tt = ATrend()
    elseif trend == "Ad"
        tt = AdTrend()
    elseif trend == "M"
        tt = MTrend()
    elseif trend == "Md"
        tt = MdTrend()
    else
        tt = NTrend()
    end

    if season == "A"
        st = ASeason(s)
    elseif season == "M"
        st = Mseason(s)
    else
        st = NSeason()
    end
    return ETSModel(et, tt, st)
end

"""
    ETSSpace(L, B, S)

State-space representation for ETS models.

# Fields
- `L`: Level component
- `B`: Trend component (zero when no trend is present)
- `S`: Seasonal components (length `s` for seasonal models, `[0.0]` otherwise)

Supports elementwise `+` and `*` arithmetic for state updates.
"""
struct ETSSpace{T <: Real, V <: AbstractVector{T}}
    L::T
    B::T
    S::V
end

function ETSSpace(L::Real, B::Real, S::AbstractVector{<:Real})
    T = float(promote_type(typeof(L), typeof(B), eltype(S)))
    S_conv = eltype(S) === T ? S : T.(S)
    return ETSSpace{T, typeof(S_conv)}(T(L), T(B), S_conv)
end

function Adapt.adapt_structure(to, z::ETSSpace)
    return ETSSpace(adapt(to, z.L), adapt(to, z.B), adapt(to, z.S))
end

"""
    ETSTuning(α, β, γ, ϕ)

Smoothing parameters for ETS models.

# Fields
- `α`: Level smoothing parameter (`0 ≤ α ≤ 1`)
- `β`: Trend smoothing parameter (`0 ≤ β ≤ α`)
- `γ`: Seasonal smoothing parameter (`0 ≤ γ ≤ 1 - α`)
- `ϕ`: Damping parameter (`0 ≤ ϕ ≤ 1`, used only for damped trends)
"""
struct ETSTuning{T <: Real}
    α::T
    β::T
    γ::T
    ϕ::T
end

function ETSTuning(α::Real, β::Real, γ::Real, ϕ::Real)
    T = float(promote_type(typeof(α), typeof(β), typeof(γ), typeof(ϕ)))
    return ETSTuning{T}(T(α), T(β), T(γ), T(ϕ))
end

function Adapt.adapt_structure(to, θ::ETSTuning)
    return ETSTuning(adapt(to, θ.α), adapt(to, θ.β), adapt(to, θ.γ), adapt(to, θ.ϕ))
end

"""
    ETSParameter(θ::ETSTuning, z0::ETSSpace)

Complete parameter set for a fitted ETS model.

# Fields
- `θ`: Smoothing parameters
- `z0`: Initial state values
"""
struct ETSParameter{Th <: ETSTuning, Z <: ETSSpace} <: AbstractModelParameters
    θ::Th
    z0::Z
end

function Adapt.adapt_structure(to, p::ETSParameter)
    return ETSParameter(adapt(to, p.θ), adapt(to, p.z0))
end

# Parameter vector packing and unpacking (generic over AbstractVector for AD)

function ETSθ2par(
        θ::AbstractVector{T}, model::ETSModel{<:ErrorType, NTrend, NSeason}
    ) where {T <: Real}
    z = zero(T)
    return ETSParameter(ETSTuning(θ[1], z, z, z), ETSSpace(θ[2], z, T[z]))
end

function ETSθ2par(
        θ::AbstractVector{T}, model::ETSModel{<:ErrorType, NTrend, <:Union{ASeason, Mseason}}
    ) where {T <: Real}
    z = zero(T)
    return ETSParameter(
        ETSTuning(θ[1], z, θ[2], z),
        ETSSpace(θ[3], z, collect(view(θ, 4:(3 + model.season.s))))
    )
end

function ETSθ2par(
        θ::AbstractVector{T}, model::ETSModel{<:ErrorType, <:Union{ATrend, MTrend}, NSeason}
    ) where {T <: Real}
    z = zero(T)
    return ETSParameter(ETSTuning(θ[1], θ[2], z, z), ETSSpace(θ[3], θ[4], T[z]))
end

function ETSθ2par(
        θ::AbstractVector{T},
        model::ETSModel{<:ErrorType, <:Union{ATrend, MTrend}, <:Union{ASeason, Mseason}}
    ) where {T <: Real}
    z = zero(T)
    return ETSParameter(
        ETSTuning(θ[1], θ[2], θ[3], z),
        ETSSpace(θ[4], θ[5], collect(view(θ, 6:(5 + model.season.s))))
    )
end

function ETSθ2par(
        θ::AbstractVector{T}, model::ETSModel{<:ErrorType, <:Union{AdTrend, MdTrend}, NSeason}
    ) where {T <: Real}
    z = zero(T)
    return ETSParameter(ETSTuning(θ[1], θ[2], z, θ[3]), ETSSpace(θ[4], θ[5], T[z]))
end

function ETSθ2par(
        θ::AbstractVector{T},
        model::ETSModel{<:ErrorType, <:Union{AdTrend, MdTrend}, <:Union{ASeason, Mseason}}
    ) where {T <: Real}
    return ETSParameter(
        ETSTuning(θ[1], θ[2], θ[3], θ[4]),
        ETSSpace(θ[5], θ[6], collect(view(θ, 7:(6 + model.season.s))))
    )
end

function ETSpar2θ(par::ETSParameter, model::ETSModel{<:ErrorType, NTrend, NSeason})
    return [par.θ.α; par.z0.L]
end

function ETSpar2θ(
        par::ETSParameter, model::ETSModel{<:ErrorType, NTrend, <:Union{ASeason, Mseason}}
    )
    return [par.θ.α; par.θ.γ; par.z0.L; par.z0.S]
end

function ETSpar2θ(
        par::ETSParameter, model::ETSModel{<:ErrorType, <:Union{ATrend, MTrend}, NSeason}
    )
    return [par.θ.α; par.θ.β; par.z0.L; par.z0.B]
end

function ETSpar2θ(
        par::ETSParameter,
        model::ETSModel{<:ErrorType, <:Union{ATrend, MTrend}, <:Union{ASeason, Mseason}}
    )
    return [par.θ.α; par.θ.β; par.θ.γ; par.z0.L; par.z0.B; par.z0.S]
end

function ETSpar2θ(
        par::ETSParameter, model::ETSModel{<:ErrorType, <:Union{AdTrend, MdTrend}, NSeason}
    )
    return [par.θ.α; par.θ.β; par.θ.ϕ; par.z0.L; par.z0.B]
end

function ETSpar2θ(
        par::ETSParameter,
        model::ETSModel{<:ErrorType, <:Union{AdTrend, MdTrend}, <:Union{ASeason, Mseason}}
    )
    return [par.θ.α; par.θ.β; par.θ.γ; par.θ.ϕ; par.z0.L; par.z0.B; par.z0.S]
end

@inline _ets_sigmoid(u) = inv(one(u) + exp(-u))

function ETSfree2θ(u::AbstractVector{T}, model::ETSModel) where {T <: Real}
    Tf = float(T)
    θ = similar(u, Tf)
    copyto!(θ, u)
    α = _ets_sigmoid(Tf(u[1]))
    θ[1] = α
    k = 2
    if !(model.trend isa NTrend)
        θ[k] = α * _ets_sigmoid(Tf(u[k]))
        k += 1
    end
    if !(model.season isa NSeason)
        θ[k] = (one(Tf) - α) * _ets_sigmoid(Tf(u[k]))
        k += 1
    end
    if model.trend isa Union{AdTrend, MdTrend}
        θ[k] = _ets_sigmoid(Tf(u[k]))
    end
    return θ
end

function ETSθ2free(θ::AbstractVector{T}, model::ETSModel) where {T <: Real}
    Tf = float(T)
    u = similar(θ, Tf)
    copyto!(u, θ)
    eps_b = Tf(1.0e-6)
    α = clamp(Tf(θ[1]), eps_b, one(Tf) - eps_b)
    u[1] = log(α / (one(Tf) - α))
    k = 2
    if !(model.trend isa NTrend)
        p = clamp(Tf(θ[k]) / α, eps_b, one(Tf) - eps_b)
        u[k] = log(p / (one(Tf) - p))
        k += 1
    end
    if !(model.season isa NSeason)
        p = clamp(Tf(θ[k]) / (one(Tf) - α), eps_b, one(Tf) - eps_b)
        u[k] = log(p / (one(Tf) - p))
        k += 1
    end
    if model.trend isa Union{AdTrend, MdTrend}
        p = clamp(Tf(θ[k]), eps_b, one(Tf) - eps_b)
        u[k] = log(p / (one(Tf) - p))
    end
    return u
end

# ============================================================================
# Scalar ETS transition equations for all 30 variants
# ============================================================================

@inline _ets_season_period(::ETSModel{<:ErrorType, <:TrendType, NSeason}) = 1
@inline _ets_season_period(model::ETSModel) = model.season.s

@inline _ets_season_stub(::Type{NSeason}) = NSeason()
@inline _ets_season_stub(::Type{ASeason}) = ASeason(1)
@inline _ets_season_stub(::Type{Mseason}) = Mseason(1)

@inline _ets_mu(::NTrend, L, B, ϕ) = L
@inline _ets_mu(::ATrend, L, B, ϕ) = L + B
@inline _ets_mu(::AdTrend, L, B, ϕ) = L + ϕ * B
@inline _ets_mu(::MTrend, L, B, ϕ) = L * B
@inline _ets_mu(::MdTrend, L, B, ϕ) = L * B^ϕ

@inline _ets_w(::NSeason, μ, S) = μ
@inline _ets_w(::ASeason, μ, S) = μ + S
@inline _ets_w(::Mseason, μ, S) = μ * S

@inline _ets_r(::AError, w) = one(w)
@inline _ets_r(::MError, w) = w

@inline _ets_fB(::NTrend, B, ϕ) = zero(B)
@inline _ets_fB(::ATrend, B, ϕ) = B
@inline _ets_fB(::AdTrend, B, ϕ) = ϕ * B
@inline _ets_fB(::MTrend, B, ϕ) = B
@inline _ets_fB(::MdTrend, B, ϕ) = B^ϕ

@inline _ets_fS(::NSeason, S) = zero(S)
@inline _ets_fS(::Union{ASeason, Mseason}, S) = S

# Additive error innovation gains
@inline _ets_gL(::AError, ::Union{NSeason, ASeason}, α, L, B, S, μ, w) = α
@inline _ets_gL(::AError, ::Mseason, α, L, B, S, μ, w) = α / S

@inline _ets_gB(::AError, ::NTrend, ::SeasonType, β, L, B, S, fB, μ, w) = zero(β)
@inline function _ets_gB(
        ::AError, ::Union{ATrend, AdTrend}, ::Union{NSeason, ASeason},
        β, L, B, S, fB, μ, w
    )
    return β
end
@inline _ets_gB(::AError, ::Union{ATrend, AdTrend}, ::Mseason, β, L, B, S, fB, μ, w) = β / S
@inline function _ets_gB(
        ::AError, ::Union{MTrend, MdTrend}, ::Union{NSeason, ASeason},
        β, L, B, S, fB, μ, w
    )
    return β / L
end
@inline function _ets_gB(::AError, ::Union{MTrend, MdTrend}, ::Mseason, β, L, B, S, fB, μ, w)
    return β / (S * L)
end

@inline _ets_gS(::AError, ::NSeason, γ, S, μ, w) = zero(γ)
@inline _ets_gS(::AError, ::ASeason, γ, S, μ, w) = γ
@inline _ets_gS(::AError, ::Mseason, γ, S, μ, w) = γ / μ

# Multiplicative error innovation gains
@inline _ets_gL(::MError, ::Union{NSeason, Mseason}, α, L, B, S, μ, w) = α * μ
@inline _ets_gL(::MError, ::ASeason, α, L, B, S, μ, w) = α * w

@inline _ets_gB(::MError, ::NTrend, ::SeasonType, β, L, B, S, fB, μ, w) = zero(β)
@inline function _ets_gB(
        ::MError, ::Union{ATrend, AdTrend}, ::Union{NSeason, Mseason},
        β, L, B, S, fB, μ, w
    )
    return β * μ
end
@inline _ets_gB(::MError, ::Union{ATrend, AdTrend}, ::ASeason, β, L, B, S, fB, μ, w) = β * w
@inline function _ets_gB(
        ::MError, ::Union{MTrend, MdTrend}, ::Union{NSeason, Mseason},
        β, L, B, S, fB, μ, w
    )
    return β * fB
end
@inline function _ets_gB(::MError, ::Union{MTrend, MdTrend}, ::ASeason, β, L, B, S, fB, μ, w)
    return β * w / L
end

@inline _ets_gS(::MError, ::NSeason, γ, S, μ, w) = zero(γ)
@inline _ets_gS(::MError, ::ASeason, γ, S, μ, w) = γ * w
@inline _ets_gS(::MError, ::Mseason, γ, S, μ, w) = γ * S

@inline function _ets_filter_scalar(
        E::ErrorType, Tr::TrendType, Se::SeasonType, L, B, S, α, β, γ, ϕ, x_t
    )
    μ = _ets_mu(Tr, L, B, ϕ)
    w = _ets_w(Se, μ, S)
    r = _ets_r(E, w)
    ϵ = (x_t - w) / r
    fB = _ets_fB(Tr, B, ϕ)
    fS = _ets_fS(Se, S)
    gL = _ets_gL(E, Se, α, L, B, S, μ, w)
    gB = _ets_gB(E, Tr, Se, β, L, B, S, fB, μ, w)
    gS = _ets_gS(E, Se, γ, S, μ, w)
    return μ + gL * ϵ, fB + gB * ϵ, fS + gS * ϵ, ϵ, r, w
end

@inline function _ets_sim_scalar(
        E::ErrorType, Tr::TrendType, Se::SeasonType, L, B, S, α, β, γ, ϕ, ϵ
    )
    μ = _ets_mu(Tr, L, B, ϕ)
    w = _ets_w(Se, μ, S)
    r = _ets_r(E, w)
    x_hat = w + r * ϵ
    fB = _ets_fB(Tr, B, ϕ)
    fS = _ets_fS(Se, S)
    gL = _ets_gL(E, Se, α, L, B, S, μ, w)
    gB = _ets_gB(E, Tr, Se, β, L, B, S, fB, μ, w)
    gS = _ets_gS(E, Se, γ, S, μ, w)
    return μ + gL * ϵ, fB + gB * ϵ, fS + gS * ϵ, x_hat
end

# ============================================================================
# ComposableRecurrences.jl State1D modifiers
# Level (L) and trend (B) live in modifier state; only the seasonal ring S
# travels through the 1D Recurrence lag-s buffer.
# ============================================================================

struct ETSStepFilter{
        E <: ErrorType, Tr <: TrendType, Se <: SeasonType,
        A, B, G, P, L0T, B0T, XT,
    }
    error::E
    trend::Tr
    season::Se
    α::A
    β::B
    γ::G
    ϕ::P
    L0::L0T
    B0::B0T
    x::XT
end

function Adapt.adapt_structure(to, m::ETSStepFilter)
    return ETSStepFilter(
        m.error, m.trend, m.season,
        adapt(to, m.α), adapt(to, m.β), adapt(to, m.γ), adapt(to, m.ϕ),
        adapt(to, m.L0), adapt(to, m.B0), adapt(to, m.x)
    )
end

# Block shapes: (nv, ns)
# NSeason + AError: y = (ϵ,)             -> nv = 1
# NSeason + MError: y = (ϵ, r)           -> nv = 2
# Season  + AError: y = (S′, ϵ)          -> nv = 2
# Season  + MError: y = (S′, ϵ, r)       -> nv = 3
# NTrend: ns = 1 (L); Trend: ns = 2 (L, B)
ComposableRecurrences.blocks(::ETSStepFilter{AError, NTrend, NSeason}) = (1, 1)
ComposableRecurrences.blocks(::ETSStepFilter{AError, <:TrendType, NSeason}) = (1, 2)
ComposableRecurrences.blocks(::ETSStepFilter{MError, NTrend, NSeason}) = (2, 1)
ComposableRecurrences.blocks(::ETSStepFilter{MError, <:TrendType, NSeason}) = (2, 2)
ComposableRecurrences.blocks(::ETSStepFilter{AError, NTrend, <:Union{ASeason, Mseason}}) = (2, 1)
ComposableRecurrences.blocks(::ETSStepFilter{AError, <:TrendType, <:Union{ASeason, Mseason}}) = (2, 2)
ComposableRecurrences.blocks(::ETSStepFilter{MError, NTrend, <:Union{ASeason, Mseason}}) = (3, 1)
ComposableRecurrences.blocks(::ETSStepFilter{MError, <:TrendType, <:Union{ASeason, Mseason}}) = (3, 2)
ComposableRecurrences.isstateless(::ETSStepFilter) = false

# Scalar init/step for blocks=(1, 1), tuple init/step for all other block shapes
ComposableRecurrences.init(::ETSStepFilter{AError, NTrend, NSeason}, θ, history) = θ.L0
ComposableRecurrences.init(::ETSStepFilter{<:ErrorType, NTrend}, θ, history) = (θ.L0,)
ComposableRecurrences.init(::ETSStepFilter, θ, history) = (θ.L0, θ.B0)

@inline function ComposableRecurrences.step(
        ::ETSStepFilter{AError, NTrend, NSeason}, θ, v, L
    )
    ϵ = θ.x - L
    L′ = L + θ.α * ϵ
    return ϵ, L′
end

@inline function ComposableRecurrences.step(
        ::ETSStepFilter{AError, Tr, NSeason}, θ, v, s
    ) where {Tr <: TrendType}
    L, B = s
    L′, B′, _, ϵ, _, _ = _ets_filter_scalar(
        AError(), Tr(), NSeason(), L, B, zero(L), θ.α, θ.β, θ.γ, θ.ϕ, θ.x
    )
    return (ϵ,), (L′, B′)
end

@inline function ComposableRecurrences.step(
        ::ETSStepFilter{MError, NTrend, NSeason}, θ, v, s
    )
    L = s[1]
    L′, _, _, ϵ, r, _ = _ets_filter_scalar(
        MError(), NTrend(), NSeason(), L, zero(L), zero(L), θ.α, θ.β, θ.γ, θ.ϕ, θ.x
    )
    return (ϵ, r), (L′,)
end

@inline function ComposableRecurrences.step(
        ::ETSStepFilter{MError, Tr, NSeason}, θ, v, s
    ) where {Tr <: TrendType}
    L, B = s
    L′, B′, _, ϵ, r, _ = _ets_filter_scalar(
        MError(), Tr(), NSeason(), L, B, zero(L), θ.α, θ.β, θ.γ, θ.ϕ, θ.x
    )
    return (ϵ, r), (L′, B′)
end

@inline function ComposableRecurrences.step(
        ::ETSStepFilter{AError, NTrend, Se}, θ, v, s
    ) where {Se <: Union{ASeason, Mseason}}
    S = v[1]
    L = s[1]
    L′, _, S′, ϵ, _, _ = _ets_filter_scalar(
        AError(), NTrend(), _ets_season_stub(Se), L, zero(L), S, θ.α, θ.β, θ.γ, θ.ϕ, θ.x
    )
    return (S′, ϵ), (L′,)
end

@inline function ComposableRecurrences.step(
        ::ETSStepFilter{AError, Tr, Se}, θ, v, s
    ) where {Tr <: TrendType, Se <: Union{ASeason, Mseason}}
    S = v[1]
    L, B = s
    L′, B′, S′, ϵ, _, _ = _ets_filter_scalar(
        AError(), Tr(), _ets_season_stub(Se), L, B, S, θ.α, θ.β, θ.γ, θ.ϕ, θ.x
    )
    return (S′, ϵ), (L′, B′)
end

@inline function ComposableRecurrences.step(
        ::ETSStepFilter{MError, NTrend, Se}, θ, v, s
    ) where {Se <: Union{ASeason, Mseason}}
    S = v[1]
    L = s[1]
    L′, _, S′, ϵ, r, _ = _ets_filter_scalar(
        MError(), NTrend(), _ets_season_stub(Se), L, zero(L), S, θ.α, θ.β, θ.γ, θ.ϕ, θ.x
    )
    return (S′, ϵ, r), (L′,)
end

@inline function ComposableRecurrences.step(
        ::ETSStepFilter{MError, Tr, Se}, θ, v, s
    ) where {Tr <: TrendType, Se <: Union{ASeason, Mseason}}
    S = v[1]
    L, B = s
    L′, B′, S′, ϵ, r, _ = _ets_filter_scalar(
        MError(), Tr(), _ets_season_stub(Se), L, B, S, θ.α, θ.β, θ.γ, θ.ϕ, θ.x
    )
    return (S′, ϵ, r), (L′, B′)
end

# Optional trace for ETSFilter (only invoked when record = Trace() is requested)
_ets_filter_nv(::ETSStepFilter{AError, <:TrendType, NSeason}) = 1
_ets_filter_nv(::ETSStepFilter{MError, <:TrendType, NSeason}) = 2
_ets_filter_nv(::ETSStepFilter{AError, <:TrendType, <:Union{ASeason, Mseason}}) = 2
_ets_filter_nv(::ETSStepFilter{MError, <:TrendType, <:Union{ASeason, Mseason}}) = 3

function ComposableRecurrences.ntrace(m::ETSStepFilter, S)
    G = S ÷ _ets_filter_nv(m)
    return 3 * G
end

function ComposableRecurrences.trace_rows(m::ETSStepFilter, S)
    G = S ÷ _ets_filter_nv(m)
    return (; L = G, B = G, xHat = G)
end

@inline function ComposableRecurrences.trace(
        ::ETSStepFilter{AError, NTrend, NSeason}, θ, v, L, v′, L′
    )
    return (L′, zero(L′), L)
end

@inline function ComposableRecurrences.trace(
        ::ETSStepFilter{E, NTrend, NSeason}, θ, v, s, v′, s′
    ) where {E <: ErrorType}
    L = s[1]
    L′ = s′[1]
    return (L′, zero(L′), L)
end

@inline function ComposableRecurrences.trace(
        ::ETSStepFilter{E, Tr, NSeason}, θ, v, s, v′, s′
    ) where {E <: ErrorType, Tr <: TrendType}
    L, B = s
    L′, B′ = s′
    w = _ets_mu(Tr(), L, B, θ.ϕ)
    return (L′, B′, w)
end

@inline function ComposableRecurrences.trace(
        ::ETSStepFilter{E, NTrend, Se}, θ, v, s, v′, s′
    ) where {E <: ErrorType, Se <: Union{ASeason, Mseason}}
    S = v[1]
    L = s[1]
    L′ = s′[1]
    w = _ets_w(_ets_season_stub(Se), L, S)
    return (L′, zero(L′), w)
end

@inline function ComposableRecurrences.trace(
        ::ETSStepFilter{E, Tr, Se}, θ, v, s, v′, s′
    ) where {E <: ErrorType, Tr <: TrendType, Se <: Union{ASeason, Mseason}}
    S = v[1]
    L, B = s
    L′, B′ = s′
    w = _ets_w(_ets_season_stub(Se), _ets_mu(Tr(), L, B, θ.ϕ), S)
    return (L′, B′, w)
end

# Simulation and deterministic point-forecast State1D modifier
struct ETSStepSim{
        E <: ErrorType, Tr <: TrendType, Se <: SeasonType,
        A, B, G, P, L0T, B0T, ET,
    }
    error::E
    trend::Tr
    season::Se
    α::A
    β::B
    γ::G
    ϕ::P
    L0::L0T
    B0::B0T
    ϵ::ET
end

function Adapt.adapt_structure(to, m::ETSStepSim)
    return ETSStepSim(
        m.error, m.trend, m.season,
        adapt(to, m.α), adapt(to, m.β), adapt(to, m.γ), adapt(to, m.ϕ),
        adapt(to, m.L0), adapt(to, m.B0), adapt(to, m.ϵ)
    )
end

# NSeason: y = (x_sim,) -> nv = 1; Season: y = (S′, x_sim) -> nv = 2
ComposableRecurrences.blocks(::ETSStepSim{<:ErrorType, NTrend, NSeason}) = (1, 1)
ComposableRecurrences.blocks(::ETSStepSim{<:ErrorType, <:TrendType, NSeason}) = (1, 2)
ComposableRecurrences.blocks(::ETSStepSim{<:ErrorType, NTrend, <:Union{ASeason, Mseason}}) = (2, 1)
ComposableRecurrences.blocks(::ETSStepSim{<:ErrorType, <:TrendType, <:Union{ASeason, Mseason}}) = (2, 2)
ComposableRecurrences.isstateless(::ETSStepSim) = false

ComposableRecurrences.init(::ETSStepSim{<:ErrorType, NTrend, NSeason}, θ, history) = θ.L0
ComposableRecurrences.init(::ETSStepSim{<:ErrorType, NTrend}, θ, history) = (θ.L0,)
ComposableRecurrences.init(::ETSStepSim, θ, history) = (θ.L0, θ.B0)

@inline function ComposableRecurrences.step(
        ::ETSStepSim{E, NTrend, NSeason}, θ, v, L
    ) where {E <: ErrorType}
    L′, _, _, x_hat = _ets_sim_scalar(
        E(), NTrend(), NSeason(), L, zero(L), zero(L), θ.α, θ.β, θ.γ, θ.ϕ, θ.ϵ
    )
    return x_hat, L′
end

@inline function ComposableRecurrences.step(
        ::ETSStepSim{E, Tr, NSeason}, θ, v, s
    ) where {E <: ErrorType, Tr <: TrendType}
    L, B = s
    L′, B′, _, x_hat = _ets_sim_scalar(
        E(), Tr(), NSeason(), L, B, zero(L), θ.α, θ.β, θ.γ, θ.ϕ, θ.ϵ
    )
    return (x_hat,), (L′, B′)
end

@inline function ComposableRecurrences.step(
        ::ETSStepSim{E, NTrend, Se}, θ, v, s
    ) where {E <: ErrorType, Se <: Union{ASeason, Mseason}}
    S = v[1]
    L = s[1]
    L′, _, S′, x_hat = _ets_sim_scalar(
        E(), NTrend(), _ets_season_stub(Se), L, zero(L), S, θ.α, θ.β, θ.γ, θ.ϕ, θ.ϵ
    )
    return (S′, x_hat), (L′,)
end

@inline function ComposableRecurrences.step(
        ::ETSStepSim{E, Tr, Se}, θ, v, s
    ) where {E <: ErrorType, Tr <: TrendType, Se <: Union{ASeason, Mseason}}
    S = v[1]
    L, B = s
    L′, B′, S′, x_hat = _ets_sim_scalar(
        E(), Tr(), _ets_season_stub(Se), L, B, S, θ.α, θ.β, θ.γ, θ.ϕ, θ.ϵ
    )
    return (S′, x_hat), (L′, B′)
end

# 1D lag-s kernel [0, ..., 0, 1] matching the seasonal ring delay on `like`'s device
function _ets_1d_kernel(like::AbstractArray, s::Int, ::Type{T}) where {T}
    k_host = zeros(T, s)
    k_host[s] = one(T)
    return like isa Array ? k_host : copyto!(similar(like, T, s), k_host)
end

function _ets_filter_history(
        ::ETSModel{AError, <:TrendType, NSeason}, S0::AbstractVector{T}
    ) where {T}
    return S0 isa Array ? T[zero(T)] : fill!(similar(S0, T, 1), zero(T))
end

function _ets_filter_history(
        ::ETSModel{MError, <:TrendType, NSeason}, S0::AbstractVector{T}
    ) where {T}
    return S0 isa Array ? zeros(T, 2, 1) : fill!(similar(S0, T, 2, 1), zero(T))
end

function _ets_filter_history(
        model::ETSModel{AError, <:TrendType, <:Union{ASeason, Mseason}},
        S0::AbstractVector{T}
    ) where {T}
    s = model.season.s
    if S0 isa Array
        H = zeros(T, 2, s)
        @inbounds for j in 1:s
            H[1, j] = S0[s - j + 1]
        end
        return H
    end
    H = fill!(similar(S0, T, 2, s), zero(T))
    copyto!(view(H, 1, :), S0[s:-1:1])
    return H
end

function _ets_filter_history(
        model::ETSModel{MError, <:TrendType, <:Union{ASeason, Mseason}},
        S0::AbstractVector{T}
    ) where {T}
    s = model.season.s
    if S0 isa Array
        H = zeros(T, 3, s)
        @inbounds for j in 1:s
            H[1, j] = S0[s - j + 1]
        end
        return H
    end
    H = fill!(similar(S0, T, 3, s), zero(T))
    copyto!(view(H, 1, :), S0[s:-1:1])
    return H
end

function _ets_filter_recurrence(
        x::AbstractVector, model::ETSModel, α, β, γ, ϕ, L0, B0, S0::AbstractVector
    )
    s = _ets_season_period(model)
    Tf = float(promote_type(eltype(x), typeof(α), typeof(β), typeof(γ), typeof(ϕ), typeof(L0), typeof(B0), eltype(S0)))
    k = _ets_1d_kernel(x, s, Tf)
    mod = ETSStepFilter(model.error, model.trend, model.season, α, β, γ, ϕ, L0, B0, TimeVarying(x))
    r = Recurrence(k; modifiers = (mod,))
    S_vec = if eltype(S0) === Tf
        S0
    else
        Tf.(S0)
    end
    if !(x isa Array) && (S_vec isa Array)
        S_vec = copyto!(similar(x, Tf, length(S_vec)), S_vec)
    end
    H = _ets_filter_history(model, S_vec)
    return r, H
end

function _ets_sim_history(
        ::ETSModel{<:ErrorType, <:TrendType, NSeason}, S0::AbstractVector{T}, B::Int
    ) where {T}
    if S0 isa Array
        return B == 1 ? T[zero(T)] : zeros(T, B, 1)
    end
    return B == 1 ? fill!(similar(S0, T, 1), zero(T)) : fill!(similar(S0, T, B, 1), zero(T))
end

function _ets_sim_history(
        model::ETSModel{<:ErrorType, <:TrendType, <:Union{ASeason, Mseason}},
        S0::AbstractVector{T}, B::Int
    ) where {T}
    s = model.season.s
    if S0 isa Array
        H = zeros(T, 2 * B, s)
        @inbounds for j in 1:s
            val = S0[s - j + 1]
            for g in 1:B
                H[g, j] = val
            end
        end
        return H
    end
    H = fill!(similar(S0, T, 2 * B, s), zero(T))
    S_rev = reshape(S0[s:-1:1], 1, s)
    H[1:B, :] .= S_rev
    return H
end

function _ets_sim_recurrence(
        model::ETSModel, α, β, γ, ϕ, L0, B0, S0::AbstractVector, E_in
    )
    s = _ets_season_period(model)
    Tf = float(promote_type(typeof(α), typeof(β), typeof(γ), typeof(ϕ), typeof(L0), typeof(B0), eltype(S0), eltype(E_in)))
    like = E_in isa AbstractArray ? E_in : S0
    k = _ets_1d_kernel(like, s, Tf)
    B = E_in isa AbstractMatrix ? size(E_in, 1) : 1
    ϵ_param = E_in isa AbstractMatrix ? TimeVarying(PerStratum(E_in)) : E_in
    mod = ETSStepSim(model.error, model.trend, model.season, α, β, γ, ϕ, L0, B0, ϵ_param)
    r = Recurrence(k; modifiers = (mod,))
    S_vec = eltype(S0) === Tf ? S0 : Tf.(S0)
    if !(like isa Array) && (S_vec isa Array)
        S_vec = copyto!(similar(like, Tf, length(S_vec)), S_vec)
    end
    H = _ets_sim_history(model, S_vec, B)
    return r, H
end

# Arithmetic for ETSSpace objects
Base.:+(s1::ETSSpace, s2::ETSSpace) = ETSSpace(s1.L + s2.L, s1.B + s2.B, s1.S .+ s2.S)
Base.:*(s1::ETSSpace, s2::ETSSpace) = ETSSpace(s1.L * s2.L, s1.B * s2.B, s1.S .* s2.S)
Base.:*(s1::ETSSpace, s2::Real) = ETSSpace(s1.L * s2, s1.B * s2, s1.S .* s2)

"""
    ETSFiltered(z0, z, xHat, ϵ)

Results from ETS filtering.

# Fields
- `z0`: Initial state
- `z`: State evolution over time
- `xHat`: One-step-ahead fitted values
- `ϵ`: Standardised residuals
"""
struct ETSFiltered{
        Z <: ETSSpace, VZ <: AbstractVector{Z}, VX <: AbstractVector, VE <: AbstractVector,
    }
    z0::Z
    z::VZ
    xHat::VX
    ϵ::VE
    function ETSFiltered(z0::Z, z::VZ, xHat::AbstractVector, ϵ::AbstractVector) where {Z <: ETSSpace, VZ <: AbstractVector{Z}}
        xHat_f = eltype(xHat) <: AbstractFloat ? xHat : float.(xHat)
        ϵ_f = eltype(ϵ) <: AbstractFloat ? ϵ : float.(ϵ)
        return new{Z, VZ, typeof(xHat_f), typeof(ϵ_f)}(z0, z, xHat_f, ϵ_f)
    end
end

@inline _extract_eps(::ETSModel{AError, <:TrendType, NSeason}, y) = y
@inline _extract_eps(::ETSModel{MError, <:TrendType, NSeason}, y) = y[1, :]
@inline _extract_eps(::ETSModel{<:ErrorType, <:TrendType, <:Union{ASeason, Mseason}}, y) = y[2, :]

@inline _extract_r(::ETSModel{MError, <:TrendType, NSeason}, y) = y[2, :]
@inline _extract_r(::ETSModel{MError, <:TrendType, <:Union{ASeason, Mseason}}, y) = y[3, :]

@inline function _extract_terminal_LB(::ETSModel{<:ErrorType, NTrend}, states)
    s1 = states[1]
    L_T = s1 isa AbstractArray && !(s1 isa Array) ? Array(s1)[1] : s1[1]
    return (L_T, zero(L_T))
end

@inline function _extract_terminal_LB(::ETSModel, states)
    s1 = states[1]
    s_host = s1 isa AbstractArray && !(s1 isa Array) ? Array(s1) : s1
    return (s_host[1], s_host[2])
end

function _extract_terminal_state(
        model::ETSModel{<:ErrorType, <:TrendType, NSeason}, par::ETSParameter, state
    )
    L_T, B_T = _extract_terminal_LB(model, state.states)
    T = promote_type(typeof(L_T), typeof(B_T))
    S_T = par.z0.S isa Array ? T[zero(T)] : fill!(similar(par.z0.S, T, 1), zero(T))
    return ETSSpace(L_T, B_T, S_T)
end

function _extract_terminal_state(
        model::ETSModel{<:ErrorType, <:TrendType, <:Union{ASeason, Mseason}},
        par::ETSParameter, state
    )
    L_T, B_T = _extract_terminal_LB(model, state.states)
    S_T = reverse(vec(state.history[1, :]))
    return ETSSpace(L_T, B_T, S_T)
end

function _ets_filter_terminal(x::AbstractVector, model::ETSModel, par::ETSParameter)
    r, H = _ets_filter_recurrence(
        x, model, par.θ.α, par.θ.β, par.θ.γ, par.θ.ϕ, par.z0.L, par.z0.B, par.z0.S
    )
    out = r(; history = H, stop = length(x), record = Resume())
    ϵ = _extract_eps(model, out.y)
    z_last = _extract_terminal_state(model, par, out.state)
    return z_last, ϵ
end

"""
    ETSFilter(x::AbstractVector, model::ETSModel, par::ETSParameter) -> ETSFiltered

Apply ETS filtering to a time series using the `ComposableRecurrences.jl`
state-space recurrence.

Computes one-step-ahead predictions, standardised residuals, and the full
sequence of filtered states `z_1, ..., z_T`.
"""
function ETSFilter(x::AbstractVector{<:Real}, model::ETSModel, par::ETSParameter)
    Tlen = length(x)
    r, H = _ets_filter_recurrence(
        x, model, par.θ.α, par.θ.β, par.θ.γ, par.θ.ϕ, par.z0.L, par.z0.B, par.z0.S
    )
    out = r(; history = H, stop = Tlen, record = (Resume(), Trace()))
    y = out.y
    ϵ = _extract_eps(model, y)
    tr = only(out.trace)
    L_vec = vec(tr.L)
    B_vec = vec(tr.B)
    xHat = vec(tr.xHat)

    Tf = promote_type(eltype(L_vec), eltype(B_vec), eltype(par.z0.S))
    z0_typed = ETSSpace(Tf(par.z0.L), Tf(par.z0.B), Tf.(par.z0.S))
    z = Vector{typeof(z0_typed)}(undef, Tlen)

    if model.season isa NSeason
        @inbounds for t in 1:Tlen
            z[t] = ETSSpace(L_vec[t], B_vec[t], Tf[zero(Tf)])
        end
    else
        s = model.season.s
        # Buffer holds oldest-first seasonal values: initial reverse(z0.S) then y[1, 1:Tlen]
        s_all = Vector{Tf}(undef, s + Tlen)
        @inbounds for j in 1:s
            s_all[j] = par.z0.S[s - j + 1]
        end
        @inbounds for t in 1:Tlen
            s_all[s + t] = y[1, t]
        end
        @inbounds for t in 1:Tlen
            S_t = Vector{Tf}(undef, s)
            for j in 1:s
                S_t[j] = s_all[s + t - j + 1]
            end
            z[t] = ETSSpace(L_vec[t], B_vec[t], S_t)
        end
    end
    return ETSFiltered(z0_typed, z, xHat, ϵ)
end

"""
    getInitial(x::AbstractVector, model::ETSModel) -> ETSParameter

Generate initial parameter values for ETS estimation.

Uses classical moving-average decomposition (via `window_sums`) for seasonal
initialisation, linear regression for level and trend initialisation, and
default smoothing parameters (`α = 0.1`, `β = 0.01`, `γ = 0.01`, `ϕ = 0.99`).
"""
function getInitial(x::AbstractVector{<:Real}, model::ETSModel)
    coef = ETSTuning(0.1, 0.01, 0.01, 0.99)
    T = length(x)
    if !(model.season isa NSeason)
        s = model.season.s
        # The moving average over two seasons leaves T - 2s + 1 deviations, and each
        # season needs at least one of them.
        if T - 2 * s + 1 >= s
            n_win = T - 2 * s + 1
            ff = window_sums(x, 1:n_win, (2 * s):T) ./ (2 * s)
            tSeq = (1:n_win) .+ s
            if model.season isa ASeason
                xx = x[tSeq] .- ff
                sRaw = [mean(view(xx, ss:s:length(xx))) for ss in 1:s]
                # Additive seasonal effects sum to zero.
                sNorm = sRaw .- mean(sRaw)
            else
                xx = x[tSeq] ./ ff
                sRaw = [mean(view(xx, ss:s:length(xx))) for ss in 1:s]
                # Multiplicative seasonal factors average one.
                sNorm = sRaw ./ mean(sRaw)
            end
        else
            sNorm = model.season isa ASeason ? zeros(s) : ones(s)
        end
        # The filter reads S[end] at t = 1, S[end - 1] at t = 2, and so on.
        sNorm = reverse(sNorm)
    else
        sNorm = [0.0]
    end

    if model.season isa NSeason
        adjusted = x
    else
        season_of_t = reverse(sNorm)[mod1.(1:T, model.season.s)]
        adjusted = model.season isa ASeason ? x .- season_of_t : x ./ season_of_t
    end
    nxx = min(10, length(adjusted))
    yy = adjusted[1:nxx]
    X = [ones(nxx) collect(1:nxx)]
    beta = inv(X'X) * (X' * yy)
    l = beta[1]
    if model.trend isa ATrend || model.trend isa AdTrend
        b = beta[2]
    elseif model.trend isa MTrend || model.trend isa MdTrend
        if all(yy .> 0)
            log_beta = inv(X'X) * (X' * log.(yy))
            l = exp(log_beta[1])
            b = exp(log_beta[2])
        else
            b = 1.0
        end
    else
        b = 0.0
    end
    return ETSParameter(coef, ETSSpace(l, b, sNorm))
end

function _ets_unpack_vec(parVec::AbstractVector{T}, model::ETSModel) where {T <: Real}
    z = zero(T)
    α = parVec[1]
    k = 2
    if model.trend isa NTrend
        β = z
    else
        β = parVec[k]
        k += 1
    end
    if model.season isa NSeason
        γ = z
    else
        γ = parVec[k]
        k += 1
    end
    if model.trend isa Union{AdTrend, MdTrend}
        ϕ = parVec[k]
        k += 1
    else
        ϕ = z
    end
    L0 = parVec[k]
    k += 1
    if model.trend isa NTrend
        B0 = z
    else
        B0 = parVec[k]
        k += 1
    end
    if model.season isa NSeason
        S0 = T[z]
    else
        S0 = view(parVec, k:(k + model.season.s - 1))
    end
    return α, β, γ, ϕ, L0, B0, S0
end

function _ets_nll_core(x::AbstractVector, model::ETSModel, parVec::AbstractVector)
    α, β, γ, ϕ, L0, B0, S0 = _ets_unpack_vec(parVec, model)
    r, H = _ets_filter_recurrence(x, model, α, β, γ, ϕ, L0, B0, S0)
    out = r(; history = H, stop = length(x), record = Resume())
    if model.trend isa MdTrend
        _, B_last = _extract_terminal_LB(model, out.state.states)
        if B_last < zero(B_last)
            return oftype(B_last, 1.0e8) * (one(B_last) - B_last)
        end
    end
    ϵ = _extract_eps(model, out.y)
    sse = sum(abs2.(ϵ))
    value = length(x) * log(sse)
    if model.error isa MError
        rr = _extract_r(model, out.y)
        value = value + 2 * sum(log.(abs.(rr)))
    end
    return value
end

function L_fun(
        x::AbstractVector{<:Real}, model::ETSModel, parVec::AbstractVector{T}
    ) where {T <: Real}
    Tf = float(promote_type(eltype(x), T))
    α, β, γ, ϕ, _, _, _ = _ets_unpack_vec(parVec, model)
    z = zero(Tf)
    o = one(Tf)
    violation = max(z, -α) + max(z, α - o) +
        max(z, -β) + max(z, β - α) +
        max(z, -γ) + max(z, γ - (o - α)) +
        max(z, -ϕ) + max(z, ϕ - o)
    if violation > z
        return Tf(1.0e8) * (o + violation)
    end

    value = if model.trend isa MdTrend
        try
            _ets_nll_core(x, model, parVec)
        catch err
            err isa DomainError || rethrow()
            return Tf(1.0e8)
        end
    else
        _ets_nll_core(x, model, parVec)
    end
    return (isfinite(value) || value == -Inf) ? value : Tf(1.0e8)
end

# A multiplicative trend is a growth factor and must stay positive before being raised to ϕ.
check_trend_positive(z::ETSSpace, ::ETSModel) = z
function check_trend_positive(z::ETSSpace, ::ETSModel{<:ErrorType, MdTrend})
    z.B > 0 && return z
    throw(
        ArgumentError(
            "A simulated trend state of a damped multiplicative trend became non-positive or NaN. " *
                "The noise can flip the sign of the growth factor, so this model cannot be " *
                "simulated reliably. Consider a damped additive trend (\"Ad\") instead."
        )
    )
end

"""
    ETSEstimationSetting()

Estimation settings for an [`ETSModel`](@ref). Parameters are estimated by
minimising the concentrated log-likelihood using L-BFGS with automatic
differentiation, falling back to Nelder-Mead if needed.
"""
struct ETSEstimationSetting <: AbstractEstimationSetting
end

"""
    ETSFitted

Container for a fitted ETS model.

# Fields
- `x`: Original time series
- `model`: Model specification
- `par`: Estimated parameters
- `estimation_setting`: Estimation settings used
- `temporal_info`: Temporal metadata
- `optimisation`: Convergence summary from the optimiser
"""
struct ETSFitted{M <: ETSModel, P <: ETSParameter, X <: AbstractVector} <: AbstractFittedModel
    x::X
    model::M
    par::P
    estimation_setting::ETSEstimationSetting
    temporal_info::TemporalInfo
    optimisation::Union{OptimisationInfo, Nothing}
    function ETSFitted(
            x::AbstractVector,
            model::M,
            par::P,
            estimation_setting::ETSEstimationSetting,
            temporal_info::TemporalInfo = TemporalInfo(),
            optimisation::Union{OptimisationInfo, Nothing} = nothing
        ) where {M <: ETSModel, P <: ETSParameter}
        x_f = eltype(x) <: AbstractFloat ? x : float.(x)
        return new{M, P, typeof(x_f)}(
            x_f, model, par, estimation_setting, temporal_info, optimisation
        )
    end
end

"""
    fit_baseline(x::AbstractVector, model::ETSModel;
                 setting::Union{ETSEstimationSetting, Nothing} = ETSEstimationSetting(),
                 temporal_info::TemporalInfo = TemporalInfo(),
                 start::Union{ETSParameter, Nothing} = nothing) -> ETSFitted

Fit an ETS model using maximum likelihood estimation.

Minimises the concentrated log-likelihood in smooth unconstrained space using
L-BFGS with forward-mode automatic differentiation, falling back to Nelder-Mead
when L-BFGS does not converge.

`start` replaces the default initial values from [`getInitial`](@ref) with the
parameters of an earlier fit.
"""
function fit_baseline(
        x::AbstractVector{<:Real},
        model::ETSModel;
        setting::Union{ETSEstimationSetting, Nothing} = ETSEstimationSetting(),
        temporal_info::TemporalInfo = TemporalInfo(),
        start::Union{ETSParameter, Nothing} = nothing
    )
    if isnothing(setting)
        setting = ETSEstimationSetting()
    end
    init_par = isnothing(start) ? getInitial(x, model) : start
    starts = [init_par]
    if isnothing(start)
        push!(starts, ETSParameter(ETSTuning(0.8, 0.4, 0.1, 0.9), init_par.z0))
    end

    u_starts = [ETSθ2free(ETSpar2θ(par, model), model) for par in starts]
    objective = u -> L_fun(x, model, ETSfree2θ(u, model))
    backend = AutoForwardDiff()
    prep = prepare_gradient(objective, backend, u_starts[1])

    function f_obj(u)
        val = objective(u)
        return isfinite(val) ? val : 1.0e8
    end
    function g_obj!(G, u)
        val, grad = value_and_gradient(objective, prep, backend, u)
        if isfinite(val) && all(isfinite, grad)
            copyto!(G, grad)
        else
            fill!(G, 0.0)
        end
        return G
    end

    best_res = nothing
    best_min = Inf
    for u0 in u_starts
        res = try
            optimize(
                f_obj, g_obj!, u0, LBFGS(),
                Optim.Options(iterations = 500, g_tol = 1.0e-6)
            )
        catch err
            err isa Union{AssertionError, DomainError} || rethrow()
            nothing
        end
        if !isnothing(res) && Optim.minimum(res) < best_min
            best_res = res
            best_min = Optim.minimum(res)
        end
    end

    estVec = isnothing(best_res) ? ETSpar2θ(init_par, model) : ETSfree2θ(best_res.minimizer, model)
    result = best_res

    # Fall back to derivative-free search only when L-BFGS fails to converge.
    if isnothing(result) || !Optim.converged(result)
        nm_res = argmin(
            Optim.minimum, [
                optimize(objective, u0, NelderMead(), Optim.Options(iterations = 2000))
                    for u0 in u_starts
            ]
        )
        polished = try
            optimize(
                f_obj, g_obj!, nm_res.minimizer, LBFGS(),
                Optim.Options(iterations = 500, g_tol = 1.0e-6)
            )
        catch err
            err isa Union{AssertionError, DomainError} || rethrow()
            nothing
        end
        cand = (!isnothing(polished) && Optim.minimum(polished) <= Optim.minimum(nm_res)) ?
            polished : nm_res
        if isnothing(result) || Optim.minimum(cand) < Optim.minimum(result)
            result = cand
            estVec = ETSfree2θ(result.minimizer, model)
        end

        constrained_res = optimize(
            vars -> L_fun(x, model, vars), ETSpar2θ(init_par, model),
            NelderMead(), Optim.Options(iterations = 1000)
        )
        if Optim.minimum(constrained_res) < Optim.minimum(result)
            result = constrained_res
            estVec = constrained_res.minimizer
        end
    end

    return ETSFitted(
        x, model, ETSθ2par(estVec, model), setting, temporal_info,
        optimisation_info(result, "ETS")
    )
end

# The parameters of the fit to the full series are close to the optimum for a shorter series.
function refit_baseline(fitted::ETSFitted, x::AbstractVector)
    return fit_baseline(x, fitted.model, setting = fitted.estimation_setting, start = fitted.par)
end

has_converged(fitted::ETSFitted) = isnothing(fitted.optimisation) ? nothing : fitted.optimisation.converged

"""
    point_forecast(fitted::ETSFitted, horizon::Union{Vector{Int}, Int, UnitRange{Int}}) -> Vector

Generate point forecasts from a fitted ETS model using the `State1D` recurrence.
"""
function point_forecast(fitted::ETSFitted, horizon::Union{Vector{Int}, Int, UnitRange{Int}})
    if horizon isa Int
        horizon = collect(1:horizon)
    elseif horizon isa UnitRange{Int}
        horizon = collect(horizon)
    end

    all(horizon .> 0) || throw(ArgumentError("Horizons must be non-negative."))
    length(horizon) > 0 || throw(ArgumentError("Valid forecast horizons must be provided."))

    hMax = maximum(horizon)
    model = fitted.model
    par = fitted.par
    z_last, _ = _ets_filter_terminal(fitted.x, model, par)
    r, H = _ets_sim_recurrence(
        model, par.θ.α, par.θ.β, par.θ.γ, par.θ.ϕ,
        z_last.L, z_last.B, z_last.S, zero(z_last.L)
    )
    y = r(; history = H, stop = hMax)
    fc_point = model.season isa NSeason ? vec(y) : vec(y[2, :])
    return fc_point[horizon]
end

function _ets_simulate_truncated(
        rng, model::ETSModel, par::ETSParameter, z_last::ETSSpace,
        σ::Real, n_traj::Int, hMax::Int
    )
    Tf = float(promote_type(typeof(z_last.L), typeof(σ)))
    s = _ets_season_period(model)
    trajectories = Matrix{Tf}(undef, n_traj, hMax)
    Sbuf = Vector{Tf}(undef, s)
    α, β, γ, ϕ = par.θ.α, par.θ.β, par.θ.γ, par.θ.ϕ
    @inbounds for i in 1:n_traj
        L = Tf(z_last.L)
        B = Tf(z_last.B)
        for j in 1:s
            Sbuf[j] = Tf(z_last.S[s - j + 1])
        end
        pos = 1
        for hh in 1:hMax
            S_lag = Sbuf[pos]
            μ = _ets_mu(model.trend, L, B, ϕ)
            wCurr = _ets_w(model.season, μ, S_lag)
            rCurr = _ets_r(model.error, wCurr)
            ϵ_hh = if rCurr > zero(rCurr)
                rand(rng, truncated(Normal(zero(Tf), σ), -wCurr / rCurr, Tf(Inf)))
            else
                rand(rng, truncated(Normal(zero(Tf), σ), Tf(-Inf), -wCurr / rCurr))
            end
            L, B, S_new, x_hat = _ets_sim_scalar(
                model.error, model.trend, model.season, L, B, S_lag, α, β, γ, ϕ, ϵ_hh
            )
            Sbuf[pos] = S_new
            pos = pos == s ? 1 : pos + 1
            trajectories[i, hh] = x_hat
            if hh < hMax && model.trend isa MdTrend && !(B > zero(B))
                check_trend_positive(ETSSpace(L, B, Sbuf), model)
            end
        end
    end
    return trajectories
end

function _ets_simulate_batched(
        rng, model::ETSModel, par::ETSParameter, z_last::ETSSpace,
        σ::Real, n_traj::Int, hMax::Int, positivity_correction::Symbol
    )
    Tf = float(promote_type(typeof(z_last.L), typeof(σ)))
    # Draw trajectory by trajectory so a seeded call gives the same noise as
    # simulating each path in turn.
    Emat_host = Matrix{Tf}(undef, n_traj, hMax)
    @inbounds for i in 1:n_traj, hh in 1:hMax
        Emat_host[i, hh] = Tf(σ) * randn(rng, Tf)
    end
    Emat = z_last.S isa Array ? Emat_host : copyto!(similar(z_last.S, Tf, n_traj, hMax), Emat_host)
    r, H = _ets_sim_recurrence(
        model, par.θ.α, par.θ.β, par.θ.γ, par.θ.ϕ,
        z_last.L, z_last.B, z_last.S, Emat
    )
    y = try
        r(; history = H, stop = hMax)
    catch err
        if err isa DomainError && model.trend isa MdTrend
            check_trend_positive(ETSSpace(z_last.L, -one(Tf), z_last.S), model)
        end
        rethrow()
    end
    trajectories = model.season isa NSeason ? y : y[(n_traj + 1):(2 * n_traj), :]
    if model.trend isa MdTrend && !all(isfinite, trajectories)
        check_trend_positive(ETSSpace(z_last.L, -one(Tf), z_last.S), model)
    end
    if positivity_correction == :zero_floor || positivity_correction == :post_clip
        trajectories = max.(trajectories, zero(eltype(trajectories)))
    end
    return trajectories
end

"""
    interval_forecast(fitted::ETSFitted, method::ModelTrajectoryInterval,
                      horizon::Union{Vector{Int}, Int, UnitRange{Int}} = [1],
                      levels::Vector{Float64} = [0.95];
                      alpha_precision::Int = 10,
                      include_median::Bool = true)

Generate prediction intervals using batched ETS model trajectories.

Simulation with a damped multiplicative trend throws an `ArgumentError` if the
noise pushes the growth factor to zero or below.
"""
function interval_forecast(
        fitted::ETSFitted,
        method::ModelTrajectoryInterval,
        horizon::Union{Vector{Int}, Int, UnitRange{Int}} = [1],
        levels::Vector{Float64} = [0.95];
        alpha_precision::Int = 10,
        include_median::Bool = true
    )
    if horizon isa Int
        horizon = collect(1:horizon)
    elseif horizon isa UnitRange{Int}
        horizon = collect(horizon)
    end

    all(0 .< levels .< 1.0) || throw(ArgumentError("Levels must be between 0 and 1"))
    all(horizon .> 0) || throw(ArgumentError("Horizons must be positive"))
    length(horizon) > 0 || throw(ArgumentError("Valid forecast horizons must be provided."))

    rng = isnothing(method.seed) ? Random.default_rng() : Random.Xoshiro(method.seed)

    model = fitted.model
    par = fitted.par
    hMax = maximum(horizon)
    z_last, ϵ_hist = _ets_filter_terminal(fitted.x, model, par)
    σ_est = std(ϵ_hist)
    σ = σ_est + oftype(σ_est, 0.01)

    # Deterministic point forecasts from the terminal filtered state
    r_pt, H_pt = _ets_sim_recurrence(
        model, par.θ.α, par.θ.β, par.θ.γ, par.θ.ϕ,
        z_last.L, z_last.B, z_last.S, zero(z_last.L)
    )
    y_pt = r_pt(; history = H_pt, stop = hMax)
    fc_point = (model.season isa NSeason ? vec(y_pt) : vec(y_pt[2, :]))[horizon]

    if include_median
        levels = [levels; 0.0]
    end
    levels = sort(levels)
    alpha = sort(unique(round.(vcat((l -> 0.5 .+ [-1, 1] .* l * 0.5).(levels)...), digits = alpha_precision)))

    trajectories_all = if method.positivity_correction == :truncate
        _ets_simulate_truncated(rng, model, par, z_last, σ, method.n_trajectories, hMax)
    else
        _ets_simulate_batched(
            rng, model, par, z_last, σ, method.n_trajectories, hMax,
            method.positivity_correction
        )
    end

    trajectories = trajectories_all[:, horizon]
    traj_q = trajectories isa Array ? trajectories : Array(trajectories)

    fc_intervals = Vector{ForecastInterval}(undef, length(horizon))
    fc_median = include_median ? zeros(length(horizon)) : nothing
    i_median = include_median ? findfirst(alpha .== 0.5) : nothing

    for i in 1:length(horizon)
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
