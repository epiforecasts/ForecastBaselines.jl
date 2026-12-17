# Code file for forecast error types and computations
# Prep for a scoring rule wrapper function
# Split into point errors, interval errors and trajectory errors

"""
    AbstractError

Supertype of the errors that compare a forecast with the observed value. Subtypes
are grouped by what they compare: point forecasts ([`AbstractPointError`](@ref)),
prediction intervals ([`AbstractIntervalError`](@ref)) or trajectories
([`AbstractTrajectoryError`](@ref)).
"""
abstract type AbstractError end

####################
### Point errors ###
####################

"""
    AbstractPointError <: AbstractError

Supertype of errors computed from a point forecast, such as [`AbsoluteError`](@ref).
"""
abstract type AbstractPointError <: AbstractError end

"""
    ForecastError(;relative::Bool = false)

Standard forecast error: target - truth.

# Fields
- `relative::Bool`: If true, compute relative error (target - truth)/truth

Used for bias measurement and signed error analysis.
"""
struct ForecastError <: AbstractPointError
    relative::Bool
    function ForecastError(; relative::Bool = false)
        return new(relative)
    end
end

"""
    AbsoluteError(;relative::Bool = false, inner::Bool = true)

Absolute forecast error for accuracy measurement.

# Fields  
- `relative::Bool`: If true, compute relative version
- `inner::Bool`: For relative errors, whether to apply abs() inside (true) or outside (false) division

Computes |target - truth| or |target - truth|/truth depending on configuration.
"""
struct AbsoluteError <: AbstractPointError
    relative::Bool
    inner::Bool
    function AbsoluteError(; relative::Bool = false, inner::Bool = true)
        return new(relative, inner)
    end
end

"""
    SquaredError(;relative::Bool = false, inner::Bool = true)

Squared forecast error for variance-based metrics.

# Fields
- `relative::Bool`: If true, compute relative version  
- `inner::Bool`: For relative errors, whether to square inside (true) or outside (false) division

Used in MSE, RMSE calculations and emphasizes larger errors.
"""
struct SquaredError <: AbstractPointError
    relative::Bool
    inner::Bool
    function SquaredError(; relative::Bool = false, inner::Bool = true)
        return new(relative, inner)
    end
end

"""
    SignError()

Sign of forecast error for directional accuracy.

Returns sign(target - truth): +1, 0, or -1.
Used to assess whether forecasts correctly predict direction of change.
"""
struct SignError <: AbstractPointError end

"""
    PinballError(alpha = nothing)

Asymmetric loss function for quantile forecasting.

# Fields
- `alpha::Union{Float64, Nothing}`: Quantile level (0 < alpha < 1)

Computes: 2 × [α × (truth - target) if truth < target, else (1-α) × (target - truth)]

If `alpha = nothing`, automatically inferred from target quantile specification.
"""
struct PinballError <: AbstractPointError
    alpha::Union{Float64, Nothing}
    function PinballError(alpha = nothing)
        (isnothing(alpha) || (0 < alpha < 1)) || throw(ArgumentError("`alpha` must be between 0 and 1"))
        return new(alpha)
    end
end

# Helper function that gets the target from a forecast object
# - fc::Forecast
# - target::Symbol One of :mean, :median, :qXXX where for example :q50 yields the median, :q25 the lower quartile etc.
"""
    get_target_from_forecast(fc::Forecast, target::Symbol) -> Vector{Float64}

Extract target values from forecast object.

# Arguments
- `fc::Forecast`: Forecast object
- `target::Symbol`: Target specification
  - `:mean`: Point forecasts
  - `:median`: Median forecasts  
  - `:qXX`: Quantile forecasts (e.g., `:q25`, `:q75`, `:q95`)

# Returns
- `Vector{Float64}`: Extracted target values for all horizons

# Quantile Specification
- `:q50` equivalent to `:median`
- `:q25` extracts 25th percentile from prediction intervals
- Automatically finds appropriate confidence level in intervals

Fallback to `:mean` if requested target unavailable.
"""
function get_target_from_forecast(fc::Forecast, target::Symbol)
    out = nothing
    if target == :median
        has_median(fc) || throw(ArgumentError("Median forecast must be provided"))
        out = fc.median
    elseif (string(target)[1] == 'q') & all((n -> n in string.(0:9)).(split(string(target), "")[2:end]))
        prob_string = string(target)[2:end]
        alpha = parse(Int, prob_string) / (10^length(prob_string))
        if alpha == 0.5
            return fc.median
        end
        has_intervals(fc) || throw(ArgumentError("Forecast object does not have quantile forecast"))

        level = abs(1 - 2 * alpha)
        out = zeros(Union{Missing, Float64}, length(fc.horizon))

        for h in 1:length(fc.horizon)
            if any(fc.intervals[h].levels .≈ level)
                l_ind = findfirst(fc.intervals[h].levels .≈ level)
                if alpha > 0.5
                    out[h] = fc.intervals[h].upper[l_ind]
                else
                    out[h] = fc.intervals[h].lower[l_ind]
                end
            else
                out[h] = missing
            end
        end

        if !any(ismissing.(out))
            out = Vector{Float64}(out)
        end
    end

    # Fallback
    if isnothing(out)
        out = fc.mean
    end

    return out
end

# Given values for target and truth, compute errors
"""
    compute_error(target::Real, truth::Real, error::AbstractPointError) -> Float64

Compute single point forecast error.

# Arguments
- `target::Real`: Forecast value
- `truth::Real`: Observed value  
- `error::AbstractPointError`: Error type specification

# Returns
- `Float64`: Computed error value

Core error computation for all point error types with automatic dispatch.
"""
function compute_error(target::Real, truth::Real, error::ForecastError)
    if error.relative
        (truth != 0) || throw(ArgumentError("Truth cannot be zero for relative errors"))
        return (target - truth) / truth
    end
    return target - truth
end

function compute_error(target::Real, truth::Real, error::AbsoluteError)
    if error.relative
        (truth != 0) || throw(ArgumentError("Truth cannot be zero for relative errors"))
        if error.inner
            return abs(target - truth) / truth
        else
            return abs((target - truth) / truth)
        end
    end
    return abs(target - truth)
end

function compute_error(target::Real, truth::Real, error::SquaredError)
    if error.relative
        (truth != 0) || throw(ArgumentError("Truth cannot be zero for relative errors"))
        if error.inner
            return (target - truth)^2 / truth
        else
            return ((target - truth) / truth)^2
        end
    end
    return (target - truth)^2
end

function compute_error(target::Real, truth::Real, error::SignError)
    return sign(target - truth)
end

# Kept native: PinballError uses 2x scaling, whereas ScoringRules.quantile_score
# uses 1x scaling on quantile vectors.
function compute_error(target::Real, truth::Real, error::PinballError)
    return 2 * ifelse(truth < target, (1 - error.alpha) * (target - truth), error.alpha * (truth - target))
end

function compute_error(
        target::Union{Missing, Real},
        truth::Union{Missing, Real},
        error::AbstractPointError,
        missing_strategy::Symbol = :skip
    )
    if !(missing_strategy in [:error, :skip, :propagate])
        missing_strategy = :skip
    end
    if ismissing(target) || ismissing(truth)
        if missing_strategy == :error
            throw(ArgumentError("Missing value in truth or target"))
        end
        if missing_strategy == :skip
            return nothing
        end
        if missing_strategy == :propagate
            return missing
        end
    else
        return compute_error(target, truth, error)
    end
end

"""
    compute_error(target::Vector, truth::Vector, error::AbstractPointError, missing_strategy::Symbol = :skip) -> Vector{Float64}

Compute vector of point forecast errors with missing value handling.

# Arguments
- `target::Vector`: Forecast values (may contain missing)
- `truth::Vector`: Observed values (may contain missing)
- `error::AbstractPointError`: Error type
- `missing_strategy::Symbol`: How to handle missing values
  - `:skip`: Remove missing observations
  - `:error`: Throw error if missing found
  - `:propagate`: Keep missing in results

# Returns
- `Vector{Float64}`: Error values (length depends on missing strategy)

Vectorized error computation with flexible missing value handling.
"""
function compute_error(
        target::AbstractVector,
        truth::AbstractVector{<:Union{Missing, Real}},
        error::AbstractPointError,
        missing_strategy::Symbol = :skip
    )
    length(target) == length(truth) || throw(ArgumentError("Target and truth must be the same length"))
    errors = [compute_error(target[i], truth[i], error, :propagate) for i in 1:length(truth)]

    if !(missing_strategy in [:error, :skip, :propagate])
        missing_strategy = :skip
    end

    if missing_strategy == :error
        if any(ismissing.(errors))
            n_missing = sum(ismissing.(errors))
            missing_idx = findall(ismissing.(errors))
            throw(ArgumentError("Found $n_missing missing values at indices: $missing_idx"))
        end
        return errors
    elseif missing_strategy == :skip
        if any(.!ismissing.(errors))
            return collect(skipmissing(errors))
        else
            return Float64[]
        end
    elseif missing_strategy == :propagate
        return errors
    end
end

"""
    forecast_error(fc::Forecast, error::AbstractPointError;
                   horizon::Int = fc.horizon[1],
                   truth::Union{Vector, Real, Nothing} = fc.truth,  
                   target::Symbol = :mean,
                   missing_strategy::Symbol = :skip) -> Union{Float64, Nothing, Missing}

Compute forecast error for single horizon.

# Arguments
- `fc::Forecast`: Forecast object
- `error::AbstractPointError`: Error type specification
- `horizon::Int`: Specific horizon to evaluate
- `truth`: Truth values (defaults to fc.truth)
- `target::Symbol`: Which forecast component to use
- `missing_strategy::Symbol`: Missing value handling

# Returns
- Error value, `nothing` (if skipped), or `missing` (if propagated)

Evaluates forecast accuracy for a specific horizon and target combination.
"""
function forecast_error(
        fc::Forecast,
        error::T1;
        horizon::Int = fc.horizon[1],
        truth::Union{AbstractVector{<:Real}, Real, Nothing} = fc.truth,
        target::Symbol = :mean,
        missing_strategy::Symbol = :skip
    ) where {T1 <: AbstractPointError}
    # Check validity of horizons
    (horizon > 0) || throw(ArgumentError("Horizon must be positive"))
    (horizon in fc.horizon) || throw(ArgumentError("Selected horizon must be in forecast"))

    # Check missing strategy
    if !(missing_strategy in [:error, :skip, :propagate])
        missing_strategy = :skip
    end

    # Check if truth is available
    if isnothing(truth)
        truth = fill(missing, length(fc.horizon))
    end

    # If truth provided as argument, check validity
    h_ind = findfirst(fc.horizon .== horizon)
    if truth isa Real
        truth_val = truth
    else
        (length(truth) == length(fc.horizon)) || throw(ArgumentError("Length of truth must match horizons"))
        truth_val = truth[h_ind]
    end

    # Get target from forecast object
    target_val = get_target_from_forecast(fc, target)

    # Check if alpha is given for pinball loss and replace if not
    if error isa PinballError
        if isnothing(error.alpha)
            if target in [:mean, :median]
                error = PinballError(0.5)
            else
                ((string(target)[1] == 'q') && all((n -> n in string.(0:9)).(split(string(target), "")[2:end]))) || throw(ArgumentError("Target is not a valid quantile"))
                prob_string = string(target)[2:end]
                alpha = parse(Int, prob_string) / (10^length(prob_string))
                error = PinballError(alpha)
            end
        end
    end

    compute_error(target_val[h_ind], truth_val, error, missing_strategy)
end

"""
    all_forecast_errors(fc::Forecast, error::AbstractPointError;
                        truth::Union{Vector, Real, Nothing} = fc.truth,
                        target::Symbol = :mean, 
                        missing_strategy::Symbol = :skip) -> Vector{Float64}

Compute forecast errors for all horizons.

# Arguments  
- `fc::Forecast`: Forecast object
- `error::AbstractPointError`: Error type specification
- `truth`: Truth values (defaults to fc.truth)
- `target::Symbol`: Which forecast component to use
- `missing_strategy::Symbol`: Missing value handling

# Returns
- `Vector{Float64}`: Errors for all horizons (length depends on missing strategy)

Batch computation of forecast errors across all available horizons.
"""
function all_forecast_errors(
        fc::Forecast,
        error::T1;
        truth::Union{AbstractVector{<:Real}, Real, Nothing} = fc.truth,
        target::Symbol = :mean,
        missing_strategy::Symbol = :skip
    ) where {T1 <: AbstractPointError}
    if isnothing(truth)
        truth = fill(missing, length(fc.horizon))
    end

    length(truth) == length(fc.horizon) || throw(ArgumentError("Truth must match length of horizon"))

    target_val = get_target_from_forecast(fc, target)

    if !(missing_strategy in [:error, :skip, :propagate])
        missing_strategy = :skip
    end

    if error isa PinballError
        if isnothing(error.alpha)
            if target in [:mean, :median]
                error = PinballError(0.5)
            else
                ((string(target)[1] == 'q') && all((n -> n in string.(0:9)).(split(string(target), "")[2:end]))) || throw(ArgumentError("Target is not a valid quantile"))
                prob_string = string(target)[2:end]
                alpha = parse(Int, prob_string) / (10^length(prob_string))
                error = PinballError(alpha)
            end
        end
    end

    compute_error(target_val, truth, error, missing_strategy)
end

#######################
### Interval Errors ###
#######################

# Define error types for a target and truth value, where
# the target is a forecast interval
"""
    AbstractIntervalError <: AbstractError

Supertype of errors computed from prediction intervals, such as
[`IntervalScore`](@ref).
"""
abstract type AbstractIntervalError <: AbstractError end

"""
    CoverageError(;correct_level::Bool = true)

Miss indicator for prediction intervals, used to assess their calibration.

For each interval, the error is 1 if the observation falls outside it and 0 if it falls
inside. With `correct_level = true` the nominal miss rate, one minus the interval's level,
is subtracted, so the error averages to zero over well-calibrated intervals, is positive
when intervals miss more often than their level implies (too narrow) and negative when
they miss less often (too wide).

# Fields
- `correct_level::Bool`: If true, subtract the nominal miss rate `1 - level` from the
  miss indicator.
"""
struct CoverageError <: AbstractIntervalError
    correct_level::Bool
    function CoverageError(; correct_level::Bool = true)
        return new(correct_level)
    end
end

"""
    IntervalWidth()

Width of prediction intervals.

Computes upper - lower bounds for each confidence level.
Used to assess forecast uncertainty and interval efficiency.
"""
struct IntervalWidth <: AbstractIntervalError end

"""
    IntervalScore()

Interval score combining coverage and width.

Computes: width + 2/α × undercoverage_penalty + 2/α × overcoverage_penalty
where α = 1 - confidence_level.

Proper scoring rule that rewards both coverage and sharpness.
"""
struct IntervalScore <: AbstractIntervalError end

"""
    CRPScore()

Continuous Ranked Probability Score for interval forecasts.

Approximates CRPS using prediction intervals and median forecast.
Integrates squared differences between forecast and empirical CDFs.

Proper scoring rule for probabilistic forecasts represented as quantiles.
"""
struct CRPScore <: AbstractIntervalError end

"""
    compute_error(target::ForecastInterval, truth::Real, error::AbstractIntervalError) -> Vector{Float64}

Compute interval forecast errors.

Returns vector of errors (one per confidence level) for interval-type errors,
or scalar for summary errors like CRPS.
"""
function compute_error(target::ForecastInterval, truth::Real, error::CoverageError)
    if error.correct_level
        return .!(target.lower .<= truth .<= target.upper) .- (1 .- target.levels)
    else
        return .!(target.lower .<= truth .<= target.upper)
    end
end

function compute_error(target::ForecastInterval, truth::Real, error::IntervalWidth)
    return target.upper .- target.lower
end

function compute_error(target::ForecastInterval, truth::Real, error::IntervalScore)
    return interval_score.(target.lower, target.upper, truth, target.levels)
end

# Kept native: ScoringRules.jl has no interval-based CRPS approximation.
function compute_error(
        target::ForecastInterval,
        target_median::Union{Real, Nothing},
        truth::Real,
        error::CRPScore
    )
    med = !isnothing(target_median)
    y_seq = [reverse(target.lower); ifelse(med, target_median, []); target.upper]
    alpha = (1 .- target.levels) ./ 2
    alpha = [reverse(alpha); ifelse(med, 0.5, []); 1 .- alpha]

    out = 0.0
    for i in 1:(length(y_seq) - 1)
        if y_seq[i + 1] < truth
            out += alpha[i] * (y_seq[i + 1] - y_seq[i])
        elseif y_seq[i] > truth
            out += (1 - alpha[i]) * (y_seq[i + 1] - y_seq[i])
        else
            out += alpha[i] * (truth - y_seq[i])
            out += (1 - alpha[i]) * (y_seq[i + 1] - truth)
        end
    end
    return out
end


function compute_error(
        target::Union{Missing, ForecastInterval},
        truth::Union{Missing, Real},
        error::AbstractIntervalError,
        missing_strategy::Symbol = :skip;
        target_median::Union{Nothing, Real} = nothing
    )
    if !(missing_strategy in [:error, :skip, :propagate])
        missing_strategy = :skip
    end
    if !ismissing(target)
        n_levels = length(target.levels)
    else
        n_levels = 1
    end

    if error isa CRPScore
        returnScalar = true
    else
        returnScalar = false
    end

    return if ismissing(target) || ismissing(truth)
        if missing_strategy == :error
            throw(ArgumentError("Missing value in truth or target"))
        end
        if missing_strategy == :skip
            return ifelse(returnScalar, nothing, fill(nothing, n_levels))
        end
        if missing_strategy == :propagate
            return ifelse(returnScalar, missing, fill(missing, n_levels))
        end
    else
        # might not be needed, as there is a fallback?
        if error isa CRPScore
            return compute_error(target, target_median, truth, error)
        else
            return compute_error(target, truth, error)
        end
    end
end

function compute_error(
        target::AbstractVector{<:Union{Missing, ForecastInterval}},
        truth::AbstractVector{<:Union{Missing, Real}},
        error::AbstractIntervalError,
        missing_strategy::Symbol = :skip;
        target_median::Union{Nothing, AbstractVector{<:Union{Nothing, Real}}} = nothing
    )
    length(target) == length(truth) || throw(ArgumentError("Target and truth must be the same length"))
    if isnothing(target_median)
        target_median = fill(nothing, length(target))
    end
    if error isa CRPScore
        errors = [compute_error(target[i], truth[i], error, :propagate, target_median = target_median[i]) for i in 1:length(truth)]
    else
        errors = [compute_error(target[i], truth[i], error, :propagate) for i in 1:length(truth)]
    end

    if !(missing_strategy in [:error, :skip, :propagate])
        missing_strategy = :skip
    end

    if missing_strategy == :error
        if any(ismissing.(errors))
            n_missing = sum(ismissing.(errors))
            missing_idx = findall(ismissing.(errors))
            throw(ArgumentError("Found $n_missing missing values at indices: $missing_idx"))
        end
        return errors
    elseif missing_strategy == :skip
        if any(.!ismissing.(errors))
            return collect(skipmissing(errors))
        else
            if error isa CRPScore
                returnScalar = true
            else
                returnScalar = false
            end
            return ifelse(returnScalar, Float64[], fill(Float64[], length(target.levels)))
        end
    elseif missing_strategy == :propagate
        return errors
    end
end


function forecast_error(
        fc::Forecast,
        error::T1;
        horizon::Int = fc.horizon[1],
        truth::Union{AbstractVector{<:Real}, Real, Nothing} = fc.truth,
        missing_strategy::Symbol = :skip
    ) where {T1 <: AbstractIntervalError}
    # Check validity of horizons
    (horizon > 0) || throw(ArgumentError("Horizon must be positive"))
    (horizon in fc.horizon) || throw(ArgumentError("Selected horizon must be in forecast"))

    # Check missing strategy
    if !(missing_strategy in [:error, :skip, :propagate])
        missing_strategy = :skip
    end

    # Check if truth is available
    if isnothing(truth)
        truth = fill(missing, length(truth.horizon))
    end

    # If truth provided as argument, check validity
    h_ind = findfirst(fc.horizon .== horizon)
    if truth isa Real
        truth_val = truth
    else
        (length(truth) == length(fc.horizon)) || throw(ArgumentError("Length of truth must match horizons"))
        truth_val = truth[h_ind]
    end

    if error isa CRPScore
        return compute_error(fc.intervals[h_ind], truth_val, error, missing_strategy, target_median = fc.median)
    else
        return compute_error(fc.intervals[h_ind], truth_val, error, missing_strategy)
    end
end

function all_forecast_errors(
        fc::Forecast,
        error::T1;
        truth::Union{AbstractVector{<:Real}, Real, Nothing} = fc.truth,
        missing_strategy::Symbol = :skip
    ) where {T1 <: AbstractIntervalError}
    if isnothing(truth)
        truth = fill(missing, length(fc.horizon))
    end
    length(truth) == length(fc.horizon) || throw(ArgumentError("Truth must match length of horizon"))

    if !(missing_strategy in [:error, :skip, :propagate])
        missing_strategy = :skip
    end

    if error isa CRPScore
        return compute_error(fc.intervals, truth, error, missing_strategy, target_median = fc.median)
    else
        return compute_error(fc.intervals, truth, error, missing_strategy)
    end
end

#########################
### Trajectory Errors ###
#########################

# Define error types for a target and truth value, where
# the target is a forecast trajectory
"""
    AbstractTrajectoryError <: AbstractError

Supertype of errors computed from sampled trajectories, such as
[`CRPScore_trajectory`](@ref).
"""
abstract type AbstractTrajectoryError <: AbstractError end

"""
    LogLoss(;offset::Float64 = 0.01, score::Bool = false)

Logarithmic loss for trajectory forecasts.

# Fields
- `offset::Float64`: Small constant to prevent log(0)
- `score::Bool`: Currently unused

Computes -log(P(truth)) where P(truth) is empirical probability from trajectories.
Proper scoring rule for probabilistic forecasts.
"""
struct LogLoss <: AbstractTrajectoryError
    offset::Float64
    score::Bool
    # For continuous data might add kernel here?
    function LogLoss(; offset::T1 = 0.01, score::Bool = false) where {T1 <: Real}
        return new(Float64(offset), score)
    end
end

"""
    CRPScore_trajectory(;n_points::Int = 0, alpha_seq = Float64[])

CRPS for trajectory-based forecasts.

# Fields
- `n_points::Int`: Number of evaluation points (if > 1)
- `alpha_seq::Vector{Float64}`: Specific quantile levels to use

Computes exact CRPS using full trajectory distribution.
More accurate than interval-based approximation when trajectories available.
"""
struct CRPScore_trajectory <: AbstractTrajectoryError
    n_points::Int
    alpha_seq::Vector{Float64}
    function CRPScore_trajectory(; n_points::Int = 0, alpha_seq = Float64[])
        if alpha_seq isa StepRangeLen
            alpha_seq = collect(alpha_seq)
        end
        if n_points <= 1
            n_points = 0
        end
        (alpha_seq isa Vector) || throw(ArgumentError("Sequence of probabilities `alpha_seq` must be a vector."))
        all(0 .< alpha_seq .< 1) || throw(ArgumentError("All probabilities in `alpha_seq` must be between 0 and 1"))
        ((n_points == 0) || (length(alpha_seq) == 0)) || throw(ArgumentError("Specify only one, the number of points `n_points` or the sequence of probabilities `alpha_seq`"))
        return new(n_points, alpha_seq)
    end
end

"""
    compute_error(target::Vector{Float64}, truth::Real, error::AbstractTrajectoryError) -> Float64

Compute trajectory forecast errors.

# Arguments
- `target::Vector{Float64}`: Sample trajectories for single horizon
- `truth::Real`: Observed value
- `error::AbstractTrajectoryError`: Error type

Evaluates probabilistic forecast accuracy using full trajectory information.
"""
# Kept native: LogLoss uses exact-match empirical mass with an additive
# offset, whereas ScoringRules.logs uses a Gaussian KDE without an offset.
function compute_error(target::Vector{Float64}, truth::Real, error::LogLoss)
    n_trajectories = length(target)
    return -log(mean(target .== truth) + error.offset)
end

function _crps_cdf_grid(y_seq, alpha, truth::Real)
    out = 0.0
    truth < y_seq[1] && (out += y_seq[1] - truth)
    truth > y_seq[end] && (out += truth - y_seq[end])
    for i in 1:(length(y_seq) - 1)
        width = y_seq[i + 1] - y_seq[i]
        if y_seq[i + 1] <= truth
            out += alpha[i]^2 * width
        elseif y_seq[i] >= truth
            out += (1 - alpha[i])^2 * width
        else
            out += alpha[i]^2 * (truth - y_seq[i]) +
                (1 - alpha[i])^2 * (y_seq[i + 1] - truth)
        end
    end
    return out
end

function compute_error(target::Vector{Float64}, truth::Real, error::CRPScore_trajectory)
    if error.n_points > 1
        y_min, y_max = extrema(target)
        y_seq = range(y_min, y_max, length = error.n_points)
        alpha = [mean(target .<= yy) for yy in y_seq]
        return _crps_cdf_grid(y_seq, alpha, truth)
    elseif !isempty(error.alpha_seq)
        isempty(target) &&
            throw(ArgumentError("the ensemble `target` must not be empty"))
        q = quantile(target, error.alpha_seq)
        return 2 * quantile_score(error.alpha_seq, q, truth)
    else
        return crps(target, truth)
    end
end

function compute_error(
        target::Union{Missing, AbstractVector{<:Real}},
        truth::Union{Missing, Real},
        error::AbstractTrajectoryError,
        missing_strategy::Symbol = :skip
    )
    if !(missing_strategy in [:error, :skip, :propagate])
        missing_strategy = :skip
    end

    if ismissing(target) || ismissing(truth)
        if missing_strategy == :error
            throw(ArgumentError("Missing value in truth or target"))
        end
        if missing_strategy == :skip
            return nothing
        end
        if missing_strategy == :propagate
            return missing
        end
    else
        # might not be needed, as there is a fallback?
        return compute_error(target, truth, error)
    end
end

function compute_error(
        target::AbstractMatrix{<:Union{Missing, Real}},
        truth::AbstractVector{<:Union{Missing, Real}},
        error::AbstractTrajectoryError,
        missing_strategy::Symbol = :skip
    )
    size(target)[2] == length(truth) || throw(ArgumentError("Number of columns in target must equal the length of truth"))
    errors = [compute_error(target[:, i], truth[i], error, :propagate) for i in 1:length(truth)]

    if !(missing_strategy in [:error, :skip, :propagate])
        missing_strategy = :skip
    end

    if missing_strategy == :error
        if any(ismissing.(errors))
            n_missing = sum(ismissing.(errors))
            missing_idx = findall(ismissing.(errors))
            throw(ArgumentError("Found $n_missing missing values at indices: $missing_idx"))
        end
        return errors
    elseif missing_strategy == :skip
        if any(.!ismissing.(errors))
            return collect(skipmissing(errors))
        else
            return Float64[]
        end
    elseif missing_strategy == :propagate
        return errors
    end
end

function forecast_error(
        fc::Forecast,
        error::T1;
        horizon::Int = fc.horizon[1],
        truth::Union{AbstractVector{<:Real}, Real, Nothing} = fc.truth,
        missing_strategy::Symbol = :skip
    ) where {T1 <: AbstractTrajectoryError}
    # Check validity of horizons
    (horizon > 0) || throw(ArgumentError("Horizon must be positive"))
    (horizon in fc.horizon) || throw(ArgumentError("Selected horizon must be in forecast"))

    # Check missing strategy
    if !(missing_strategy in [:error, :skip, :propagate])
        missing_strategy = :skip
    end

    # Check if truth is available
    if isnothing(truth)
        truth = fill(missing, length(truth.horizon))
    end

    # If truth provided as argument, check validity
    h_ind = findfirst(fc.horizon .== horizon)
    if truth isa Real
        truth_val = truth
    else
        (length(truth) == length(fc.horizon)) || throw(ArgumentError("Length of truth must match horizons"))
        truth_val = truth[h_ind]
    end

    if has_trajectories(fc)
        return compute_error(fc.trajectories[:, h_ind], truth_val, error, missing_strategy)
    else
        return compute_error(missing, truth_val, error, missing_strategy)
    end
end

function all_forecast_errors(
        fc::Forecast,
        error::T1;
        truth::Union{AbstractVector{<:Real}, Real, Nothing} = fc.truth,
        missing_strategy::Symbol = :skip
    ) where {T1 <: AbstractTrajectoryError}
    if isnothing(truth)
        truth = fill(missing, length(fc.horizon))
    end
    length(truth) == length(fc.horizon) || throw(ArgumentError("Truth must match length of horizon"))

    if !(missing_strategy in [:error, :skip, :propagate])
        missing_strategy = :skip
    end

    compute_error(fc.trajectories, truth, error, missing_strategy)
end

# General vector evaluation of forecast_error
# Truth must be in the forecast object already here
"""
    forecast_error(fc::Vector{Forecast}, error::AbstractError; 
                   horizon::Int = fc[1].horizon[1],
                   missing_strategy::Symbol = :skip) -> Vector

Compute forecast errors across multiple forecast objects.

Batch processing for forecast evaluation across different models, time periods,
or forecast origins. Returns vector of error values matching input forecasts.
"""
function forecast_error(
        fc::Vector{Forecast}, error::T1;
        horizon::Int = fc[1].horizon[1],
        missing_strategy::Symbol = :skip
    ) where {T1 <: AbstractError}
    return [forecast_error(fc[i], error, horizon = horizon, missing_strategy = missing_strategy) for i in 1:length(fc)]
end

"""
    all_forecast_errors(fc::Vector{Forecast}, error::AbstractError;
                        missing_strategy::Symbol = :skip) -> Vector{Vector}

Compute all forecast errors across multiple forecast objects.

Returns nested vector structure: outer vector for forecasts, 
inner vectors for horizons within each forecast.
"""
function all_forecast_errors(
        fc::Vector{Forecast}, error::T1;
        missing_strategy::Symbol = :skip
    ) where {T1 <: AbstractError}
    return [all_forecast_errors(fc[i], error, missing_strategy = missing_strategy) for i in 1:length(fc)]
end
