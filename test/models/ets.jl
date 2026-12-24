@testitem "ETS Model Tests" setup = [TestData] tags = [:models, :ets] begin
    using Random, Distributions, Dates
    # Test simple ETS(A,N,N)
    model = ETSModel(error = "A", trend = "N", season = "N")
    fitted = fit_baseline(stationary_data, model)

    @test fitted isa ETSFitted
    @test fitted.model.error isa AError
    @test fitted.model.trend isa NTrend
    @test fitted.model.season isa NSeason

    # Test point forecasts
    fc = point_forecast(fitted, 1:3)
    @test length(fc) == 3

    # Test trajectory intervals
    fc_point, fc_median, fc_intervals, fc_traj = interval_forecast(
        fitted, ModelTrajectoryInterval(n_trajectories = 50, return_trajectories = true), 1:2, [0.8]
    )
    @test size(fc_traj) == (50, 2)

    # Test ETS(A,A,N) with trend
    model_trend = ETSModel(error = "A", trend = "A", season = "N")
    fitted_trend = fit_baseline(trend_data, model_trend)
    @test fitted_trend.model.trend isa ATrend

    # Test ETS(A,N,A) with seasonality
    model_seasonal = ETSModel(error = "A", trend = "N", season = "A", s = 12)
    fitted_seasonal = fit_baseline(seasonal_data, model_seasonal)
    @test fitted_seasonal.model.season isa ASeason
    @test fitted_seasonal.model.season.s == 12
end

@testitem "ETSModel error argument selects the error type" setup = [TestData] tags = [:models, :ets] begin
    using Random, Distributions, Dates
    @test ETSModel(error = "A").error isa AError
    @test ETSModel(error = "M").error isa MError
    @test_throws ArgumentError ETSModel(error = "N")
end

@testitem "ETS estimates the parameters of damped trends" setup = [TestData] tags = [:models, :ets] begin
    using Random, Distributions, Dates
    Random.seed!(3)
    n = 300
    y = collect((100.0 .+ 0.4 .* (1:n)) .* (1 .+ 0.05 .* randn(n)))
    model = ETSModel(error = "M", trend = "Ad")
    start = ForecastBaselines.getInitial(y, model)
    fitted = fit_baseline(y, model)
    moved = [
        !(fitted.par.θ.α ≈ start.θ.α), !(fitted.par.θ.β ≈ start.θ.β),
        !(fitted.par.θ.ϕ ≈ start.θ.ϕ),
    ]
    @test any(moved)
    @test 0 <= fitted.par.θ.ϕ <= 1
end

@testitem "Damped trends start from the fitted slope" setup = [TestData] tags = [:models, :ets] begin
    using Random, Distributions, Dates
    Random.seed!(7)
    x = collect(300.0 .- 2.25 .* (1:60) .+ randn(60))
    slope(trend) = ForecastBaselines.getInitial(
        x, ETSModel(error = "A", trend = trend)
    ).z0.B
    @test slope("Ad") ≈ slope("A")
    @test slope("Md") ≈ slope("M")
    @test slope("A") < -2
end

@testitem "Damped multiplicative trends fit the seasonal test series" setup = [TestData] tags = [:models, :ets] begin
    # From the old starting values the search turned the trend negative here and the
    # fit crashed.
    for error in ("A", "M")
        fitted = fit_baseline(seasonal_data, ETSModel(error = error, trend = "Md", season = "A", s = 12))
        @test all(isfinite, point_forecast(fitted, 1:6))
    end
end

@testitem "Damped multiplicative trends fit a rising and a falling series" setup = [TestData] tags = [:models, :ets] begin
    using Random
    # Both used to start with a negative trend or level and crash during the search.
    Random.seed!(1)
    rising = 2.0 .* (1:40) .- 1 .+ 0.1 .* randn(40)
    Random.seed!(7)
    falling = collect(300.0 .- 2.25 .* (1:60) .+ randn(60))
    for (name, x) in (("rising", rising), ("falling", falling)), error in ("A", "M"), season in ("N", "A")
        model = ETSModel(error = error, trend = "Md", season = season, s = 12)
        @testset "$name,$error,Md,$season" begin
            fitted = fit_baseline(x, model)
            season == "A" && @test fitted.par.z0.L > 0
            @test fitted.par.z0.B > 0
            @test all(isfinite, point_forecast(fitted, 1:3))
        end
    end
end

@testitem "Damped multiplicative trends can keep a negative level" setup = [TestData] tags = [:models, :ets] begin
    using Random
    # A rising series of negative values: the trend stays positive while the level is
    # negative, so the fit should follow the rise rather than flatten out.
    Random.seed!(1)
    x = -50 .+ 0.5 .* (1:60) .+ randn(60)
    for error in ("A", "M"), season in ("N", "A")
        fitted = fit_baseline(x, ETSModel(error = error, trend = "Md", season = season, s = 12))
        @testset "$error,Md,$season" begin
            @test fitted.par.z0.L < 0
            # The data rise by 0.5 a step, about 6 a year; a seasonal forecast moves
            # within the year, so compare yearly averages.
            fc = point_forecast(fitted, 1:24)
            @test sum(fc[13:24]) / 12 - sum(fc[1:12]) / 12 > 2
        end
    end
end

@testitem "Damped multiplicative trends forecast from a positive final trend" setup = [TestData] tags = [:models, :ets] begin
    using Random
    # A peaked series: the parameters that fit it best end with a negative trend state,
    # which point_forecast would raise to the power ϕ.
    for seed in (4, 5, 9)
        Random.seed!(seed)
        x = collect(100 .* exp.(-((1:60) .- 30) .^ 2 ./ 100) .+ 1 .+ randn(60))
        fitted = fit_baseline(x, ETSModel(error = "A", trend = "Md"))
        @test all(isfinite, point_forecast(fitted, 1:6))
    end
end

@testitem "ETS starts additive seasonal effects that sum to zero" setup = [TestData] tags = [:models, :ets] begin
    for x in (seasonal_data, seasonal_data .- 10)
        S = ForecastBaselines.getInitial(x, ETSModel(season = "A", s = 12)).z0.S
        @test sum(S) ≈ 0 atol = 1.0e-10
        # The pattern keeps the amplitude of the data rather than being rescaled.
        @test 1 < maximum(S) - minimum(S) < 8
    end
    S = ForecastBaselines.getInitial(seasonal_data, ETSModel(season = "M", s = 12)).z0.S
    @test sum(S) / 12 ≈ 1
end

@testitem "ETS starting seasonal states line up with the first observations" setup = [TestData] tags = [:models, :ets] begin
    pattern = 2 .* sin.(2π .* (1:12) ./ 12) .+ [0.0, 0.5, 0, 0, -0.5, 0, 0, 0, 0.3, 0, 0, 0]
    x = [10 + pattern[mod1(t, 12)] for t in 1:72]
    S = ForecastBaselines.getInitial(x, ETSModel(season = "A", s = 12)).z0.S
    # S[end] is used for observation 1, S[end - 1] for observation 2, ...
    @test reverse(S) ≈ pattern .- sum(pattern) / 12
end

@testitem "ETS starts the level of a seasonal model at the level of the data" setup = [TestData] tags = [:models, :ets] begin
    using Random
    Random.seed!(7)
    falling = collect(300.0 .- 2.25 .* (1:60) .+ randn(60))
    for season in ("A", "M")
        z0 = ForecastBaselines.getInitial(falling, ETSModel(trend = "A", season = season, s = 12)).z0
        @test z0.L ≈ 300 rtol = 0.05
        @test z0.B ≈ -2.25 rtol = 0.25
    end
end

@testitem "ETS starts a multiplicative trend at a positive growth factor" setup = [TestData] tags = [:models, :ets] begin
    using Random
    Random.seed!(1)
    rising = 2.0 .* (1:40) .- 1 .+ 0.1 .* randn(40)
    growth = [5 * 1.05^t for t in 1:40]
    for trend in ("M", "Md")
        z0 = ForecastBaselines.getInitial(rising, ETSModel(trend = trend)).z0
        @test z0.L > 0
        @test z0.B > 1
        z0 = ForecastBaselines.getInitial(growth, ETSModel(trend = trend)).z0
        @test z0.L ≈ 5
        @test z0.B ≈ 1.05
    end
end

@testitem "ETS starts a short seasonal series from no seasonal pattern" setup = [TestData] tags = [:models, :ets] begin
    # Two seasons and a half leave too few deviations from the moving average to
    # cover every season.
    @test all(isfinite, ForecastBaselines.getInitial(seasonal_data[1:30], ETSModel(season = "A", s = 12)).z0.S)
    x = seasonal_data[1:20]
    @test ForecastBaselines.getInitial(x, ETSModel(season = "A", s = 12)).z0.S == zeros(12)
    @test ForecastBaselines.getInitial(x, ETSModel(season = "M", s = 12)).z0.S == ones(12)
    # Without random starting values, repeated fits agree.
    fit() = point_forecast(fit_baseline(x, ETSModel(season = "A", s = 12)), 1:3)
    @test isequal(fit(), fit())
end

@testitem "Simulated damped multiplicative trends that turn negative throw an informative error" setup = [TestData] tags = [:models, :ets] begin
    using Random
    # Noisy data with a large trend smoothing parameter: the simulated trend state is
    # pushed below zero on some paths, where B^ϕ is undefined.
    Random.seed!(2)
    x = 10 .+ 5 .* randn(40)
    model = ETSModel(error = "A", trend = "Md")
    par = ForecastBaselines.ETSParameter(
        ForecastBaselines.ETSTuning(0.5, 0.4, 0.0, 0.98),
        ForecastBaselines.ETSSpace(10.0, 1.0, [0.0])
    )
    fitted = ForecastBaselines.ETSFitted(x, model, par, ForecastBaselines.ETSEstimationSetting())
    method = ModelTrajectoryInterval(n_trajectories = 2000, return_trajectories = true)
    @test_throws ArgumentError interval_forecast(fitted, method, 1:12, [0.5, 0.9])
end

@testitem "A damped multiplicative trend fitted to a positive trending series simulates" setup = [TestData] tags = [:models, :ets] begin
    using Random
    Random.seed!(1)
    x = [20 * 1.02^t * (1 + 0.01 * randn()) for t in 1:40]
    fitted = fit_baseline(x, ETSModel(error = "A", trend = "Md"))
    method = ModelTrajectoryInterval(n_trajectories = 500, return_trajectories = true)
    _, _, intervals, trajectories = interval_forecast(fitted, method, 1:6, [0.5, 0.9])
    @test size(trajectories) == (500, 6)
    @test all(isfinite, trajectories)
    @test length(intervals) == 6
end

@testitem "Multiplicative-error ETS without a trend keeps a positive level on a rising series" setup = [TestData] tags = [:models, :ets] begin
    x = [76, 537, 11114, 40683, 61423, 67193]
    model = ETSModel(error = "M", trend = "N", season = "N")
    @test getInitial(Float64.(x), model).z0.L > 0
    fitted = fit_baseline(x, model)
    @test fitted.par.z0.L > 1
    @test fitted.par.θ.α > 0.5
    @test all(point_forecast(fitted, 1:4) .> 10_000)
end

@testitem "Multiplicative-error ETS loss is no higher than the raw-scale fit" setup = [TestData] tags = [:models, :ets] begin
    using Optim
    series = [
        [76, 537, 11114, 40683, 61423, 67193],
        fill(10, 12),
        [0, 0, 1, 3, 0, 5, 9, 14, 0, 22, 31, 40, 55, 61],
    ]
    for x in series, trend in ["N", "A", "Ad", "M", "Md"]
        xf = Float64.(x)
        model = ETSModel(error = "M", trend = trend, season = "N")
        fitted = fit_baseline(xf, model)
        loss = ForecastBaselines.L_fun(xf, model, ForecastBaselines.ETSpar2θ(fitted.par, model))
        init = ForecastBaselines.getInitial(xf, model)
        starts = [init, ForecastBaselines.ETSParameter(ForecastBaselines.ETSTuning(0.8, 0.4, 0.1, 0.9), init.z0)]
        raw = minimum(
            Optim.minimum(
                    optimize(
                        u -> ForecastBaselines.L_fun(xf, model, ForecastBaselines.ETSfree2θ(u, model; log_level = false)),
                        ForecastBaselines.ETSθ2free(ForecastBaselines.ETSpar2θ(s, model), model; log_level = false),
                        NelderMead(), Optim.Options(iterations = 2000)
                    )
                ) for s in starts
        )
        @test loss <= raw + 1.0e-6
    end
end
