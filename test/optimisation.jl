@testitem "Fits report whether the optimiser converged" setup = [TestData] tags = [:optimisation] begin
    using ForecastBaselines: OptimisationInfo
    holt_winters = fit_baseline(seasonal_data, ETSModel(error = "A", trend = "A", season = "A", s = 12))
    @test has_converged(holt_winters) === true

    for fitted in (
            fit_baseline(seasonal_data, ETSModel()),
            fit_baseline(stationary_data, ARMAModel(p = 1, q = 1)),
            fit_baseline(count_data, INARCHModel(p = 1)),
        )
        @test has_converged(fitted) === true
        @test 0 < fitted.optimisation.iterations < 1000
    end

    # A transformed fit reports the fit it wraps.
    transformed = fit_baseline(seasonal_data, ForecastBaselines.transform(ETSModel(), transformation = LogTransform()))
    @test has_converged(transformed) === true

    # Models that are not fitted by optimisation, or fits built directly, report nothing.
    @test isnothing(has_converged(fit_baseline(stationary_data, ConstantModel())))
    @test isnothing(has_converged(ETSFitted(seasonal_data, ETSModel(), holt_winters.par, ETSEstimationSetting())))
end

@testitem "A fit that stops without converging warns" setup = [TestData] tags = [:optimisation] begin
    using Optim: NelderMead, Options, optimize
    # Smooth unconstrained PACF + L-BFGS converges cleanly on ARMA(3, 3).
    @test has_converged(fit_baseline(stationary_data, ARMAModel(p = 3, q = 3))) === true
    unconverged = optimize(u -> sum(abs2, u .- 10.0), zeros(4), NelderMead(), Options(iterations = 1))
    @test_logs (:warn, r"without converging") ForecastBaselines.optimisation_info(unconverged, "TestARMA")
    @test_logs fit_baseline(seasonal_data, ETSModel())
end

@testitem "Refits behind empirical intervals do not warn" setup = [TestData] tags = [:optimisation] begin
    using Logging, Random
    # The fit itself converges, but some of the refits on shorter stretches of the
    # series that empirical intervals use do not.
    Random.seed!(1)
    x = [10 + 5 * sin(2π * t / 12) + randn() for t in 1:60]
    fitted = fit_baseline(x, ETSModel(error = "A", trend = "A"))
    @test has_converged(fitted)
    @test_logs min_level = Logging.Warn forecast(fitted; interval_method = EmpiricalInterval(), horizon = 1:4)
end

@testitem "ETS refits can start from an earlier fit" setup = [TestData] tags = [:optimisation] begin
    model = ETSModel(error = "A", trend = "A")
    full = fit_baseline(trend_data, model)
    shorter = trend_data[1:(end - 5)]
    refit = fit_baseline(shorter, model, start = full.par)
    @test refit.par.θ.α ≈ fit_baseline(shorter, model).par.θ.α atol = 0.05
end

@testitem "Historical ETS refits start from the full fit" setup = [TestData] tags = [:optimisation] begin
    model = ETSModel(error = "A", trend = "A")
    full = fit_baseline(trend_data, model)
    shorter = trend_data[1:(end - 5)]
    refit = ForecastBaselines.refit_baseline(full, shorter)
    started = fit_baseline(shorter, model, start = full.par)
    @test refit.par.θ.α == started.par.θ.α
    @test refit.par.θ.β == started.par.θ.β
end
