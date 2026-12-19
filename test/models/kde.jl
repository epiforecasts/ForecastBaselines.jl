@testitem "KDE Model Tests" setup = [TestData] tags = [:models, :kde] begin
    using Random, Distributions, Dates
    model = KDEModel()
    fitted = fit_baseline(stationary_data, model)

    @test fitted isa KDEFitted
    @test length(fitted.par.x_seq) == length(fitted.par.density)

    # Test point forecasts
    fc = point_forecast(fitted, 1:3)
    @test length(fc) == 3
    @test all(fc .≈ fc[1])  # KDE gives constant forecast (mean)

    # Test parametric intervals
    fc_point, fc_median, fc_intervals, fc_traj = interval_forecast(
        fitted, ParametricInterval(), 1:2, [0.9]
    )
    @test length(fc_intervals) == 2

    # Test trajectory intervals
    fc_point, fc_median, fc_intervals, fc_traj = interval_forecast(
        fitted, ModelTrajectoryInterval(n_trajectories = 50, return_trajectories = true), 1:2, [0.8]
    )
    @test size(fc_traj) == (50, 2)
end

@testitem "KDE quantiles interpolate towards the higher grid point" tags = [:models, :kde] begin
    # A flat density on 0, ..., 9 puts the cumulative probability 0.1 at 0,
    # 0.2 at 1 and so on, so a level a fifth of the way from 0.1 to 0.2 lies a
    # fifth of the way from 0 to 1.
    par = ForecastBaselines.KDEParameter(0.0:1.0:9.0, ones(10))
    @test ForecastBaselines.quantile_from_kde(par, [0.12, 0.53, 0.98]) ≈ [0.2, 4.3, 8.8]
end

@testitem "KDE quantiles ignore grid points with zero density" tags = [:models, :kde] begin
    # The density is zero below 3 and above 9, so padding the grid with those
    # points must not move any quantile.
    trimmed = ForecastBaselines.KDEParameter(3.0:1.0:9.0, ones(7))
    padded = ForecastBaselines.KDEParameter(0.0:1.0:12.0, [zeros(3); ones(7); zeros(3)])
    q = [0.1, 0.5, 0.9]
    @test ForecastBaselines.quantile_from_kde(trimmed, q) ≈ [2.7, 5.5, 8.3]
    @test ForecastBaselines.quantile_from_kde(padded, q) ≈ ForecastBaselines.quantile_from_kde(trimmed, q)
end

@testitem "KDE quantiles skip a zero-density gap between modes" tags = [:models, :kde] begin
    # Two modes with no mass at 2, 3 and 4: the cumulative probability stays
    # at 0.5 across the gap, so levels just above it lie between 4 and 5.
    par = ForecastBaselines.KDEParameter(0.0:1.0:6.0, [1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0])
    @test ForecastBaselines.quantile_from_kde(par, [0.55, 0.6]) ≈ [4.2, 4.4]
end
