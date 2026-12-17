@testitem "ARMA CR.jl types, parity, and edge cases" setup = [TestData] tags = [:models, :arma, :cr] begin
    using ForecastBaselines: ARMAtoMA, _arma_residuals, _arma_nll
    using Distributions: Normal, logpdf
    using Random

    # Concrete parameterisation of ARMAModel and ARMAParameter
    m21 = ARMAModel(p = 2, q = 1)
    @test isconcretetype(typeof(m21))
    @test m21.μ isa Function
    p32 = ARMAParameter(Float32[0.5, -0.2], Float32[0.3], Float32[5.0], 0.25f0)
    @test p32 isa ARMAParameter{Float32}

    # AbstractVector / SubArray view input works
    x_view = @view stationary_data[1:120]
    fit_view = fit_baseline(x_view, ARMAModel(p = 1, q = 1))
    @test fit_view isa ARMAFitted
    @test length(point_forecast(fit_view, 1:4)) == 4

    # ARMAtoMA edge cases (p == 0, q == 0, iMax < q, iMax == 0)
    @test ARMAtoMA(Float64[], [0.5, -0.2], 5) ≈ [0.5, -0.2, 0.0, 0.0, 0.0]
    @test ARMAtoMA([0.4, -0.1], [0.5, 0.3, 0.1], 2) ≈ [0.9, 0.56]
    @test ARMAtoMA([0.5, -0.2], Float64[], 4) ≈ [0.5, 0.05, -0.075, -0.0475]
    @test isempty(ARMAtoMA([0.5], [0.2], 0))

    # Exact NLL parity against direct manual ARMA recursion (including 1:M with yHat=0)
    for (model, α, β, μp, σ², x) in [
            (ARMAModel(p = 2, q = 1), [0.55, -0.2], [0.35], [5.0], 0.12, stationary_data),
            (ARMAModel(p = 2, q = 1, s = 12), [0.3, -0.1], [0.2], [10.0, 1.9, 0.1], 0.3, seasonal_data),
            (ARMAModel(p = 1, q = 1, trend = true), [0.2], [0.1], [0.5, 1.0], 0.05, trend_data),
        ]
        T = length(x)
        M = max(model.p, model.q)
        m_ref = [model.μ(μp, t) for t in 1:T]
        y_ref = x .- m_ref
        yhat_ref = zeros(T)
        for t in (M + 1):T
            s_ar = sum(α[i] * y_ref[t - i] for i in 1:model.p; init = 0.0)
            s_ma = sum(β[j] * (y_ref[t - j] - yhat_ref[t - j]) for j in 1:model.q; init = 0.0)
            yhat_ref[t] = s_ar + s_ma
        end
        nll_ref = -sum(logpdf.(Normal.(yhat_ref, sqrt(σ²)), y_ref))
        nll_cr = _arma_nll(x, model, α, β, μp, σ²)
        @test nll_cr ≈ nll_ref atol = 1.0e-11
    end

    # Local RNG: seeded interval_forecast does not disturb Random.default_rng()
    fitted = fit_baseline(stationary_data, ARMAModel(p = 2, q = 1))
    Random.seed!(42)
    expected_next = rand()
    Random.seed!(42)
    _, _, _, t1 = interval_forecast(
        fitted,
        ModelTrajectoryInterval(n_trajectories = 50, seed = 7, return_trajectories = true),
        1:5, [0.8, 0.95]
    )
    @test rand() == expected_next

    _, _, _, t2 = interval_forecast(
        fitted,
        ModelTrajectoryInterval(n_trajectories = 50, seed = 7, return_trajectories = true),
        1:5, [0.8, 0.95]
    )
    @test t1 == t2

    # AR(2) (q == 0) :zero_floor path produces non-negative trajectories
    fit_ar2 = fit_baseline(stationary_data .- 4.9, ARMAModel(p = 2, q = 0))
    _, _, _, t_zf = interval_forecast(
        fit_ar2,
        ModelTrajectoryInterval(
            n_trajectories = 80, seed = 9, positivity_correction = :zero_floor,
            return_trajectories = true
        ),
        1:6, [0.9]
    )
    @test all(t_zf .>= 0)
end

@testitem "ARMA smooth PACF + L-BFGS fitting converges cleanly" setup = [TestData] tags = [:models, :arma, :cr] begin
    using ForecastBaselines: _arma_nll, check_stability

    # ARMA(3,3) converges strictly within stability region
    fit33 = fit_baseline(stationary_data, ARMAModel(p = 3, q = 3))
    @test has_converged(fit33) === true
    @test check_stability(fit33.par.α, fit33.par.β)

    # Trending ARMA(2,1) escapes the poor Nelder-Mead local basin
    m_tr = ARMAModel(p = 2, q = 1, trend = true)
    fit_tr = fit_baseline(trend_data, m_tr)
    @test has_converged(fit_tr) === true
    @test check_stability(fit_tr.par.α, fit_tr.par.β)
    @test _arma_nll(trend_data, m_tr, fit_tr.par.α, fit_tr.par.β, fit_tr.par.μ, fit_tr.par.σ²) < -200.0

    # Seasonal ARMA(2,1,s=12) reaches global basin via OLS mean initialisation
    m_seas = ARMAModel(p = 2, q = 1, s = 12)
    fit_seas = fit_baseline(seasonal_data, m_seas)
    @test has_converged(fit_seas) === true
    @test _arma_nll(seasonal_data, m_seas, fit_seas.par.α, fit_seas.par.β, fit_seas.par.μ, fit_seas.par.σ²) < 180.0
end

@testitem "ARMA AD parity (ForwardDiff vs Mooncake) and JLArrays smoke" setup = [TestData] tags = [:models, :arma, :cr, :ad, :gpu] begin
    using ForecastBaselines: _arma_nll, _arma_unpack_stable, ARMAtoMA
    using DifferentiationInterface: gradient
    using ADTypes: AutoForwardDiff, AutoMooncake
    using ForwardDiff
    using Mooncake
    using JLArrays: JLArray
    using GPUArrays: GPUArrays
    using Adapt: adapt

    m_seas = ARMAModel(p = 2, q = 1, s = 12)
    x200 = seasonal_data[1:200]
    u0 = [0.3, -0.2, 0.25, 10.0, 1.5, -0.2, log(0.4)]

    function nll_obj(u)
        α, β, μ, σ² = _arma_unpack_stable(u, m_seas)
        return _arma_nll(x200, m_seas, α, β, μ, σ²)
    end

    g_fd = gradient(nll_obj, AutoForwardDiff(), u0)
    g_mc = gradient(nll_obj, AutoMooncake(; config = nothing), u0)
    @test g_mc ≈ g_fd atol = 1.0e-10 rtol = 1.0e-10

    # Point forecast differentiability
    function pf_obj(u)
        α, β, μ, _ = _arma_unpack_stable(u, m_seas)
        fitted = ARMAFitted(x200, m_seas, ARMAParameter(α, β, μ, one(eltype(u))), ARMAEstimationSetting())
        return sum(point_forecast(fitted, 1:6))
    end
    g_pf_fd = gradient(pf_obj, AutoForwardDiff(), u0)
    g_pf_mc = gradient(pf_obj, AutoMooncake(; config = nothing), u0)
    @test g_pf_mc ≈ g_pf_fd atol = 1.0e-10 rtol = 1.0e-10

    # JLArrays smoke with scalar indexing disabled
    GPUArrays.allowscalar(false)
    try
        x_jl = JLArray(Float32.(x200))
        α_jl = JLArray(Float32[0.3, -0.2])
        β_jl = JLArray(Float32[0.25])
        μ_jl = JLArray(Float32[10.0, 1.5, -0.2])

        nll_jl = _arma_nll(x_jl, m_seas, α_jl, β_jl, μ_jl, 0.4f0)
        nll_cpu = _arma_nll(Float32.(x200), m_seas, Float32[0.3, -0.2], Float32[0.25], Float32[10.0, 1.5, -0.2], 0.4f0)
        @test nll_jl ≈ nll_cpu rtol = 1.0e-4

        ψ_jl = ARMAtoMA(α_jl, β_jl, 10)
        ψ_cpu = ARMAtoMA(Float32[0.3, -0.2], Float32[0.25], 10)
        @test Array(ψ_jl) ≈ ψ_cpu rtol = 1.0e-5

        fit_jl = ARMAFitted(x_jl, m_seas, ARMAParameter(α_jl, β_jl, μ_jl, 0.4f0), ARMAEstimationSetting())
        fit_cpu = ARMAFitted(Float32.(x200), m_seas, ARMAParameter(Float32[0.3, -0.2], Float32[0.25], Float32[10.0, 1.5, -0.2], 0.4f0), ARMAEstimationSetting())
        @test Array(point_forecast(fit_jl, 1:6)) ≈ point_forecast(fit_cpu, 1:6) rtol = 1.0e-4

        # ForwardDiff Dual-element JLArray derivative smoke (matches CR.jl JLArrays CI)
        x64_jl = JLArray(x200)
        α_dual = JLArray([ForwardDiff.Dual(0.3, 1.0, 0.0), ForwardDiff.Dual(-0.2, 0.0, 1.0)])
        β_64 = JLArray([0.25])
        μ_64 = JLArray([10.0, 1.5, -0.2])
        nll_d = _arma_nll(x64_jl, m_seas, α_dual, β_64, μ_64, 0.4)
        g_cpu_fd = gradient(a -> _arma_nll(x200, m_seas, a, [0.25], [10.0, 1.5, -0.2], 0.4), AutoForwardDiff(), [0.3, -0.2])
        @test collect(ForwardDiff.partials(nll_d)) ≈ g_cpu_fd atol = 1.0e-10 rtol = 1.0e-10
    finally
        GPUArrays.allowscalar(true)
    end
end

@testitem "INARCH CR.jl parity, trajectories, AD, and JLArrays smoke" setup = [TestData] tags = [:models, :inarch, :cr, :ad, :gpu] begin
    using ForecastBaselines: _inarch_intensity, _inarch_unpack, _inarch_nll, _inarch_simulate
    using Distributions: Poisson, NegativeBinomial, mean, var
    using DifferentiationInterface: gradient
    using ADTypes: AutoForwardDiff, AutoMooncake
    using ForwardDiff
    using Mooncake
    using JLArrays: JLArray
    using GPUArrays: GPUArrays
    using Adapt: adapt
    using Random

    # Exact seasonal intensity check (seas multiplies β0 as well as lag sum)
    m_seas = INARCHModel(p = 2, s = 12, k = 1, nb = false)
    β0, α, γ = 2.0, [0.4, 0.25], [0.4, -0.3]
    T = length(count_data)
    seas_ref = [exp(γ[1] * sin(2π * t / 12) + γ[2] * cos(2π * t / 12)) for t in 1:T]
    x_scl = count_data ./ seas_ref
    λ_ref = [seas_ref[t] * (β0 + α[1] * x_scl[t - 1] + α[2] * x_scl[t - 2]) for t in 3:T]
    λ_cr = _inarch_intensity(β0, α, γ, count_data, 12, 1)
    @test λ_cr ≈ λ_ref atol = 1.0e-12

    # Parameterised INARCHParameter + AbstractVector view fit
    p32 = INARCHParameter(2.0f0, Float32[0.4], Inf32, Float32[0.1, -0.1])
    @test p32 isa INARCHParameter{Float32}
    fit_view = fit_baseline(@view(count_data[1:120]), INARCHModel(p = 2))
    @test fit_view isa INARCHFitted
    @test has_converged(fit_view) === true
    @test fit_view.par.β0 > 0 && all(fit_view.par.α .> 0) && sum(fit_view.par.α) < 1

    # NegBin fit convergence & parameter validity
    fit_nb = fit_baseline(count_data, INARCHModel(p = 2, s = 12, k = 1, nb = true))
    @test has_converged(fit_nb) === true
    @test fit_nb.par.ϕ > 0 && sum(fit_nb.par.α) < 1

    # Local RNG & moment parity for Poisson, NegBin, and large-λ (> 30) trajectories
    Random.seed!(99)
    expected_r = rand()
    Random.seed!(99)
    m_nb = INARCHModel(p = 1, s = 0, nb = true)
    fit_nb_const = INARCHFitted(
        fill(10, 20), m_nb, INARCHParameter(10.0, [0.0], 4.0, Float64[]),
        INARCHEstimationSetting(), TemporalInfo()
    )
    _, _, _, traj_nb = interval_forecast(
        fit_nb_const,
        ModelTrajectoryInterval(n_trajectories = 8000, seed = 17, return_trajectories = true),
        1:2, [0.9]
    )
    @test rand() == expected_r
    @test eltype(traj_nb) <: Integer
    @test all(traj_nb .>= 0)
    # Mean = 10, Var = 10 + 10^2 / 4 = 35
    @test abs(mean(traj_nb[:, 1]) - 10.0) < 0.4
    @test abs(var(traj_nb[:, 1]) - 35.0) < 3.0

    # Large-λ (> 30) Poisson safety (must not underflow exp(-λ) to zero)
    fit_large = INARCHFitted(
        fill(200, 20), INARCHModel(p = 1, s = 0, nb = false),
        INARCHParameter(200.0, [0.0], Inf, Float64[]),
        INARCHEstimationSetting(), TemporalInfo()
    )
    _, _, _, traj_large = interval_forecast(
        fit_large,
        ModelTrajectoryInterval(n_trajectories = 2000, seed = 23, return_trajectories = true),
        1:2, [0.9]
    )
    @test abs(mean(traj_large[:, 1]) - 200.0) < 2.0
    @test abs(var(traj_large[:, 1]) - 200.0) < 25.0

    # AD parity (ForwardDiff vs Mooncake) for Poisson & NegBin NLL and point_forecast
    u_pois = [0.7, -0.5, -0.8, 0.3, -0.2]
    f_pois(u) = begin
        b0, a, ph, g = _inarch_unpack(u, m_seas)
        _inarch_nll(b0, a, ph, g, count_data, m_seas)
    end
    @test gradient(f_pois, AutoMooncake(; config = nothing), u_pois) ≈
        gradient(f_pois, AutoForwardDiff(), u_pois) atol = 1.0e-10 rtol = 1.0e-10

    m_nb_s = INARCHModel(p = 2, s = 12, k = 1, nb = true)
    u_nb = [0.7, -0.5, -0.8, log(4.0), 0.3, -0.2]
    f_nb(u) = begin
        b0, a, ph, g = _inarch_unpack(u, m_nb_s)
        _inarch_nll(b0, a, ph, g, count_data, m_nb_s)
    end
    @test gradient(f_nb, AutoMooncake(; config = nothing), u_nb) ≈
        gradient(f_nb, AutoForwardDiff(), u_nb) atol = 1.0e-10 rtol = 1.0e-10

    f_in_pf(u) = begin
        b0, a, ph, g = _inarch_unpack(u, m_seas)
        fitted = INARCHFitted(count_data, m_seas, INARCHParameter(b0, a, ph, g), INARCHEstimationSetting())
        sum(point_forecast(fitted, 1:6))
    end
    @test gradient(f_in_pf, AutoMooncake(; config = nothing), u_pois) ≈
        gradient(f_in_pf, AutoForwardDiff(), u_pois) atol = 1.0e-10 rtol = 1.0e-10

    # JLArrays smoke (intensity, point_forecast, and stateless INARCHStep trajectories)
    GPUArrays.allowscalar(false)
    try
        x_jl = JLArray(Float32.(count_data))
        α_jl = JLArray(Float32[0.4, 0.25])
        γ_jl = JLArray(Float32[0.4, -0.3])
        λ_jl = _inarch_intensity(2.0f0, α_jl, γ_jl, x_jl, 12, 1)
        @test Array(λ_jl) ≈ Float32.(λ_ref) rtol = 1.0e-4

        # Stateless _INARCHStep on JLArray (both small λ and large λ > 30)
        rng = MersenneTwister(123)
        u_mat = JLArray(rand(rng, Float32, 200, 4))
        z_mat = JLArray(randn(rng, Float32, 200, 4))
        seas_jl = JLArray(ones(Float32, 4))
        hist_small = JLArray(fill(5.0f0, 200, 1))
        traj_small_jl = _inarch_simulate(JLArray(Float32[0.2]), 4.0f0, Inf32, seas_jl, hist_small, u_mat, z_mat, nothing)
        @test size(traj_small_jl) == (200, 4)
        @test all(Array(traj_small_jl) .>= 0)

        hist_big = JLArray(fill(150.0f0, 200, 1))
        traj_big_jl = _inarch_simulate(JLArray(Float32[0.0]), 150.0f0, Inf32, seas_jl, hist_big, u_mat, z_mat, nothing)
        @test abs(mean(Array(traj_big_jl)[:, 1]) - 150.0f0) < 5.0f0
    finally
        GPUArrays.allowscalar(true)
    end
end

@testitem "Stepwise RW and STL moving_average via CR.jl" setup = [TestData] tags = [:models, :stl, :ols, :intervals, :cr, :gpu] begin
    using ForecastBaselines: _stepwise_rw, moving_average
    using JLArrays: JLArray
    using GPUArrays: GPUArrays
    using Random

    # _stepwise_rw parity (:none and :zero_floor)
    rng = MersenneTwister(7)
    E = randn(rng, 50, 6) .* 2.0
    rw_none = _stepwise_rw(1.5, E; zero_floor = false)
    rw_zf = _stepwise_rw(1.5, E; zero_floor = true)
    ref_none = zeros(50, 6)
    ref_zf = zeros(50, 6)
    for i in 1:50
        v1 = 1.5
        v2 = 1.5
        for h in 1:6
            v1 = v1 + E[i, h]
            v2 = max(v2 + E[i, h], 0.0)
            ref_none[i, h] = v1
            ref_zf[i, h] = v2
        end
    end
    @test rw_none ≈ ref_none atol = 1.0e-13
    @test rw_zf ≈ ref_zf atol = 1.0e-13

    # STL moving_average via window_sums parity
    for q in (1, 3, 12, 24)
        y = seasonal_data[1:80]
        ref = [sum(y[(1:q) .+ i]) / q for i in 0:(length(y) - q)]
        @test moving_average(y, q) ≈ ref atol = 1.0e-13
        @test moving_average(@view(y[1:50]), q) ≈ [sum(y[(1:q) .+ i]) / q for i in 0:(50 - q)] atol = 1.0e-13
    end

    # Local RNG check for EmpiricalInterval(stepwise=true), OLS, and STL
    for (fit, meth) in [
            (fit_baseline(stationary_data, ConstantModel()), EmpiricalInterval(n_trajectories = 40, min_observation = 5, stepwise = true, seed = 11, return_trajectories = true)),
            (fit_baseline(trend_data[1:50], OLSModel(p = 10, d = 1)), ModelTrajectoryInterval(n_trajectories = 40, seed = 11, return_trajectories = true)),
            (fit_baseline(seasonal_data, STLModel(s = 12)), ModelTrajectoryInterval(n_trajectories = 40, seed = 11, positivity_correction = :zero_floor, return_trajectories = true)),
        ]
        Random.seed!(314)
        expected = rand()
        Random.seed!(314)
        _, _, _, tr = interval_forecast(fit, meth, 1:4, [0.9])
        @test rand() == expected
        @test size(tr) == (40, 4)
    end

    # JLArrays smoke for _stepwise_rw and moving_average
    GPUArrays.allowscalar(false)
    try
        E_jl = JLArray(Float32.(E))
        @test Array(_stepwise_rw(1.5f0, E_jl; zero_floor = false)) ≈ Float32.(ref_none) rtol = 1.0e-5
        @test Array(_stepwise_rw(1.5f0, E_jl; zero_floor = true)) ≈ Float32.(ref_zf) rtol = 1.0e-5

        y_jl = JLArray(Float32.(seasonal_data[1:80]))
        ref12 = Float32[sum(seasonal_data[(1:12) .+ i]) / 12 for i in 0:(80 - 12)]
        @test Array(moving_average(y_jl, 12)) ≈ ref12 rtol = 1.0e-5
    finally
        GPUArrays.allowscalar(true)
    end
end
