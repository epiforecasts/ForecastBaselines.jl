@testitem "ETS State1D CR.jl parity across all 30 variants" setup = [ETSReference] tags = [:models, :ets, :cr] begin
    using ForecastBaselines: ETSFilter, ETSParameter, ETSTuning, ETSSpace,
        ETSEstimationSetting, L_fun

    m = 4
    y = [20.0 + 0.25 * t + 2.0 * sin(2π * t / m) + 0.4 * cos(1.7 * t) for t in 1:60]
    α, β, γ, ϕ = 0.25, 0.08, 0.15, 0.92

    for error in ("A", "M"), trend in ("N", "A", "Ad", "M", "Md"), season in ("N", "A", "M")
        model = ETSModel(error = error, trend = trend, season = season, s = m)
        b0 = trend in ("M", "Md") ? 1.02 : trend == "N" ? 0.0 : 0.2
        s0 = season == "A" ? [0.5, -1.0, -0.5, 1.0] :
            season == "M" ? [1.05, 0.9, 0.95, 1.1] : [0.0]
        par = ETSParameter(ETSTuning(α, β, γ, ϕ), ETSSpace(20.0, b0, s0))
        fitted = ETSFitted(y, model, par, ETSEstimationSetting(), TemporalInfo())

        yhat_ref, l_ref, b_ref, s_ref = reference_filter(
            y, Symbol(trend), Symbol(season), α, β, γ, ϕ, 20.0, b0, s0
        )
        fc_ref = [reference_forecast(Symbol(trend), Symbol(season), ϕ, l_ref, b_ref, s_ref, h) for h in 1:8]

        @testset "$error,$trend,$season" begin
            filt = ETSFilter(y, model, par)
            @test filt.xHat ≈ yhat_ref rtol = 1.0e-12
            @test filt.z[end].L ≈ l_ref rtol = 1.0e-12
            @test filt.z[end].B ≈ b_ref rtol = 1.0e-12
            if season != "N"
                @test filt.z[end].S ≈ s_ref rtol = 1.0e-12
            end
            @test point_forecast(fitted, 1:8) ≈ fc_ref rtol = 1.0e-12

            # L_fun matches reference residuals and scales
            ϵ_ref = error == "A" ? y .- yhat_ref : (y .- yhat_ref) ./ yhat_ref
            r_ref = error == "A" ? ones(length(y)) : yhat_ref
            L_ref = length(y) * log(sum(abs2, ϵ_ref)) + 2 * sum(log ∘ abs, r_ref)
            θvec = ForecastBaselines.ETSpar2θ(par, model)
            @test L_fun(y, model, θvec) ≈ L_ref rtol = 1.0e-12
        end
    end
end

@testitem "ETS type stability, AbstractVector views, Float32, and local RNG" setup = [TestData] tags = [:models, :ets, :cr] begin
    using Random
    using ForecastBaselines: ETSFilter, L_fun, ETSpar2θ, getInitial

    model = ETSModel(error = "A", trend = "A", season = "A", s = 12)
    fitted = fit_baseline(seasonal_data, model)

    # Concrete parameterisation of ETSFitted.model
    @test typeof(fitted).parameters[1] === typeof(model)
    @test isconcretetype(typeof(fitted))

    # AbstractVector (SubArray view) accepted without MethodError
    v = @view seasonal_data[1:80]
    par_v = getInitial(v, model)
    filt_v = ETSFilter(v, model, par_v)
    @test length(filt_v.ϵ) == 80
    @test isfinite(L_fun(v, model, ETSpar2θ(par_v, model)))
    fitted_v = fit_baseline(v, model)
    @test length(point_forecast(fitted_v, 1:6)) == 6

    # Float32 support
    x32 = Float32.(seasonal_data[1:80])
    par32 = ETSParameter(
        ETSTuning(0.25f0, 0.05f0, 0.1f0, 0.0f0),
        ETSSpace(Float32(par_v.z0.L), Float32(par_v.z0.B), Float32.(par_v.z0.S))
    )
    filt32 = ETSFilter(x32, model, par32)
    @test eltype(filt32.ϵ) === Float32
    @test eltype(filt32.xHat) === Float32

    # Local RNG: seeded interval_forecast does not clobber Random.default_rng()
    Random.seed!(999)
    expected_next = rand()
    Random.seed!(999)
    m_seed = ModelTrajectoryInterval(n_trajectories = 50, seed = 42, return_trajectories = true)
    _, _, _, t1 = interval_forecast(fitted, m_seed, 1:4, [0.8])
    actual_next = rand()
    @test actual_next == expected_next
    _, _, _, t2 = interval_forecast(fitted, m_seed, 1:4, [0.8])
    @test t1 == t2
end

@testitem "ETS State1D AD gradients (ForwardDiff and Mooncake)" setup = [TestData] tags = [:models, :ets, :cr, :ad] begin
    using DifferentiationInterface: AutoForwardDiff, AutoMooncake, gradient
    using ForwardDiff: ForwardDiff
    using Mooncake: Mooncake
    using ForecastBaselines: ETSfree2θ, ETSθ2free, ETSpar2θ, getInitial, L_fun

    for (e, tr, se, s_val) in (
            ("A", "N", "N", 1),
            ("A", "A", "A", 12),
            ("M", "Ad", "M", 12),
            ("A", "A", "A", 52),
        )
        x = [50.0 + 0.15 * t + 8.0 * sin(2π * t / max(s_val, 2)) + 0.5 * cos(1.3 * t) for t in 1:120]
        model = ETSModel(error = e, trend = tr, season = se, s = s_val)
        par0 = getInitial(x, model)
        par = ETSParameter(ETSTuning(0.25, 0.08, 0.12, 0.92), par0.z0)
        u = ETSθ2free(ETSpar2θ(par, model), model)

        loss(uu) = L_fun(x, model, ETSfree2θ(uu, model))
        g_fwd = gradient(loss, AutoForwardDiff(), u)
        g_mc = gradient(loss, AutoMooncake(; config = nothing), u)
        @testset "$e,$tr,$se s=$s_val" begin
            @test all(isfinite, g_fwd)
            @test g_mc ≈ g_fwd rtol = 1.0e-10
        end
    end
end

@testitem "ETS State1D JLArrays GPU-array smoke test" tags = [:models, :ets, :cr, :gpu] begin
    using Adapt: adapt
    using ComposableRecurrences: convert_floats
    using Functors: Functors
    using GPUArrays: GPUArrays
    using JLArrays: JLArray
    using Random: MersenneTwister

    GPUArrays.allowscalar(false)
    try
        for (e, tr, se, s_val) in (
                ("A", "N", "N", 1),
                ("A", "A", "A", 12),
                ("M", "Ad", "M", 12),
            )
            x = Float32[50.0 + 0.15 * t + 8.0 * sin(2π * t / max(s_val, 2)) for t in 1:60]
            model = ETSModel(error = e, trend = tr, season = se, s = s_val)
            par0 = ForecastBaselines.getInitial(Float64.(x), model)
            L0 = Float32(par0.z0.L)
            B0 = Float32(par0.z0.B)
            S0 = Float32.(par0.z0.S)
            α, β, γ, ϕ = 0.25f0, 0.08f0, 0.12f0, 0.92f0

            # Filter on CPU vs JLArray
            r_cpu, H_cpu = ForecastBaselines._ets_filter_recurrence(
                x, model, α, β, γ, ϕ, L0, B0, S0
            )
            y_cpu = r_cpu(; history = H_cpu, stop = length(x))

            r_jl = adapt(JLArray, convert_floats(Float32, r_cpu))
            H_jl = JLArray(H_cpu)
            y_jl = r_jl(; history = H_jl, stop = length(x))
            @testset "filter $e,$tr,$se s=$s_val" begin
                @test y_jl isa JLArray
                @test Array(y_jl) ≈ y_cpu rtol = 1.0f-5
            end

            # Batched trajectories on CPU vs JLArray
            B = 32
            h = 8
            rng = MersenneTwister(7)
            E_cpu = 0.05f0 .* randn(rng, B, h)
            r_sim_cpu, H_sim_cpu = ForecastBaselines._ets_sim_recurrence(
                model, α, β, γ, ϕ, L0, B0, S0, E_cpu
            )
            ys_cpu = r_sim_cpu(; history = H_sim_cpu, stop = h)

            r_sim_jl = adapt(JLArray, convert_floats(Float32, r_sim_cpu))
            ys_jl = r_sim_jl(; history = JLArray(H_sim_cpu), stop = h)
            @testset "sim $e,$tr,$se s=$s_val" begin
                @test ys_jl isa JLArray
                @test Array(ys_jl) ≈ ys_cpu rtol = 1.0f-5
            end
        end
    finally
        GPUArrays.allowscalar(true)
    end
end
