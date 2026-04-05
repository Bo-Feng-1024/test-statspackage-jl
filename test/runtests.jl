using Test
using DiffinDiffsCS
using CSV
using DataFrames

const TESTDATA_DIR = joinpath(@__DIR__, "data")

@testset "DiffinDiffsCS.jl" begin

    @testset "Type definitions" begin
        # ATTResult construction
        r = ATTResult(3, 1, 1.5, 0.1, 100, 200)
        @test r.group == 3
        @test r.time == 1
        @test r.att == 1.5
        @test r.se == 0.1
        @test r.n_treated == 100
        @test r.n_comparison == 200

        # CSDIDResult construction
        results = [ATTResult(3, 1, 1.5, 0.1, 100, 200),
                   ATTResult(4, 1, 2.0, 0.2, 50, 200)]
        cr = CSDIDResult(results, [3, 4], [1, 2, 3])
        @test length(cr.results) == 2
        @test cr.groups == [3, 4]
        @test cr.times == [1, 2, 3]

        # show methods do not error
        buf = IOBuffer()
        show(buf, r)
        @test length(String(take!(buf))) > 0

        buf = IOBuffer()
        show(buf, cr)
        @test length(String(take!(buf))) > 0
    end

    @testset "Input validation" begin
        # Valid minimal panel
        valid_data = DataFrame(
            unit = repeat(1:4, inner=3),
            time = repeat(1:3, outer=4),
            group = repeat([0, 0, 3, 3], inner=3),
            y = randn(12)
        )

        # Should not throw
        @test att_gt(valid_data) isa CSDIDResult

        # Missing required column
        bad_cols = DataFrame(unit=1:3, time=1:3, group=1:3)
        @test_throws ArgumentError att_gt(bad_cols)

        # No never-treated group
        no_control = DataFrame(
            unit = repeat(1:4, inner=2),
            time = repeat(1:2, outer=4),
            group = repeat([3, 3, 4, 4], inner=2),
            y = randn(8)
        )
        @test_throws ArgumentError att_gt(no_control)

        # No treated group
        no_treated = DataFrame(
            unit = repeat(1:4, inner=2),
            time = repeat(1:2, outer=4),
            group = repeat([0, 0, 0, 0], inner=2),
            y = randn(8)
        )
        @test_throws ArgumentError att_gt(no_treated)

        # Unbalanced panel (unit 1 has only 1 observation)
        unbalanced = DataFrame(
            unit = [1, 2, 2, 3, 3, 3],
            time = [1, 1, 2, 1, 2, 3],
            group = [0, 0, 0, 3, 3, 3],
            y = randn(6)
        )
        @test_throws ArgumentError att_gt(unbalanced)
    end

    @testset "ATT(g,t) computation - simple known case" begin
        # Construct a simple known case:
        # 2 groups: 0 (never-treated, 2 units) and 2 (treated at t=2, 2 units)
        # 3 time periods: 1, 2, 3
        # Base period for g=2: b=1
        # Treatment effect = exactly 5.0 added at t>=2 for group 2
        data = DataFrame(
            unit = repeat(1:4, inner=3),
            time = repeat(1:3, outer=4),
            group = repeat([0, 0, 2, 2], inner=3),
            y = Float64[
                # Unit 1 (group 0): baseline outcomes
                1.0, 2.0, 3.0,
                # Unit 2 (group 0): baseline outcomes
                2.0, 3.0, 4.0,
                # Unit 3 (group 2): same trend as control + 5.0 treatment effect at t>=2
                1.0, 2.0 + 5.0, 3.0 + 5.0,
                # Unit 4 (group 2): same trend as control + 5.0 treatment effect at t>=2
                2.0, 3.0 + 5.0, 4.0 + 5.0
            ]
        )

        result = att_gt(data)
        @test result isa CSDIDResult
        @test length(result.results) == 2  # t=2 and t=3 (skip t=1=base period)
        @test result.groups == [2]
        @test result.times == [1, 2, 3]

        # ATT(g=2, t=2): treatment effect should be 5.0
        att_2_2 = filter(r -> r.group == 2 && r.time == 2, result.results)
        @test length(att_2_2) == 1
        @test isapprox(att_2_2[1].att, 5.0; atol=1e-10)
        @test att_2_2[1].n_treated == 2
        @test att_2_2[1].n_comparison == 2

        # ATT(g=2, t=3): treatment effect should be 5.0
        att_2_3 = filter(r -> r.group == 2 && r.time == 3, result.results)
        @test length(att_2_3) == 1
        @test isapprox(att_2_3[1].att, 5.0; atol=1e-10)
    end

    @testset "Cross-validation against Python baseline" begin
        # Load shared test data
        test_data = CSV.read(joinpath(TESTDATA_DIR, "shared_test_data_dgp1.csv"), DataFrame)
        @test nrow(test_data) == 3000
        @test Set(names(test_data)) == Set(["unit", "time", "group", "y"])

        # Load Python baseline
        baseline = CSV.read(joinpath(TESTDATA_DIR, "python_att_gt_baseline.csv"), DataFrame)
        @test nrow(baseline) == 8

        # Run our implementation
        result = att_gt(test_data)

        # Verify we produce the same number of (g,t) pairs
        @test length(result.results) == 8

        # Cross-check each ATT(g,t) against the Python baseline
        for row in eachrow(baseline)
            g = row.group
            t = row.time
            expected_att = row.att
            expected_se = row.se

            matches = filter(r -> r.group == g && r.time == t, result.results)
            @test length(matches) == 1
            julia_result = matches[1]

            # ATT match within tolerance
            att_diff = abs(julia_result.att - expected_att)
            @test att_diff < 0.01

            # SE should be in reasonable agreement (within 20% or 0.01 absolute)
            se_diff = abs(julia_result.se - expected_se)
            se_reldiff = se_diff / max(expected_se, 1e-10)
            @test (se_diff < 0.01 || se_reldiff < 0.2)
        end
    end

    @testset "Custom column names" begin
        data = DataFrame(
            id = repeat(1:4, inner=3),
            period = repeat(1:3, outer=4),
            cohort = repeat([0, 0, 2, 2], inner=3),
            outcome = Float64[
                1.0, 2.0, 3.0,
                2.0, 3.0, 4.0,
                1.0, 7.0, 8.0,
                2.0, 8.0, 9.0
            ]
        )

        result = att_gt(data; yname=:outcome, tname=:period, idname=:id, gname=:cohort)
        @test result isa CSDIDResult
        @test length(result.results) == 2
    end

    @testset "Multiple treatment cohorts" begin
        # 3 groups: 0 (4 units), 3 (2 units), 4 (2 units)
        # 5 time periods: 1-5
        n_units = 8
        n_times = 5

        units = repeat(1:n_units, inner=n_times)
        times = repeat(1:n_times, outer=n_units)
        groups = repeat([0, 0, 0, 0, 3, 3, 4, 4], inner=n_times)

        # Simple outcomes: y = time for all (no treatment effect for simplicity)
        # Then add treatment effects manually
        y = Float64.(times)
        for i in eachindex(units)
            uid = units[i]
            t = times[i]
            g = groups[i]
            if g == 3 && t >= 3
                y[i] += 10.0  # treatment effect of 10 for group 3
            elseif g == 4 && t >= 4
                y[i] += 20.0  # treatment effect of 20 for group 4
            end
        end

        data = DataFrame(unit=units, time=times, group=groups, y=y)
        result = att_gt(data)

        @test Set(result.groups) == Set([3, 4])
        @test result.times == [1, 2, 3, 4, 5]

        # Group 3: base period = 2, computed for t=1,3,4,5 (skip t=2)
        g3_results = filter(r -> r.group == 3, result.results)
        @test length(g3_results) == 4

        # ATT(g=3, t=3) should be 10.0
        att_3_3 = filter(r -> r.group == 3 && r.time == 3, result.results)
        @test isapprox(att_3_3[1].att, 10.0; atol=1e-10)

        # ATT(g=3, t=1) should be 0.0 (pre-treatment)
        att_3_1 = filter(r -> r.group == 3 && r.time == 1, result.results)
        @test isapprox(att_3_1[1].att, 0.0; atol=1e-10)

        # Group 4: base period = 3, computed for t=1,2,4,5 (skip t=3)
        g4_results = filter(r -> r.group == 4, result.results)
        @test length(g4_results) == 4

        # ATT(g=4, t=4) should be 20.0
        att_4_4 = filter(r -> r.group == 4 && r.time == 4, result.results)
        @test isapprox(att_4_4[1].att, 20.0; atol=1e-10)

        # ATT(g=4, t=1) should be 0.0 (pre-treatment)
        att_4_1 = filter(r -> r.group == 4 && r.time == 1, result.results)
        @test isapprox(att_4_1[1].att, 0.0; atol=1e-10)
    end

    @testset "Edge case: base period check" begin
        # Group 1 with time starting at 1 means base period = 0, which doesn't exist
        bad_base = DataFrame(
            unit = repeat(1:4, inner=3),
            time = repeat(1:3, outer=4),
            group = repeat([0, 0, 1, 1], inner=3),
            y = randn(12)
        )
        @test_throws ArgumentError att_gt(bad_base)
    end

end
