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

    # =========================================================================
    # Aggregation Function Tests
    # =========================================================================

    # --- Shared test data setup for aggregation tests ---

    # Dataset A: Two-Group Simple Case (reused from existing test)
    data_A = DataFrame(
        unit = repeat(1:4, inner=3),
        time = repeat(1:3, outer=4),
        group = repeat([0, 0, 2, 2], inner=3),
        y = Float64[
            1.0, 2.0, 3.0,
            2.0, 3.0, 4.0,
            1.0, 7.0, 8.0,
            2.0, 8.0, 9.0
        ]
    )
    result_A = att_gt(data_A)

    # Dataset B: Multi-Group Case (reused from existing test)
    n_units_B = 8
    n_times_B = 5
    units_B = repeat(1:n_units_B, inner=n_times_B)
    times_B = repeat(1:n_times_B, outer=n_units_B)
    groups_B = repeat([0, 0, 0, 0, 3, 3, 4, 4], inner=n_times_B)
    y_B = Float64.(times_B)
    for i in eachindex(units_B)
        t = times_B[i]
        g = groups_B[i]
        if g == 3 && t >= 3
            y_B[i] += 10.0
        elseif g == 4 && t >= 4
            y_B[i] += 20.0
        end
    end
    data_B = DataFrame(unit=units_B, time=times_B, group=groups_B, y=y_B)
    result_B = att_gt(data_B)

    @testset "Aggregation: Type and Export Tests (3.1)" begin
        # AggregationResult is a valid type and is exported
        @test AggregationResult isa DataType

        # aggregate is exported and callable
        agg = aggregate(result_A)
        @test agg isa AggregationResult

        # AggregationResult fields are accessible with correct types
        @test agg.type isa Symbol
        @test agg.egt isa Vector{Int}
        @test agg.att isa Vector{Float64}
        @test agg.se isa Vector{Float64}
        @test agg.crit_val isa Float64
        @test agg.alpha isa Float64

        # Show method does not error
        buf = IOBuffer()
        show(buf, agg)
        @test length(String(take!(buf))) > 0

        # Module exports check (7.2)
        @test isdefined(DiffinDiffsCS, :aggregate)
        @test isdefined(DiffinDiffsCS, :AggregationResult)
    end

    @testset "Aggregation: Simple — Dataset A (3.2)" begin
        agg = aggregate(result_A; type=:simple)

        @test agg.type == :simple
        @test agg.egt == [0]

        # Post-treatment pairs: ATT(2,2)=5.0, ATT(2,3)=5.0, both n_treated=2
        # Weights: [0.5, 0.5], ATT = 0.5*5.0 + 0.5*5.0 = 5.0
        @test isapprox(agg.att[1], 5.0; atol=1e-10)

        # SE = sqrt(0.5^2 * 0.0^2 + 0.5^2 * 0.0^2) = 0.0
        @test isapprox(agg.se[1], 0.0; atol=1e-10)

        # Simple aggregation has no overall
        @test agg.overall_att === nothing
        @test agg.overall_se === nothing
    end

    @testset "Aggregation: Simple — Dataset B (3.3)" begin
        agg = aggregate(result_B; type=:simple)

        @test agg.type == :simple

        # Post-treatment pairs: ATT(3,3)=10, ATT(3,4)=10, ATT(3,5)=10, ATT(4,4)=20, ATT(4,5)=20
        # Raw weights all = 2, normalized = [0.2, 0.2, 0.2, 0.2, 0.2]
        # ATT = 0.2*(10+10+10+20+20) = 14.0
        @test isapprox(agg.att[1], 14.0; atol=1e-10)

        # SE = 0.0 (all individual SEs are 0)
        @test isapprox(agg.se[1], 0.0; atol=1e-10)
    end

    @testset "Aggregation: Dynamic — Dataset B (3.4)" begin
        agg = aggregate(result_B; type=:dynamic)

        @test agg.type == :dynamic

        # Expected event times: [-3, -2, 0, 1, 2]
        @test agg.egt == [-3, -2, 0, 1, 2]

        # Expected ATTs per event time:
        # e=-3: ATT(4,1)=0.0 only -> 0.0
        # e=-2: ATT(3,1)=0.0 (n=2), ATT(4,2)=0.0 (n=2) -> 0.0
        # e=0: ATT(3,3)=10.0 (n=2), ATT(4,4)=20.0 (n=2) -> 0.5*10+0.5*20 = 15.0
        # e=1: ATT(3,4)=10.0 (n=2), ATT(4,5)=20.0 (n=2) -> 15.0
        # e=2: ATT(3,5)=10.0 only -> 10.0
        @test isapprox(agg.att[1], 0.0; atol=1e-10)   # e=-3
        @test isapprox(agg.att[2], 0.0; atol=1e-10)   # e=-2
        @test isapprox(agg.att[3], 15.0; atol=1e-10)  # e=0
        @test isapprox(agg.att[4], 15.0; atol=1e-10)  # e=1
        @test isapprox(agg.att[5], 10.0; atol=1e-10)  # e=2

        # All SEs = 0.0
        @test all(isapprox.(agg.se, 0.0; atol=1e-10))

        # Dynamic aggregation has no overall
        @test agg.overall_att === nothing
    end

    @testset "Aggregation: Dynamic with Bounds — Dataset B (3.5)" begin
        agg = aggregate(result_B; type=:dynamic, min_event_time=0, max_event_time=1)

        # Only event times 0 and 1 included
        @test agg.egt == [0, 1]
        @test isapprox(agg.att[1], 15.0; atol=1e-10)  # e=0
        @test isapprox(agg.att[2], 15.0; atol=1e-10)  # e=1
    end

    @testset "Aggregation: Group — Dataset B (3.6)" begin
        agg = aggregate(result_B; type=:group)

        @test agg.type == :group
        @test agg.egt == [3, 4]

        # Group 3: post-treatment t=3,4,5. ATTs=[10,10,10]. Mean=10.0
        @test isapprox(agg.att[1], 10.0; atol=1e-10)
        @test isapprox(agg.se[1], 0.0; atol=1e-10)

        # Group 4: post-treatment t=4,5. ATTs=[20,20]. Mean=20.0
        @test isapprox(agg.att[2], 20.0; atol=1e-10)
        @test isapprox(agg.se[2], 0.0; atol=1e-10)

        # Overall: weights n_3=2, n_4=2 -> [0.5, 0.5]
        # ATT = 0.5*10.0 + 0.5*20.0 = 15.0
        @test agg.overall_att !== nothing
        @test agg.overall_se !== nothing
        @test isapprox(agg.overall_att, 15.0; atol=1e-10)
        @test isapprox(agg.overall_se, 0.0; atol=1e-10)
    end

    @testset "Aggregation: Calendar — Dataset B (3.7)" begin
        agg = aggregate(result_B; type=:calendar)

        @test agg.type == :calendar
        @test agg.egt == [3, 4, 5]

        # t=3: only group 3 (ATT=10.0). ATT_cal(3) = 10.0
        @test isapprox(agg.att[1], 10.0; atol=1e-10)

        # t=4: group 3 (ATT=10, n=2) and group 4 (ATT=20, n=2)
        # weights [0.5, 0.5] -> ATT_cal(4) = 15.0
        @test isapprox(agg.att[2], 15.0; atol=1e-10)

        # t=5: group 3 (ATT=10, n=2) and group 4 (ATT=20, n=2)
        # weights [0.5, 0.5] -> ATT_cal(5) = 15.0
        @test isapprox(agg.att[3], 15.0; atol=1e-10)

        # All SEs = 0.0
        @test all(isapprox.(agg.se, 0.0; atol=1e-10))

        # Overall: equal weight across 3 calendar times
        # ATT = (10.0 + 15.0 + 15.0) / 3 = 40/3 ≈ 13.3333
        @test agg.overall_att !== nothing
        @test agg.overall_se !== nothing
        @test isapprox(agg.overall_att, 40.0/3; atol=1e-8)
        @test isapprox(agg.overall_se, 0.0; atol=1e-10)
    end

    @testset "Aggregation: Simple — Dataset A Trivial (3.8)" begin
        agg = aggregate(result_A; type=:simple)

        # Single group with constant effect 5.0
        @test isapprox(agg.att[1], 5.0; atol=1e-10)
    end

    @testset "Aggregation: Group — Dataset A Single Group (3.9)" begin
        agg = aggregate(result_A; type=:group)

        @test agg.egt == [2]
        @test isapprox(agg.att[1], 5.0; atol=1e-10)

        # Overall = 5.0 (trivially, single group)
        @test agg.overall_att !== nothing
        @test isapprox(agg.overall_att, 5.0; atol=1e-10)
    end

    @testset "Aggregation: Alpha Parameter (3.10)" begin
        # Default alpha=0.05 -> crit_val ≈ 1.9600
        agg_default = aggregate(result_A; type=:simple)
        @test agg_default.alpha == 0.05
        @test isapprox(agg_default.crit_val, 1.9600; atol=0.001)

        # Custom alpha=0.10 -> crit_val ≈ 1.6449
        agg_10 = aggregate(result_A; type=:simple, alpha=0.10)
        @test agg_10.alpha == 0.10
        @test isapprox(agg_10.crit_val, 1.6449; atol=0.001)
    end

    @testset "Aggregation: Edge Cases (4.1–4.6)" begin
        # 4.1: Invalid type
        @test_throws ArgumentError aggregate(result_A; type=:invalid)

        # 4.2: Invalid alpha
        @test_throws ArgumentError aggregate(result_A; type=:simple, alpha=0.0)
        @test_throws ArgumentError aggregate(result_A; type=:simple, alpha=1.0)

        # 4.3: Empty CSDIDResult
        empty_cr = CSDIDResult(ATTResult[], Int[], Int[])
        @test_throws ArgumentError aggregate(empty_cr)

        # 4.4: No post-treatment pairs (all t < g)
        no_post = CSDIDResult(
            [ATTResult(5, 1, 1.0, 0.1, 10, 50),
             ATTResult(5, 2, 0.5, 0.1, 10, 50)],
            [5], [1, 2, 3]
        )
        @test_throws ArgumentError aggregate(no_post; type=:simple)

        # 4.5: Dynamic with no matching event times
        @test_throws ArgumentError aggregate(result_B; type=:dynamic, min_event_time=100, max_event_time=200)

        # 4.6: Single post-treatment pair
        single_cr = CSDIDResult(
            [ATTResult(3, 3, 7.5, 1.2, 10, 50)],
            [3], [1, 2, 3]
        )
        agg_single = aggregate(single_cr; type=:simple)
        @test isapprox(agg_single.att[1], 7.5; atol=1e-10)
        @test isapprox(agg_single.se[1], 1.2; atol=1e-10)
    end

    @testset "Aggregation: Property Invariants (5.1–5.6)" begin
        # 5.1: Weight normalization — constant ATTs yield same constant after aggregation
        # Dataset A: all post-treatment ATTs = 5.0, so simple agg must be 5.0
        agg_51 = aggregate(result_A; type=:simple)
        @test isapprox(agg_51.att[1], 5.0; atol=1e-10)

        # 5.2: Idempotency of single-element aggregation
        single_cr = CSDIDResult(
            [ATTResult(3, 3, 7.5, 1.2, 10, 50)],
            [3], [1, 2, 3]
        )
        agg_52 = aggregate(single_cr; type=:simple)
        @test isapprox(agg_52.att[1], 7.5; atol=1e-10)
        @test isapprox(agg_52.se[1], 1.2; atol=1e-10)

        # 5.3: SE non-negativity — check for all aggregation types on Dataset B
        for agg_type in [:simple, :dynamic, :group, :calendar]
            agg_53 = aggregate(result_B; type=agg_type)
            @test all(agg_53.se .>= 0)
            if agg_53.overall_se !== nothing
                @test agg_53.overall_se >= 0
            end
        end

        # 5.4: Aggregated SE <= max(individual SEs) for Dataset B
        # (All SEs are 0.0 for this dataset, so this holds trivially)
        for agg_type in [:simple, :dynamic, :group, :calendar]
            agg_54 = aggregate(result_B; type=agg_type)
            @test all(agg_54.se .<= 0.0 + 1e-10)
        end

        # 5.5: Overall ATT presence
        agg_simple = aggregate(result_B; type=:simple)
        agg_dynamic = aggregate(result_B; type=:dynamic)
        agg_group = aggregate(result_B; type=:group)
        agg_cal = aggregate(result_B; type=:calendar)

        @test agg_simple.overall_att === nothing
        @test agg_simple.overall_se === nothing
        @test agg_dynamic.overall_att === nothing
        @test agg_dynamic.overall_se === nothing
        @test agg_group.overall_att !== nothing
        @test agg_group.overall_se !== nothing
        @test agg_cal.overall_att !== nothing
        @test agg_cal.overall_se !== nothing

        # 5.6: Dimensional consistency
        for agg_type in [:simple, :dynamic, :group, :calendar]
            agg_56 = aggregate(result_B; type=agg_type)
            @test length(agg_56.egt) == length(agg_56.att) == length(agg_56.se)
        end
    end

    @testset "Aggregation: Cross-Validation Against Python Baseline (6.1–6.2)" begin
        # Load shared test data
        test_data = CSV.read(joinpath(TESTDATA_DIR, "shared_test_data_dgp1.csv"), DataFrame)
        baseline = CSV.read(joinpath(TESTDATA_DIR, "python_att_gt_baseline.csv"), DataFrame)

        # Run Julia ATT(g,t) on shared data
        result_shared = att_gt(test_data)

        # Compute expected aggregation values by hand from the Python baseline
        # Python baseline has 8 ATT(g,t) estimates for groups 3 and 4

        # --- Get n_treated from Julia results for each group ---
        g3_julia = filter(r -> r.group == 3, result_shared.results)
        g4_julia = filter(r -> r.group == 4, result_shared.results)
        n_treated_3 = g3_julia[1].n_treated
        n_treated_4 = g4_julia[1].n_treated

        # --- Read Python baseline values ---
        py = Dict{Tuple{Int,Int},Float64}()
        for row in eachrow(baseline)
            py[(row.group, row.time)] = row.att
        end

        # 6.1: Simple aggregation cross-validation
        # Post-treatment pairs: (3,3), (3,4), (3,5), (4,4), (4,5)
        post_pairs = [(3,3), (3,4), (3,5), (4,4), (4,5)]
        raw_w = [g <= 3 ? n_treated_3 : n_treated_4 for (g,t) in post_pairs]
        total_w = sum(raw_w)
        norm_w = raw_w ./ total_w
        expected_simple_att = sum(norm_w[i] * py[post_pairs[i]] for i in eachindex(post_pairs))

        agg_simple_shared = aggregate(result_shared; type=:simple)
        @test isapprox(agg_simple_shared.att[1], expected_simple_att; atol=0.01)

        # Group aggregation cross-validation
        # Group 3: mean of (3,3), (3,4), (3,5)
        g3_att = (py[(3,3)] + py[(3,4)] + py[(3,5)]) / 3
        # Group 4: mean of (4,4), (4,5)
        g4_att = (py[(4,4)] + py[(4,5)]) / 2
        # Overall: weighted by n_treated
        w_g3 = n_treated_3 / (n_treated_3 + n_treated_4)
        w_g4 = n_treated_4 / (n_treated_3 + n_treated_4)
        expected_group_overall = w_g3 * g3_att + w_g4 * g4_att

        agg_group_shared = aggregate(result_shared; type=:group)
        @test isapprox(agg_group_shared.att[1], g3_att; atol=0.01)
        @test isapprox(agg_group_shared.att[2], g4_att; atol=0.01)
        @test isapprox(agg_group_shared.overall_att, expected_group_overall; atol=0.01)

        # Dynamic aggregation cross-validation
        # Event times: e = t - g
        # (3,1) -> -2, (3,3) -> 0, (3,4) -> 1, (3,5) -> 2
        # (4,1) -> -3, (4,2) -> -2, (4,4) -> 0, (4,5) -> 1
        # e=-3: ATT(4,1) only
        # e=-2: ATT(3,1), ATT(4,2) weighted by n_treated
        # e=0: ATT(3,3), ATT(4,4) weighted by n_treated
        # e=1: ATT(3,4), ATT(4,5) weighted by n_treated
        # e=2: ATT(3,5) only
        expected_dyn = Dict{Int,Float64}()
        expected_dyn[-3] = py[(4,1)]
        expected_dyn[-2] = (n_treated_3 * py[(3,1)] + n_treated_4 * py[(4,2)]) / (n_treated_3 + n_treated_4)
        expected_dyn[0] = (n_treated_3 * py[(3,3)] + n_treated_4 * py[(4,4)]) / (n_treated_3 + n_treated_4)
        expected_dyn[1] = (n_treated_3 * py[(3,4)] + n_treated_4 * py[(4,5)]) / (n_treated_3 + n_treated_4)
        expected_dyn[2] = py[(3,5)]

        agg_dyn_shared = aggregate(result_shared; type=:dynamic)
        for (i, e) in enumerate(agg_dyn_shared.egt)
            @test isapprox(agg_dyn_shared.att[i], expected_dyn[e]; atol=0.01)
        end

        # Calendar aggregation cross-validation
        # Post-treatment only: (3,3), (3,4), (3,5), (4,4), (4,5)
        # t=3: only group 3 -> ATT(3,3)
        # t=4: group 3 + group 4, weighted by n_treated
        # t=5: group 3 + group 4, weighted by n_treated
        expected_cal = Dict{Int,Float64}()
        expected_cal[3] = py[(3,3)]
        expected_cal[4] = (n_treated_3 * py[(3,4)] + n_treated_4 * py[(4,4)]) / (n_treated_3 + n_treated_4)
        expected_cal[5] = (n_treated_3 * py[(3,5)] + n_treated_4 * py[(4,5)]) / (n_treated_3 + n_treated_4)
        expected_cal_overall = (expected_cal[3] + expected_cal[4] + expected_cal[5]) / 3

        agg_cal_shared = aggregate(result_shared; type=:calendar)
        for (i, t) in enumerate(agg_cal_shared.egt)
            @test isapprox(agg_cal_shared.att[i], expected_cal[t]; atol=0.01)
        end
        @test isapprox(agg_cal_shared.overall_att, expected_cal_overall; atol=0.01)

        # 6.2: SE reasonableness check — SEs should be positive and finite
        for agg_type in [:simple, :dynamic, :group, :calendar]
            agg_se_check = aggregate(result_shared; type=agg_type)
            @test all(agg_se_check.se .>= 0)
            @test all(isfinite.(agg_se_check.se))
            if agg_se_check.overall_se !== nothing
                @test agg_se_check.overall_se >= 0
                @test isfinite(agg_se_check.overall_se)
            end
        end
    end

end
