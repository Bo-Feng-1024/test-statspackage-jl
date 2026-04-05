"""
    att_gt(data::DataFrame; yname::Symbol=:y, tname::Symbol=:time,
           idname::Symbol=:unit, gname::Symbol=:group) -> CSDIDResult

Compute Callaway and Sant'Anna (2021) group-time ATT estimates using the
never-treated group as the comparison group.

For each treatment cohort `g` and time period `t`, the ATT(g,t) is computed as:

    ATT(g,t) = mean(Y_{i,t} - Y_{i,b} for i in group g)
             - mean(Y_{i,t} - Y_{i,b} for i in group 0)

where `b = g - 1` is the base period (one period before treatment onset).

Standard errors are computed using the two-sample formula on differenced outcomes:

    SE(g,t) = sqrt(var(Delta_g) / n_g + var(Delta_0) / n_0)

# Arguments
- `data`: A `DataFrame` with balanced panel data.
- `yname`: Column name for the outcome variable (default `:y`).
- `tname`: Column name for the time period (default `:time`).
- `idname`: Column name for the unit identifier (default `:unit`).
- `gname`: Column name for the group/treatment cohort (default `:group`).
  Units with `group=0` are the never-treated comparison group.

# Returns
A [`CSDIDResult`](@ref) containing all ATT(g,t) estimates with standard errors.

# Examples
```julia
using DiffinDiffsCS, DataFrames, CSV

data = CSV.read("panel_data.csv", DataFrame)
result = att_gt(data)
```
"""
function att_gt(data::DataFrame; yname::Symbol=:y, tname::Symbol=:time,
                idname::Symbol=:unit, gname::Symbol=:group)
    # Step 1: Validate input data
    _validate_panel(data, yname, tname, idname, gname)

    # Step 2: Extract metadata
    all_groups = sort(unique(data[!, gname]))
    groups_treated = filter(g -> g > 0, all_groups)
    times = sort(unique(data[!, tname]))

    # Step 3: Build unit-level lookup via dictionary for O(1) access
    # Map (unit_id, time) -> outcome value
    outcome_lookup = Dict{Tuple{Int,Int},Float64}()
    for row in eachrow(data)
        key = (Int(row[idname]), Int(row[tname]))
        outcome_lookup[key] = Float64(row[yname])
    end

    # Build unit-to-group mapping
    unit_group = Dict{Int,Int}()
    for row in eachrow(data)
        uid = Int(row[idname])
        if !haskey(unit_group, uid)
            unit_group[uid] = Int(row[gname])
        end
    end

    # Partition units by group
    units_by_group = Dict{Int,Vector{Int}}()
    for (uid, g) in unit_group
        if !haskey(units_by_group, g)
            units_by_group[g] = Int[]
        end
        push!(units_by_group[g], uid)
    end

    # Get never-treated units (sorted for reproducibility)
    units_0 = sort(get(units_by_group, 0, Int[]))
    n_0 = length(units_0)

    # Step 4: Compute ATT(g,t) for each treatment cohort and time period
    results = ATTResult[]

    for g in groups_treated
        b = g - 1  # base period

        units_g = sort(get(units_by_group, g, Int[]))
        n_g = length(units_g)

        for t in times
            # Skip the base period itself
            if t == b
                continue
            end

            # Compute differenced outcomes for treated units: Y_{i,t} - Y_{i,b}
            delta_g = Vector{Float64}(undef, n_g)
            for (j, uid) in enumerate(units_g)
                delta_g[j] = outcome_lookup[(uid, t)] - outcome_lookup[(uid, b)]
            end

            # Compute differenced outcomes for comparison (never-treated) units
            delta_0 = Vector{Float64}(undef, n_0)
            for (j, uid) in enumerate(units_0)
                delta_0[j] = outcome_lookup[(uid, t)] - outcome_lookup[(uid, b)]
            end

            # ATT point estimate
            att_val = mean(delta_g) - mean(delta_0)

            # Standard error (two-sample SE on differenced outcomes)
            se_val = sqrt(var(delta_g) / n_g + var(delta_0) / n_0)

            push!(results, ATTResult(g, t, att_val, se_val, n_g, n_0))
        end
    end

    # Step 5: Return result
    return CSDIDResult(results, groups_treated, times)
end
