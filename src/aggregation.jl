"""
    aggregate(result::CSDIDResult; type=:simple, alpha=0.05,
              min_event_time=nothing, max_event_time=nothing) -> AggregationResult

Aggregate group-time ATT estimates from a Callaway and Sant'Anna (2021) analysis.

Supports four aggregation types:
- `:simple` — Weighted average of all post-treatment ATT(g,t), weighted by group size.
- `:dynamic` — Average ATT by event time (e = t - g), weighted by group size within each event time.
- `:group` — Average ATT per group over post-treatment periods, with overall weighted summary.
- `:calendar` — Average ATT per calendar time period over active groups, with overall summary.

Standard errors are computed using the delta method (independence approximation):
`SE = sqrt(sum(w_i^2 * SE_i^2))`.

# Arguments
- `result::CSDIDResult`: The group-time ATT estimates from [`att_gt`](@ref).
- `type::Symbol`: Aggregation method (default `:simple`).
- `alpha::Float64`: Significance level for confidence intervals (default `0.05`).
- `min_event_time::Union{Int, Nothing}`: Lower bound on event time (`:dynamic` only).
- `max_event_time::Union{Int, Nothing}`: Upper bound on event time (`:dynamic` only).

# Returns
An [`AggregationResult`](@ref) containing the aggregated estimates.

# Examples
```julia
result = att_gt(data)
agg_simple = aggregate(result)
agg_dynamic = aggregate(result; type=:dynamic, min_event_time=-5, max_event_time=10)
agg_group = aggregate(result; type=:group)
agg_cal = aggregate(result; type=:calendar)
```
"""
function aggregate(result::CSDIDResult;
                   type::Symbol = :simple,
                   alpha::Float64 = 0.05,
                   min_event_time::Union{Int, Nothing} = nothing,
                   max_event_time::Union{Int, Nothing} = nothing)
    # Input validation
    if !(type in (:simple, :dynamic, :group, :calendar))
        throw(ArgumentError("type must be one of: :simple, :dynamic, :group, :calendar"))
    end
    if !(0 < alpha < 1)
        throw(ArgumentError("alpha must be between 0 and 1 (exclusive)"))
    end
    if length(result.results) == 0
        throw(ArgumentError("No ATT(g,t) estimates to aggregate"))
    end

    # Compute critical value
    crit_val = quantile(Normal(), 1 - alpha / 2)

    # Dispatch
    if type == :simple
        return _aggregate_simple(result, alpha, crit_val)
    elseif type == :dynamic
        return _aggregate_dynamic(result, alpha, crit_val, min_event_time, max_event_time)
    elseif type == :group
        return _aggregate_group(result, alpha, crit_val)
    else  # :calendar
        return _aggregate_calendar(result, alpha, crit_val)
    end
end

"""
    _get_post_treatment_mask(result::CSDIDResult) -> BitVector

Return a boolean mask of length `length(result.results)` where element `i` is `true`
iff `result.results[i].time >= result.results[i].group` (post-treatment).
"""
function _get_post_treatment_mask(result::CSDIDResult)
    return BitVector([r.time >= r.group for r in result.results])
end

"""
    _aggregate_simple(result, alpha, crit_val) -> AggregationResult

Simple aggregation: weighted average of all post-treatment ATT(g,t) estimates,
weighted by group size (n_treated).
"""
function _aggregate_simple(result::CSDIDResult, alpha::Float64, crit_val::Float64)
    mask = _get_post_treatment_mask(result)
    post_results = result.results[mask]

    if isempty(post_results)
        throw(ArgumentError("No post-treatment ATT(g,t) estimates to aggregate"))
    end

    # Raw weights = n_treated for each post-treatment pair
    raw_weights = Float64[r.n_treated for r in post_results]
    w = raw_weights ./ sum(raw_weights)

    att_vals = Float64[r.att for r in post_results]
    se_vals = Float64[r.se for r in post_results]

    # Point estimate: weighted average
    att_simple = sum(w .* att_vals)

    # SE: delta method (independence approximation)
    se_simple = sqrt(sum(w .^ 2 .* se_vals .^ 2))

    return AggregationResult(:simple, [0], [att_simple], [se_simple],
                             nothing, nothing, crit_val, alpha)
end

"""
    _aggregate_dynamic(result, alpha, crit_val, min_event_time, max_event_time) -> AggregationResult

Dynamic (event-study) aggregation: average ATT by event time (e = t - g),
weighted by group size within each event time.
"""
function _aggregate_dynamic(result::CSDIDResult, alpha::Float64, crit_val::Float64,
                            min_event_time::Union{Int, Nothing},
                            max_event_time::Union{Int, Nothing})
    # Step 1: Compute event times for all pairs
    event_times = [r.time - r.group for r in result.results]

    # Step 2: Apply event-time filter
    keep = trues(length(result.results))
    if min_event_time !== nothing
        keep .&= (event_times .>= min_event_time)
    end
    if max_event_time !== nothing
        keep .&= (event_times .<= max_event_time)
    end

    filtered_results = result.results[keep]
    filtered_events = event_times[keep]

    if isempty(filtered_results)
        throw(ArgumentError("No ATT(g,t) estimates in the specified event-time range"))
    end

    # Step 3: Collect unique sorted event times
    e_values = sort(unique(filtered_events))

    # Step 4: Aggregate within each event time
    att_vec = Float64[]
    se_vec = Float64[]

    for e in e_values
        # Select pairs with this event time
        e_mask = filtered_events .== e
        e_results = filtered_results[e_mask]

        # Raw weights = n_treated
        raw_weights = Float64[r.n_treated for r in e_results]
        w = raw_weights ./ sum(raw_weights)

        att_vals = Float64[r.att for r in e_results]
        se_vals = Float64[r.se for r in e_results]

        push!(att_vec, sum(w .* att_vals))
        push!(se_vec, sqrt(sum(w .^ 2 .* se_vals .^ 2)))
    end

    return AggregationResult(:dynamic, e_values, att_vec, se_vec,
                             nothing, nothing, crit_val, alpha)
end

"""
    _aggregate_group(result, alpha, crit_val) -> AggregationResult

Group aggregation: average ATT per group over post-treatment periods,
with overall weighted summary.
"""
function _aggregate_group(result::CSDIDResult, alpha::Float64, crit_val::Float64)
    # Step 1: Identify unique groups
    unique_groups = sort(unique(result.groups))

    group_labels = Int[]
    group_atts = Float64[]
    group_ses = Float64[]
    group_n_treated = Int[]

    # Step 2: For each group, compute per-group ATT
    for g in unique_groups
        # Select post-treatment entries for this group
        post_entries = [r for r in result.results if r.group == g && r.time >= g]

        if isempty(post_entries)
            continue  # Skip groups with no post-treatment entries
        end

        T_g = length(post_entries)

        # Per-group ATT: equal weight across time periods
        att_group = sum(r.att for r in post_entries) / T_g

        # Per-group SE: sqrt((1/T_g^2) * sum(SE^2))
        se_group = sqrt(sum(r.se^2 for r in post_entries) / T_g^2)

        push!(group_labels, g)
        push!(group_atts, att_group)
        push!(group_ses, se_group)
        push!(group_n_treated, post_entries[1].n_treated)
    end

    # Step 3: Check we have valid groups
    if isempty(group_labels)
        throw(ArgumentError("No post-treatment estimates for any group"))
    end

    # Step 4: Compute overall weighted average
    raw_weights = Float64.(group_n_treated)
    w = raw_weights ./ sum(raw_weights)

    overall_att = sum(w .* group_atts)
    overall_se = sqrt(sum(w .^ 2 .* group_ses .^ 2))

    return AggregationResult(:group, group_labels, group_atts, group_ses,
                             overall_att, overall_se, crit_val, alpha)
end

"""
    _aggregate_calendar(result, alpha, crit_val) -> AggregationResult

Calendar-time aggregation: average ATT per calendar time period over active groups,
with overall summary.
"""
function _aggregate_calendar(result::CSDIDResult, alpha::Float64, crit_val::Float64)
    # Step 1: Identify post-treatment pairs
    mask = _get_post_treatment_mask(result)
    post_results = result.results[mask]

    if isempty(post_results)
        throw(ArgumentError("No post-treatment ATT(g,t) estimates to aggregate"))
    end

    # Step 2: Collect unique calendar times from post-treatment pairs
    t_values = sort(unique([r.time for r in post_results]))

    cal_times = Int[]
    cal_atts = Float64[]
    cal_ses = Float64[]

    # Step 3: Aggregate within each calendar time
    for t in t_values
        # Select post-treatment pairs at this calendar time
        t_entries = [r for r in post_results if r.time == t]

        if isempty(t_entries)
            continue  # Skip (shouldn't happen since t_values come from post_results)
        end

        # Raw weights = n_treated
        raw_weights = Float64[r.n_treated for r in t_entries]
        w = raw_weights ./ sum(raw_weights)

        att_vals = Float64[r.att for r in t_entries]
        se_vals = Float64[r.se for r in t_entries]

        push!(cal_times, t)
        push!(cal_atts, sum(w .* att_vals))
        push!(cal_ses, sqrt(sum(w .^ 2 .* se_vals .^ 2)))
    end

    # Step 4: Overall (equal weight across calendar times)
    M = length(cal_times)
    overall_att = sum(cal_atts) / M
    overall_se = sqrt(sum(cal_ses .^ 2) / M^2)

    return AggregationResult(:calendar, cal_times, cal_atts, cal_ses,
                             overall_att, overall_se, crit_val, alpha)
end
