"""
    _validate_panel(data, yname, tname, idname, gname)

Validate that `data` is a properly structured balanced panel dataset suitable
for the Callaway and Sant'Anna (2021) DID estimator.

Throws `ArgumentError` if any validation check fails.
"""
function _validate_panel(data::DataFrame, yname::Symbol, tname::Symbol,
                         idname::Symbol, gname::Symbol)
    # 1. Required columns exist
    required_cols = [yname, tname, idname, gname]
    for col in required_cols
        if !(col in propertynames(data))
            throw(ArgumentError("Required column :$col not found in DataFrame. " *
                                "Available columns: $(propertynames(data))"))
        end
    end

    # 2. No missing values in required columns
    for col in required_cols
        if any(ismissing, data[!, col])
            throw(ArgumentError("Column :$col contains missing values. " *
                                "All required columns must be non-missing."))
        end
    end

    # 3. Numeric outcome
    yt = eltype(data[!, yname])
    # Handle Union{Missing, T} and plain T
    base_type = yt isa Union ? Base.typesplit(yt, Missing) : yt
    if !(base_type <: Real)
        throw(ArgumentError("Outcome column :$yname must be numeric (eltype <: Real), " *
                            "got eltype=$yt"))
    end

    # 4. Never-treated group exists
    groups_in_data = unique(data[!, gname])
    if !(0 in groups_in_data)
        throw(ArgumentError("No never-treated group (group=0) found in column :$gname. " *
                            "At least one unit must have group=0."))
    end

    # 5. At least one treated group
    treated_groups = filter(g -> g > 0, groups_in_data)
    if isempty(treated_groups)
        throw(ArgumentError("No treated groups found (group > 0) in column :$gname. " *
                            "At least one treatment cohort is required."))
    end

    # 6. Balanced panel
    units = unique(data[!, idname])
    times = unique(data[!, tname])
    n_units = length(units)
    n_times = length(times)
    expected_rows = n_units * n_times
    actual_rows = nrow(data)
    if actual_rows != expected_rows
        throw(ArgumentError("Panel is not balanced. Expected $n_units units x $n_times times " *
                            "= $expected_rows rows, but got $actual_rows rows."))
    end

    # 7. Base period exists for all treated groups
    sorted_times = sort(collect(times))
    for g in sort(collect(treated_groups))
        base = g - 1
        if !(base in sorted_times)
            throw(ArgumentError("Base period $(base) (= group $g - 1) " *
                                "not found in time periods: $sorted_times"))
        end
    end

    return nothing
end
