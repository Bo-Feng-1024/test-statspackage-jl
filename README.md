# DiffinDiffsCS.jl

A Julia implementation of the Callaway and Sant'Anna (2021) difference-in-differences estimator for staggered treatment adoption designs.

## Installation

```julia
using Pkg
Pkg.add(url="https://github.com/Bo-Feng-1024/test-statspackage-jl")
```

## Usage

```julia
using DiffinDiffsCS
using CSV, DataFrames

# Load balanced panel data with columns: unit, time, group, y
data = CSV.read("panel_data.csv", DataFrame)

# Compute group-time ATT estimates
result = att_gt(data)
```

The `att_gt` function computes ATT(g,t) for all treatment cohorts `g` and time periods `t`, using the never-treated group (group=0) as the comparison group.

### Custom column names

```julia
result = att_gt(data; yname=:outcome, tname=:period, idname=:id, gname=:cohort)
```

## Data Requirements

- **Balanced panel**: Every unit must appear exactly once per time period.
- **Never-treated group**: At least one unit must have `group=0`.
- **Base period**: For each treatment cohort `g`, the period `g-1` must exist in the data.
- **No missing values** in the required columns.

## Method

For each treatment cohort `g` and time period `t`:

```
ATT(g,t) = mean(Y_{i,t} - Y_{i,b} for i in group g)
         - mean(Y_{i,t} - Y_{i,b} for i in group 0)
```

where `b = g - 1` is the base period. Standard errors use the two-sample formula on differenced outcomes.

## Reference

Callaway, B. and Sant'Anna, P.H.C. (2021). "Difference-in-Differences with Multiple Time Periods." *Journal of Econometrics*, 225(2), 200-230.

## License

MIT
