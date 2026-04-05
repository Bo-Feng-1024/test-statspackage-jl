"""
    ATTResult

Result for a single (g, t) ATT estimate from the Callaway and Sant'Anna (2021)
difference-in-differences estimator.

# Fields
- `group::Int`: Treatment cohort (period of first treatment)
- `time::Int`: Calendar time period
- `att::Float64`: Point estimate of ATT(g,t)
- `se::Float64`: Standard error
- `n_treated::Int`: Number of treated units used
- `n_comparison::Int`: Number of comparison (never-treated) units used
"""
struct ATTResult
    group::Int
    time::Int
    att::Float64
    se::Float64
    n_treated::Int
    n_comparison::Int
end

function Base.show(io::IO, r::ATTResult)
    print(io, "ATT(g=$(r.group), t=$(r.time)) = $(round(r.att; digits=4))",
          " (SE=$(round(r.se; digits=4)), n_treated=$(r.n_treated), n_comp=$(r.n_comparison))")
end

"""
    CSDIDResult

Collection of all ATT(g,t) estimates from a Callaway and Sant'Anna (2021)
difference-in-differences analysis.

# Fields
- `results::Vector{ATTResult}`: All (g,t) estimates
- `groups::Vector{Int}`: Unique treatment cohorts (excluding never-treated group 0)
- `times::Vector{Int}`: Unique time periods
"""
struct CSDIDResult
    results::Vector{ATTResult}
    groups::Vector{Int}
    times::Vector{Int}
end

function Base.show(io::IO, r::CSDIDResult)
    println(io, "CSDIDResult: $(length(r.results)) ATT(g,t) estimates")
    println(io, "  Groups: $(r.groups)")
    println(io, "  Times:  $(r.times)")
    println(io, "  ─────────────────────────────────────────────────────")
    for att in r.results
        println(io, "  ", att)
    end
end
