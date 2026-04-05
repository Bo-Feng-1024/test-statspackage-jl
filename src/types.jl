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

"""
    AggregationResult

Result container for aggregated ATT estimates from a Callaway and Sant'Anna (2021)
difference-in-differences analysis.

Holds the aggregated point estimates, standard errors, and optionally an overall
weighted summary (for group and calendar-time aggregation).

# Fields
- `type::Symbol`: Aggregation type (`:simple`, `:dynamic`, `:group`, or `:calendar`)
- `egt::Vector{Int}`: Aggregation dimension values (event times, group labels, or calendar times)
- `att::Vector{Float64}`: Aggregated ATT estimates
- `se::Vector{Float64}`: Standard errors (delta method, independence approximation)
- `overall_att::Union{Float64, Nothing}`: Overall scalar summary (group/calendar only)
- `overall_se::Union{Float64, Nothing}`: Overall SE (group/calendar only)
- `crit_val::Float64`: Critical value for pointwise CIs (z_{α/2})
- `alpha::Float64`: Significance level used
"""
struct AggregationResult
    type::Symbol
    egt::Vector{Int}
    att::Vector{Float64}
    se::Vector{Float64}
    overall_att::Union{Float64, Nothing}
    overall_se::Union{Float64, Nothing}
    crit_val::Float64
    alpha::Float64
end

function Base.show(io::IO, r::AggregationResult)
    println(io, "AggregationResult ($(r.type)): $(length(r.att)) estimates")
    println(io, "  Alpha: $(r.alpha), Critical value: $(round(r.crit_val; digits=3))")
    println(io, "  ─────────────────────────────────────────────────")
    for i in eachindex(r.att)
        ci_lo = r.att[i] - r.crit_val * r.se[i]
        ci_hi = r.att[i] + r.crit_val * r.se[i]
        println(io, "  $(r.egt[i]) => ATT=$(round(r.att[i]; digits=4)) ",
                "(SE=$(round(r.se[i]; digits=4)), CI=[$(round(ci_lo; digits=4)), $(round(ci_hi; digits=4))])")
    end
    if r.overall_att !== nothing
        ci_lo = r.overall_att - r.crit_val * r.overall_se
        ci_hi = r.overall_att + r.crit_val * r.overall_se
        println(io, "  ─────────────────────────────────────────────────")
        println(io, "  Overall => ATT=$(round(r.overall_att; digits=4)) ",
                "(SE=$(round(r.overall_se; digits=4)), CI=[$(round(ci_lo; digits=4)), $(round(ci_hi; digits=4))])")
    end
end
