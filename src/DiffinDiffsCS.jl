module DiffinDiffsCS

using Statistics
using CSV
using DataFrames
using Distributions

include("types.jl")
include("utils.jl")
include("att_gt.jl")
include("aggregation.jl")

export att_gt, ATTResult, CSDIDResult, AggregationResult, aggregate

end # module DiffinDiffsCS
