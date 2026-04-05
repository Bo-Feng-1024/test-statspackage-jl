module DiffinDiffsCS

using Statistics
using CSV
using DataFrames
using Distributions

include("types.jl")
include("utils.jl")
include("att_gt.jl")

export att_gt, ATTResult, CSDIDResult

end # module DiffinDiffsCS
