include("vsm_rollout.jl")
mkpath(joinpath(@__DIR__,"output"))
xs=collect(.5:.005:1.)
ys=collect(2.55:.0005:2.605)
data=zeros(27,length(xs)*length(ys))
Threads.@threads for i in eachindex(ys)
 for (j,p) in enumerate(xs)
    ms=copy(cfg.machines)
    a=copy(STUDY["machines"][1])
    a["droop₊Pset"]=p
    ms[1]=GFMModel.Machine(a)
    c=Config(cfg.control,cfg.mp,cfg.taup,cfg.H,cfg.D1,cfg.D2,cfg.wd,ms,cfg.lines,ys[i],1.,20.,1.,1.2)
    s=make_stage(c,"pre")
    y,e=equilibrium(seed,s;tol=1e-8)
    @assert e<=1e-8
    data[:,(i-1)*length(xs)+j]=observation(y,s,0,20,[Inf,Inf])
 end
end
writedlm(joinpath(@__DIR__,"output","states.csv"),data',',')
