cd(@__DIR__)
mkpath("data")
include("../model/fast/simulation.jl")
BLAS.set_num_threads(1)
const cases=readlines("../model/studies/time_domain/cases.csv")
const cfg=load_config("../model/models/parameters.toml",Dict(zip(split(cases[1],","),split(cases[4],","))))
const initial=vec(readdlm("../model/models/prefault_equilibrium_guess.csv",','))
function series(name,p,g)
 ms=copy(cfg.machines)
 a=copy(STUDY["machines"][1]);a["droop₊Pset"]=p
 ms[1]=GFMModel.Machine(a)
 c=Config(cfg.control,cfg.mp,cfg.taup,cfg.H,cfg.D1,cfg.D2,cfg.wd,ms,cfg.lines,g,1.,20.,1.,1.2)
 pre=make_stage(c,"pre")
 y,e=equilibrium(legacy_to_native(initial,c),pre;tol=1e-8)
 @assert e<1e-8 && maximum(real,spectrum(y,pre))<0
 function row(t,u,s)
  m=measurements(u,s)
  [t;abs.(getproperty.(m,:u));abs.(getproperty.(m,:ig));u[stateindices(:angle)];ms[1].w0.*(1 .+ u[stateindices(:frequency)]);abs(voltages(u,s)[5])]
 end
 open("data/"*name*".csv","w") do f
  println(f,"time_s,",join([string(k,"_",j) for k in ["Vpu","Ipu","delta_rad","omega_rad_s"] for j in BUS],","),",Vpu_5")
  for t in 0.:.01:1.
   println(f,join(row(t,y,pre),","))
  end
  for (stage,t,b,dt) in [("fault",1.,1.2,.000025),("post",1.2,1.3,.000025),("post",1.3,20.,.001)]
   s=make_stage(c,stage)
   sol=solvepart(y,s,t,b;strict=true,step=dt)
   @assert string(sol.retcode)=="Success"
   for (tt,u) in zip(sol.t,sol.u)
    println(f,join(row(tt,u,s),","))
   end
   y=sol.u[end]
  end
 end
end
Threads.@threads for args in [("stable",.5,2.59),("acceleration",.8,2.59),("deceleration",.5,2.6),("both",.8,2.6)]
 series(args...)
end
