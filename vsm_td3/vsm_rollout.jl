const root = joinpath(@__DIR__,"model")
include(joinpath(root,"fast","simulation.jl"))
BLAS.set_num_threads(1)
const cases = readlines(joinpath(root,"studies/time_domain/cases.csv"))
const cfg = load_config(joinpath(root,"models/parameters.toml"), Dict(zip(split(cases[1],","),split(cases[4],","))))
@assert isapprox(inv(hypot(cfg.lines[2,:]...)),5.03)
const seed = legacy_to_native(vec(readdlm(joinpath(root,"models/prefault_equilibrium_guess.csv"),',')),cfg)
const angles = stateindices(:angle)
const freq = stateindices(:frequency)

function observation(y,s,t,T,hit)
    m = measurements(y,s)
    [y[angles]; y[freq]; getproperty.(m,:pcap); getproperty.(m,:qcap);
     abs.(getproperty.(m,:u)); abs(voltages(y,s)[5]); s.config.machines[1].Pset;
     s.config.G; (T-t)/10; Float64.(hit .<= t); Float64(t>=1)]
end

function episode(p,nominal,b,T,g,fault_g,duration;return_hits=false)
    @assert 0 < duration < 1
    clearing = 1. + duration
    machines = copy(cfg.machines)
    a = copy(STUDY["machines"][1])
    a["droop₊Pset"] = p
    machines[1] = GFMModel.Machine(a)
    config_for(load) = Config(cfg.control,cfg.mp,cfg.taup,cfg.H,cfg.D1,cfg.D2,cfg.wd,
               machines,cfg.lines,load,b,fault_g,1.,clearing)
    c = config_for(g)
    # Forecast observation only. The physical rollout starts at its own equilibrium.
    forecast = make_stage(config_for(nominal),"pre")
    plan,err = equilibrium(seed,forecast;tol=1e-8)
    err<=1e-8 || error("invalid forecast equilibrium")
    pre = make_stage(c,"pre")
    fault = make_stage(c,"fault")
    post = make_stage(c,"post")
    y,e = equilibrium(seed,pre;tol=1e-8)
    e<=1e-8 && maximum(real,spectrum(y,pre))<0 || error("invalid equilibrium")
    z = y[angles]
    hit = [Inf,Inf]
    # Latch threshold hits on accepted internal steps, including during the fault.
    function check(u,t,integrator)
        if isinf(hit[1]) && u[13]-z[1]>=2pi
            hit[1]=t
        end
        if isinf(hit[2]) && min(u[26]-z[2],u[39]-z[3],u[52]-z[4])<=-2pi
            hit[2]=t
        end
        false
    end
    cb=DiscreteCallback(check,identity;save_positions=(false,false))
    rows=[observation(plan,forecast,0,T,hit),observation(y,fault,1,T,hit)]
    for (s,start,stop,ts) in ((fault,1.,clearing,[clearing]),(post,clearing,T,collect(2.:T)))
        sol=solve(ODEProblem(rhs!,y,(start,stop),s),Rodas5P();reltol=1e-9,abstol=1e-11,
                  dtmax=.005,saveat=ts,save_start=false,save_everystep=false,
                  dense=false,callback=cb,maxiters=100000000)
        string(sol.retcode)=="Success" && length(sol.t)==length(ts) || error(string(sol.retcode))
        y=sol.u[end]
        if s===post
            for (t,u) in zip(sol.t,sol.u)
                push!(rows,observation(u,post,t,T,hit))
                maximum(hit)<=t && break
            end
        end
    end
    all(r->length(r)==27 && all(isfinite,r),rows) || error("invalid observations")
    return_hits && return hit
    join([hit;reduce(vcat,rows)],',')
end

if abspath(PROGRAM_FILE) == @__FILE__
for line in eachline(stdin)
    jobs=split(line,';')
    results=Vector{String}(undef,length(jobs))
    Threads.@threads for i in eachindex(jobs)
        results[i]=try
            episode(parse.(Float64,split(jobs[i],','))...)
        catch err
            "ERROR "*replace(sprint(showerror,err),'\n'=>' ')
        end
    end
    foreach(println,results)
    flush(stdout)
end
end
