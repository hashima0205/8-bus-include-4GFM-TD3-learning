include("vsm_rollout.jl")
mkpath(joinpath(@__DIR__,"output","mc"))
cd(joinpath(@__DIR__,"output","mc"))
using Random
function main()
    rng=Xoshiro(20261217)
    grid=[(i/1000,j/1000) for j in 2580:2609 for i in 500:25:1000]
    start=time()
    for k in 1:(isempty(ARGS) ? 100 : parse(Int, only(ARGS)))
        jobs=map(grid) do (p,g)
            d=.20+.02randn(rng)
            while !(0<d<1)
                d=.20+.02randn(rng)
            end
            (p,g,1.,20.,g+.005randn(rng),15+10rand(rng),d)
        end
        path="round_$k.csv"
        isfile(path) && continue
        shuffle_order=randperm(Xoshiro(1000+k),630)
        # Compile before starting the parallel loop.
        if k==1
            @assert all(isfinite,episode(.8,2.6,1.,20.,2.6,20.,.2;return_hits=true))
        end
        completed=Threads.Atomic{Int}(0)
        lk=ReentrantLock()
        open(path*".part","w") do io
            println(io,"trial,P,G,B,T,G_actual,G_fault,duration,t_acc,t_dec")
            Threads.@threads :greedy for j in shuffle_order
                args=jobs[j]
                hit=episode(args...;return_hits=true)
                lock(lk) do
                    println(io,k,",",join(args,","),",",join(hit,","))
                    n=Threads.atomic_add!(completed,1)+1
                    if n%100==0 || n==630
                        flush(io)
                        println("round=",k," n=",n," elapsed=",round(time()-start,digits=1));flush(stdout)
                    end
                end
            end
        end
        mv(path*".part",path)
    end
end
main()
