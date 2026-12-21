using CUDA
using PaperBenchmarks
using DFTK
using MPI

# Results to be analyzed, but maybe should pick a bulk material?

ncalcs = 3

# warmup
res = gaas_110_slab(; Ecut=10.0, architecture=DFTK.GPU(CuArray), callback=DFTK.ScfDefaultCallback(),
                      kgrid=(1,1,1), maxiter=3)

# Actual calculation
times = []
for icalc = 1:ncalcs
    stats = @timed gaas_110_slab(; architecture=DFTK.GPU(CuArray), callback=DFTK.ScfDefaultCallback(),
                                   kgrid=(6,6,1), maxiter=10)
    push!(times, stats.time)
end
avg_time = sum(times)/ncalcs
@show "Avg time = ", avg_time


