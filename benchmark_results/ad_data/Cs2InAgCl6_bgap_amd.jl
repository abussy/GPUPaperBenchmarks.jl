using DFTK, PseudoPotentialData, AtomsIO
using AMDGPU
using ForwardDiff, DifferentiationInterface, Optim
DFTK.setup_threading()

architecture = DFTK.GPU(ROCArray)

# Cs2InAgCl6 conventional cell (40 atoms)
pseudopotentials = PseudoFamily("dojo.nc.sr.pbe.v0_4_1.standard.upf")
system = load_system("Cs2InAgCl6_conv.cif")
Ecut = 30.0
@show "Ecut:", Ecut
model0 = model_DFT(system; functionals=PBE(), pseudopotentials,
                   smearing=Smearing.Gaussian(), temperature=1e-3)

function strain_bandgap(η)
    model = Model(model0; lattice=(1 + η) * model0.lattice)
    basis = PlaneWaveBasis(model; Ecut=Ecut, kgrid=(1, 1, 1),
                           architecture)
    scfres = self_consistent_field(basis; tol=1e-8)
    eigenvalues_Γ = scfres.eigenvalues[1]      # the only k-point is Γ
    ε_vbm = maximum(eigenvalues_Γ[eigenvalues_Γ .≤ scfres.εF])
    ε_cbm = minimum(eigenvalues_Γ[eigenvalues_Γ .> scfres.εF])
    # To remove from paper version
    @show "Bandgap: ", ε_cbm - ε_vbm
    @show "Strain: ", η
    GC.gc()
    AMDGPU.reclaim()
    ε_cbm - ε_vbm
end

η0 = [0.0]             # Initialize with zero strain (at equilibrium)
bandgap_target = 0.05  # Target band gap in Hartree
bandgap_loss(η) = (bandgap_target - strain_bandgap(η[1]))^2
# warm-up
res = Optim.optimize(bandgap_loss, η0, BFGS(),
                     Optim.Options(; iterations=0, x_abstol=1.0,
                     show_trace=true);
                     autodiff=AutoForwardDiff())
# Actual run
DFTK.reset_timer!(DFTK.timer)
@time res = Optim.optimize(bandgap_loss, η0, BFGS(),
                     Optim.Options(; iterations=5, x_abstol=1e-3,
                     show_trace=true);
                     autodiff=AutoForwardDiff())
display(res)
println("Optimized design strain η = ", res.minimizer)
@show DFTK.timer
