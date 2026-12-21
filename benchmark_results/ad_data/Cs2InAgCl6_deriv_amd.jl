using DFTK
using DftFunctionals
using ForwardDiff
using PseudoPotentialData
using ComponentArrays
using AMDGPU
using AtomsIO
using LinearAlgebra
using Printf # Remove from paper

DFTK.setup_threading()

architecture = DFTK.GPU(ROCArray)

# Parametreize parts of PBE functionals (PBEsol style)
pbe_xc(μ, β) = [
    PbeExchange(ComponentArray(; κ=0.804, μ)),
    PbeCorrelation(ComponentArray(; β, γ=(1 - log(2)) / π^2)),
]

# Reference PBE parameters
β_PBE  = 0.06672455060314922
μ_PBE  = β_PBE * π^2 / 3

# Cs2InAgCl6 conventional cell (40 atoms)
pseudopotentials = PseudoFamily("dojo.nc.sr.pbe.v0_4_1.standard.upf")
system      = load_system("Cs2InAgCl6_conv.cif")
Ecut        = 30.0
kgrid       = (1, 1, 1) # Γ-point only
temperature = 1e-3
tol         = 1e-8

model0  = model_DFT(system; functionals=pbe_xc(μ_PBE, β_PBE), pseudopotentials,
                    smearing=Smearing.Gaussian(), temperature)
a_CIF     = norm(model0.lattice[:, 1])     # CIF cell-vector length a
A0        = model0.lattice ./ a_CIF        # dimensionless cell shape
atoms     = model0.atoms
positions = model0.positions
cubic_lattice(a) = a .* A0

a0_PBE    = 20.217835
a0_PBEsol = 19.807628

function setup_basis(a, functionals)
    model = model_DFT(cubic_lattice(a), atoms, positions;
                      functionals, temperature, smearing=Smearing.Gaussian())
    PlaneWaveBasis(model; Ecut, kgrid, architecture)
end

# Calculates ∂E/∂a0, ∂E/∂μ, ∂E/∂β
function hf_gradient(a, μ, β)
    scfres = self_consistent_field(setup_basis(a, pbe_xc(μ, β)); tol)

    function f(x)                               # x = [a, μ, β]
        basis = setup_basis(x[1], pbe_xc(x[2], x[3]))
        ρ = compute_density(basis, scfres.ψ, scfres.occupation)
        DFTK.energy(basis, scfres.ψ, scfres.occupation;
                    ρ, scfres.eigenvalues, scfres.εF).energies.total
    end
    ForwardDiff.gradient(f, [a, μ, β])
end

# Calculates ∂a0/∂μ and ∂a0/∂β via
# ∂a0/∂x = -(∂^2E/∂a0^2)^-1 * ∂^2E/∂a0∂x
function da0_dparams(a0, μ, β)
    d = ForwardDiff.derivative(a -> hf_gradient(a, μ, β), a0)
    d[2:3] ./ (-d[1])                           # [∂a0/∂μ, ∂a0/∂β]
end

# Derivative of equilibirum lattice constant wrt μ, β PBE parameters

# warm-up (remove from paper)
da_dμ, da_dβ = da0_dparams(a0_PBE, μ_PBE, β_PBE)
DFTK.reset_timer!(DFTK.timer)
@time da_dμ, da_dβ = da0_dparams(a0_PBE, μ_PBE, β_PBE)

# Comparison with PBEsol
μ_PBEsol = 10 / 81
β_PBEsol = 0.046

Δμ = μ_PBEsol - μ_PBE
Δβ = β_PBEsol - β_PBE
a0_pred = a0_PBE + da_dμ*Δμ + da_dβ*Δβ

# Remove from paper
@printf "a0(PBE)          = %.6f bohr\n" a0_PBE
@printf "a0(PBEsol)       = %.6f bohr\n" a0_PBEsol
@printf "Extrapolatied a0 = %.6f bohr\n" a0_pred
@show DFTK.timer
