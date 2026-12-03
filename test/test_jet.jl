# JET static-analysis gate for the v1.0.0 CV / fermion surface. Whole-package `report_package` is noisy on a
# scientific package (generic/dynamic code + external solvers like KrylovKit that are correct at runtime), so
# this gate is TARGETED: `@test_call target_modules=(RestrictedSpinDynamics,)` asserts the new symbolic-algebra
# entry points are free of inference-detectable errors *in our own code* (external-package reports are scoped
# out). The dense-Fock engine entries (steady_state/propagate) wrap KrylovKit and are intentionally not gated
# here - their correctness is covered by the exact cross-check gates in test_fock/test_spinboson.

using RestrictedSpinDynamics
using JET
using Test
using LinearAlgebra: I

const _TM = (RestrictedSpinDynamics,)

@testset "JET: new CV/fermion surface is inference-clean" begin
    @testset "fermionic Jordan-Wigner layer" begin
        Hf = fermion_hamiltonian(4; hoppings = [(i, i + 1, -1.0) for i in 1:3], interactions = [(1, 2, 2.0)])
        @test_call target_modules = _TM jordan_wigner(Hf, 4)
        @test_call target_modules = _TM fermion_hamiltonian(3; hoppings = [(1, 2, 1.0)])
        @test_call target_modules = _TM hopping(2, 1, 2, 1.0)
        @test_call target_modules = _TM density_interaction(2, 1, 2, 4.0)
        @test_call target_modules = _TM fermion_mult(FermionLabel(0, 1), FermionLabel(1, 0), 2)
    end

    @testset "bosonic / spin-boson composers + algebra" begin
        @test_call target_modules = _TM boson_hamiltonian(; detuning = 1.0, drive = 0.3, kerr = 0.1)
        @test_call target_modules = _TM boson_relaxation(; cavity_loss = 1.0, thermal = (1.0, 0.5))
        @test_call target_modules = _TM spinboson_hamiltonian(1; tc_coupling = 0.3, zeeman = 1.0)
        @test_call target_modules = _TM spinboson_relaxation(1; cavity_loss = 1.0, spin_pump = 0.5)
        @test_call target_modules = _TM boson_mult(BosonLabel(1, 0), BosonLabel(0, 1), 1)
        @test_call target_modules = _TM displace(bnumber(1), 0.5 + 0.2im)
        @test_call target_modules = _TM polariton_op(1, 1.0 + 0im, 1.0 + 0im)
    end

    @testset "moment generators + render" begin
        bsb = restricted_basis(1, 2; spinboson = true, nmode = 1)
        Hsb = spinboson_hamiltonian(1; tc_coupling = 0.3)
        @test_call target_modules = _TM spinboson_moment_generator(bsb, Hsb)
        bb = restricted_basis(1, 2; boson = true)
        @test_call target_modules = _TM boson_moment_generator(bb, boson_hamiltonian(; detuning = 1.0))
        s = FockSpinSpace(8, 1)
        @test_call target_modules = _TM dense_operator(Hsb, s)
        @test_call target_modules = _TM dense_operator(bnumber(1), s)
    end

    @testset "CV ModelContract (pure, no QuantumCumulants)" begin
        H = hamiltonian(zeeman(1, [0.0]))
        jumps = [(spin_pm(1, 1, -1), 0.1)]
        @test_call target_modules = _TM model_contract(1, H, jumps; coupling = 0.3, cavity_loss = 1.0)
    end

    @testset "HEOM: one-sided superops + bath + generator assembly" begin
        b = restricted_basis(1, 1)
        Q = spin_op(1, 1, :x)
        @test_call target_modules = _TM left_super(b, Q)
        @test_call target_modules = _TM right_super(b, Q)
        @test_call target_modules = _TM RestrictedSpinDynamics.decompose(LorentzianBath(coupling = 0.3, damping = 1.0))
        @test_call target_modules = _TM RestrictedSpinDynamics.decompose(DrudeLorentzBath(reorganization = 0.2, cutoff = 1.0); beta = 1.0, n_matsubara = 3)
        # the fermionic-bath decompositions (particle/hole exponentials)
        @test_call target_modules = _TM RestrictedSpinDynamics.decompose(FermionicLorentzianBath(coupling = 0.3, frequency = 1.0, damping = 0.8); beta = 1.5, mu = 0.0)
        @test_call target_modules = _TM RestrictedSpinDynamics.decompose(FermionicDrudeBath(coupling = 0.3, level = 0.0, width = 2.0); beta = 1.5, mu = 0.0, n_matsubara = 3)
        # heom_generator (sparse COO assembly + closure) and heom_propagate (expv) follow the precedent of
        # build_liouvillian / the dense-Fock steppers and are left to the exact cross-check gates, not JET.
    end

    @testset "Korringa/Knight + grade-flow + majorization surface" begin
        b = restricted_basis(2, 2)
        @test_call target_modules = _TM korringa_relaxation(2, 1:2, 0.1; T = 300.0)
        @test_call target_modules = _TM korringa_operators(2, 1:2)
        @test_call target_modules = _TM knight(2, 1:2, 3.0)
        @test_call target_modules = _TM electron_bath(coupling = 0.1, cutoff = 1.5)
        c = state(b, polarized(1, :z))
        @test_call target_modules = _TM grade_purity_profile(b, c)
        @test_call target_modules = _TM grade_flow_horizon(b, hamiltonian(jcoupling(2, 1, 2, 5.0)); jumps = decay(2, 1:2, 0.5))
        @test_call target_modules = _TM grade_flow_decompose(Float64[0.5, 0.3, 0.2]; nchannels = 4, Rmax = 3.0)
        @test_call target_modules = _TM minimum_grade(2, hamiltonian(jcoupling(2, 1, 2, 5.0)), (b, c); jumps = decay(2, 1:2, 0.5))
        ρ = Matrix{ComplexF64}(I, 4, 4) / 4
        @test_call target_modules = _TM majorizes(ρ, ρ)
        @test_call target_modules = _TM reachable_expectation_bound(ρ, ρ)
        @test_call target_modules = _TM athermality(ρ, Matrix{ComplexF64}(I, 4, 4), 1.0)
    end
end
