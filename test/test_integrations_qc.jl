# Gated QuantumCumulants extension render test. QuantumCumulants is a weak dependency, so `to_quantumcumulants`
# is only a stub until it is loaded; this exercises the real render for BOTH the spin-only `SpinContract` and
# the continuous-variable `ModelContract` (spins + one coil mode), and checks the rendered operators drive
# `meanfield`. Skips cleanly if QuantumCumulants is unavailable (it is a test dep, so Pkg.test always runs it).

using RestrictedSpinDynamics
using Test

const _HAS_QC = try
    @eval using QuantumCumulants
    true
catch
    false
end

@testset "QuantumCumulants extension render" begin
    if !_HAS_QC
        @test_skip "QuantumCumulants not available (weakdep); extension render not exercised"
    else
        N = 2
        H = hamiltonian(zeeman(N, [1.0, 1.0]), jcoupling(N, 1, 2, 5.0))
        jumps = [(spin_pm(N, k, -1), 0.05) for k in 1:N]           # σ⁻ decay on each spin

        @testset "SpinContract -> QC operators + meanfield" begin
            qc = to_quantumcumulants(spin_contract(N, H, jumps))
            @test Set((:h, :H, :J, :rates, :σ)) ⊆ Set(keys(qc))   # expected named-tuple shape
            @test length(qc.J) == N                               # one σ⁻ collapse per spin
            @test length(qc.rates) == N
            eqs = QuantumCumulants.meanfield([qc.σ(2, 1, 1)], qc.H, qc.J; rates = qc.rates)
            @test length(eqs.equations) >= 1                      # the cumulant EOMs build
        end

        @testset "ModelContract (coil mode) -> QC operators + meanfield" begin
            mc = model_contract(N, H, jumps; coil_omega = 0.0, coupling = 0.3, cavity_loss = 1.0)
            qcm = to_quantumcumulants(mc)
            @test haskey(qcm, :a)                                 # the coil annihilation operator is present
            @test length(qcm.J) == N + 1                          # N spin collapses + the appended coil-loss jump
            eqs = QuantumCumulants.meanfield([qcm.a, qcm.σ(2, 1, 1)], qcm.H, qcm.J; rates = qcm.rates)
            @test length(eqs.equations) >= 1                      # coil + spin mean-field equations build
        end

        @testset "unrendered mappings error loudly" begin
            mc = model_contract(N, H, jumps; coupling = 0.3, cavity_loss = 1.0, mapping = HolsteinPrimakoff())
            @test_throws Exception to_quantumcumulants(mc)        # only TwoLevel is rendered; others say so
        end
    end
end
