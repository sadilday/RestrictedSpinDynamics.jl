# Package extension: render a RestrictedSpinDynamics `SpinContract` into QuantumCumulants.jl operators.
# Active only when QuantumCumulants is loaded alongside RSD (a weak dependency), so the base package
# stays lean. The spin-only model renderer (no coil mode), via the generic
# `to_quantumcumulants` function.
module RestrictedSpinDynamicsQuantumCumulantsExt

using RestrictedSpinDynamics
using QuantumCumulants
import RestrictedSpinDynamics: to_quantumcumulants

"""
    to_quantumcumulants(c::SpinContract) -> (; h, H, J, rates, σ)

`N` individual two-level emitters; `H` and collapse operators `J` with `rates`, ready for
`meanfield(ops, H, J; rates = rates)`. Convention: QuantumCumulants uses `1 = ground, 2 = excited`
(opposite RSD, where `|e>` = 1), so `σx = σ21 + σ12`, `σy = i(σ12 - σ21)`, `σz = σ22 - σ11`.
"""
function to_quantumcumulants(c::RestrictedSpinDynamics.SpinContract)
    N = c.N
    N >= 1 || error("to_quantumcumulants: SpinContract needs N >= 1 spins")
    has = [NLevelSpace(Symbol(:spin, k), 2) for k in 1:N]
    h = N == 1 ? has[1] : tensor(has...)
    σ(α, β, k) = N == 1 ? Transition(h, Symbol(:σ, k), α, β) : Transition(h, Symbol(:σ, k), α, β, k)
    axop(ax, k) = ax === :X ? (σ(2, 1, k) + σ(1, 2, k)) :
                  ax === :Y ? (im * (σ(1, 2, k) - σ(2, 1, k))) :
                              (σ(2, 2, k) - σ(1, 1, k))
    function term(t)
        op = t.coeff
        for (k, ax) in t.paulis; op = op * axop(ax, k); end
        return op
    end
    H = sum(term(t) for t in c.hamiltonian)
    J = [sum(term(t) for t in ops) for (ops, _) in c.jumps]
    rates = [float(r) for (_, r) in c.jumps]
    return (; h, H, J, rates, σ)
end

"""
    to_quantumcumulants(c::ModelContract) -> (; h, H, J, rates, a, σ)

Render the CV contract (spins + one coil mode) into QuantumCumulants operators ready for
`meanfield([a, σ...], H, J; rates = rates, order = order)`. Dispatches on `c.mapping::BosonMapping`: `TwoLevel`
is rendered here (two-level spins + explicit coil - coil is Fock subspace 1, spin `k` is subspace `k+1`; `H`
gains `coil_omega·a†a + Σ_k g_k(a† σ_k⁻ + a σ_k⁺)`, `J` gains the coil jump `a` at rate `κ`; `1=ground/2=excited`
convention). The collective-spin bosonizations (`DysonMaleev`/`HolsteinPrimakoff`/`HolsteinPrimakoffTaylor`) are
a DIFFERENT construction (a second Fock mode with the mapping-specific coupling) and error until implemented -
deliberately not silently rendered as `TwoLevel`.
"""
to_quantumcumulants(c::RestrictedSpinDynamics.ModelContract) = _render_qc(c, c.mapping)

_render_qc(::RestrictedSpinDynamics.ModelContract, m::RestrictedSpinDynamics.BosonMapping) = error(
    "to_quantumcumulants(ModelContract): mapping $(nameof(typeof(m))) is not rendered to QuantumCumulants yet; " *
    "only TwoLevel (two-level spins + explicit coil) is implemented. The collective-spin bosonizations are a " *
    "different construction (a second Fock mode with the mapping-specific coupling) and must not be silently " *
    "rendered as TwoLevel.")

function _render_qc(c::RestrictedSpinDynamics.ModelContract, ::RestrictedSpinDynamics.TwoLevel)
    sc = c.spin
    N = sc.N
    N >= 1 || error("to_quantumcumulants: ModelContract needs N >= 1 spins")
    hc = FockSpace(:coil)
    has = [NLevelSpace(Symbol(:spin, k), 2) for k in 1:N]
    h = tensor(hc, has...)                                  # coil = subspace 1, spin k = subspace k+1
    a = Destroy(h, :a, 1)
    σ(α, β, k) = Transition(h, Symbol(:σ, k), α, β, k + 1)
    axop(ax, k) = ax === :X ? (σ(2, 1, k) + σ(1, 2, k)) :
                  ax === :Y ? (im * (σ(1, 2, k) - σ(2, 1, k))) :
                              (σ(2, 2, k) - σ(1, 1, k))
    function term(t)
        op = t.coeff
        for (k, ax) in t.paulis; op = op * axop(ax, k); end
        return op
    end
    H = c.coil_omega * (a' * a)                             # coil term
    for t in sc.hamiltonian; H = H + term(t); end           # spin terms
    for k in 1:N                                            # Tavis-Cummings coupling
        c.coupling[k] == 0 && continue
        H = H + c.coupling[k] * (a' * σ(1, 2, k) + a * σ(2, 1, k))
    end
    Jspin = [sum(term(t) for t in ops) for (ops, _) in sc.jumps]
    J = vcat(Jspin, [a])                                    # coil loss jump
    rates = vcat([float(r) for (_, r) in sc.jumps], [c.cavity_loss])
    return (; h, H, J, rates, a, σ)
end

end # module RestrictedSpinDynamicsQuantumCumulantsExt
