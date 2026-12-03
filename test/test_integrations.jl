@isdefined(_RSD_TESTUTILS) || include("testutils.jl")

using RestrictedSpinDynamics
using Test

@testset "spin_contract (integrations)" begin
    N = 2
    # H = 0.5 σz₁ + 0.3 σx₁σx₂, built as an explicit PauliDict (I=(0,0) X=(1,0) Y=(1,1) Z=(0,1))
    z1 = (UInt64(0), UInt64(1))          # Z on site 1
    xx = (UInt64(0b11), UInt64(0))       # X on sites 1 and 2
    H = PauliDict(z1 => 0.5 + 0im, xx => 0.3 + 0im)
    jumps = [(spin_pm(N, 1, -1), 0.1)]   # σ⁻ on spin 1 -> X and Y single-site terms
    c = spin_contract(N, H, jumps)

    @test c.N == 2
    @test length(c.hamiltonian) == 2
    zt = only(filter(t -> t.paulis == [(1, :Z)], c.hamiltonian))
    @test zt.coeff ≈ 0.5
    xxt = only(filter(t -> t.paulis == [(1, :X), (2, :X)], c.hamiltonian))
    @test xxt.coeff ≈ 0.3

    ops, r = c.jumps[1]
    @test r == 0.1
    @test Set(t.paulis for t in ops) == Set([[(1, :X)], [(1, :Y)]])    # σ⁻ decodes to X, Y

    @test !isempty(sprint(show, c))      # renders without error
end

@testset "ModelContract + BosonMapping axis (CV contract, callable qualified)" begin
    using RestrictedSpinDynamics: model_contract, ModelContract, BosonMapping, TwoLevel, DysonMaleev,
        HolsteinPrimakoff, HolsteinPrimakoffTaylor, holstein_primakoff_taylor, Villain, Schwinger,
        villain, schwinger, _boson_mapping, spinboson_hamiltonian, spinboson_relaxation

    # mapping-axis normalization: Symbol -> BosonMapping type
    @test _boson_mapping(:none) === TwoLevel()
    @test _boson_mapping(:dm) === DysonMaleev()
    @test _boson_mapping(:hp) === HolsteinPrimakoff()
    @test _boson_mapping(:hp_taylor) == HolsteinPrimakoffTaylor(2)
    @test _boson_mapping(:villain) === Villain()
    @test _boson_mapping(:schwinger) == Schwinger(:relaxed)
    @test _boson_mapping(DysonMaleev()) === DysonMaleev()
    @test_throws ArgumentError _boson_mapping(:bogus)
    @test_throws ArgumentError holstein_primakoff_taylor(order = 0)
    @test holstein_primakoff_taylor(order = 3) == HolsteinPrimakoffTaylor(3)   # valid-order constructor path

    # Villain / Schwinger constructors and the Schwinger constraint axis
    @test villain() === Villain()
    @test villain() isa BosonMapping
    @test schwinger() == Schwinger(:relaxed)             # default is the independent (relaxed) node
    @test schwinger(constraint = :exact) == Schwinger(:exact)
    @test_throws ArgumentError schwinger(constraint = :bogus)
    @test model_contract(1, PauliDict(), []; coupling = 0.2, cavity_loss = 0.3,
                         mapping = :villain).mapping === Villain()

    # explicit N-first builder (coupling scalar -> uniform)
    ce = model_contract(2, PauliDict(), []; coil_omega = 1.0, coupling = 0.4, cavity_loss = 0.7, mapping = :dm)
    @test ce.coil_omega == 1.0 && ce.coupling == [0.4, 0.4] && ce.cavity_loss == 0.7
    @test ce.mapping === DysonMaleev()

    # derive-from-RFD round-trip: parse a spinboson model into the neutral pieces
    N = 2
    spin = hamiltonian(zeeman(N, [3.0, -2.0]), jcoupling(N, 1, 2, 5.0))
    H  = spinboson_hamiltonian(N; detuning = 1.5, spin = spin, tc_coupling = 0.3)
    js = spinboson_relaxation(N; cavity_loss = 0.5, spin_decay = 0.1, spin_pump = 2.0, spin_dephasing = 0.05)
    basis = restricted_basis(N, 2; spinboson = true, nmode = 1)
    c = model_contract(basis, H, js)
    @test c.coil_omega ≈ 1.5
    @test c.coupling ≈ [0.3, 0.3]            # tc_coupling round-trips UNIFORM
    @test c.cavity_loss ≈ 0.5
    @test c.mapping === TwoLevel()
    @test c.spin.N == 2
    @test length(c.spin.jumps) == 6          # 2 decay + 2 pump + 2 dephasing
    @test !isempty(c.spin.hamiltonian)       # offsets + J recovered via ladder_to_pauli

    # loud rejects: kerr/squeeze/drive, Dicke, multi-mode, non-cavity boson jumps
    b1 = restricted_basis(1, 2; spinboson = true, nmode = 1)
    @test_throws ArgumentError model_contract(b1, spinboson_hamiltonian(1; squeeze = 0.2), [])
    @test_throws ArgumentError model_contract(b1, spinboson_hamiltonian(1; dicke_coupling = 0.2), [])
    @test_throws ArgumentError model_contract(b1, spinboson_hamiltonian(1; detuning = 1.0),
                                              spinboson_relaxation(1; dephasing = 0.1))   # coil D[a†a], not a
end
