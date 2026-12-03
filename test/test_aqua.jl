# Aqua.jl quality gate - all checks strict. The zero-arg `hamiltonian()` method resolves the variadic-dispatch
# ambiguity and the moment `expect` methods are typed to their own operator dict (no ambiguities). The variadic
# `hamiltonian`/`dissipator` methods over a `where`-parameterized dict take a leading non-vararg arg, so their
# type param is always bound (no unbound args). `test_persistent_tasks` confirms no stray tasks survive load.

using RestrictedSpinDynamics
using Aqua
using Test

@testset "Aqua quality" begin
    Aqua.test_undefined_exports(RestrictedSpinDynamics)
    Aqua.test_stale_deps(RestrictedSpinDynamics)
    Aqua.test_deps_compat(RestrictedSpinDynamics)
    Aqua.test_piracies(RestrictedSpinDynamics)
    Aqua.test_project_extras(RestrictedSpinDynamics)
    Aqua.test_ambiguities(RestrictedSpinDynamics)
    Aqua.test_unbound_args(RestrictedSpinDynamics)
    Aqua.test_persistent_tasks(RestrictedSpinDynamics)
end
