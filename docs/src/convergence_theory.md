# The Convergence Rate

When the cutoff sits below the floor ([The Exactness Condition](@ref)), grade truncation is a
convergence-controlled approximation. Its error is governed by a single block of the generator, the one rung
that carries correlation past the cutoff, and the per-grade decay rate that block sets is a gauge-invariant
structural property, computable before any propagation.

## The Rate as a Generator Property

Grade truncation makes ``\mathcal{L}`` grade-tridiagonal (single-spin terms preserve grade, two-spin couplings
move it by ±1), so the only link across the cutoff is the top grade-raising rung, the block
``\mathcal{Q}\mathcal{L}\mathcal{P}``. A correlation reaching the cutoff either climbs that rung into the
discarded space or is resolved within the retained space, and the fraction of amplitude it loses per grade, the
per-grade convergence factor ``r``, is the branching ratio between the two rates,

```math
r \;\approx\; \frac{\zeta}{1+\zeta}, \qquad
\zeta \;=\; \frac{\sigma_{\max}(\mathcal{Q}\mathcal{L}\mathcal{P})}{\sigma_{\max}\!\big((1-\Pi)\,\mathcal{P}\mathcal{L}\mathcal{P}\big)},
```

the grade-raising ratio, with ``\Pi`` the projector that removes the conserved-generator commutators
``[C,\cdot]`` (gauge fixing, below). Three choices make this law parameter-free (``R^2 \approx 0.6`` across the
ensemble below, with unit coefficient):

- **Spectral norm.** The rate is the dominant singular value ``\sigma_{\max}`` (operator-2 norm), not the
  Frobenius or ``\infty`` norm. It is the norm induced by the Hilbert-Schmidt metric in which truncation error
  is measured, so it is the actual amplitude-transfer rate. The spreading rides the leading singular
  vector of ``\mathcal{Q}\mathcal{L}\mathcal{P}``, a coherent, unequally weighted combination of the
  grade-raising channels.
- **Gauge fixing.** ``\Pi`` projects out the conserved-generator commutators ``[C,\cdot]`` (the common-mode
  ``I_z^{\mathrm{tot}}`` for homonuclear spins, or one conserved ``I_z`` per species for a heteronuclear
  system). The gauged piece is the uniform offset, every site shifted
  equally: the component of the offset vector along the all-ones direction, equivalently the drift
  ``\propto I_z^{\mathrm{tot}}``. That is a global rotation and cannot change convergence, so it must not enter
  ``\zeta``; removing it is the mean-subtraction of the offsets.
- **Field-independence.** ``\zeta`` is one axis. At high field it is the strong-coupling parameter
  ``\sum|J_{ij}|/\Delta\delta`` (coupling over shift dispersion); at zero field ``\sigma((1-\Pi)\mathcal{P}\mathcal{L}\mathcal{P})``
  is carried by the coupling itself and ``\zeta`` is a field-free connectivity number. There is no separate ZULF
  theory of truncation, only ``\zeta`` growing large.

Across a grid of random six-spin systems spanning coupling strength and graph density, the measured ``r``
collapses onto this law (below). Graph density on its own does not predict ``r`` (rank correlation ``0.53``):
connectivity matters only through the coupling it carries, so a dense but weakly coupled cluster, a tight
proton network or an NOE-style dipolar web, behaves like a strongly coupled sparse one.

![The per-grade convergence factor against two predictors, over random six-spin systems.](assets/validation/grade_convergence_predictor.png)

The per-grade factor ``r`` over random six-spin systems, versus total coupling ``\sum|J|`` **(a)** and the
grade-raising ratio ``\zeta`` **(b)**; the law ``r = \zeta/(1+\zeta)`` is dashed.

A single block, ``\mathcal{Q}\mathcal{L}\mathcal{P}``, sets both the exactness and the rate. Where it vanishes
the truncation is exact (``\zeta=0``, ``r=0``); where it is largest, at the isotropic and ZULF limit, ``r``
approaches its ceiling and no low cutoff helps. Exactness is not separate from convergence; it is the
``\zeta=0`` end of the same law.

## Convergent and Semi-Convergent Truncation

Below a low closing grade the failure is qualitative: a cutoff that severs the algebra leaves the generator
returning *identically zero* where the signal is large. Once the kept grades span the algebra the error
converges instead, at a rate ``\zeta`` sets, and the
mechanism of correlation spreading fixes which end of that rate a system lives at. Local coupling carries
correlation only a finite range at a time, so a low cutoff already holds most of the weight and the tail falls
geometrically; a moderately coupled ``N=8`` chain reaches 1% by grade five. Collective coupling, routed through
one shared mode, has no finite spreading range, so correlation fills every grade at once and the series turns
*semi-convergent*: the error oscillates rather than falls, and the cost of chasing it explodes. The remedy is a
different basis, not a deeper cutoff. For the ``N=12`` superradiant burst (`D[J^-]`, the RASER limit), grade-5
truncation spends 239,122 rows to sit 25% off, and grade 7 spends 2.6 million only to reach 8%, worse than
grade 6, while a 455-row permutation-symmetric sector carries it exactly. Collective correlation asks for
symmetry or a cumulant closure.

![Grade convergence in two regimes: a weakly-correlated chain and a collective
burst.](assets/figures/f2_exactness_convergence.png)

Maximum ``\langle\text{spin}\rangle`` error versus grade cutoff for the chain and the collective burst, against
an exact reference.

## The Lowering Rung

The rate so far counts only the raising rung ``\mathcal{Q}\mathcal{L}\mathcal{P}``, the leak out of the retained
space. For a coherent generator that is enough: ``\mathcal{L} = -i[H,\cdot]`` is anti-Hermitian in the
Hilbert-Schmidt metric, so the lowering rung is its adjoint, ``\mathcal{P}\mathcal{L}\mathcal{Q} =
-(\mathcal{Q}\mathcal{L}\mathcal{P})^\dagger``, with the same singular values.

A dissipative generator breaks that symmetry: ``\mathcal{P}\mathcal{L}\mathcal{Q}`` is no longer the adjoint of
``\mathcal{Q}\mathcal{L}\mathcal{P}``, so the lowering rung carries its own scale. Eliminating the discarded
space exactly, rather than setting it to zero, leaves the retained generator with a correction term,

```math
\mathcal{L}_{\mathrm{eff}} = \mathcal{P}\mathcal{L}\mathcal{P}
  - \mathcal{P}\mathcal{L}\mathcal{Q}\,(\mathcal{Q}\mathcal{L}\mathcal{Q})^{-1}\,\mathcal{Q}\mathcal{L}\mathcal{P}.
```

That correction is the Nakajima-Zwanzig self-energy, and its three factors are a round trip: amplitude leaks up
through ``\mathcal{Q}\mathcal{L}\mathcal{P}``, is resolved in the discarded space by
``(\mathcal{Q}\mathcal{L}\mathcal{Q})^{-1}``, and returns through ``\mathcal{P}\mathcal{L}\mathcal{Q}``. Its size
is the product ``\sigma_{\max}(\mathcal{P}\mathcal{L}\mathcal{Q})\,\sigma_{\max}(\mathcal{Q}\mathcal{L}\mathcal{P}) /
\mathrm{gap}(\mathcal{Q}\mathcal{L}\mathcal{Q})``. Relaxation widens that gap, shrinking
``(\mathcal{Q}\mathcal{L}\mathcal{Q})^{-1}``, so less amplitude survives the sojourn to return and corrupt the
retained space. Open systems therefore truncate better than closed ones, and the round trip is the first
correction beyond the one-rung law, the next term in the grade-ladder continued fraction below.

This reduction is realized in the package: [`effective_liouvillian`](@ref) assembles the zero-frequency
``\mathcal{L}_{\mathrm{eff}}`` above, falling back to a Drazin inverse when ``\mathcal{Q}\mathcal{L}\mathcal{Q}``
is singular (the long-lived-singlet case), and [`memory_kernel`](@ref) carries the full non-Markovian envelope
``K(\tau) = \mathcal{P}\mathcal{L}\mathcal{Q}\,e^{\tau \mathcal{Q}\mathcal{L}\mathcal{Q}}\,\mathcal{Q}\mathcal{L}\mathcal{P}``.
The [Nakajima-Zwanzig Formalism](@ref) guide gives the full derivation.

## Connections and Open Directions

The mean correlation order grows linearly, ``\langle k\rangle(t) = \sigma_{\max}(\mathcal{Q}\mathcal{L}\mathcal{P})\,t``, a correlation-order Krylov complexity
([Krylov](@ref ref-liu-krylov-2023)), so grade-truncation convergence is the operator-growth question posed in
correlation-order space. The grade cutoff
plays the role bond dimension plays for matrix-product states: there the truncation is controlled by the
entanglement entropy (``\chi \sim e^{S}``), here by the grade-distribution Shannon entropy
``S_{\mathrm{grade}} = -\sum_k p_k \ln p_k`` (a scalar over the grade populations ``p_k``). Grade truncation is,
in that sense, a renormalization in correlation order, with ``\zeta`` the relevant-to-marginal ratio of the flow.

![The dissipative loss along the operator-growth chain and the resulting saturation of the Krylov
complexity.](assets/figures/operator_growth.png)

The dissipative loss ``d_n`` on the ``n``-th Krylov vector **(a)** and the Krylov complexity ``K(t)`` **(b)**,
from [`lanczos_loss`](@ref) and [`krylov_complexity`](@ref); ``K`` is shown closed (dashed) and under dissipation
of rate ``\gamma``.

The mean-field descriptors work in the statistical limit: for a chaotic system the exact Lanczos coefficients
``b_n`` are discrete and finite-size-erratic at small ``N`` and smooth into a ramp as ``N`` grows, their
relative fluctuation falling with the spin count, so the averaged scale they summarize becomes accurate just
where the system is too large to treat exactly.

![Operator-growth coefficients smoothing from discrete to statistical with system
size.](assets/figures/operator_growth_scaling.png)

Normalized Lanczos coefficients ``b_n`` for a chaotic system at ``N = 5, 6, 7`` **(a)**, and their relative
fluctuation ``\sigma(b_n)/\langle b_n\rangle`` versus spin count **(b)**.

- **The information dimension as an a-priori cutoff.** The effective number of occupied grades is
  ``D = e^{S_{\mathrm{grade}}}``,
  the correlation-order analogue of a bond dimension. [`grade_flow_horizon`](@ref) reads the horizon
  ``R = J/\gamma`` off the generator and [`grade_purity_profile`](@ref) resolves the grade occupation, so ``D``
  and a recommended ``k_{\max}`` follow without a convergence sweep ([`minimum_grade`](@ref) composes this with
  the algebra-closure floor). The exact a-priori ``D``, beyond the mean-field band, is open.
- **Dissipation as a cutoff.** Relaxation damps high-grade coherences (``\sim k\gamma``), so open systems
  truncate better than closed ones, with a finite horizon ``k_\ast \sim v/\gamma`` that
  [`grade_flow_horizon`](@ref) computes directly. The exact dissipative closure is the Nakajima-Zwanzig
  reduction above ([`effective_liouvillian`](@ref), [`memory_kernel`](@ref)); what stays open is the demanding
  regime, the long-lived states (nuclear singlets, hyperpolarization, zero field) where ``k_\ast`` is large.
- **The exact rate.** The branching law is the leading, one-rung term of a grade-ladder continued fraction. The
  Nakajima-Zwanzig self-energy above is its next term, and [`grade_flow_decompose`](@ref) gives the
  Poisson-channel (Matsubara-analogue) decomposition of the grade occupation. A closed-form exact rate and
  state-resolved error bounds are still open; [`grade_tiers`](@ref) reports only a monotone indicator, not a
  bound.
- **A thermodynamic formulation.** The entropy production is nonnegative and the relative entropy
  ``D(\rho(t)\,\|\,\rho_{\mathrm{ss}})`` to the dissipative steady state decreases monotonically
  ([Spohn](@ref ref-spohn-1978)), a c-function descending a non-equilibrium free energy. This is the all-grade
  generalization of the classical polarization-relaxation thermodynamics ([de Groot, Mazur](@ref ref-degroot-mazur),
  Ch. 14): their entropy balance and Debye/Bloch magnetization relaxation are the grade-1 projection, and the
  linear ``\alpha``/``\beta`` internal variables they add to Debye theory become the higher grades, coupled
  nonlinearly through the open moment hierarchy. Whether the steady-state grade distribution is itself a Gibbs
  distribution over an effective grade-energy is open.
