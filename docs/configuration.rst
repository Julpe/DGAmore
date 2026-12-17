Configuration
=============

Run parameters are specified through a YAML configuration file. You can either create a new file or modify the
default one, ``dga_config.yaml``, which is shipped with the repository. Its default entries are chosen to be
sensible for typical use cases, so whenever a parameter is unclear the default can usually be kept; the only
exceptions are the input file paths, which always have to be set explicitly.

Individual settings within a section, or even whole sections, may be omitted, in which case DGAmore falls back to
the predefined defaults listed below alongside the variable type the code expects. The order of the sections in the
file does not matter for parsing; the sections are discussed here in the order in which they appear in the default
``dga_config.yaml``.

A key left empty (``output_path:``) or an empty section is treated as not set and takes the default. A boolean
setting takes ``True``/``False`` or one of ``yes``/``no``, ``on``/``off`` (in any case). A value that cannot be
converted to the expected type, such as a number with a fractional part for an integer setting, stops the run with an
error naming the key. Sections and keys that DGAmore does not know are ignored with a warning in the log, which
catches typos and outdated entries.

Matsubara frequencies
---------------------

The first section governs the frequency box sizes used throughout the calculation.

.. code-block:: yaml

   box_sizes:
     niw_core: -1 # int
     niv_core: -1 # int
     niv_shell: 0 # int
     use_shell_sde: False # bool

The "core" region defines the frequency box on which the Bethe-Salpeter and Schwinger-Dyson equations are solved
explicitly, while the "shell" region sets the size of the asymptotic tails used for the vertex reconstruction
through the U-range method. Here ``niw_core`` is the number of positive bosonic Matsubara frequencies and
``niv_core`` the number of positive fermionic ones, so that the objects carry ``2 * niw_core + 1`` bosonic and
``2 * niv_core`` fermionic frequencies in total. Setting either core size to ``-1`` instructs the code to take the
full number of positive frequencies available from the DMFT calculation; if a smaller box is requested, the DMFT
vertices are cut down to the specified size. Setting ``niv_shell`` to ``-1`` takes the largest shell the
one-particle DMFT box admits, ``niv_dmft - niv_core - niw_core``, since the bubble on the full box reads the
Green's function up to ``niv_full + niw_core``; a larger ``niv_shell`` is clamped to that value.

By default the non-local Schwinger-Dyson equation yields the self-energy on the core box only, and the frequencies
beyond it carry the DMFT self-energy. With ``use_shell_sde`` the equation also runs over the shell, ``niv_core`` to
``niv_full``, under the same assumption the shell correction of the susceptibilities makes there: the local
irreducible vertex is the bare interaction, :math:`\Gamma_{r} = U_{r}`, so the auxiliary three-leg vertex is one,
:math:`\gamma^{*}_{r} = 1`. The channel kernel then reduces to
:math:`-\mathcal{U}^{\mathbf{q}}_{r}\chi^{\mathrm{phys};\mathrm{q}}_{r}\mathcal{U}^{\mathbf{q}}_{r}` and the
double-counting kernel to the shell column of the padded local full vertex,
:math:`F_{r}^{\nu'\nu_{\mathrm{s}}} = \gamma^{*}_{r}(\nu')\,W_{r}` with :math:`W_{r} = U_{r} - U_{r}\chi_{r}U_{r}`;
neither depends on the shell frequency. The local self-energy takes the same unit three-leg vertex on the shell, so
the noise-removal term :math:`\Sigma_{\mathrm{DMFT}} - \Sigma_{\mathrm{loc}}` there restores the local part of what
the bosonic box cuts off. The DMFT self-energy starts at ``niv_full``.
The self-consistency stores and mixes the self-energy on the whole ``niv_full`` box, and the
self-energy kernel grows by the factor ``niv_full / niv_core``. The local part must run with the switch on, since it
writes the shell column into ``f_dc_loc``. A non-local step with the switch and a vertex without that column stops
with an error. Without a shell the frequency range stays unchanged.

The shell SDE does not support Jacobian tracking or exact Jacobian calculations. When ``use_shell_sde`` is enabled,
both ``stabilization.use_jacobian_stabilization`` and ``stabilization.use_exact_jacobian`` must be ``False``.
The configuration check rejects either conflict even when ``niv_shell`` is zero.

Lattice and symmetries
-----------------------

The next section describes the Hamiltonian and the lattice symmetries of the system.

.. code-block:: yaml

   lattice:
     symmetries: "auto"            # str | list[str]
     type: "from_wannier90"        # str
     hr_input: "/path/to/file"     # str | list[float]
     interaction_type: "from_dmft" # str
     interaction_input: ""         # str
     nk: [ 16, 16, 1 ]             # list[int]

The ``symmetries`` field controls how the irreducible Brillouin zone is built. Entering ``auto`` enables the
automatic symmetry discovery, which probes a large number of combined momentum and orbital transformations,
constructs the irreducible zone together with its map onto the full zone, and always yields the smallest possible
number of irreducible momenta; it is the preferred choice. Alternatively, one of the predefined symmetry sets, such
as ``two_dimensional_square`` or ``three_dimensional_cubic``, can be supplied, or a list of individual symmetries
can be passed explicitly. The supported single operations are ``x-inv``, ``y-inv`` and ``z-inv`` (inverting the
respective momentum component), ``x-y-sym``, ``x-z-sym`` and ``y-z-sym`` (exchanging two components), and
``x-y-inv`` (inverting both in-plane components at once). Passing
``[ "x-inv", "y-inv", "z-inv", "x-y-sym", "x-z-sym", "y-z-sym" ]`` is, for instance, equivalent to
``three_dimensional_cubic``. The predefined and individual operations always act on the primitive reciprocal
lattice axes, so they map the grids incorrectly when not every calculated orbital shares the requested symmetry, or
when the primitive reciprocal lattice vectors are not orthogonal; the automatic discovery is free of both
limitations because it inspects the Hamiltonian directly.

The ``type`` field selects the form in which the kinetic part of the Hamiltonian is provided. With
``from_wannier90`` the ``hr_input`` field points to a real-space Hamiltonian file holding the hopping elements,
whereas ``from_wannierHK`` expects a file giving the Hamiltonian directly in momentum space. The third option,
``t_tp_tpp``, is available for single-band input only and reads a list of three floating-point values for the
nearest, next-nearest and third-nearest neighbor hoppings from ``hr_input``, for example ``[1.0, -0.25, 0.12]``.

Because DGAmore supports multi-orbital calculations with non-local interactions, an interaction type and input must
be specified as well. With ``from_dmft`` the interaction values are read from the DMFT input once per inequivalent
atom, and every atom gets its own Kanamori block on its own orbitals: the intra-orbital Hubbard :math:`U` on every
orbital, the inter-orbital density-density :math:`V` and Hund's :math:`J` on the orbital pairs of that atom, which
a single band does not have, so there the block reduces to the plain Hubbard :math:`U`. Orbitals of different atoms
are left uncoupled, since what connects them is the non-local :math:`V^{\mathbf{q}}` and not the local tensor. The
``interaction_input`` field is ignored. Choosing ``custom`` instead
reads the interaction from the file referenced in ``interaction_input``, which is structured like a real-space
Hamiltonian file but with four orbital indices instead of two and may also encode non-local interactions.
``custom`` is the only value that selects the file; anything else, empty or misspelled entries included, falls back
to ``from_dmft`` with a warning in the log.

The custom interaction file follows the layout of a ``wannier_hr.dat`` file without its leading comment line (no
comments or empty lines anywhere): the first line gives the number of orbitals, the second the number of lattice
vectors (including ``0 0 0``), the third lists one weight per lattice vector in the order the vectors first appear
(each vector's contribution to :math:`V^{\mathbf{q}}` is divided by its weight, the wannier90 degeneracy convention;
``R`` and ``-R`` both have to be listed; a tensor violating the pair-exchange or reality symmetry of a real Coulomb
interaction is rejected), and every further line holds one tensor element as ``Rx Ry Rz o1 o2 o3 o4 Re Im`` with
1-based orbital indices (the imaginary part is ignored). Energies are in the unit of the Wannier Hamiltonian and the
lattice vectors in its lattice-vector basis, so the two files have to match. Rows with ``R = 0`` form the local
:math:`U`, all other rows the non-local :math:`V^{\mathbf{q}} = \sum_{\mathbf{R} \neq 0}
e^{i\mathbf{q}\cdot\mathbf{R}} V(\mathbf{R})`. The orbital slots of the **file** follow the w2dynamics convention
:math:`C_{ijkl}` (pairs :math:`(i,k)` and :math:`(j,l)`): the intra-orbital :math:`U` sits at ``a a a a``, the
inter-orbital density-density :math:`U'` at ``a b a b``, Hund's :math:`J` at ``a b b a`` and the pair hopping at
``a a b b``; a density-density interaction between orbital ``a`` at the origin and orbital ``b`` at ``R`` therefore
goes to ``a b a b`` as well, the orientation of a hopping row ``R m n``, which couples ``m`` at the origin to ``n`` at
``R``. Internally the tensor is stored in the layout of the equations,
:math:`U_{1234} c^{\dagger}_1 c_2 c^{\dagger}_3 c_4` (:math:`U'` at ``a a b b``): the reader swaps the middle two
orbital indices, so file and equations never need to be reconciled by hand. The example below describes two orbitals
with :math:`U = 3.2` eV, :math:`J = 0.4` eV and :math:`U' = U - 2J`, plus a density-density tail :math:`V(\mathbf{R}) =
0.4\,\mathrm{eV}/|\mathbf{R}|` on the square lattice up to the next-nearest neighbors. The numbers are illustrative
only and do not describe a real material; they serve to show the file layout and the index convention:

.. literalinclude:: u_matrix.dat
   :caption: ``u_matrix.dat``

With uncorrelated orbitals in the Hamiltonian (see :ref:`uncorrelated-orbitals`), the interaction file describes the
correlated orbitals alone. Its orbital indices count only the correlated orbitals, 1, 2, ..., atom by atom in the
order of ``ineq_ordering`` and within an atom in the order of the Hamiltonian, skipping every uncorrelated orbital, and
its first line gives the number of correlated orbitals. The uncorrelated orbitals take no entry, local or non-local.
For example, with ``ineq_ordering: [1, 2]``, one correlated and two uncorrelated orbitals on atom 1 and three
correlated and one uncorrelated orbital on atom 2, the Hamiltonian orbitals are ordered d p p d d d p; its correlated
orbitals 1, 4, 5 and 6 are the interaction indices 1, 2, 3 and 4, and the file starts with ``4``.

Finally, ``nk`` sets the size of the momentum grid, which is shared by the one-particle quantities and the
ladder (the q-grid always equals the k-grid).

Self-consistency
----------------

This section controls the self-consistency cycle.

.. code-block:: yaml

   self_consistency:
     max_iter: 20                  # int
     epsilon: 1e-4                 # float
     mixing: 0.2                   # float
     mixing_strategy: "linear"     # str
     mixing_history_length: 3      # int
     previous_sc_path: ""          # str
     use_interpolated_sigma: False # bool
     save_sigma_iterates: True     # bool

The ``max_iter`` field puts an upper limit on the number of iterations; if the self-energy has not converged by
then, the loop stops and the program exits. The non-local self-energy is written to the output folder for every
iteration. Convergence itself is judged by ``epsilon`` through three relative residuals of the Schwinger-Dyson
iteration, each taken over the full momentum grid, all orbital combinations and the positive fermionic frequencies of
the iterated box (core plus shell with ``use_shell_sde``, core otherwise). The log reports all three residuals.
The *step* residual measures the norm of the change between consecutive mixed self-energies divided by the norm
of the previous one. The *proposal step* residual compares consecutive un-mixed proposals in the same way.
The *map* residual compares the proposal with the iterate it was computed from.
The real and the imaginary part are measured separately, each
against its own norm, and the larger of the two is the residual. All three must fall below ``epsilon``, and the
chemical potential must also settle, changing by less than a small temperature-dependent threshold between
iterations. With ``use_jacobian_stabilization`` on, the step residual of a damped step is rescaled to the configured
``mixing`` and the tracker can ask for a minimum number of iterations before the verdict (see the
:ref:`stabilization section <stabilization>`).

The ``mixing`` parameter is a floating-point number between zero and one that sets the weight of the new self-energy
in the update. With ``use_jacobian_stabilization`` on (see the :ref:`stabilization section <stabilization>`) it
remains the ceiling of every damped step on the directions the tracker does not certify and of the accelerated
steps, while a certified direction takes a step of its own that is capped at one rather than at ``mixing``, so a
certified flat direction may step further than the configured value. The accompanying ``mixing_strategy`` selects
between ``linear``, ``pulay`` and ``anderson`` mixing; the latter two build a secant model from the last
``mixing_history_length`` pairs of an iterate and the un-mixed self-energy the Schwinger-Dyson map produced from it,
collected in memory as the run iterates, and mix linearly for the first ``mixing_history_length`` iterations while
those pairs accumulate. The ``previous_sc_path`` field points to
the folder (``LDGA_...``) of an earlier, possibly unconverged, self-consistency run: the code then resumes from the
last iteration found in its ``Sigma_Iterates`` subfolder (or in the run folder itself for older runs), or from its
final ``sigma_dga.npy`` with the iteration count restarting at 1 if it kept no iterates, and from its chemical
potential, and continues converging. With ``use_jacobian_stabilization`` on, every iteration also writes
the core window of the un-mixed proposal (``sigma_dga_proposal_iteration_<i>.npy``) next to the mixed self-energy.
The resumed run
rebuilds the accelerated-mixing history from scratch, mixing linearly for the first ``mixing_history_length``
iterations: the previous run's pairs sample a different map, and seeding a secant model with them lets the fit cancel
the new residual and stall at the old solution. Enabling ``use_interpolated_sigma`` makes the cycle start from the
interpolated self-energy of the previous run, with the interpolation itself configured in the
:ref:`self-energy interpolation section <self-energy-interpolation>`. Setting ``save_sigma_iterates`` to ``False``
saves disk space: during the loop only the files of the last ``mixing_history_length + 1`` iterations stay in
``Sigma_Iterates``, and once the final self-energy is written to ``sigma_dga.npy`` after the loop, the iterates and
the emptied subfolder are deleted; a resumed run then reads ``sigma_dga.npy``.

.. _stabilization:

Stabilization
-------------

This section collects the convergence-stabilization options of the self-consistency cycle. How the three techniques
work, what they have in common and when to reach for which is discussed on the :doc:`cooldown` page.

.. code-block:: yaml

   stabilization:
     use_lambda_correction: False      # bool
     use_chi_phys_restriction: False   # bool
     use_lambda_annealing: False       # bool
     use_jacobian_stabilization: False # bool
     use_exact_jacobian: False         # bool

Setting ``use_lambda_correction`` to ``True`` applies the lambda correction to the physical susceptibilities
in every iteration of the cycle. The correction is dispatched by the band count (and the choice is logged), and
both branches take their scheme from the ``type`` field of the
:ref:`lambda correction section <lambda-correction>`. Single-band data uses the scalar Moriya correction. The Moriya
lambda correction has formally only been derived for single-band models; for multi-band data the code therefore
applies the similar, heuristic scheme described below purely to stabilize convergence. In both cases the correction
acts as a
*releasing scaffold*: the loop converges at a relaxed
(tenfold) threshold with the correction on, then automatically disables it, resets the mixing history and converges
the *uncorrected* self-consistent solution to the full ``epsilon``, so the corrected susceptibilities never enter
the final result. It is independent of the one-shot ``perform_lambda_correction`` of the
:ref:`lambda correction section <lambda-correction>`, which takes precedence when both are enabled.

The per-iteration single-band search differs from the one-shot one: it scans the sum rule upward from the static
divergence bound, so that the corrected susceptibility stays positive at :math:`\omega = 0`, and solves at its first
sign change, the root the one-shot Newton iteration walks towards from that bound. The one-shot correction is
unchanged by this. The reason is described on the :doc:`cooldown` page.

The multi-band scheme mimics the scalar correction without being derived from it: instead of one scalar per channel
it calibrates a full :math:`n_{\mathrm{o}}^2 \times n_{\mathrm{o}}^2` real-symmetric mass matrix
:math:`\Lambda_{\mathrm{r}}` per channel (both density and magnetic), added to the compound inverse susceptibility
so that the momentum- and frequency-summed corrected susceptibility matches the local (impurity) sum rule component
by component. The number
of conditions matches the number of parameters exactly, so the calibration is a well-posed matrix root problem; it
runs in double precision. The magnetic mass is solved by a damped Newton iteration that keeps the static
susceptibility positive definite, where the map is strictly monotone and the root unique. The density mass keeps the
static inertia of the uncorrected density susceptibility instead (the number of its negative static eigenvalues at
every momentum), starts from zero mass and is continued to the root by pseudo-arclength continuation, since there the
map can fold. The momentum sum is taken over the *full* Brillouin zone rather than by weighting the irreducible-zone
value with its multiplicity, because symmetry-related momenta carry orbitally-rotated susceptibility matrices that only
combine correctly once the star is summed explicitly. The solve sums the star group by group on the irreducible
wedge: the momenta that share one orbital rotation share one inversion, and every block is cut to the on-site pairs of
all atoms together, the only ones the mass fills. Only the non-negative bosonic frequencies are summed, since the
susceptibility at :math:`-\omega` is the Hermitian conjugate of the one at :math:`\omega`. Every MPI rank sums its own
momenta of each evaluation, and rank 0 runs the iteration on the reduced sums. Inside the self-consistency cycle a mass
whose kept static inertia is positive definite (always the magnetic one) starts from the previous iteration's root,
which is the same root because it is unique; any other is continued from zero mass in every iteration. The self-energy
kernel and the Eliashberg vertex take the mass as a frequency-constant shift of the irreducible vertex,
:math:`\Gamma_{\mathrm{r}} \to \Gamma_{\mathrm{r}} + \Lambda_{\mathrm{r}}`, whose ladder has exactly the corrected
susceptibility. For a single band the matrix sum rule collapses to the scalar one, so the mass and the corrected
susceptibility equal those of the ordinary lambda correction. The single-band code keeps the ordinary form, though:
its kernel reads the corrected susceptibility but keeps the three-leg vertex of the uncorrected ladder, so its
self-energy is not the one of the shifted vertex.

The option ``use_chi_phys_restriction`` regularizes the physical
susceptibilities with the two bounds a bosonic susceptibility obeys, per momentum: at the static frequency the
eigenvalues of the Hermitian part of the inverse susceptibility are floored (a negative eigenvalue of the inverse
marks a crossed pole of the Bethe-Salpeter equation), at half the smallest one of the healthy static blocks of that
channel, so a crossed mode is pinned at twice the largest healthy static susceptibility; and at every finite
frequency the eigenvalues of the Hermitian and of the skew-Hermitian part of the susceptibility are clipped into
[-c, c], with c the largest static eigenvalue at that momentum (a larger value marks a pole at that frequency, e.g.
the first-frequency density pole the static bound cannot see). Blocks within both bounds, including legitimately
negative off-diagonal matrix elements and the small negative values of the frequency-box truncation, pass through bit
for bit. This stabilizes cycles that would otherwise converge onto an unphysical branch, but the floored blocks are a
regularization rather than physics, so once the self-energy converges with this option enabled and iterations
remain, the option is switched off automatically and the cycle continues until convergence is reached again or
``max_iter`` is hit. The restricted phase only serves as a scaffold for the unrestricted one, so it is converged to
a relaxed threshold of ten times ``epsilon``; at the release the mixing history is reset (the accelerated schemes
must not extrapolate across the discontinuity) and the unrestricted phase then converges to the full ``epsilon``.
The log reports the number of restricted eigenvalues per iteration - releasing is only promising once that count has
decayed to zero - and the minimum static eigenvalue of every channel's susceptibility, which certifies whether the
final state is physical. Combining ``use_chi_phys_restriction`` with the lambda correction is not recommended (the lambda
correction would calibrate its sum rule on eigenvalue-floored susceptibilities); if both are enabled, the lambda
correction takes precedence and ``use_chi_phys_restriction`` is disabled automatically with a warning.

Setting ``use_lambda_annealing`` to ``True`` protects the cycle with the *lambda-annealing scaffold*: a bosonic
mass :math:`\lambda` is added to the inverse physical susceptibility of every channel, which damps the
susceptibility and keeps the Bethe-Salpeter pole at bay - a sum-rule-free alternative to the lambda
correction. A single *shared* mass is used for all channels (they are coupled through the self-energy,
so per-channel masses would chase each other to unphysical values); it is sized automatically from the worst
channel's static (:math:`\omega=0`) gap, raised toward its target with damping so it tracks the self-energy's own
relaxation, and clamped at a ceiling past which the pole is too deep for the scaffold (the log then advises a warmer
start). The mass is never chosen by the user: a healthy susceptibility leaves the scaffold inert, and the mass is
halved between converged phases and re-armed automatically if a pole reopens mid-run. Phases converge at ten times ``epsilon``; only a converged phase with **all masses at exactly zero**
counts as the final result, so the returned self-energy is always pure self-consistency - the scaffold merely
guides the iteration there. If the pure phase cannot converge, the run stops at ``max_iter`` with the honest
verdict that no stable physical fixed point was found. It is mutually exclusive with the other
susceptibility-reshaping options - the lambda correction and ``use_chi_phys_restriction`` (the sum rule must not be
calibrated on mass-shifted susceptibilities, and the two scaffolds would fight); if combined, a lambda correction
or ``use_chi_phys_restriction`` takes precedence and the annealing scaffold is disabled with a warning.

Setting ``use_jacobian_stabilization`` to ``True`` turns on :mod:`dgamore.jacobian_stabilization`: the cycle tracks the
leading eigenvalues of the Jacobian of the self-energy map from its own (iterate, proposal) history at no extra proposal
evaluation (a secant Rayleigh-Ritz estimate, refreshed every iteration), and stabilizes the physical fixed point by
flipping the sign of the damping on the certified unstable eigendirections - the modified iteration of arXiv:2606.04936,
Eqs. 25-26, built on Phys. Rev. Lett. doi:10.1103/zjy7-4jqd - reflecting the proposal residual on the unstable subspace
before the configured mixing (linear, Pulay or Anderson) acts on it, and overwriting the certified directions of a
damped step afterwards with the step their own eigenvalues allow. The cycle also lowers the mixing parameter to the
largest value the measured spectrum allows (arXiv:2606.04936 Eq. 13, whose safety factor ``c`` in ``(0, 1)`` widens the
basin as it shrinks and is taken at the vertex of the stability parabola, arXiv:2609.11405 App. F), never above
``self_consistency.mixing`` and never below a floor of 0.01 (a warning says when the spectrum asks for less), on every
damped step (linear mixing, and the warm-up and fallbacks of the accelerated schemes); a certified mode whose real part
lies inside its undecidable band on the unstable side enters that bound with the band in place of its real part, the
two departures from Eq. 13. An accelerated step keeps its configured parameter, because a whole-spectrum bound
describes the damped Picard iteration and not the damping of a quasi-Newton step. That scalar governs only the
directions the estimate does not certify: each certified direction of a damped step is damped instead by the amount
its own eigenvalue allows (Eq. 27 of arXiv:2606.04936 and Eq. 21 of arXiv:2609.11405, capped at one as Eq. 27 is,
though Eq. 21 is not, rather than at ``mixing``, and taken with the reversed sign where the direction is flipped), so a
stiff certified mode is damped hard while a flat one advances its whole
residual in a single step, whatever the damping did to it. The per-direction damping gave no speed-up for the parquet
iteration of the earlier paper and looked less stable there than uniform damping, while the later one finds it helps
TRILEX and SBE and that uniform mixing is more stable for MBE, which it attributes to MBE being affected by vertex
divergences the way the parquet iteration is; ladder DGA iterates the self-energy alone but sits close to those
divergences on the beta ladder, so its benefit here is a hypothesis for the ladder to confirm rather than a settled
result. An accelerated Pulay or Anderson step keeps the step it computed on the reflected map, since its secant model of
the certified span is built from the same secants that certified it; only while a reflection is installed is an
accelerated step whose component on the reflected subspace points against the flipped damped step replaced by the
stabilized damped step, with a warning, since a quasi-Newton step can converge to any fixed point, the unphysical one
included. A certified unstable direction is flipped on the
iteration that certifies it, since the tracker updates on that iteration's pair before the step; one whose flip is not
acted on, held off for three updates after a growth release or with its reflection refused, is no part of that map and
keeps the mixing's step, and a certified direction whose negative real part lies inside its
undecidable band, whose sign is not resolved, takes the damping of the damped step in the map, in the map of a carried
or exact-check set as well. Without ``use_exact_jacobian`` a certified value whose modulus exceeds 5, a secant across a
near-singular stretch of the map, is no flip unless it jumps through a pole, is reproduced, certified unstable on
seven consecutive informative iterations with the values of the first and the last, whose secant windows share no
increment, within their summed undecidable bands, or lies in the reflection in force; until then it binds the damping
and takes the damping of the damped step in the map. Where two certified
directions of opposite sign lie too close for any bounded map to reverse one and fix the other, no per-direction damping
is built at all and the log says so. The per-direction damping is rebuilt on every iteration that certifies a direction,
with or without a flip, keeping a stiff mode whose damping bound waits for its second certification in it while the
estimate still sees that mode, and otherwise stays in force: it ends when the residual grows on three consecutive
iterations,
which releases it and holds it off for three further informative iterations (an iteration frozen below the noise floor
does not count) before the estimate may install it again, when the calm release of the reflection beside it drops it
until the next certifying iteration, or when a scaffold pauses the flips. A reflection, the tracker's own or a carried
one, is released by the calm release once a certified stable mode lies inside it on three consecutive updates, the mark
of a wrong flip, and by the same growth of the residual; a correct flip whose direction has contracted out of the
estimate stays in force. The certified span is taken out of the damped
step along the oblique spectral projector onto it, so a direction the estimate does not certify keeps exactly the step
the mixing gave it; where the certified and the uncertified subspace are too close to separate that way, the orthogonal
projector is used instead and the log records it. The estimate needs three recorded pairs, so the first steps of a cold
run are taken at the configured ``mixing`` with nothing measured yet; a run started from a predecessor with the flag on
carries that predecessor's spectrum in (``jacobian.npz`` in its run folder) and starts with its flips (without
``use_exact_jacobian`` none on an estimated value past the modulus 5 the predecessor did not flip itself) and with the
damping bound that spectrum allows (the damping the predecessor ended with is a record and is not read back), see the
:ref:`cooldown procedure <cooldown-jacobian>`. A direction is also flipped ahead of its crossing, when three
consecutive estimates extrapolate its real part across the boundary beyond their error bar or when its eigenvalue has
just passed through a pole, and a carried direction when its values at the two preceding rungs extrapolate across it
in :math:`\beta`; both predictions are module constants of :mod:`dgamore.jacobian_stabilization`, not YAML options.
The tracker follows at most six directions (the secant window it
estimates from), so it addresses an instability carried by a few unstable modes; a post-divergence instability whose
unstable directions form a band growing with the grid size (arXiv:2606.04936, appendix D.1) is beyond its reach, and
a full window whose directions are all certified and flipped is warned about once per run. Since the damped steps run at
the lowered damping and are shorter by that ratio, the step residual of a damped step is multiplied by
``mixing / p_eff`` before it is compared with ``epsilon``, so the verdict means the same distance from the fixed point
as without the flag, and the pure fixed point is not declared before the minimum number of iterations the certified
modes outside their undecidable band ask for (arXiv:2609.11405 App. G4, capped at 15000 and by ``max_iter``) has
passed since the run's start.
The tracker records the core window alone, so with a non-zero :math:`V^{\mathbf{q}}`, whose Hartree-Fock offset of the
self-energy's shell the loop recomputes from every iterate's occupations, the measured spectrum leaves out that
feedback and the loop warns about it once, before its first iteration. It
composes with the three susceptibility-reshaping scaffolds above: monitoring runs throughout, flips are paused while a
scaffold is active (the scaffolded map is not the physical map) and resume after its release. It is not compatible with
a one-shot run, i.e. ``max_iter: 1`` or the one-shot ``perform_lambda_correction`` of the :ref:`lambda correction
section <lambda-correction>` (a single iteration has no history): ``use_jacobian_stabilization`` is then disabled
automatically with a warning, and ``use_exact_jacobian`` with it.
A run whose certified spectrum holds no unstable direction never flips, but it does not proceed as it would with the
flag off: from the first iteration that certifies a direction, every certified direction takes the step its own
eigenvalue allows on each damped step, a certified overshoot mode lowers the damping of those steps once a second
certification confirms it, and the
convergence verdict reads those steps at the configured mixing and waits for the minimum iteration count, so the
iterates differ from the flag-off run from that iteration on. Beyond the Rayleigh-Ritz estimate per iteration on
rank 0, what the flag buys is a run whose start sits near a direction the map has already turned unstable, typically
after a large step in temperature or interaction.

Setting ``use_exact_jacobian`` to ``True`` as well (see :mod:`dgamore.sigma_jacobian`) uses the exact Jacobian of the
loop's self-energy map, the chemical-potential and occupation updates included, in two places. Inside the loop, a short
exact Arnoldi of at most ten Jacobian-vector products runs before the step of an iteration whose estimate keeps seeing a
least-stable mode below the storage band without certifying it (at most five times per run, plus up to five checks
that certify their lead pair and find every certified pair above its undecidable band,
:math:`\mathrm{Re}\,\lambda_\Pi > \max(10^{-2}, \mathrm{res})`), and before the first step
of a run started from an exact spectrum, on the near-unstable modes that spectrum carries; the pairs it certifies act at
once, as a carried set does. Once the run reaches the pure fixed point, the six eigenpairs with the smallest real part
of :math:`\lambda_\Pi` (the largest real part of the Jacobian's eigenvalues) and the six with the largest modulus are
computed, which replace the tracker's certified spectrum in ``jacobian.npz`` for the next run of a ladder, with the
vectors of every mode whose real part lies below one; a reflected flip none of them matches stays in the file beside
them. With the blocks of products the memory autodetection allows (``blocks of <b>`` in its log line), one block
search finds both sets at once on block products, each block costing about one Bethe-Salpeter pass per channel, and
gives up after 150 blocks; its first block holds the run's least-stable and stiffest certified directions beside a fixed
random vector. With one-column products ARPACK runs the two searches one after the other, up to about 300
Jacobian-vector products of one to two proposals each; both start from one vector that holds those directions, so the
second search reuses the products of the first one's opening Arnoldi factorization (41 products) instead of
recomputing them. A warning flags the case where every pair the search for the smallest real part of :math:`\lambda_\Pi`
returns is unstable, since the Jacobian may then have more unstable directions, and an unstable exact mode the
reflection in force does not hold, which the run reached by another route than the damped iteration. Both uses are exact
for :math:`V = 0` (the :math:`V^{\mathbf{q}}` Hartree-Fock offset of the self-energy's shell is held; the loop's warning
about a non-zero :math:`V^{\mathbf{q}}` then names the exact Jacobian too) and while the fit windows of the
high-frequency moment :math:`\Sigma_\infty`, which is held as well, lie beyond the core window, which the operator
checks with a warning. The flag is disabled with a warning without ``use_jacobian_stabilization`` or when its memory
estimate does not fit the job; a run that stops at ``max_iter`` or in a scaffolded phase skips the end-of-run
evaluation.

.. _lambda-correction:

Lambda correction
------------------

This section controls the one-shot lambda correction.

.. code-block:: yaml

   lambda_correction:
     perform_lambda_correction: False # bool
     type: "spch"                     # str

When ``perform_lambda_correction`` is ``True``, the code performs a one-shot DΓA with lambda correction:
``max_iter`` is overridden to 1 and ``mixing`` to 1.0, and the correction is applied once, dispatched by the band
count exactly like ``stabilization.use_lambda_correction`` (over which it takes precedence when both are enabled);
recall that for multi-band data this is the heuristic stabilization scheme of the
:ref:`stabilization section <stabilization>`, not a derived lambda correction.
The ``type`` field selects the correction scheme for any number of bands: ``spch`` corrects both the density and the
magnetic susceptibility, each against its own local sum rule, whereas ``sp`` corrects only the magnetic one, against
the sum rule of both channels together, and leaves the density susceptibility as the ladder gives it. For several
bands the ``spch`` density mass keeps the static inertia of the uncorrected density susceptibility rather than making
it positive (see the :ref:`stabilization section <stabilization>`). The multi-band correction returns a mass only at a
root of its sum rule: if its solve ends without one, the run stops with ``Multi-orbital lambda correction did not
converge`` instead of applying the unconverged mass (see :ref:`the cooldown chapter <cooldown>`).

.. _misc:

FLEX and RPA
------------

This section replaces the ladder of the non-local step by one of two bare-vertex modes, particle-hole FLEX or the
multi-orbital random phase approximation (RPA). The two exclude each other.

.. code-block:: yaml

   misc:
     do_flex: False # bool
     do_rpa: False # bool

Both take the local irreducible vertex as the bare interaction, :math:`\Gamma_{r} = U_{r}`. No auxiliary
susceptibility and no three-leg vertex are calculated: the three-leg vertex is one, and the physical susceptibility is
the RPA susceptibility of the bubble,

.. math:: \chi^{\mathrm{q}}_{r} = \chi^{\mathrm{q}}_{0} \big(1 + (U_{r} + V^{\mathbf{q}}_{r})
   \chi^{\mathrm{q}}_{0}\big)^{-1}, \qquad
   \chi^{\mathrm{q}}_{0} = \frac{1}{\beta^2} \sum_{\nu} \chi^{\mathrm{q}\nu}_{0}.

The bubble is summed over all fermionic frequencies: over the box of :math:`n` = ``niv_core + niv_shell`` positive
and as many negative frequencies, plus the analytic sum beyond it to the leading order :math:`G \simeq 1/\imath\nu` of
the Green's function (:func:`~dgamore.sde_kernels.create_bubble_tail`). Without that tail the bubble falls short by
about :math:`\beta / (2\pi^2 n)` on the diagonal of its compound-index matrix, which keeps every susceptibility away
from its Stoner pole, most at low temperature. The tail is of second order for bosonic frequencies well inside the
box; towards its edge the left-out frequencies reach :math:`\nu \approx \omega`, where :math:`G(\nu - \omega)` is far
from its asymptote, and the error stays of first order, so ``niv_core + niv_shell`` should be about twice
``niw_core`` or more. The ladder's shell correction keeps the box sum.

The kernel of each channel reduces to :math:`-\mathcal{U}^{\mathbf{q}}_{r} \chi^{\mathrm{q}}_{r}
\mathcal{U}^{\mathbf{q}}_{r}`, no noise-removal term :math:`\Sigma_{\mathrm{DMFT}} - \Sigma_{\mathrm{loc}}` is added,
and the pairing vertex of each channel is :math:`F^{\mathrm{q}}_{r} = \mathcal{U}^{\mathbf{q}}_{r} -
\mathcal{U}^{\mathbf{q}}_{r} \chi^{\mathrm{q}}_{r} \mathcal{U}^{\mathbf{q}}_{r}`. The local Schwinger-Dyson step still
runs and writes its local self-energy as a diagnostic. ``use_exact_jacobian`` linearizes the ladder map and is
disabled with a warning. Every iteration logs the static Stoner factor of each channel, the largest eigenvalue of
:math:`-(U_{r} + V^{\mathbf{q}}_{r}) \chi^{(\mathbf{q},\omega=0)}_{0}`. Where it reaches 1 and no lambda correction,
restriction or annealing moves the pole, the RPA susceptibility is past its pole, and a warning says that the
self-energy and the pairing vertices built from it are unphysical.

**FLEX** (``do_flex``). The magnetic kernel enters three times, its longitudinal and both transverse spin components,
and the double-counting kernel of the Schwinger-Dyson equation subtracts the bare vertex
:math:`\tfrac12(U_{\mathrm{d}} + 3U_{\mathrm{m}})` instead of the local one, so the second-order diagram is counted
once. The density and magnetic kernels then form the particle-hole fluctuation-exchange (FLEX) self-energy, without
the particle-particle T-matrix; since the self-consistent loop rebuilds the bubble from the dressed Green's function, a
self-consistent run is particle-hole FLEX started from DMFT. The lambda correction, the restriction and the annealing of
the :ref:`stabilization section <stabilization>` act on the RPA susceptibility as on the ladder one, the lambda
correction with the local susceptibilities of the local step. At couplings typical of DΓA the magnetic RPA
susceptibility can lie beyond its Stoner pole, where only a lambda correction makes it physical. The pairing vertices
are combined into the singlet and triplet vertex like the ladder vertex, with the bare up-down interaction counted once
in place of the local diagrams; for one band these are the spin-fluctuation interactions
:math:`U + \tfrac32 U^2 \chi_{\mathrm{m}} - \tfrac12 U^2 \chi_{\mathrm{d}}` (singlet) and
:math:`-\tfrac12 U^2 (\chi_{\mathrm{m}} + \chi_{\mathrm{d}})` (triplet).

**RPA** (``do_rpa``). The multi-orbital random phase approximation of spin-fluctuation pairing used for multi-orbital
materials (e.g. Graser et al., New J. Phys. 11, 025016 (2009)): the channel interactions, the kernels and the pairing
vertices of FLEX, evaluated on the non-interacting (DFT) lattice. The run starts from a zero self-energy at the
chemical potential at which the non-interacting lattice holds the DMFT filling, from the Fermi sum of the band
energies. With ``max_iter`` 1 it is the one-shot RPA: the pairing vertices carry the longitudinal and both transverse
spin fluctuations of the non-interacting bubble, for one band the singlet and triplet interactions above, the kernels
give the one-shot FLEX self-energy of the non-interacting Green's function, which is written to ``sigma_dga.npy`` and
dresses ``giwk_dga.npy``, and the Eliashberg bubble takes the non-interacting Green's function. With ``max_iter`` above
1 the self-energy is fed back with the configured mixing and the run is self-consistent RPA, particle-hole FLEX from
the non-interacting lattice; the Eliashberg bubble then takes the converged Green's function. In both the self-energy
carries no DMFT part: beyond the core box it is the Hartree-Fock term of the current occupations and the
:math:`1/\imath\nu` tail of the kernels, the coefficient their contraction approaches at large :math:`\nu`. The
bare-vertex modes take :math:`H(\mathbf{k})` as the non-interacting lattice and add the full Hartree-Fock term, like a
DMFT input without double counting. ``previous_sc_path`` is ignored, and a lambda correction, the restriction or the
annealing stop the run with an error, since each reshapes the RPA susceptibility (the lambda corrections with the local
DMFT susceptibility). At couplings typical of DΓA the RPA susceptibility lies beyond its Stoner pole, which is why RPA
studies take a smaller interaction.

DMFT input
----------

This section specifies the DMFT result files and the structure of the vertex.

.. code-block:: yaml

   dmft_input:
     type: "w2dyn"             # str
     input_path: "./"          # str
     fname_1p: "1p-data.hdf5"  # str
     fname_2p: "g4iw_sym.hdf5" # str
     symmetrize_orbitals: []   # list[int] | list[list[int]]
     n_ineq: 1                 # int
     ineq_ordering: [ 1 ]      # list[int]

Currently only w2dynamics output is supported, though support for further DMFT solvers is planned. The result files
are expected in the folder given by ``input_path``, with ``fname_1p`` and ``fname_2p`` naming the one- and
two-particle results. The two-particle Green's function is always symmetrized under the exchange of its two
fermionic frequencies :math:`(\nu, \nu')` on load, averaging :math:`G_{1234}(\nu, \nu', \omega)` with its
time-reversal partner :math:`G_{4321}(\nu', \nu, \omega)`. This requires real hoppings;
with complex hoppings the averaging changes the input. The same symmetry lets the double-counting kernel of the
Schwinger-Dyson equation read its summed (second) frequency argument off the stored first axis of the local vertex.
That kernel subtracts the local part of the transversal ladder term, :math:`\tfrac12(F_{\mathrm{d}} + 3F_{\mathrm{m}})`
(see :func:`dgamore.local_sde.double_counting_vertex`), paired with the density form of the local equation.

The ``symmetrize_orbitals`` field allows the local DMFT quantities, namely the self-energy and the one- and
two-particle Green's functions, to be symmetrized over orbitals, which is well defined because these quantities are
purely local. For the three orbitals of a material such as :math:`\mathrm{SrVO}_3`, entering ``[1, 2, 3]``
symmetrizes all three with respect to one another. Subsets and multiple subsets are equally possible: for a
four-orbital case in which orbitals one and three as well as orbitals two and four are locally equivalent, one
enters ``[[1, 3], [2, 4]]``.

The last two settings were introduced for multi-layered materials such as :math:`\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7`.
There the DΓA calculation uses a four-orbital model, while at the DMFT level the symmetry of the system lets one
treat pairs of orbitals as equivalent atoms, producing two-orbital DMFT quantities that must be mapped back onto the
full four-band orbital-diagonal space. The ``n_ineq`` field gives the number of inequivalent atoms treated in DMFT
(one for :math:`\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7`), and ``ineq_ordering`` specifies how these are distributed
across the orbital-diagonal entries of the Hamiltonian; setting it to ``[1, 1]`` correctly populates the four-orbital
space by repeating the first atom's data. The entries may be ordered arbitrarily or repeated to suit different
layered geometries, as long as the total number of orbitals they represent (correlated and uncorrelated ones
together, see below) matches the number of bands in the Hamiltonian input.

.. _uncorrelated-orbitals:

Uncorrelated orbitals
^^^^^^^^^^^^^^^^^^^^^

A Hamiltonian may hold non-interacting orbitals next to the correlated ones, for example the two oxygen
:math:`p` orbitals of the three-band Emery model beside its copper :math:`d_{x^2-y^2}` orbital. Nothing has to be
configured: the number of such orbitals of every inequivalent atom is read from the w2dynamics input
(``atoms.<i>.np``), and the Hamiltonian is expected in the w2dynamics layout, every atom of ``ineq_ordering``
holding its correlated (:math:`d`) orbitals followed by its uncorrelated (:math:`p`) ones. A Hamiltonian whose
orbital count differs from that of its atoms is refused at startup.

Because the interaction acts on the correlated orbitals only, the local vertex and the full vertex have correlated
legs only, so the Bethe-Salpeter and Schwinger-Dyson equations, the lambda correction and the Eliashberg equation
are solved for the correlated orbitals alone, exactly. The uncorrelated orbitals enter the lattice Dyson equation,
whose correlated block of the inverse over every orbital is the Green's function the ladder uses, the filling and
chemical potential (which count every electron), the occupation and the kinetic energy. Orbitals with an interaction
(``Udp``, ``Upp``, ``Jdp``, ``Jpp``, ``Vpp``, ``Uppod``, ``Jppod`` non-zero) and a double counting outside the
correlated orbitals are not supported and refused at startup.

With ``symmetries: "auto"`` the operations are discovered on the correlated block of the powers of the Hamiltonian,
so the full point group is found even where the uncorrelated orbitals sit off the unit-cell origin (in the
cell-periodic Wannier gauge the mirrors of the Emery model act on its :math:`p` orbitals with momentum-dependent
phases), and every discovered operation is checked exactly against the Hamiltonian before it is used. The predefined
and individual symmetries act on the correlated orbitals. All written quantities, the Green's functions and the
spectral functions included, hold the correlated orbitals; the spectral functions are continued in the eigenbasis of
the correlated block of the Hamiltonian.

Eliashberg equation
-------------------

Superconducting properties are obtained by solving the linearized Eliashberg equation, configured here.

.. code-block:: yaml

   eliashberg:
     perform_eliashberg: False            # bool
     save_pairing_vertex: False           # bool
     save_fq: False                       # bool
     n_eig: 4                             # int
     epsilon: 1e-6                        # float
     symmetry: "random"                   # str
     symmetrize_degenerate_gaps: True     # bool
     resolve_degenerate_multiplets: False # bool
     resolve_parity_sectors: True         # bool
     subfolder_name: "Eliashberg"         # str

The equation is solved only when ``perform_eliashberg`` is ``True``. Enabling ``save_pairing_vertex`` or ``save_fq``
writes the pairing vertex or the full ladder vertex on the irreducible Brillouin zone to the output folder. With
``save_fq`` every rank streams its blocks of the full vertex into a single memory-mapped ``.npy`` file while the
pairing vertex is assembled, so no rank ever gathers or holds the whole object; the file layout is unchanged. It is
still an inherently large file (``nk_irr * no^4 * (niw_core + 1) * (2 niv_core)^2`` complex64 entries), so writing it
remains I/O-bound at scale.

The equation is solved with a Lanczos algorithm based on the ARPACK routines, retrieving the ``n_eig`` largest
eigenvalues and the corresponding gap functions to an accuracy of ``epsilon``. A sector that misses it
within 3000 restarts is solved again with a 100 times looser tolerance, twice at most, with a warning
each time: in single precision a sector whose eigenvalues are small against the rest of the kernel cannot
reach a small relative accuracy, since the kernel's rounding is absolute. The ``symmetry`` field sets the
starting vector of the iteration: entering ``"d-wave"``, for example, begins from a gap function with d-wave
symmetry, but ``"random"`` is sufficient most of the time. The random start is drawn from a fixed seed, so a run
reproduces the same gap functions when repeated. A single start vector reaches only one direction of an exactly
degenerate eigenvalue, so the partners of a multiplet the lattice symmetry forces (the :math:`p`-wave doublets of a
square lattice, the triplets of a cubic one) can be missing from the result, most likely when the eigenvalues below
them lie close together. With ``resolve_degenerate_multiplets`` enabled, sectors in which the symmetry group of the
k-grid forces such multiplets are solved with a block Krylov-Schur iteration started from as many vectors as the
largest multiplet, which finds every partner but needs more operator applications (about 1.4-2 times as many on a
square lattice, up to several times on a cubic one); every other sector keeps the single-vector solve. The pairing vertex always
includes the local reducible pp diagrams. With ``symmetrize_degenerate_gaps`` enabled (the
default), gap functions belonging to (near-)degenerate eigenvalues are orthogonalized with a Loewdin scheme and
rotated to their mirror-adapted partners: single-axis (:math:`p_x`/:math:`p_y`/:math:`p_z`-like) and two-axis
(:math:`d_{xy}`/:math:`d_{xz}`/:math:`d_{yz}`-like) modes are ordered by the mirrors they are odd under. The mirrors
are the full point-group ones, :math:`\Delta(\mathbf{k}) \to U_i \Delta(M_i \mathbf{k}) U_i^\dagger`, whose orbital
part :math:`U_i` is solved for from :math:`H(\mathbf{k})` rather than tabulated per orbital set, so multi-orbital
multiplets (including purely local, momentum-independent ones) are resolved as well. A multiplet the coordinate mirrors cannot split - an
:math:`E_g` doublet, for instance, which would need a three-fold rotation about :math:`[111]` - keeps its Loewdin
basis instead of being rotated arbitrarily.

The ``resolve_parity_sectors`` field controls whether each channel is solved in its two exact parity sectors. The
unprojected eigensolver converges onto the globally dominant eigenvector of the channel; restricting the trial vector
to a fixed symmetry sector at every iteration returns the leading gaps of both sectors.

The orbital gap :math:`\Delta_{12}(\mathbf{k}, \nu)` (orbital 1 at :math:`-\mathbf{k}`, orbital 2 at
:math:`\mathbf{k}`, the spin part folded into the channel) is acted on by the frequency flip
:math:`(T\Delta)_{12}(\mathbf{k}, \nu) = \Delta_{12}(\mathbf{k}, -\nu)`, the momentum flip
:math:`(P\Delta)_{12}(\mathbf{k}, \nu) = \Delta_{12}(-\mathbf{k}, \nu)` and the orbital transpose
:math:`(O\Delta)_{12}(\mathbf{k}, \nu) = \Delta_{21}(\mathbf{k}, \nu)`. The Pauli principle requires the Cooper-pair
amplitude to be antisymmetric under the combined exchange of spin, momentum, orbital and frequency,

.. math::

   \hat{S}\, P\, O\, T\, \Delta = -\Delta ,

where :math:`\hat{S}` is the spin exchange (:math:`-1` for the singlet, :math:`+1` for the triplet), so physical gaps
satisfy :math:`P\,O\,T\,\Delta = \mathrm{sign}\,\Delta` with the channel sign ``sign`` (:math:`+1` singlet,
:math:`-1` triplet); the kernel maps every gap onto this form.

The frequency flip :math:`T` is a symmetry of the kernel only for one band or for orbitals that do not hybridize; once
they hybridize, even and odd frequencies mix (Black-Schaffer and Balatsky, Phys. Rev. B **88**, 104514 (2013)). The
exact quantum number is the inversion parity. Inversion maps the Hamiltonian as
:math:`H(-\mathbf{k}) = U(\mathbf{k})\, H(\mathbf{k})\, U(\mathbf{k})^\dagger` with an orbital action
:math:`U(\mathbf{k})`, :math:`U(\mathbf{k})\, U(-\mathbf{k}) = 1`: the identity for inversion-even orbitals on a site
at the inversion center, a permutation for sites that inversion exchanges (the two layers of a bilayer), and
momentum-dependent, :math:`U(\mathbf{k}) = U_0\, \mathrm{diag}(e^{i\mathbf{k}\cdot\mathbf{s}_a})`, where inversion
maps a site into another unit cell relative to the others (sites on inversion centers of different kind, as in CsCl
or the B sites of a distorted perovskite, or the outer layers of a trilayer stored one cell apart). It acts on the
gap as

.. math::

   (P_U\Delta)(\mathbf{k}, \nu) = U(\mathbf{k})\, \Delta(-\mathbf{k}, \nu)\, U(-\mathbf{k})^T , \qquad
   (O_U\Delta)(\mathbf{k}, \nu) = U(\mathbf{k})\, \Delta(\mathbf{k}, \nu)^T\, U(-\mathbf{k})^T ,

so that :math:`O_U P_U = O\,P` and the Pauli condition reads :math:`T\,O_U = \mathrm{sign}\, P_U` on physical gaps.
Choosing the parity :math:`\varepsilon_T \in \{+1\ (\text{even}), -1\ (\text{odd})\}` under :math:`T\,O_U` therefore
fixes the inversion parity :math:`\varepsilon_P = \mathrm{sign}\cdot\varepsilon_T`:

.. list-table::
   :header-rows: 1

   * - channel
     - ``sign``
     - :math:`\varepsilon_T` (even / odd)
     - forced :math:`\varepsilon_P`
   * - singlet
     - :math:`+1`
     - :math:`+1` / :math:`-1`
     - :math:`+1` / :math:`-1`
   * - triplet
     - :math:`-1`
     - :math:`+1` / :math:`-1`
     - :math:`-1` / :math:`+1`

For one band :math:`O_U` and :math:`U` are trivial and :math:`\varepsilon_T` is the frequency parity, so the labels
keep their one-band meaning: the singlet-even sector holds the s- and d-wave gaps, the triplet-even one the p-wave
gaps. The gap is projected onto a sector with the commuting Hermitian projector

.. math::

   \Pi = \tfrac{1}{2}\left(1 + \varepsilon_T\, T\,O_U\right)\,\tfrac{1}{2}\left(1 + \varepsilon_P\, P_U\right) ,

the projector onto the physical gaps of inversion parity :math:`\varepsilon_P`, applied to both the matrix-vector
product and the starting vector at every iteration. Wherever inversion is a symmetry the pairing kernel commutes with
:math:`P_U`, so the two sectors of a channel are invariant subspaces that together hold its whole spectrum.

At the start of the run the orbital action is solved for from :math:`H(\mathbf{k})` (from the correlated block of its
resolvent when uncorrelated orbitals are present), to :math:`10^{-4}` of its largest element (above the print
precision of a Wannier Hamiltonian), and the local interaction and, outside RPA mode, the local DMFT self-energy are
checked to keep their form under it to the same relative precision; the non-local interaction is taken to share the
symmetry of :math:`H(\mathbf{k})`, as in the symmetry reduction of the momenta. Without inversion (a
non-centrosymmetric lattice), or with a local interaction or DMFT self-energy that breaks it, the sectors would mix:
``resolve_parity_sectors`` is then switched off with a warning and both channels are solved unprojected. Two atoms
that inversion maps onto each other but DMFT solved as separate impurities (``ineq_ordering: [1, 2]``) differ by
their QMC noise and lose the sectors this way; ``ineq_ordering: [1, 1]`` reads both from one impurity. After each
projected solve the log reports the residual of the sector's leading gap under the unprojected kernel, relative to
the larger of its eigenvalue and 1 (the instability), which vanishes up to rounding and the eigensolver tolerance
where the sector is exact; above the larger of :math:`10^{-4}` and ten times ``epsilon`` a warning says the sectors are
no symmetry of the kernel.

Setting ``resolve_parity_sectors`` to ``True`` (the default) returns both sectors of the singlet and the triplet
channel, while ``False`` returns the overall leading eigenpairs without any projection. With more than one orbital
every gap holds an even- and an odd-frequency part,
:math:`\Delta^{\pm}(\nu) = \tfrac{1}{2}\left[\Delta(\nu) \pm \Delta(-\nu)\right]`: the log reports the even-frequency
weight :math:`\lVert\Delta^{+}\rVert^2 / \lVert\Delta\rVert^2` of every gap. Sector-resolved gap functions are
written as ``gap_<channel>_<parity>_<i>`` (for example ``gap_sing_even_1``), while the unprojected case keeps the
``gap_<channel>_<i>`` naming. A ``gap_parity.txt`` file is written alongside them with one line per saved gap: a
compact wave-symmetry label followed by ``+`` / ``-`` for the frequency parity, the measured parity Rayleigh quotients
:math:`\langle \Delta, X\Delta \rangle / \langle \Delta, \Delta \rangle` for
:math:`X \in \{T\,O_U, P_U, T, P, O, P\,O\}` (keys ``TOU``, ``PU``, ``T``, ``P``, ``O``, ``PO``, the first two only
where the sectors were solved) and the even-frequency weight ``freq_even``. The wave is ``s``, ``s±``, ``d`` (the
:math:`d_{x^2-y^2}` type), ``dxy`` (``dxz``, ``dyz`` in the other planes), ``g`` or ``p``, or ``x`` if none of these
match; the momentum tests reflect the grid axes, so the names presume the axes of a square or cubic lattice (on other
lattices read the parity quotients).
An ``s`` wave becomes ``s±`` when its band gap :math:`\psi_n^\dagger \Delta^{T} \psi_n` (the gap's first orbital sits
at :math:`-\mathbf{k}`) at the first Matsubara frequency has opposite signs on the Fermi sheets of two bands, those of
the bare bands at the run's filling; bands degenerate at a momentum all carry their summed band gap there. The wave
is read from the momentum structure of every orbital block that carries appreciable weight, not only the
orbital-diagonal one: when the blocks agree the label stays a single token, and when they differ it lists each wave
with the blocks realizing it, ordered by weight (for example ``d+[00,11]|s+[22]``), while the frequency-parity sign
is taken from the global :math:`T` Rayleigh quotient. Finally, the results are written to a subfolder named according
to ``subfolder_name``.

.. _self-energy-interpolation:

Self-energy interpolation
-------------------------

When a low-temperature parameter set is hard to converge, a common strategy is to bootstrap the solution from a
converged result at a higher temperature, interpolating the self-energy to the target temperature and frequency grid
before entering the self-consistency cycle.

.. code-block:: yaml

   self_energy_interpolation:
     do_interpolation: False # bool
     target_beta: 1.0        # float
     target_niv: 10          # int

The interpolation runs when ``do_interpolation`` is ``True``, once, on the final self-energy of the run. The result
lives on the grid of the new inverse temperature ``target_beta`` with ``target_niv`` positive fermionic frequencies
and is written to the output folder as ``sigma_dga_interpolated_beta<b>_niv<n>.npy``. How to chain runs this way is
described on the :doc:`cooldown` page. Wherever the source grid covers a target frequency, the value is interpolated
per momentum and orbital pair: linearly among the innermost four source frequencies, with shape-preserving PCHIP
splines above.

Cooling is the interesting case. With ``target_beta`` above the current :math:`\beta`, the innermost target frequency
falls below the innermost source frequency :math:`\nu_0`, and there is nothing to interpolate between. The code
extrapolates this point from the same-sign branch of the source data with PCHIP and does not clip the result. The
obvious alternative, interpolating straight across :math:`\nu = 0`, is wrong for a self-energy: the imaginary part
is odd, so the chord forces it toward zero at small frequencies, although
:math:`\mathrm{Im}\,\Sigma(i0^+) = -\Gamma(0)` stays finite. In practice the chord rescales
:math:`\mathrm{Im}\,\Sigma(i\nu_0)` by :math:`\beta_{\mathrm{source}} / \beta_{\mathrm{target}}` at every momentum.

A ladder self-energy can turn non-causal in parts of the Brillouin zone on cooling, with a diagonal element
:math:`\mathrm{Im}\,\Sigma_{11}(i\nu_0) > 0`. Such momenta get a second treatment for the target frequencies below
:math:`\nu_0`: a minimal pole representation (MiniPole, the ``mini_pole`` package) fitted to the positive branch of
every orbital pair separately, with the static part :math:`\Sigma_\infty` removed and restored. The fits run over
the irreducible Brillouin zone, distributed over the MPI ranks, and are unfolded with the lattice symmetries. Two
guards decide whether a fit replaces the plain extrapolation. It must not place a pole in the upper half plane,
where the target frequencies lie; such fits are over-fitting artifacts of near-noiseless data. Its value must also
stay within one source step, :math:`|\Sigma_{12}(i\nu_0) - \Sigma_{12}(i\nu_1)|`, of the plain extrapolation,
which rules out fits that reproduce the grid points through canceling poles. A non-causal self-energy as such is
never rejected; poles in the lower half plane with negative weights represent it. Pole-like shapes, where the
scattering keeps growing toward :math:`\nu \to 0` as in a pseudogap, stay with the plain extrapolation: at the noise
level of a DGA self-energy their pole fits are not stable. Expect about one second per flagged momentum and orbital
pair. ``mini_pole`` and its dependency ``kneed`` are research codes and therefore pinned to exact versions in
``pyproject.toml``.

Output
------

This section collects further output settings.

.. code-block:: yaml

   output:
     output_path: ""                  # str
     do_plotting: True                # bool
     plotting_subfolder_name: "Plots" # str

Every run creates its own subfolder, named after the momentum grid and the frequency box, inside ``output_path``;
when ``output_path`` is empty it is taken to be the folder holding the DMFT input files. If ``do_plotting`` is
enabled, a few quantities such as the self-energy and the Green's function are plotted with matplotlib into the
subfolder named by ``plotting_subfolder_name``.

Analytic continuation
---------------------

The code integrates support for continuing Green's functions from the Matsubara axis to the real-frequency axis
through the ``ana_cont`` package.

.. code-block:: yaml

   ana_cont:
     do_spectrum_dga: False                                     # bool
     do_spectrum_dmft: False                                    # bool
     w_count: 1001                                              # int
     plot_spectrum: True                                        # bool
     k_path: [ [0.0, 0.0, 0.0, "Gamma"], [0.0, 0.5, 0.0, "X"] ] # list[tuple]
     energy_window: [ -2, 3 ]                                   # list[float]

The flags ``do_spectrum_dga`` and ``do_spectrum_dmft`` toggle the continuation of the DΓA and DMFT
Green's functions, respectively. The procedure yields the spectral function over a symmetric interval of ``w_count``
real-frequency points, both band-resolved and as the full orbital matrix with its off-diagonal elements. The
continuation runs in the eigenbasis of :math:`H(\mathbf{k})`, where the Green's function is closest to diagonal: the
band off-diagonals are continued with a positive-negative entropy and the matrix is rotated back into the orbital
basis. Off-diagonal parts whose Matsubara data stay within the assumed noise, such as those a symmetry forces to
zero, are set to zero without a fit. As the elements are continued one by one, the matrix can come out with negative
eigenvalues; per momentum and frequency these are cut and the rest rescaled to the band-resolved trace, so no
spectral weight is added, and the log reports the eigenvalue range before the cut. When
``plot_spectrum`` is enabled, the spectral function is plotted along the path given in
``k_path``, a list of tuples whose first three elements are the coordinates of a high-symmetry point in the
primitive reciprocal lattice and whose fourth element is its label (the example above is truncated relative to the
default path). The ``energy_window`` parameter sets the bounds of the frequency axis in the resulting spectral
plots.

