Output files
============

Every quantity a run produces is written as a plain NumPy ``.npy`` file (created with ``allow_pickle=False``, so the
files contain nothing but the raw array). All of them end up under the ``output_path`` of the ``output``
configuration section, in a run-specific subdirectory whose name encodes the momentum grid and the frequency box,
following the pattern ``LDGA_Nk<nk_tot>_Nq<nk_tot>_wc<niw_core>_vc<niv_core>_vs<niv_shell>``. That directory is
referred to as ``output_path`` below and holds the main results; the quantities of the Eliashberg step go to the
subfolder ``eliashberg_path`` and the figures to the subfolder ``plotting_path``, both named in the configuration
file and described on the :doc:`configuration` page, and the per-iteration self-energies of the self-consistency
loop to the fixed subfolder ``Sigma_Iterates``. That subfolder is a change of the folder layout: earlier versions
wrote ``sigma_dga_iteration_<i>.npy`` into the run folder itself. A resumed run reads the iterates from
``Sigma_Iterates`` and falls back to the run folder for a predecessor of the earlier layout, but a script of your own
that reads them from the run folder has to look in the subfolder now.

Because a ``.npy`` file stores only the array, none of the metadata that the corresponding class carries survives the
round trip: the spin channel, the frequency notation, the momentum layout and the two frequency ranges have to be
supplied again when the file is read back. The conventions below fix the layout of every stored array, and the tables
list the layout of each individual quantity.

Storage conventions
-------------------

The following symbols are used throughout this page:

* :math:`n_{\mathrm{o}}` (written ``no`` in the tables) is the number of bands (orbitals) of the full multi-band
  problem; with uncorrelated orbitals in the Hamiltonian it counts the correlated ones only, which every written
  quantity holds,
* ``(nkx, nky, nkz)`` is the momentum grid ``nk``, :math:`n_{\mathbf{q}}^{\mathrm{irr}}` (written ``nq_irr``, or
  :math:`n_{\mathbf{k}}^{\mathrm{irr}}` and ``nk_irr`` for the same irreducible momenta of a single-particle
  quantity) the number of momenta in the irreducible Brillouin zone and ``nq_rank`` the number of them held by one MPI
  rank,
* ``niw_core``, ``niv_core``, ``niv_full`` (``= niv_core + niv_shell``) and ``niv_dmft`` are the frequency-box sizes
  of the ``box_sizes`` configuration section,
* ``niv_pp = min(niw_core // 2, niv_core // 2)`` is the fermionic box of the particle-particle (Eliashberg)
  quantities.

**Axis order.** Every stored array follows the same order: first the momentum axes (absent for purely local
quantities), then the orbital axes, then the bosonic frequency axis (if the quantity has one), then the fermionic
frequency axes (up to two).

**Momentum.** The momentum-dependent quantities are stored in one of two layouts, depending on the type of object:

* The single-particle (two-point) quantities - the self-energy, the Green's function and the gap function - are
  stored in the **full Brillouin zone** with three **separate** momentum axes, that is ``[kx, ky, kz, ...]``.
* The vertex-like (four-point) quantities - the susceptibilities, the three-leg vertices, the bubble and the ladder
  and pairing vertices - are stored in the **irreducible Brillouin zone** with a single **compressed** momentum axis,
  that is ``[q, ...]`` with :math:`n_{\mathbf{q}}^{\mathrm{irr}}` entries. Their momenta are the irreducible
  representatives in the order of ``k_grid.irrk_ind``. To recover the full zone, use
  :meth:`~dgamore.n_point_base.IAmNonLocal.map_to_full_bz` rather than plain indexing with ``k_grid.irrk_inv``: on
  grids whose symmetries were discovered automatically, symmetry-related momenta additionally carry an orbital
  rotation that only that method applies.

**Orbitals.** Two-point quantities carry two orbital axes, four-point quantities carry four, each of length
:math:`n_{\mathrm{o}}`. The index convention is the one of the operator ordering
:math:`G_{1234} = \langle T[c_1 c^\dagger_2 c_3 c^\dagger_4]\rangle`, so the first and third orbital index belong to
an annihilation operator and the second and fourth to a creation operator.

**Bosonic frequencies.** A quantity with a bosonic frequency axis is always saved over the **positive slice only**,
that is over :math:`\omega \geq 0`. The axis therefore has ``niw_core + 1`` entries and index ``i`` corresponds to
:math:`\omega_i = 2 i \pi / \beta`, with index ``0`` being :math:`\omega = 0`. The negative half is not stored because
it follows from the positive one. Complex conjugation reverses the orbital indices and exchanges the fermionic
frequencies at the same momentum,

.. math:: F^{(\mathbf{q},-\omega)\nu\nu'}_{1234} = \left(F^{(\mathbf{q},\omega)(-\nu')(-\nu)}_{4321}\right)^{*} ,

so it maps an object onto itself only if the object is symmetric under this reversal of its legs: a susceptibility,
the bare bubble, or a full or irreducible vertex. For these,
:meth:`~dgamore.local_four_point.LocalFourPoint.to_full_niw_range_by_conjugation` restores the signed bosonic axis
exactly, directly on the stored irreducible zone. A one-sided object, such as a three-leg vertex, is restored by
:meth:`~dgamore.local_n_point.LocalNPoint.to_full_niw_range` (or
:meth:`~dgamore.local_n_point.LocalNPoint.to_negative_niw_range` for the negative block alone) through time reversal,
which holds for a Hamiltonian with real matrix elements:

.. math:: F^{(\mathbf{q},-\omega)(-\nu)(-\nu')}_{1234} = \left(F^{(-\mathbf{q},\omega)\nu\nu'}_{1234}\right)^{*} .

Both methods keep the momentum, so for a momentum-dependent one-sided object they are exact per momentum only if
:math:`H(\mathbf{k}) = H(-\mathbf{k})` (always true for one band), and in every case inside a plain sum over the full
Brillouin zone, without a further momentum-dependent factor. On the full zone,
``flip_momentum_axis().to_negative_niw_range()`` gives its exact negative block.

**Fermionic frequencies.** Fermionic axes are stored over the full, signed range. An axis with ``niv`` positive
frequencies therefore has ``2 * niv`` entries, running from :math:`\nu = -\mathrm{niv}` to
:math:`\nu = \mathrm{niv} - 1`, so index ``i`` corresponds to :math:`\nu_i = (2 (i - \mathrm{niv}) + 1) \pi / \beta`.
The two fermionic axes of a quantity need not have the same length: the local full vertex used for the
double-counting correction is stored on an asymmetric box, since one of its indices has to be summed over the full
asymptotic region. The summed frequency is the second argument of the vertex, which the double-counting kernel
reads off the stored (full-box) first axis via the compound symmetry
:math:`F^{\omega\nu\nu'}_{1234} = F^{\omega\nu'\nu}_{4321}` of the symmetrized local vertex.

**Data type.** The n-point objects store their array as ``complex64`` to save memory, and the files inherit that
data type, as does the Hermitian orbital spectral matrix. The few purely real outputs (the chemical-potential history
and the band-resolved spectral functions) are stored as ``float64`` and ``float32`` respectively.

Reading a quantity back
-----------------------

The four-point classes provide a ``load`` method whose defaults already match the conventions above: one bosonic and
two fermionic axes, the half bosonic range, the full fermionic range, particle-hole notation and, for the
momentum-dependent class, a compressed momentum axis. Everything that deviates from those defaults has to be passed
explicitly, since the file itself carries no metadata. The examples below assume

.. code-block:: python

   import numpy as np

   from dgamore.four_point import FourPoint
   from dgamore.gap_function import GapFunction
   from dgamore.greens_function import GreensFunction
   from dgamore.local_four_point import LocalFourPoint
   from dgamore.n_point_base import FrequencyNotation, SpinChannel
   from dgamore.self_energy import SelfEnergy

   run = "LDGA_Nk1024_Nq1024_wc60_vc60_vs200"   # the run's output directory
   eliashberg = f"{run}/Eliashberg"             # its Eliashberg subfolder, named in the configuration
   nk = (32, 32, 1)                             # the momentum grid the run used
   beta = 12.5                                  # the run's inverse temperature

Local four-point quantities
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Only the channel and the number of frequency axes distinguish these calls, plus the frequency notation for the
particle-particle diagrams:

.. code-block:: python

   # two fermionic axes (the default): irreducible vertex, generalized susceptibility, two-particle Green's function
   gamma_dens = LocalFourPoint.load(f"{run}/gamma_dens_loc.npy", SpinChannel.DENS)
   gchi_magn = LocalFourPoint.load(f"{run}/gchi_magn_loc.npy", SpinChannel.MAGN)
   g2_dens = LocalFourPoint.load(f"{run}/g2_dens_loc.npy", SpinChannel.DENS)

   # the double-counting vertex takes the same arguments; only its two fermionic axes have different lengths
   f_dc = LocalFourPoint.load(f"{run}/f_dc_loc.npy", SpinChannel.MAGN)

   # one fermionic axis: three-leg vertex and bare bubble
   vrg_dens = LocalFourPoint.load(f"{run}/vrg_dens_loc.npy", SpinChannel.DENS, num_vn_dimensions=1)
   gchi0 = LocalFourPoint.load(f"{run}/gchi0_loc.npy", num_vn_dimensions=1)

   # no fermionic axis: physical susceptibility
   chi_dens = LocalFourPoint.load(f"{run}/chi_dens_loc.npy", SpinChannel.DENS, num_vn_dimensions=0)

   # particle-particle diagrams at omega = 0; gamma keeps a single-entry bosonic axis, f and phi have none
   gamma_ud_pp = LocalFourPoint.load(
       f"{eliashberg}/gamma_ud_loc_pp_w0.npy", SpinChannel.UD, frequency_notation=FrequencyNotation.PP
   )
   f_ud_pp = LocalFourPoint.load(
       f"{eliashberg}/f_ud_loc_pp_w0.npy",
       SpinChannel.UD,
       num_wn_dimensions=0,
       frequency_notation=FrequencyNotation.PP,
   )

   # the file holds omega >= 0 only, so restore the signed bosonic axis before using the object
   gamma_dens = gamma_dens.to_full_niw_range_by_conjugation()

Momentum-dependent four-point quantities
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The momentum grid is the third positional argument. The stored momentum axis is compressed and covers the
irreducible zone, which is what the ``has_compressed_q_dimension=True`` default expresses:

.. code-block:: python

   # no fermionic axis: physical and RPA susceptibility
   chi_phys_dens = FourPoint.load(f"{run}/chi_phys_q_dens.npy", SpinChannel.DENS, nk, num_vn_dimensions=0)
   chi_rpa_magn = FourPoint.load(f"{run}/chi_rpa_q_magn.npy", SpinChannel.MAGN, nk, num_vn_dimensions=0)

   # two fermionic axes: the full ladder vertex written with save_fq
   f_q_dens = FourPoint.load(f"{run}/f_irrq_dens.npy", SpinChannel.DENS, nk)

   # pairing vertex: particle-particle notation without a bosonic axis
   gamma_sing = FourPoint.load(
       f"{eliashberg}/gamma_irrq_sing_pp.npy",
       SpinChannel.SING,
       nk,
       num_wn_dimensions=0,
       frequency_notation=FrequencyNotation.PP,
   )

Unfolding such an object to the full zone needs the same :class:`~dgamore.brillouin_zone.KGrid` the run used, because
the momentum axis only stores one representative per star. With a fixed symmetry list the grid is built from that list
alone, but a run configured with ``symmetries: auto`` discovered its group from the Hamiltonian, so the grid has to
rediscover it from the same ``wannier_hr.dat``:

.. code-block:: python

   from dgamore.brillouin_zone import KGrid, KnownSymmetries
   from dgamore.hamiltonian import Hamiltonian

   # KnownSymmetries.AUTO defers the reduction; until it is resolved the grid behaves as if the zone were unreduced
   k_grid = KGrid(nk, [KnownSymmetries.AUTO])

   # evaluate H(k) of the run's hopping file on that grid and let the grid discover its symmetry group on the
   # correlated orbitals the run logged (None: every orbital is correlated; np.array([0]) for the Emery model)
   ek = Hamiltonian().read_hr_w2k(f"{run}/wannier_hr.dat").get_ek(k_grid)
   k_grid.specify_auto_symmetries(ek, orbitals=None)

   # restore the signed bosonic axis on the irreducible zone and unfold to the full zone
   chi_phys_dens = chi_phys_dens.to_full_niw_range_by_conjugation().map_to_full_bz(k_grid)

The discovery has to happen before the unfold: on an auto grid the symmetry-related momenta of a star carry an orbital
rotation, and :meth:`~dgamore.n_point_base.IAmNonLocal.map_to_full_bz` applies it from the data
``specify_auto_symmetries`` stores on the grid. Unfolding against a grid whose group was never resolved silently
replicates the irreducible values instead. A run whose Hamiltonian holds uncorrelated orbitals discovered its group on
the correlated block (see :ref:`uncorrelated-orbitals`), so the grid needs the same ``orbitals``: discovered on the
whole Hamiltonian, the group can be smaller (two of the eight operations of the Emery model in the cell-periodic gauge),
and the grid then no longer matches the stored zone.

The per-rank intermediates are read the same way, but their momentum axis holds only the momenta of the writing
rank instead of the whole irreducible zone. They are therefore loaded with the default grid, and their leading axis
must be treated as an opaque chunk rather than as a momentum index:

.. code-block:: python

   gchi0_q_inv = FourPoint.load(f"{eliashberg}/gchi0_q_inv_rank_0.npy", num_vn_dimensions=1)
   vrg_q_dens = FourPoint.load(f"{eliashberg}/vrg_q_dens_rank_0.npy", SpinChannel.DENS, num_vn_dimensions=1)

Two-point quantities
~~~~~~~~~~~~~~~~~~~~

The two-point classes provide the same ``load`` method, each returning its own class. They carry no bosonic axis and
their momentum default is the decompressed layout these files are written in, so only the momentum grid and the
extra arguments the concrete behavior needs are left to supply - ``beta`` for the self-energy moments and the
Green's function, the pairing channel for the gap:

.. code-block:: python

   sigma_dga = SelfEnergy.load(f"{run}/sigma_dga.npy", nk=nk, beta=beta)

   # the local quantities are stored on a single momentum point, so nk keeps its default
   sigma_dmft = SelfEnergy.load(f"{run}/sigma_dmft.npy", beta=beta)
   g_dmft = GreensFunction.load(f"{run}/g_dmft.npy", beta=beta)

   giwk_dga = GreensFunction.load(f"{run}/giwk_dga.npy", nk=nk, beta=beta)
   gap = GapFunction.load(f"{eliashberg}/gap_sing_even_1.npy", SpinChannel.SING, nk)

Local quantities
----------------

These files are written to ``output_path`` by rank 0 around the local Schwinger-Dyson step (``g2_*_loc`` before it,
since the step builds the generalized susceptibilities in the two-particle arrays, the others after it). The four-point
quantities among them carry no momentum axis at all. The two-point ones do: the DMFT Green's function and the two
self-energies descend from :class:`~dgamore.two_point.TwoPoint`, so they are momentum-dependent objects evaluated on
a single momentum point and keep three leading axes of length one.

.. list-table::
   :header-rows: 1
   :widths: 30 34 36

   * - File
     - Quantity
     - Array layout
   * - ``g2_dens_loc.npy``, ``g2_magn_loc.npy``
     - Two-particle DMFT Green's function :math:`G^{(2)}_{\mathrm{r}}`
     - ``[no, no, no, no, niw_core + 1, 2 niv_core, 2 niv_core]``
   * - ``gchi_dens_loc.npy``, ``gchi_magn_loc.npy``
     - Generalized susceptibility :math:`\chi_{\mathrm{r}}`
     - ``[no, no, no, no, niw_core + 1, 2 niv_core, 2 niv_core]``
   * - ``gamma_dens_loc.npy``, ``gamma_magn_loc.npy``
     - Irreducible vertex :math:`\Gamma_{\mathrm{r}}`
     - ``[no, no, no, no, niw_core + 1, 2 niv_core, 2 niv_core]``
   * - ``f_dens_loc.npy``, ``f_magn_loc.npy``
     - Full vertex :math:`F_{\mathrm{r}}`, both fermionic axes on the core box
     - ``[no, no, no, no, niw_core + 1, 2 niv_core, 2 niv_core]``
   * - ``f_dc_loc.npy``
     - Double-counting vertex :math:`\tfrac12(F_{\mathrm{d}} + 3F_{\mathrm{m}})`, first fermionic axis on the full
       asymptotic box
     - ``[no, no, no, no, niw_core + 1, 2 niv_full, 2 niv_core]``
   * - ``vrg_dens_loc.npy``, ``vrg_magn_loc.npy``
     - Three-leg vertex :math:`\gamma_{\mathrm{r}}`
     - ``[no, no, no, no, niw_core + 1, 2 niv_core]``
   * - ``gchi0_loc.npy``
     - Bare bubble :math:`\chi_{0}` (only written if the Eliashberg step runs)
     - ``[no, no, no, no, niw_core + 1, 2 niv_full]``
   * - ``chi_dens_loc.npy``, ``chi_magn_loc.npy``
     - Physical susceptibility :math:`\chi^{\omega}_{\mathrm{r}}`
     - ``[no, no, no, no, niw_core + 1]``
   * - ``g_dmft.npy``
     - Local DMFT Green's function
     - ``[1, 1, 1, no, no, 2 niv_dmft]``
   * - ``sigma_dmft.npy``
     - Local DMFT self-energy
     - ``[1, 1, 1, no, no, 2 niv_dmft]``
   * - ``siw_dga_local.npy``
     - Local self-energy of the local DΓA step (a diagnostic only with ``misc.do_flex`` or ``misc.do_rpa``)
     - ``[1, 1, 1, no, no, 2 niv_core]``

Momentum-dependent quantities
-----------------------------

These files are written to ``output_path`` during and after the self-consistency loop. The susceptibilities live in
the irreducible zone with a compressed momentum axis; the single-particle quantities live in the full zone with three
separate momentum axes.

.. list-table::
   :header-rows: 1
   :widths: 30 34 36

   * - File
     - Quantity
     - Array layout
   * - ``chi_phys_q_dens.npy``, ``chi_phys_q_magn.npy``
     - Physical ladder susceptibility :math:`\chi^{\mathrm{q}}_{\mathrm{r}}` after the lambda correction (the RPA
       susceptibility with ``misc.do_flex`` or ``misc.do_rpa``) of the latest iteration; without a lambda correction
       written once after the self-consistency loop
     - ``[nq_irr, no, no, no, no, niw_core + 1]``
   * - ``chi_rpa_q_dens.npy``, ``chi_rpa_q_magn.npy``
     - RPA susceptibility, written once in the first iteration: of the bubble summed over all frequencies with
       ``misc.do_flex`` or ``misc.do_rpa``, of the box sum otherwise; a channel singular at some momentum (an exact
       Stoner pole) is not written, with a warning
     - ``[nq_irr, no, no, no, no, niw_core + 1]``
   * - ``f_irrq_dens.npy``, ``f_irrq_magn.npy``
     - Full ladder vertex :math:`F^{\mathrm{q}\nu\nu'}_{\mathrm{r}}` (only written with ``save_fq``)
     - ``[nq_irr, no, no, no, no, niw_core + 1, 2 niv_core, 2 niv_core]``
   * - ``sigma_dga.npy``
     - Converged non-local self-energy :math:`\Sigma^{\mathrm{k}}_{12}` (read back when a run is resumed from a folder
       without raw iterates)
     - ``[nkx, nky, nkz, no, no, 2 niv]``
   * - ``giwk_dga.npy``
     - Non-local Green's function built from the converged self-energy
     - ``[nkx, nky, nkz, no, no, 2 niv]``
   * - ``g_latt_dmft.npy``
     - Lattice Green's function built from the DMFT self-energy (written when ``do_spectrum_dmft`` is enabled)
     - ``[nkx, nky, nkz, no, no, 2 niv]``
   * - ``Sigma_Iterates/sigma_dga_iteration_<i>.npy``
     - Self-energy after self-consistency iteration ``i`` (also read back when a run is resumed; with
       ``save_sigma_iterates: False`` the last one is moved to ``sigma_dga.npy`` after the loop and the others are
       deleted with their subfolder)
     - ``[nkx, nky, nkz, no, no, 2 niv]``
   * - | ``sigma_dga_interpolated``
       | ``_beta<b>_niv<n>.npy``
     - The final self-energy re-gridded to the target temperature and frequency box (see the
       :ref:`self-energy interpolation section <self-energy-interpolation>`)
     - ``[nkx, nky, nkz, no, no, 2 n]``
   * - ``Sigma_Iterates/sigma_dga_proposal_iteration_<i>.npy``
     - Core window of the un-mixed self-energy proposal of iteration ``i``, the map's output for the iterate the
       iteration started from: ``sigma_dga_iteration_<i-1>``, except on a run's first iteration, whose input is the
       DMFT self-energy on a fresh run and, on a resumed run, the predecessor's last or interpolated iterate in the
       predecessor's folder (``use_jacobian_stabilization`` only, as the offline record of the pairs the tracker reads
       from memory)
     - ``[nkx, nky, nkz, no, no, 2 niv_core]``
   * - ``jacobian.npz``
     - The one Jacobian record of a run (``use_jacobian_stabilization`` only), rewritten every iteration with the
       three per-iteration traces and completed at the end of the loop with the certified spectrum; it is stored
       uncompressed and every rewrite goes to a temporary name that is then renamed onto ``jacobian.npz``, so a run
       killed while writing leaves the previous version. Traces:
       ``eigenvalues``, every Ritz value :math:`\lambda_\Pi` of every iteration's estimate (up to six), largest
       modulus first and ``nan``-padded, ``nan`` where the tracker produced no estimate on that iteration (row 0 is the
       run's first iteration, ``starting_iter + 1`` on a resumed rung, and rows measured while a
       susceptibility-reshaping or annealing scaffold shaped the map are included); ``eigenvalue_residuals``, the
       matching error bounds, the Ritz residual times the condition number of the value in the projected map, ``nan``
       likewise; ``damping``, the effective damping ``p_eff`` the tracker ran at, a
       number on every row since it holds its last value through an iteration without an estimate. Spectrum, from the
       latest of the tracker's updates that certified a mode with flips allowed, its in-loop exact checks and the set it
       carried in, or from the exact spectrum at the pure fixed point, followed by the reflected flips that snapshot no
       longer matches, with the values of the snapshot that certified them, and, outside the exact spectrum at the pure
       fixed point, by the measured modes whose bound set ``p_eff`` when that snapshot binds the damping less tightly
       and two secant windows without a common increment certified them (values without a vector): every certified
       Ritz value (``lam_pi``)
       with its error bound (``res``), its flip decision (``flip``) and whether that flip was predicted
       (``predicted``), for every mode whose real part lies below the storage band :math:`+0.1` (:math:`+1` in an exact
       spectrum; ``stored``, a band distinct from the flip band :math:`-\max(10^{-2}, \mathrm{res})`) the real and the
       imaginary part of its Ritz vector in the tracker's coordinates, the irreducible momenta and the positive core
       frequencies weighted by :math:`\sqrt{2 m_{\mathbf{k}}}` (``u_re``, ``u_im``, real, in the precision the loop
       stores its self-energies in), the grid's irreducible momenta and star sizes these coordinates belong to
       (``irrk_ind``, ``irrk_count``), per mode the
       eigenvalue, error bound and inverse temperature of the predecessor mode it matched (``lam_prev``, ``res_prev``,
       ``beta_prev``, ``nan`` without a match or a predecessor), plus the window ``shape``, ``beta``, ``p_eff``, whether
       the run ``converged`` and whether the spectrum is ``exact``, i.e. comes from the exact Jacobian
       (``use_exact_jacobian``): the leading eigenpairs at the pure fixed point, residual bounds at the eigen-solve's
       tolerance, or, in a run that stopped short of it (``converged`` false), the last in-loop exact check, whose
       Arnoldi residuals reach up to the certification gate at a non-converged iterate. A run that never ends its
       loop leaves the traces alone, which a successor does not carry. Read by a successor run started from this folder,
       which re-derives the flip decisions and the damping from ``lam_pi``, ``res``, ``lam_prev``, ``res_prev``,
       ``beta_prev`` and the vectors (``flip``, ``predicted`` and ``p_eff`` are records and never read back),
       the vectors on the same momentum grid and symmetry reduction only. Size: about
       :math:`16\,n_{\mathbf{k}}^{\mathrm{irr}}\,n_{\mathrm{o}}^{2}\,\mathrm{niv}_{\mathrm{core}}` bytes per stored
       mode in single precision, twice that in double (126 MB on a cubic :math:`50^3` grid, 3276 irreducible momenta,
       with four bands and 150 core frequencies). At most six modes are stored (more from an exact spectrum, and a few
       more when reflected flips join the snapshot), a few kilobytes plus the traces when no mode qualifies.
     - ``[n, 6]`` for ``eigenvalues``, ``eigenvalue_residuals``; ``[n]`` for ``damping``; ``[m]`` for ``lam_pi``,
       ``res``, ``flip``, ``predicted``, ``stored``, ``lam_prev``, ``res_prev``, ``beta_prev``; ``[n_s, k]`` for
       ``u_re``, ``u_im`` (``n_s`` the sector length :math:`2 n_{\mathbf{k}}^{\mathrm{irr}} n_{\mathrm{o}}^{2}
       \mathrm{niv}_{\mathrm{core}}`, ``k`` the stored count); ``[nk_irr]`` for ``irrk_ind``, ``irrk_count``;
       ``shape`` as ``[6]``; ``beta``, ``p_eff``, ``converged`` and ``exact`` as scalars
   * - ``mu_history.npy``
     - Chemical potential of every self-consistency iteration, ``float64``
     - ``[n_iterations]``

The fermionic box ``niv`` of the single-particle quantities is the one the Schwinger-Dyson step produces and is
generally larger than ``niv_core``; it is not a configuration parameter, so read it off the stored array.

Eliashberg quantities
---------------------

These files are written to ``eliashberg_path``. The vertices among them use the particle-particle frequency notation
at :math:`\omega = 0`, which is why they have no bosonic axis (or a single-entry one).

.. list-table::
   :header-rows: 1
   :widths: 30 34 36

   * - File
     - Quantity
     - Array layout
   * - ``gap_<channel>_<i>.npy``
     - The ``i``-th leading gap function of the singlet or triplet channel, written when
       ``resolve_parity_sectors`` is disabled
     - ``[nkx, nky, nkz, no, no, 2 niv_pp]``
   * - ``gap_<channel>_<parity>_<i>.npy``
     - The ``i``-th leading gap function of the given channel and parity sector (``even`` or ``odd``, the parity
       under the frequency flip times the orbital exchange, which fixes the inversion parity), written when
       ``resolve_parity_sectors`` is enabled
     - ``[nkx, nky, nkz, no, no, 2 niv_pp]``
   * - ``gamma_irrq_sing_pp.npy``, ``gamma_irrq_trip_pp.npy``
     - Pairing vertex of the singlet and triplet channel (only written with ``save_pairing_vertex``)
     - ``[nq_irr, no, no, no, no, 2 niv_pp, 2 niv_pp]``
   * - ``gamma_ud_loc_pp_w0.npy``
     - Local up-down irreducible vertex in pp notation; its bosonic axis holds the single entry
       :math:`\omega = 0` (not written with ``misc.do_flex`` or ``misc.do_rpa``)
     - ``[no, no, no, no, 1, 2 niv_pp, 2 niv_pp]``
   * - ``f_ud_loc_pp_w0.npy``, ``phi_ud_loc_pp_w0.npy``
     - Local up-down full vertex and pp-reducible diagrams, written by the Eliashberg step except with
       ``misc.do_flex`` or ``misc.do_rpa``
     - ``[no, no, no, no, 2 niv_pp, 2 niv_pp]``

Per-rank intermediates
----------------------

When the Eliashberg step is enabled, the self-consistency loop additionally dumps the ingredients of the ladder
vertex to ``eliashberg_path``, one file per MPI rank (the Green's function a single file from rank 0), so that the
vertex can be assembled after the loop. They are
written once: in the last scheduled iteration or, when the loop converges earlier, by one more kernel pass on the
converged self-energy, whose Green's function the particle-particle bubble of the Eliashberg step uses as well. Their
leading axis holds only the irreducible momenta of the writing rank, and they are deleted once the vertex has been
built. The Eliashberg step rebuilds the inverse bare bubble of its momenta on the core box from the saved Green's
function, so the three-leg vertices and the bubble share the Green's function of the pass that wrote them. A rank that fails deletes them before it aborts the job: it first places an empty ``.aborting`` marker in
``eliashberg_path``, after which the other ranks write no more rank files (a file whose save overlaps the marker's
creation is deleted again by its own rank), and then deletes every rank file present. The folder keeps its name, its
other files and the marker. For a job killed from outside (out of memory, time limit, SIGKILL), rank 0 starts a
small shell watchdog in a session of its own when the folder is created: it deletes the rank files the same way once
rank 0 ends without reporting a normal finish, and ignores the termination signal a scheduler sends before its final
kill. Ladder runs write the first three files of the table;
with ``misc.do_flex`` or ``misc.do_rpa`` only the physical susceptibilities are written.

.. list-table::
   :header-rows: 1
   :widths: 34 30 36

   * - File
     - Quantity
     - Array layout
   * - ``giwk_core_rank_0.npy``
     - Green's function :math:`G^{\mathrm{k}}_{12}` of the pass on the full grid, on the box
       :math:`n_{\nu} + n_{\omega}` the core-box bubble reads
     - ``[nkx, nky, nkz, no, no, 2 (niv_core + niw_core)]``
   * - ``vrg_q_<channel>_rank_<r>.npy``
     - Three-leg vertex :math:`\gamma^{\Gamma;\mathrm{q}\nu}_{\mathrm{r}}` of the ladder of :math:`\Gamma_{\mathrm{r}}`
       alone, on the pp box :math:`n_{\nu}^{\mathrm{pp}} = \min(n_{\omega}, n_{\nu}) / 2` of the core box (with
       ``eliashberg.save_fq`` on the whole core box, which the streamed full vertex reads)
     - ``[nq_rank, no, no, no, no, niw_core + 1, 2 niv_pp]`` (``2 niv_core`` with ``save_fq``)
   * - ``vrg_middle_q_<channel>_rank_<r>.npy``
     - Matrix :math:`Y^{\mathrm{q}}_{\mathrm{r}}` between the three-leg vertices of the ladder vertex (see
       :func:`dgamore.sde_kernels.create_ladder_vertex_middle`)
     - ``[nq_rank, no, no, no, no, niw_core + 1]``
   * - ``chi_phys_q_<channel>_rank_<r>.npy``
     - Physical susceptibility of that rank's momenta
     - ``[nq_rank, no, no, no, no, niw_core + 1]``

Real-frequency and plain-text output
------------------------------------

The analytic continuation and a few diagnostics do not follow the n-point layout:

.. list-table::
   :header-rows: 1
   :widths: 30 34 36

   * - File
     - Quantity
     - Array layout
   * - ``spectral_function_dga.npy``
     - Band-resolved DΓA spectral function :math:`A(\mathbf{k}, \omega)`, the diagonal in the eigenbasis of
       :math:`H(\mathbf{k})`, in the full Brillouin zone, ``float32`` (written when ``do_spectrum_dga`` is enabled)
     - ``[nkx, nky, nkz, no, w_count]``
   * - ``spectral_function_dmft.npy``
     - DMFT spectral function on the same real-frequency grid and in the same momentum layout
       (written when ``do_spectrum_dmft`` is enabled)
     - ``[nkx, nky, nkz, no, w_count]``
   * - ``spectral_function_matrix_dga.npy``
     - DΓA orbital spectral matrix :math:`A_{12}(\mathbf{k}, \omega)`, off-diagonal elements included, in the
       irreducible Brillouin zone in the order of ``k_grid.irrk_ind``, ``complex64``; per momentum and frequency its
       negative eigenvalues are cut and the rest rescaled to the band-resolved trace (written when
       ``do_spectrum_dga`` is enabled)
     - ``[nk_irr, no, no, w_count]``
   * - ``spectral_function_matrix_dmft.npy``
     - DMFT orbital spectral matrix in the same layout (written when ``do_spectrum_dmft`` is enabled)
     - ``[nk_irr, no, no, w_count]``
   * - ``oz_coeff.txt``
     - Ornstein-Zernike fit of the static magnetic susceptibility of the final iteration, written once after the
       self-consistency loop, one line per orbital combination with the columns ``o1 o2 o3 o4 A xi``
     - text
   * - ``eigenvalues.txt``
     - Leading Eliashberg eigenvalues, one comma-separated line per channel and parity sector
     - text
   * - ``gap_parity.txt``
     - One line per saved gap function with its wave-symmetry label, the measured parity expectation values (of the
       sector parities ``TOU`` and ``PU``, where the sectors were solved, and of ``T``, ``P``, ``O``, ``PO``) and its
       even-frequency weight
     - text

The orbital spectral matrix keeps the irreducible zone of the four-point quantities and unfolds the same way, through
:meth:`~dgamore.two_point.TwoPoint.map_to_full_bz` on the run's grid (see above), which also rotates the orbitals of
symmetry-related momenta:

.. code-block:: python

   from dgamore.two_point import TwoPoint

   a_matrix = TwoPoint.load(f"{run}/spectral_function_matrix_dga.npy", nk, has_compressed_q_dimension=True)
   a_matrix = a_matrix.map_to_full_bz(k_grid).decompress_q_dimension().mat  # [nkx, nky, nkz, no, no, w_count]
