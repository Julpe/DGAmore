# SPDX-FileCopyrightText: 2025-2026 Julian Peil <julian.peil@tuwien.ac.at>
# SPDX-License-Identifier: MIT
#
# DGAmore - Multi-Orbital Ladder Dynamical Vertex Approximation (LDGA) &
#           Eliashberg Equation Solver for Strongly Correlated Electron Systems
"""
Global configuration singleton. This module holds the process-wide mutable state of a DGAmore run as module-level
instances of the ``*Config`` classes (``box``, ``lattice``, ``sys``, ``dmft``, ``eliashberg``,
``lambda_correction``, ``rpa``, ``self_consistency``, ``stabilization``, ``self_energy_interpolation``, ``output``,
``ana_cont``, and the ``logger``). :class:`ConfigParser` populates these from a YAML file on rank 0, after which they are
broadcast to all MPI ranks; most modules read their parameters directly off this module rather than receiving them
as arguments, so mutating a field changes behavior everywhere. Each ``*Config`` class documents its fields; the
example YAML config is ``dgamore/dga_config.yaml``.
"""

import numpy as np

import dgamore.brillouin_zone as bz
from dgamore.dga_logger import DgaLogger
from dgamore.hamiltonian import Hamiltonian


class InteractionConfig:
    r"""
    Stores the interaction parameters. Currently only ``udd_per_ineq``, ``vdd_per_ineq`` and ``jdd_per_ineq`` are
    used (local and Kanamori-type interactions); the remaining parameters are reserved for future use. The three
    lists carry one entry per inequivalent atom, indexed by ``ineq - 1``.

    :ivar list udd_per_ineq: Intra-orbital Hubbard interaction :math:`U_{\mathrm{dd}}` on the d orbitals, per
        inequivalent atom.
    :ivar float udp: Inter-orbital d-p Hubbard interaction.
    :ivar float upp: Intra-orbital Hubbard interaction :math:`U_{\mathrm{pp}}` on the p orbitals.
    :ivar float uppod: Off-diagonal p-p Hubbard interaction.
    :ivar list jdd_per_ineq: Hund's exchange :math:`J_{\mathrm{dd}}` on the d orbitals, per inequivalent atom.
    :ivar float jdp: Inter-orbital d-p exchange.
    :ivar float jpp: Hund's exchange :math:`J_{\mathrm{pp}}` on the p orbitals.
    :ivar float jppod: Off-diagonal p-p exchange.
    :ivar list vdd_per_ineq: Inter-orbital interaction :math:`V_{\mathrm{dd}}` on the d orbitals, per
        inequivalent atom.
    :ivar float vpp: Inter-orbital interaction :math:`V_{\mathrm{pp}}` on the p orbitals.
    """

    def __init__(self):
        self.udd_per_ineq: list[float] = []
        self.udp: float = 0.0
        self.upp: float = 0.0
        self.uppod: float = 0.0
        self.jdd_per_ineq: list[float] = []
        self.jdp: float = 0.0
        self.jpp: float = 0.0
        self.jppod: float = 0.0
        self.vdd_per_ineq: list[float] = []
        self.vpp: float = 0.0


class BoxConfig:
    r"""
    Stores the Matsubara frequency box sizes. The main quantities live in the core region; explicit asymptotics
    correct it with shell-region quantities. The full region is the sum of core and shell and exists for convenience.

    :ivar int niw_core: Number of positive bosonic core frequencies :math:`\omega`.
    :ivar int niv_core: Number of positive fermionic core frequencies :math:`\nu`.
    :ivar int niv_shell: Number of positive fermionic shell frequencies (asymptotic correction region); ``-1``
        takes, and a larger request is clamped to, the largest shell the DMFT one-particle box admits,
        ``niv_dmft - niv_core - niw_core``.
    :ivar int niv_full: Number of positive fermionic full-region frequencies (core + shell).
    :ivar int niv_dmft: Number of positive fermionic frequencies available in the DMFT 1-particle input.
    :ivar bool use_shell_sde: Whether the non-local Schwinger-Dyson equation also yields the self-energy on the shell
        frequencies, with the three-leg vertex :math:`\gamma^{*}_{r} = 1` there (the local irreducible vertex padded with
        :math:`U_{r}`, as in the shell correction of the susceptibility); otherwise the shell carries the DMFT
        self-energy.
    """

    def __init__(self):
        self.niw_core: int = -1
        self.niv_core: int = -1
        self.niv_shell: int = 0
        self.niv_full: int = 0
        self.niv_dmft: int = 0
        self.use_shell_sde: bool = False

    @property
    def niv_sigma(self) -> int:
        """Number of positive fermionic frequencies on which the Schwinger-Dyson equation yields the non-local
        self-energy and the self-consistency stores its iterate: ``niv_full`` with ``use_shell_sde``, else
        ``niv_core``."""
        return self.niv_full if self.use_shell_sde else self.niv_core


class LatticeConfig:
    """
    Stores the lattice parameters: the symmetries, lattice type, input Hamiltonian and input interaction. The
    momentum grid is built from the number of k-points and the lattice symmetries and is shared by the k- and
    q-dependent quantities. See ``dga_config.yaml`` or the author's master's thesis for details.

    :ivar list symmetries: The lattice symmetries (a list of :class:`KnownSymmetries` or the auto sentinel).
    :ivar str type: How the kinetic Hamiltonian is provided (e.g. ``"from_wannier90"``).
    :ivar er_input: Path(s) to the hopping input.
    :vartype er_input: str | list
    :ivar str interaction_type: How the interaction is provided (e.g. ``"from_dmft"``).
    :ivar interaction_input: Path(s) to the interaction input.
    :vartype interaction_input: str | list
    :ivar tuple nk: Number of k-points per spatial direction.
    :ivar InteractionConfig interaction: The :class:`InteractionConfig`.
    :ivar Hamiltonian hamiltonian: The :class:`Hamiltonian` instance.
    :ivar KGrid k_grid: The momentum-space :class:`KGrid`.
    """

    def __init__(self):
        self.symmetries: list[bz.KnownSymmetries] = [bz.KnownSymmetries.AUTO]
        self.type: str = "from_wannier90"
        self.er_input: str | list = "/path/to/file"
        self.interaction_type: str = "from_dmft"
        self.interaction_input: str | list = ""
        self.nk: tuple[int, int, int] = (16, 16, 1)

        self.interaction: InteractionConfig = InteractionConfig()
        self.hamiltonian: Hamiltonian = Hamiltonian()
        self.k_grid: bz.KGrid = bz.KGrid(self.nk, self.symmetries)


class SelfConsistencyConfig:
    r"""
    Stores the self-consistency-loop parameters: the maximum iteration count, the convergence criterion, the mixing
    parameter/scheme and continuation options. If ``previous_sc_path`` is set, the loop resumes from a previous run.
    The mixing scheme can be ``"linear"``, ``"pulay"`` or ``"anderson"`` (the latter two use an iteration history).
    The convergence-stabilization options live in :class:`StabilizationConfig`.

    :ivar int max_iter: Maximum number of self-consistency iterations.
    :ivar float epsilon: Relative-residual convergence threshold on the self-energy.
    :ivar float mixing: The mixing parameter :math:`\alpha`.
    :ivar str mixing_strategy: The mixing scheme (``"linear"``, ``"pulay"`` or ``"anderson"``).
    :ivar int mixing_history_length: Number of past iterations used by the accelerated mixing schemes.
    :ivar str previous_sc_path: Path to a previous self-consistency run to resume from (empty to start fresh).
    :ivar bool use_interpolated_sigma: Whether to resume from the interpolated rather than the raw self-energy.
    :ivar bool save_sigma_iterates: Whether to keep every per-iteration self-energy on disk. If False, the loop deletes
        the iterates older than the last ``mixing_history_length + 1`` iterations as it goes and, once
        ``sigma_dga.npy`` is written after the loop, all of them and their emptied subfolder.
    :ivar str sigma_iterates_subfolder_name: Subfolder name (under the output path) for the per-iteration
        self-energies the loop writes; the resolved directory is :attr:`OutputConfig.sigma_iterates_path`.
    """

    def __init__(self):
        self.max_iter: int = 20
        self.epsilon: float = 1e-4
        self.mixing: float = 0.2
        self.mixing_strategy: str = "linear"
        self.mixing_history_length: int = 3
        self.previous_sc_path: str = ""
        self.use_interpolated_sigma: bool = False
        self.save_sigma_iterates: bool = True
        self.sigma_iterates_subfolder_name: str = "Sigma_Iterates"


class StabilizationConfig:
    r"""
    Stores the convergence-stabilization options of the self-consistency loop. The susceptibility-reshaping options
    (the per-iteration lambda correction, ``use_chi_phys_restriction`` and ``use_lambda_annealing``) are mutually
    exclusive; the Jacobian tracking of ``use_jacobian_stabilization`` composes with any of them.

    :ivar bool use_lambda_correction: Whether the self-consistency loop applies the Moriya lambda correction to the
        physical susceptibility in every iteration, dispatched by the band count: single-band input uses the scalar
        correction (:class:`~dgamore.lambda_ops.LambdaCorrection`), multi-band input the matrix correction
        (:class:`~dgamore.lambda_ops.MultiOrbitalLambdaCorrection`), both honoring ``lambda_correction.type``. Wired
        as a releasing scaffold: the loop converges at ten times epsilon with the correction on,
        disables it and converges the pure map to full epsilon. Independent of the one-shot
        ``lambda_correction.perform_lambda_correction``, which takes precedence when both are enabled.
    :ivar bool use_chi_phys_restriction: Whether to restrict the physical susceptibility to the bounds of a bosonic
        susceptibility, as a releasing scaffold: the static compound blocks positive-semidefinite (a crossed mode
        pinned at twice the channel's largest healthy static value) and every finite-frequency block within the
        static maximum (see :func:`~dgamore.nonlocal_sde.restrict_chi_phys_to_positive_eigenvalues`).
    :ivar bool use_lambda_annealing: Whether to protect the self-consistency with the lambda-annealing scaffold:
        a single shared bosonic mass :math:`\lambda` (measured from the worst channel's static susceptibility
        gap, never user-chosen) is added to the inverse physical susceptibility of every channel, damped toward its
        target and annealed to exactly zero between converged phases - the final result is always pure self-consistency (the schedule and
        state live in :class:`~dgamore.lambda_ops.LambdaAnnealer`, owned by the loop). Multi-orbital-safe,
        unlike the sum-rule lambda correction.
    :ivar bool use_jacobian_stabilization: Whether the self-consistency loop tracks the leading eigenvalues of the
        Jacobian of the self-energy map from its own (iterate, proposal) pairs at no extra proposal evaluation (see
        :class:`~dgamore.jacobian_stabilization.JacobianTracker`) and flips the sign of the damping on the certified
        unstable eigendirections (arXiv:2606.04936, Eqs. 25-27), reflecting the proposal residual on them before the
        configured mixing acts; the mixing parameter of a damped Picard step is lowered to the largest value the
        measured spectrum allows (Eq. 13), never above ``self_consistency.mixing``. Flips pause while a
        susceptibility-reshaping scaffold is active. Disabled with a warning in a one-shot run
        (``self_consistency.max_iter`` 1 or ``lambda_correction.perform_lambda_correction``). A run started from a
        previous one with the flag on carries that run's certified spectrum in (its ``jacobian.npz``).
    :ivar bool use_exact_jacobian: Whether a run with ``use_jacobian_stabilization`` uses the exact Jacobian of the
        self-energy map (:mod:`~dgamore.sigma_jacobian`, exact for :math:`V = 0`): in-loop checks of at most ten
        Jacobian-vector products certify uncertain tracker modes, and a run reaching the pure fixed point writes the
        leading eigenpairs there to ``jacobian.npz`` (up to about 300 products of one to two proposals each). Disabled
        with a warning without ``use_jacobian_stabilization`` or when its memory estimate does not fit.
    """

    def __init__(self):
        self.use_lambda_correction: bool = False
        self.use_chi_phys_restriction: bool = False
        self.use_lambda_annealing: bool = False
        self.use_jacobian_stabilization: bool = False
        self.use_exact_jacobian: bool = False


class EliashbergConfig:
    """
    Stores the Eliashberg-step configuration: whether to run it, power-iteration settings, and saving options for the
    pairing/full vertex in pp notation.

    :ivar bool perform_eliashberg: Whether to solve the Eliashberg equation.
    :ivar bool save_pairing_vertex: Whether to save the singlet/triplet pairing vertices.
    :ivar bool save_fq: Whether to save the full ladder vertex (in ph notation) in the irreducible BZ.
    :ivar int n_eig: Number of leading eigenvalues/gap functions to compute per channel.
    :ivar float epsilon: Convergence tolerance for the Lanczos eigensolver.
    :ivar str symmetry: Initial gap-function symmetry (``"d-wave"``, ``"p-wave-x"``, ``"p-wave-y"``, or ``"random"``).
    :ivar bool symmetrize_degenerate_gaps: Whether to orthonormalize the gap functions within (near-)degenerate
        eigenvalue clusters and rotate each cluster to the basis adapted to the point-group mirrors, which act on the
        orbital indices as well as on the momenta (see
        :func:`~dgamore.eliashberg_solver.symmetrize_degenerate_gaps`).
    :ivar bool resolve_degenerate_multiplets: Whether sectors whose point group forces degenerate multiplets are solved
        with the block Krylov-Schur iteration, which finds every partner of a multiplet at the cost of more operator
        applications (see :func:`~dgamore.eliashberg_solver.block_size`); otherwise every sector uses the
        single-vector solve.
    :ivar bool resolve_parity_sectors: Whether to solve each channel in its two exact parity sectors and return
        both, with files named ``gap_<channel>_<parity>_<i>``: the sectors of the inversion parity, with the orbital
        action of the inversion (``"even"`` and ``"odd"`` name the parity under the frequency flip times the orbital
        exchange, which the Pauli constraint ties to the inversion parity; for one band it is the frequency parity).
        Every gap is reported with its even- and odd-frequency weights. It is switched off with a warning where
        inversion is no symmetry (see :func:`~dgamore.eliashberg_solver.check_parity_sectors`); then, as when disabled,
        the overall leading eigenpairs are returned without projection and files are named ``gap_<channel>_<i>``.
    :ivar str subfolder_name: Output subfolder name for Eliashberg results.
    """

    def __init__(self):
        self.perform_eliashberg: bool = False
        self.save_pairing_vertex: bool = False
        self.save_fq: bool = False
        self.n_eig: int = 4
        self.epsilon: float = 1e-6
        self.symmetry: str = "random"
        self.symmetrize_degenerate_gaps: bool = True
        self.resolve_degenerate_multiplets: bool = False
        self.resolve_parity_sectors: bool = True
        self.subfolder_name: str = "Eliashberg"


class LambdaCorrectionConfig:
    """
    Stores the one-shot lambda-correction configuration. Enabling ``perform_lambda_correction`` runs a one-shot DGA
    with lambda correction: it overrides ``self_consistency.max_iter`` to 1 and ``self_consistency.mixing`` to 1.0
    and applies the correction (dispatched by band count) once. It is independent of the per-iteration
    ``stabilization.use_lambda_correction`` and takes precedence when both are enabled.

    :ivar bool perform_lambda_correction: Whether to apply the one-shot Moriya lambda correction.
    :ivar str type: Correction type of the single-band scalar and the multi-band matrix correction alike: ``"spch"``
        (density and magnetic channels, each against its own sum rule) or ``"sp"`` (magnetic channel only, against
        the sum rule of both channels together).
    """

    def __init__(self):
        self.perform_lambda_correction: bool = False
        self.type: str = "spch"


class MiscConfig:
    r"""
    Stores the switches of the two bare-vertex modes. In both the non-local step takes the local irreducible vertex as
    the bare interaction, :math:`\Gamma_{r} = U_{r}`: no auxiliary susceptibility or three-leg vertex is calculated (the
    three-leg vertex is one), the physical susceptibility is the RPA susceptibility
    :math:`\chi^{\mathrm{q}}_{0}(1 + (U_{r} + V^{\mathbf{q}}_{r})\chi^{\mathrm{q}}_{0})^{-1}` of the bubble summed over
    all frequencies (box plus tail), no noise-removal term :math:`\Sigma_{\mathrm{DMFT}} - \Sigma_{\mathrm{loc}}` is
    added, and the Eliashberg pairing vertex is built from the same susceptibilities without local diagrams.

    ``do_flex`` is particle-hole FLEX: the full channel interactions, the magnetic kernel three times (its longitudinal
    and both transverse components) next to the double-counting kernel of the bare vertex
    :math:`\tfrac12(U_{\mathrm{d}} + 3U_{\mathrm{m}})`, the bare up-down interaction counted once in the pairing vertex,
    and a self-consistent run starts from the DMFT self-energy.

    ``do_rpa`` is the multi-orbital random phase approximation: the channel interactions, kernels and pairing vertex of
    ``do_flex`` evaluated on the non-interacting lattice (zero self-energy, at the chemical potential at which it holds
    the DMFT filling), once with ``max_iter`` 1, where the Eliashberg equation reads the non-interacting Green's
    function, and otherwise iterated from there (self-consistent RPA, the Eliashberg equation reading the converged
    Green's function). Its self-energy carries no DMFT part: beyond the core box it is the Hartree-Fock term and the
    :math:`1/\imath\nu` tail of the kernels.

    :ivar bool do_rpa: Whether to run the multi-orbital RPA from the non-interacting (DFT) Green's function (one shot,
        or self-consistent with ``max_iter`` above 1).
    :ivar bool do_flex: Whether to run particle-hole FLEX started from DMFT.
    """

    def __init__(self):
        self.do_rpa: bool = False
        self.do_flex: bool = False

    @property
    def bare_vertex(self) -> bool:
        """Whether the non-local step takes the bare interaction as the local irreducible vertex (either mode)."""
        return self.do_rpa or self.do_flex


class DmftConfig:
    r"""
    Stores the DMFT input-file parameters: the input path, the 1- and 2-particle data filenames, symmetrization
    options and the inequivalent-atom structure.

    :ivar str type: DMFT solver/format of the input (e.g. ``"w2dyn"``).
    :ivar str input_path: Directory containing the DMFT input files.
    :ivar str fname_1p: Filename of the 1-particle data.
    :ivar str fname_2p: Filename of the 2-particle data.
    :ivar list symmetrize_orbitals: 1-based orbital indices to symmetrize over (empty for none).
    :ivar int n_ineq: Number of inequivalent atoms.
    :ivar list ineq_ordering: Ordering of the inequivalent atoms.
    :ivar list n_bands_per_ineq: Number of bands per inequivalent atom.
    :ivar list n_p_bands_per_ineq: Number of uncorrelated (p) orbitals per inequivalent atom.
    """

    def __init__(self):
        self.type: str = "w2dyn"
        self.input_path: str = "./"
        self.fname_1p: str = "1p-data.hdf5"
        self.fname_2p: str = "g4iw_sym.hdf5"
        self.symmetrize_orbitals: list = []
        self.n_ineq: int = 1
        self.ineq_ordering: list[int] = [1]
        self.n_bands_per_ineq = []
        self.n_p_bands_per_ineq: list[int] = []


class SystemConfig:
    r"""
    Stores the physical system parameters and derived quantities updated during the run.

    :ivar float beta: Inverse temperature :math:`\beta`.
    :ivar float mu: Chemical potential :math:`\mu` (updated during self-consistency).
    :ivar float mu_dmft: Chemical potential of the DMFT input.
    :ivar float mu_non_interacting: Chemical potential at which the non-interacting lattice holds the filling :math:`n`
        (set with ``misc.do_rpa``).
    :ivar float n: Total filling :math:`n`, over every orbital of H(k).
    :ivar int n_bands: Number of correlated bands (the orbitals the self-energy and the vertices act on).
    :ivar numpy.ndarray correlated_orbitals: Indices of the correlated orbitals among the orbitals of H(k); None when
        every orbital is correlated.
    :ivar numpy.ndarray occ: Local (k-averaged) occupation matrix of the correlated orbitals.
    :ivar numpy.ndarray occ_k: Full (k-resolved) occupation matrix of the correlated orbitals.
    :ivar numpy.ndarray occ_dmft: Local occupation matrix from the DMFT input.
    :ivar list occ_dmft_per_ineq: DMFT occupation matrices per inequivalent atom.
    """

    def __init__(self):
        self.beta: float = 0.0
        self.mu: float = 0.0
        self.mu_dmft: float = 0.0
        self.mu_non_interacting: float = 0.0
        self.n: float = 0.0
        self.n_bands: int = 0
        self.correlated_orbitals: np.ndarray | None = None
        self.occ: np.ndarray = np.ndarray(0)
        self.occ_k: np.ndarray = np.ndarray(0)
        self.occ_dmft: np.ndarray = np.ndarray(0)
        self.occ_dmft_per_ineq: list[np.ndarray] = []


class SelfEnergyInterpolationConfig:
    r"""
    Stores the self-energy interpolation parameters (re-gridding to a different temperature/frequency box).

    :ivar bool do_interpolation: Whether to save the final self-energy re-gridded to ``beta_target``.
    :ivar float beta_target: Target inverse temperature :math:`\beta` of the interpolation.
    :ivar int niv_target: Target number of positive fermionic frequencies of the interpolation.
    """

    def __init__(self):
        self.do_interpolation: bool = False
        self.beta_target: float = 1.0
        self.niv_target: int = 10


class OutputConfig:
    """
    Stores the output paths.

    :ivar str output_path: Directory where the main results are written.
    :ivar bool do_plotting: Whether to produce plots (rank 0 only).
    :ivar str plotting_path: Directory where plots are written.
    :ivar str plotting_subfolder_name: Subfolder name (under ``plotting_path``) for the plots.
    :ivar str eliashberg_path: Directory where Eliashberg results are written.
    :ivar str sigma_iterates_path: Directory where the per-iteration self-energies of the self-consistency loop are
        written, the subfolder :attr:`SelfConsistencyConfig.sigma_iterates_subfolder_name` of ``output_path``.
    """

    def __init__(self):
        self.output_path: str = ""
        self.do_plotting: bool = True
        self.plotting_path: str = "./Plots/"
        self.plotting_subfolder_name: str = "Plots"
        self.eliashberg_path: str = "./Eliashberg/"
        self.sigma_iterates_path: str = "./Sigma_Iterates/"


class AnaContConfig:
    """
    Stores the analytic-continuation (maximum-entropy) configuration.

    :ivar bool do_spectrum_dga: Whether to continue the DGA Green's function to real frequencies.
    :ivar bool do_spectrum_dmft: Whether to continue the DMFT Green's function to real frequencies.
    :ivar int w_count: Number of real-frequency points.
    :ivar bool plot_spectrum: Whether to plot the resulting spectral function.
    :ivar list k_path: The k-path (list of ``(kx, ky, kz, label)`` tuples) for the spectral function.
    :ivar tuple energy_window: The real-frequency window ``(w_min, w_max)``.
    """

    def __init__(self):
        self.do_spectrum_dga: bool = False
        self.do_spectrum_dmft: bool = False
        self.w_count: int = 1001
        self.plot_spectrum: bool = False
        self.k_path: list[tuple[float, float, float, str]] = [
            (0.0, 0.0, 0.0, "Gamma"),  # default for cubic, must be in primitive k-space
            (0.0, 0.5, 0.0, "X"),
            (0.5, 0.5, 0.0, "M"),
            (0.0, 0.0, 0.0, "Gamma"),
        ]
        self.energy_window: tuple[float, float] = (-2, 3)


logger: DgaLogger
box: BoxConfig = BoxConfig()
lattice: LatticeConfig = LatticeConfig()
lambda_correction: LambdaCorrectionConfig = LambdaCorrectionConfig()
misc: MiscConfig = MiscConfig()
dmft: DmftConfig = DmftConfig()
sys: SystemConfig = SystemConfig()
output: OutputConfig = OutputConfig()
self_energy_interpolation: SelfEnergyInterpolationConfig = SelfEnergyInterpolationConfig()
self_consistency: SelfConsistencyConfig = SelfConsistencyConfig()
stabilization: StabilizationConfig = StabilizationConfig()
eliashberg: EliashbergConfig = EliashbergConfig()
ana_cont: AnaContConfig = AnaContConfig()


def validate_shell_sde() -> None:
    """Reject Jacobian options with the shell SDE before the run starts."""
    if box.use_shell_sde and (stabilization.use_jacobian_stabilization or stabilization.use_exact_jacobian):
        raise ValueError(
            "box_sizes.use_shell_sde requires both stabilization.use_jacobian_stabilization and "
            "stabilization.use_exact_jacobian to be False."
        )
