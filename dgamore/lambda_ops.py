# SPDX-FileCopyrightText: 2025-2026 Julian Peil <julian.peil@tuwien.ac.at>
# SPDX-License-Identifier: MIT
#
# DGAmore - Multi-Orbital Ladder Dynamical Vertex Approximation (LDGA) &
#           Eliashberg Equation Solver for Strongly Correlated Electron Systems
r"""
Lambda operations on the physical susceptibility - the two ways DGAmore shifts :math:`\chi^{\mathrm{q}}_{r}` by a
bosonic mass :math:`\lambda`:

- :class:`LambdaCorrection` - the Moriya sum-rule :math:`\lambda`-correction: a single constant per channel chosen
  so the momentum sum of :math:`\chi^{\mathrm{q}}_{r}` matches the local sum rule. Single-band only (a multi-orbital
  correction would be non-unique).
- :class:`MultiOrbitalLambdaCorrection` - the matrix-valued generalization of the sum-rule correction: a Hermitian
  :math:`n_{\mathrm{o}}^2\times n_{\mathrm{o}}^2` mass matrix :math:`\Lambda_r` per channel, restricted to the masses
  that keep the corrected susceptibility physical and calibrated so the momentum sum of :math:`\chi^{\mathrm{q}}_{r}`
  matches the local sum rule on the components those masses reach (a well-posed matrix root). Multi-orbital.
- :class:`LambdaAnnealer` - the lambda-annealing convergence scaffold: a bosonic mass measured from the
  susceptibility spectrum, held per convergence phase and annealed to zero, so the final result is pure
  self-consistency. Multi-orbital-safe.

All three add a bosonic mass to the inverse susceptibility (:math:`\chi_r \to (\chi_r^{-1} + \lambda)^{-1}`, with
:math:`\lambda` a scalar for the sum-rule and annealing schemes and a matrix :math:`\Lambda_r` for the multi-orbital
one); they differ only in how it is chosen and whether it survives into the final result.
"""

import os
from collections.abc import Sequence

import numpy as np
from mpi4py import MPI
from scipy import optimize as opt
from scipy.linalg import block_diag

from dgamore import config, output_files
from dgamore.four_point import FourPoint
from dgamore.local_four_point import LocalFourPoint
from dgamore.mpi_utils import MpiDistributor
from dgamore.n_point_base import SpinChannel


class LambdaCorrection:
    r"""
    Moriya :math:`\lambda`-correction of the physical susceptibility. The non-local susceptibility is shifted by a
    single constant :math:`\lambda` (per channel) so its momentum sum matches the corresponding local sum rule.
    Single-band only, since a multi-orbital correction would be a non-unique multidimensional problem. All methods
    are stateless (the sum-rule targets and the determined :math:`\lambda` are read/written from files/config).
    The per-iteration correction writes each channel's :math:`\lambda` into its caller's ``lambda_previous`` dict.
    """

    _BRACKET_OFFSET = 1e-6  # relative offset of each bracket end inside the branch
    _BRACKET_DELTA = 0.1  # offset above the lower end of the first open upper end and of the open-branch fallback
    _BRACKET_XTOL = 1e-7  # absolute tolerance of Brent's method on lambda
    _MAX_BRACKET_DOUBLINGS = 60  # doublings of the open upper end's distance from the lower one before giving up
    _BRACKET_SCAN_POINTS = 64  # equal steps scanned across a closed branch whose upper end has no sign change

    @staticmethod
    def get_lambda_start(chi_r: np.ndarray) -> float:
        r"""
        Returns the lower bound for :math:`\lambda`, i.e. the value at which the corrected susceptibility at
        :math:`\omega = 0` would first diverge (:math:`-\min_{\mathbf{q}} 1/\chi^{(\mathbf{q},\omega=0)}_{r}`). The
        search starts just above it.

        :param chi_r: Physical susceptibility in the irreducible BZ with a trailing bosonic frequency axis,
            shape ``[q, w]``.
        :return: The starting (lower-bound) value of :math:`\lambda`.
        """
        w0 = chi_r.shape[-1] // 2
        return -np.min(1.0 / chi_r[..., w0].real)

    @staticmethod
    def get_lambda_branch(chi_r: np.ndarray) -> tuple[float, float]:
        r"""
        Returns the interval of :math:`\lambda` that carries the physical root of the sum-rule function
        :math:`\sum_{\mathrm{q}} (1/\chi^{\mathrm{q}}_{r} + \lambda)^{-1}`, chosen so the corrected susceptibility is
        positive at :math:`\omega = 0` and keeps a positive real part at every finite-frequency entry that had one. Its
        lower end is the larger of the static bound (:meth:`get_lambda_start`) and the largest
        :math:`-\mathrm{Re}(1/\chi^{\mathrm{q}}_{r})` over the :math:`\omega \neq 0` entries with a positive real part;
        its upper end is the smallest pole :math:`-1/\mathrm{Re}\,\chi^{\mathrm{q}}_{r}` above it of an entry with a
        negative real part, infinite when there is none.

        :param chi_r: Physical susceptibility in the irreducible BZ with a trailing bosonic frequency axis,
            shape ``[q, w]``.
        :return: A tuple of (i) the lower end of the branch and (ii) the next pole above it, infinite when no entry
            places one there.
        """
        lower = float(LambdaCorrection.get_lambda_start(chi_r))
        finite = np.delete(chi_r, chi_r.shape[-1] // 2, axis=-1)
        lower = max(lower, float(np.max(-(1.0 / finite[finite.real > 0.0]).real, initial=-np.inf)))
        poles = -1.0 / chi_r.real[chi_r.real < 0.0]
        return lower, float(np.min(poles, initial=np.inf, where=poles > lower))

    @staticmethod
    def apply_lambda(chi_r: np.ndarray, lambda_: float) -> np.ndarray:
        r"""
        Applies the :math:`\lambda`-correction :math:`\chi_r \to (1/\chi_r + \lambda)^{-1}` to the susceptibility.

        :param chi_r: Physical susceptibility array.
        :param lambda_: The correction shift :math:`\lambda`.
        :return: The corrected susceptibility, same shape as ``chi_r``.
        """
        return 1.0 / (1.0 / chi_r + lambda_)

    @staticmethod
    def find_lambda(
        chi_r_mat: np.ndarray,
        chi_r_loc_sum: complex,
        delta: float = 0.1,
        eps: float = 1e-7,
        maxiter: int = 1000,
    ) -> float:
        r"""
        Finds :math:`\lambda` such that the momentum-summed corrected susceptibility matches the local sum
        ``chi_r_loc_sum`` via a Newton-like iteration. The momentum sum is evaluated over the irreducible BZ using
        the per-point multiplicities. When a Newton step would lower :math:`\lambda` below the current value the
        step size ``delta`` is halved and the search is reset just above the divergence bound.

        :param chi_r_mat: Physical susceptibility in the irreducible BZ, shape ``[q, w]``.
        :param chi_r_loc_sum: Target value: the local susceptibility sum (already divided by :math:`\beta`).
        :param delta: Initial offset above the divergence bound and step size for the bisection-style reset.
        :param eps: Convergence tolerance on the real part of the sum-rule residual.
        :param maxiter: Maximum number of iterations before giving up (logs a warning and returns the last value).
        :return: The converged :math:`\lambda` (or the last value reached if not converged).
        """
        lambda_start = LambdaCorrection.get_lambda_start(chi_r_mat)
        lambda_: float = lambda_start + delta
        factor = 1 / config.sys.beta / config.lattice.k_grid.nk_tot

        for _ in range(maxiter):
            chi_lam = LambdaCorrection.apply_lambda(chi_r_mat, lambda_)
            chir_sum = (config.lattice.k_grid.irrk_count[:, None] * chi_lam).sum() * factor
            f_lam = chir_sum - chi_r_loc_sum
            fp_lam = -(config.lattice.k_grid.irrk_count[:, None] * chi_lam**2).sum() * factor
            # NB: a vanishing fp_lam is intentional here - the resulting (inf) Newton step is what triggers the
            # delta-halving reset branch below, so it must NOT be guarded against.
            lambda_new = lambda_ - (f_lam / fp_lam).real

            if abs(f_lam.real) < eps:
                return lambda_new

            if lambda_new < lambda_:
                delta /= 2
                lambda_ = lambda_start + delta
            else:
                lambda_ = lambda_new

        config.logger.warning(f"Lambda correction did not converge within {maxiter} iterations.")
        return lambda_

    @staticmethod
    def find_lambda_bounded(
        chi_r_mat: np.ndarray, chi_r_loc_sum: complex, lambda_previous: float | None = None
    ) -> tuple[float, bool]:
        r"""
        Finds :math:`\lambda` such that the momentum-summed corrected susceptibility matches the local sum
        ``chi_r_loc_sum`` by bracketing the root inside the branch of :meth:`get_lambda_branch`, where the sum-rule
        residual falls off from the lower end, and solving with Brent's method on the residual in double precision. Both
        bracket ends sit a relative ``1e-6`` inside the branch; a ``lambda_previous`` inside the branch halves the
        bracket, an open upper end is moved outward by doubling its distance from the lower end until the residual turns
        negative (at most ``_MAX_BRACKET_DOUBLINGS`` times, else the no-root fallback is taken), and a closed upper end
        whose residual is not negative is replaced by the first of ``64`` equal steps across the branch that is.

        :param chi_r_mat: Physical susceptibility in the irreducible BZ, shape ``[q, w]``.
        :param chi_r_loc_sum: Target value: the local susceptibility sum (already divided by :math:`\beta`).
        :param lambda_previous: The previous iteration's :math:`\lambda`, a genuine sum-rule root, which halves the
            bracket when it lies inside the branch.
        :return: A tuple of (i) the :math:`\lambda` solving the sum rule inside the branch, or, when the residual has no
            sign change there, the no-root fallback, and (ii) whether that fallback was taken. The fallback is
            ``lambda_previous`` when it lies inside the branch, else the neutral value: zero when zero lies inside the
            branch, the branch midpoint on a closed branch, or the lower end plus ``_BRACKET_DELTA`` on an open one.
        """
        chi_r_mat = chi_r_mat.astype(np.complex128, copy=False)
        lambda_lo, lambda_hi = LambdaCorrection.get_lambda_branch(chi_r_mat)
        factor = 1 / config.sys.beta / config.lattice.k_grid.nk_tot
        offset = LambdaCorrection._BRACKET_OFFSET

        def residual(lambda_: float) -> float:
            chi_lam = LambdaCorrection.apply_lambda(chi_r_mat, lambda_)
            return ((config.lattice.k_grid.irrk_count[:, None] * chi_lam).sum() * factor - chi_r_loc_sum).real

        lower = lambda_lo + offset * max(1.0, abs(lambda_lo))
        upper = np.inf if np.isinf(lambda_hi) else lambda_hi - offset * max(1.0, abs(lambda_hi))
        branch_lower, branch_upper = lower, upper

        if lambda_previous is not None and lower < lambda_previous < upper:
            if residual(lambda_previous) > 0.0:
                lower = lambda_previous
            else:
                upper = lambda_previous

        if np.isinf(upper):
            upper = max(lower, lambda_lo + LambdaCorrection._BRACKET_DELTA)
            for _ in range(LambdaCorrection._MAX_BRACKET_DOUBLINGS):
                if residual(upper) < 0.0:
                    break
                upper = lambda_lo + 2.0 * (upper - lambda_lo)
            else:
                # no sign change within reach of the doublings: the no-root fallback below decides
                config.logger.warning("Lambda correction could not bracket the sum-rule root inside the branch.")
                upper = lower
        elif residual(upper) >= 0.0:
            scan = np.linspace(lower, upper, LambdaCorrection._BRACKET_SCAN_POINTS)
            upper = next((trial for trial in scan if residual(trial) < 0.0), lower)

        if upper <= lower or residual(lower) <= 0.0:
            has_genuine_previous = lambda_previous is not None and branch_lower < lambda_previous < branch_upper
            if has_genuine_previous:
                fallback, which = lambda_previous, f"the previous iteration's lambda {lambda_previous:.6f}"
            elif branch_lower < 0.0 < branch_upper:
                fallback, which = 0.0, "zero (no correction)"
            elif np.isinf(branch_upper):
                fallback, which = lambda_lo + LambdaCorrection._BRACKET_DELTA, "the lower end plus delta"
            else:
                fallback, which = 0.5 * (branch_lower + branch_upper), "the branch midpoint"
            config.logger.warning(
                f"Lambda correction found no sum-rule root on the branch ({lambda_lo:.6f}, {lambda_hi:.6f}); "
                f"keeping {which}."
            )
            return fallback, True

        return float(opt.brentq(residual, lower, upper, xtol=LambdaCorrection._BRACKET_XTOL)), False

    @staticmethod
    def _warm_start_suffix(lambda_previous: dict | None, channel: SpinChannel) -> str:
        r"""
        Returns the log line's suffix naming the warm start the bracketed search was seeded with, or an empty string
        when the Newton search ran.

        :param lambda_previous: The per-iteration :math:`\lambda` of each corrected channel, keyed by the channel
            value, or ``None`` for the one-shot correction.
        :param channel: Spin channel of the object (see :class:`SpinChannel`).
        :return: The suffix appended to the determined-lambda log line.
        """
        if lambda_previous is None:
            return ""
        previous = lambda_previous.get(channel.value)
        start = "none" if previous is None else f"{previous:.6f}"
        return f" (bounded, warm start from {start})"

    @staticmethod
    def perform_single(
        chi_r: FourPoint, chi_r_loc_sum: complex, lambda_previous: dict | None = None
    ) -> tuple[FourPoint, float]:
        r"""
        Performs the :math:`\lambda`-correction on the physical susceptibility for a single spin channel. Only
        works for single-band systems, since a multi-orbital correction would be a non-unique multidimensional
        problem.

        :param chi_r: Physical (single-band) susceptibility in the irreducible BZ.
        :param chi_r_loc_sum: Target local susceptibility sum (already divided by :math:`\beta`).
        :param lambda_previous: The per-iteration :math:`\lambda` of each corrected channel, keyed by the channel
            value: when given, :meth:`find_lambda_bounded` runs warm-started with this channel's entry and the
            determined :math:`\lambda` is written back into the dict only when it is a genuine sum-rule root, so a
            fallback value never persists into the next iteration's warm start; ``None`` runs :meth:`find_lambda`.
        :return: A tuple of (i) the corrected susceptibility in the irreducible BZ and half bosonic frequency
            range, and (ii) the determined :math:`\lambda`.
        """
        chi_r = chi_r.to_full_niw_range_by_conjugation()
        chi_r_mat = chi_r.compress_q_dimension().mat.squeeze()
        if lambda_previous is None:
            lambda_r = LambdaCorrection.find_lambda(chi_r_mat, chi_r_loc_sum)
        else:
            lambda_r, is_fallback = LambdaCorrection.find_lambda_bounded(
                chi_r_mat, chi_r_loc_sum, lambda_previous.get(chi_r.channel.value)
            )
            if not is_fallback:
                lambda_previous[chi_r.channel.value] = lambda_r
        chi_r.mat = LambdaCorrection.apply_lambda(chi_r_mat, lambda_r)[:, None, None, None, None, :]
        return chi_r.to_half_niw_range(), lambda_r

    @staticmethod
    def perform(chi_phys_q_r: FourPoint, quiet: bool = False, lambda_previous: dict | None = None) -> FourPoint:
        r"""
        Performs the :math:`\lambda`-correction on the physical susceptibility. If 'spch' is specified, the lambda
        correction is performed on both the density and magnetic channel, whereas only the magnetic channel is
        corrected if 'sp' is specified as :math:`\lambda`-correction type in the config. The local susceptibility
        sum-rule target is read from the saved local susceptibilities, and the determined :math:`\lambda` is
        appended to a text file.

        :param chi_phys_q_r: The momentum-dependent physical susceptibility :math:`\chi^{\mathrm{q}}_{r}` to correct.
        :param quiet: If ``True``, the determined :math:`\lambda` is not appended to the lambda text file. Note the
            'sp' type reads the *saved* density susceptibility from file, so quiet evaluations use the last
            really-saved one.
        :param lambda_previous: The per-iteration :math:`\lambda` of each corrected channel, keyed by the channel value,
            passed to :meth:`perform_single`; ``None`` uses the Newton search of :meth:`find_lambda`.
        :return: The :math:`\lambda`-corrected physical susceptibility (unchanged for 'sp' in non-magnetic
            channels).
        :raises ValueError: If the configured lambda-correction type is neither 'spch' nor 'sp'.
        """
        logger = config.logger

        if config.lambda_correction.type.lower() not in ["spch", "sp"]:
            raise ValueError("Lambda correction type must be either 'spch' or 'sp'.")

        logger.info(f"Lambda correction type set to '{config.lambda_correction.type}'.")

        if config.lambda_correction.type.lower() == "spch":
            logger.info(f"Performing lambda correction for {chi_phys_q_r.channel.value} channel.")
            chi_r_loc = LocalFourPoint.load(
                output_files.npy_path(config.output.output_path, output_files.local_name("chi", chi_phys_q_r.channel)),
                chi_phys_q_r.channel,
                num_vn_dimensions=0,
            ).to_full_niw_range_by_conjugation()
            suffix = LambdaCorrection._warm_start_suffix(lambda_previous, chi_phys_q_r.channel)
            chi_phys_q_r, lambda_r = LambdaCorrection.perform_single(
                chi_phys_q_r, chi_r_loc.mat.sum() / config.sys.beta, lambda_previous
            )
            chi_r_loc.free()
            logger.info(
                f"Lambda correction for the {chi_phys_q_r.channel.value} channel applied with lambda = "
                f"{lambda_r:.6f}{suffix}."
            )

            if not quiet:
                with open(
                    os.path.join(config.output.output_path, f"lambda_{config.lambda_correction.type}.txt"), "a"
                ) as f:
                    f.write(f"lambda_{chi_phys_q_r.channel.value}: {lambda_r}\n")

            return chi_phys_q_r

        # else: "sp"
        if chi_phys_q_r.channel != SpinChannel.MAGN:
            return chi_phys_q_r

        logger.info(f"Performing lambda correction for magn channel.")
        chi_phys_q_dens = FourPoint.load(
            output_files.npy_path(
                config.output.output_path, output_files.channel_name(output_files.CHI_PHYS_Q, SpinChannel.DENS)
            ),
            SpinChannel.DENS,
            num_vn_dimensions=0,
        ).to_full_niw_range_by_conjugation()

        chi_dens_loc, chi_magn_loc = [
            LocalFourPoint.load(
                output_files.npy_path(config.output.output_path, output_files.local_name("chi", channel)),
                channel,
                num_vn_dimensions=0,
            ).to_full_niw_range_by_conjugation()
            for channel in [SpinChannel.DENS, SpinChannel.MAGN]
        ]

        chi_magn_loc_sum = (chi_dens_loc.mat + chi_magn_loc.mat).sum() - 1 / config.lattice.k_grid.nk_tot * (
            config.lattice.k_grid.irrk_count[:, None, None, None, None, None] * chi_phys_q_dens.mat
        ).sum()
        suffix = LambdaCorrection._warm_start_suffix(lambda_previous, chi_phys_q_r.channel)
        chi_phys_q_r, lambda_r = LambdaCorrection.perform_single(
            chi_phys_q_r, chi_magn_loc_sum / config.sys.beta, lambda_previous
        )
        logger.info(f"Lambda correction 'sp' applied. Lambda for magn channel is: {lambda_r:.6f}{suffix}.")

        if not quiet:
            with open(os.path.join(config.output.output_path, f"lambda_{config.lambda_correction.type}.txt"), "a") as f:
                f.write(f"lambda_{chi_phys_q_r.channel.value}: {lambda_r}\n")

        return chi_phys_q_r


class MultiOrbitalLambdaCorrection:
    r"""
    Matrix-valued Moriya :math:`\lambda`-correction for multi-orbital ladder D\ :math:`\Gamma`\ A. The single-band
    :class:`LambdaCorrection` shifts the scalar inverse susceptibility by one number; here the mass is a
    :math:`n_{\mathrm{o}}^2\times n_{\mathrm{o}}^2` matrix :math:`\Lambda_r` added to the compound inverse
    susceptibility :math:`(\chi^{\mathrm{q}}_{r})^{-1} \to (\chi^{\mathrm{q}}_{r})^{-1} + \Lambda_r`, calibrated so the
    momentum- and frequency-summed corrected susceptibility matches the local (AIM) sum rule on the components the
    allowed masses reach. The allowed masses (:meth:`_allowed_basis`) keep the corrected susceptibility physical: they
    are Hermitian (:math:`\Lambda_{1234} = \Lambda^*_{4321}`), equal to their exchange
    (:math:`\Lambda_{1234} = \Lambda_{3412}`), invariant under the site group of an auto-discovered grid
    (:meth:`_site_transforms`), zero between atoms and, when DMFT occupations are known, free of the entries linking two
    inter-orbital pairs of unequal occupation, which would shift the :math:`1/(i\omega)^2` moment
    (:meth:`_tail_coefficient`). Unknowns and matched sum-rule components span the same space (a well-posed matrix root
    problem, not a rugged optimization). The single-site AIM carries no inter-atom correlation, so those components of
    the target are not matched, and the corrected susceptibility carries them from the lattice through the matrix
    inverse. With ``spch`` both channels are corrected with independent :math:`\Lambda_d, \Lambda_m`; with ``sp`` only
    the magnetic channel is, against the sum rule of both channels together (see :meth:`perform`).

    The calibration is done in complex128 (the near-singular static inversions that dominate the sum rule are
    least trustworthy in the object's native complex64). Since the mass commutes with the site group, the converged
    :math:`\Lambda_r` is applied to the irreducible-BZ representatives and the downstream
    :meth:`~dgamore.n_point_base.IAmNonLocal.map_to_full_bz` reconstructs the corrected full-BZ susceptibility
    consistently.

    Crucially the momentum sum is evaluated over the FULL Brillouin zone, not by weighting the irreducible-BZ value
    with its multiplicity: symmetry-related momenta carry orbitally-rotated susceptibility matrices
    :math:`D\chi D^\dagger`, so the off-diagonal orbital components of the sum only come out right after the star is
    summed explicitly. Only the irreducible wedge is kept resident, though: the cached compound susceptibility lives
    on the wedge and every sum-rule evaluation expands one bosonic-frequency slice at a time to the full BZ with
    exactly the transformation of ``map_to_full_bz`` (:meth:`_expand_compound_slice_to_full_bz`, dtype-preserving on
    the raw array). The corrected susceptibility is evaluated in resolvent form,
    :math:`(\chi^{-1} + \Lambda)^{-1} = (\mathbb{1} + \chi\Lambda)^{-1}\chi`, so :math:`\chi^{-1}` is never formed:
    the high-frequency ladder tails where :math:`\chi` crosses zero (and :math:`1/\chi` blows up) enter the sum rule
    harmlessly, and the only remaining susceptibility inversion is the single static slice the feasibility/gap
    machinery diagonalizes. For a single band (:math:`N_o=1`) the matrix collapses to a scalar and this reduces
    exactly to :class:`LambdaCorrection`.
    """

    _DELTA = 0.1  # initial offset of Lambda_0 above the static-feasibility bound
    _EPS = 1e-6  # convergence tol on the Frobenius norm of the sum-rule residual; at the complex64 input floor
    # (~1e-7), a tighter target would not converge on single-precision susceptibilities and only spuriously warn
    _MAXITER = 100  # maximum number of Newton iterations before giving up
    _MAX_LINE_SEARCH = 40  # maximum step halvings in the damped line search
    _GAP_TOL = 1e-6  # static-gap floor min_q lambda_min(Herm(chi^-1 + Lambda)); set above the complex64 input
    # noise (~1e-7): a smaller gap is unresolvable given the single-precision susceptibility feeding the calibration
    _MAX_START_DOUBLINGS = 40  # doublings of the start offset above the feasibility bound before giving up
    _OCC_DEGENERACY_TOL = 1e-2  # occupation splits below this count as degenerate: above the DMFT QMC noise
    # (1e-4 .. 1e-3), far below crystal-field splits; the 1/(iw)^2 moment shift scales with the split squared

    @staticmethod
    def get_lambda_start_matrix(chi_inv_static: np.ndarray) -> float:
        r"""
        Returns the scalar feasibility bound for :math:`\Lambda`: the smallest shift
        :math:`-\min_{\mathbf{q}}\lambda_{\min}(\mathrm{Herm}((\chi^{(\mathbf{q},\omega=0)}_{r})^{-1}))` at which
        :math:`\mathrm{Herm}((\chi^{(\mathbf{q},\omega=0)}_{r})^{-1}) + \lambda\mathbb{1}` first becomes positive
        definite. The matrix generalization of :meth:`LambdaCorrection.get_lambda_start`.

        Only the STATIC (:math:`\omega=0`) blocks are passed: the domain constraint binds at :math:`\omega=0`
        (:math:`\mathrm{Herm}(\chi^{-1})` grows like :math:`\omega^2`), while the high-frequency ladder tails, where
        :math:`\chi` is small and its inverse blows up, are not genuine poles of the collective mode and must not set
        the bound.

        :param chi_inv_static: Inverse compound susceptibility at :math:`\omega=0`, shape ``[nq, no^2, no^2]``.
        :return: The lower-bound shift (Newton starts just above it).
        """
        herm = 0.5 * (chi_inv_static + np.conj(np.swapaxes(chi_inv_static, -1, -2)))
        return float(-np.linalg.eigvalsh(herm).min())

    @staticmethod
    def _static_gap(chi_inv_static: np.ndarray, lambda_mat: np.ndarray) -> float:
        r"""
        Returns :math:`\min_{\mathbf{q}}\lambda_{\min}(\mathrm{Herm}((\chi^{(\mathbf{q},\omega=0)}_{r})^{-1} +
        \Lambda))` over the static blocks - strictly positive iff :math:`\Lambda` lies in the domain where the corrected
        susceptibility is well defined at the binding (:math:`\omega=0`) frequency.

        :param chi_inv_static: Inverse compound susceptibility at :math:`\omega=0`, shape ``[nq, no^2, no^2]``.
        :param lambda_mat: The mass matrix :math:`\Lambda`, shape ``[no^2, no^2]``.
        :return: The smallest eigenvalue of the shifted Hermitian static inverse over all momenta.
        """
        shifted = chi_inv_static + lambda_mat
        herm = 0.5 * (shifted + np.conj(np.swapaxes(shifted, -1, -2)))
        return float(np.linalg.eigvalsh(herm).min())

    @staticmethod
    def _expand_compound_slice_to_full_bz(slice_irr: np.ndarray, q_grid) -> np.ndarray:
        r"""
        Expands one compound bosonic-frequency slice from the irreducible wedge to the full Brillouin zone on the
        raw array, applying exactly the transformation of :meth:`~dgamore.n_point_base.IAmNonLocal.map_to_full_bz`:
        the ``irrk_inv`` gather plus, in auto-symmetry mode, the per-k orbital rotation
        (:func:`~dgamore.symmetry_reduction.apply_auto_orbital_transform`). Works dtype-preserving on the raw array
        because the object route would coerce the calibration's complex128 back to the complex64 storage dtype.
        Both the gather and the (anti)unitary rotation commute with the compound inversion, so the slice may equally
        be the susceptibility or its cached inverse.

        :param slice_irr: Compound slice over the irreducible BZ, shape ``[nq_irr, no^2, no^2]``.
        :param q_grid: The momentum grid carrying ``irrk_inv`` and the optional auto-mode orbital rotations.
        :return: The compound slice over the full BZ, shape ``[nq, no^2, no^2]``, same dtype as the input.
        """
        full = np.take(slice_irr, q_grid.irrk_inv.ravel(), axis=0)
        if q_grid.is_auto:
            nk_tot = full.shape[0]
            full = MultiOrbitalLambdaCorrection._rotate_compound(
                full,
                q_grid._auto_us.reshape(nk_tot, *q_grid._auto_us.shape[3:]),
                q_grid._auto_sigmas.reshape(-1),
                q_grid._auto_conjs.reshape(-1),
            )
        return full

    @staticmethod
    def _rotate_compound(stack: np.ndarray, us: np.ndarray, sigmas: np.ndarray, conjs: np.ndarray) -> np.ndarray:
        r"""
        Applies the per-entry orbital transformation :math:`(\sigma, U, \mathrm{conj})` of
        :func:`~dgamore.symmetry_reduction.apply_auto_orbital_transform` to a stack of compound matrices.

        :param stack: Compound matrices, shape ``[n, no^2, no^2]``.
        :param us: One orbital unitary per matrix, shape ``[n, no, no]``.
        :param sigmas: One sign per matrix, shape ``[n]``.
        :param conjs: One conjugation flag per matrix, shape ``[n]``.
        :return: The transformed stack, same shape and dtype as ``stack``.
        """
        from dgamore import symmetry_reduction

        n, no2 = stack.shape[0], stack.shape[-1]
        n_bands = int(round(np.sqrt(no2)))
        # compound rows pair (o1 o2), columns (o4 o3); the rotation acts on the [o1, o2, o3, o4] layout
        four = stack.reshape(n, n_bands, n_bands, n_bands, n_bands).transpose(0, 1, 2, 4, 3)
        four = symmetry_reduction.apply_auto_orbital_transform(
            np.ascontiguousarray(four), us=us, sigmas=sigmas, conjs=conjs, num_orbital_dimensions=4
        )
        return np.ascontiguousarray(four.transpose(0, 1, 2, 4, 3)).reshape(n, no2, no2)

    @staticmethod
    def _transform(lambda_mat: np.ndarray, u: np.ndarray) -> np.ndarray:
        r"""
        Returns the mass rotated by the orbital unitary :math:`U` of a symmetry operation, with the action the
        operation has on the susceptibility (:meth:`_rotate_compound`). A :math:`\Lambda` invariant under every
        operation of the site group keeps the corrected susceptibility covariant.

        :param lambda_mat: The mass matrix :math:`\Lambda`, shape ``[no^2, no^2]``.
        :param u: The orbital unitary, shape ``[no, no]``.
        :return: The rotated mass, shape ``[no^2, no^2]``.
        """
        return MultiOrbitalLambdaCorrection._rotate_compound(
            lambda_mat[None], u[None], np.ones(1), np.zeros(1, dtype=bool)
        )[0]

    @staticmethod
    def _site_transforms(q_grid) -> list[np.ndarray]:
        r"""
        Returns the orbital unitaries of the site group: the unitary, sign-free symmetry operations of an
        auto-discovered grid that fix :math:`\mathbf{q} = 0`. A momentum-independent mass keeps the corrected
        susceptibility covariant iff it commutes with all of them. Named symmetries act on momenta alone, so they
        give none.

        :param q_grid: The momentum grid.
        :return: The orbital unitaries, each of shape ``[no, no]`` (empty for a grid without auto-discovered
            symmetries).
        """
        if not q_grid.is_auto:
            return []
        from dgamore import symmetry_reduction

        gamma = np.zeros(1, dtype=int)
        stabilizers = symmetry_reduction.stabilizer_unitaries(q_grid._auto_group, tuple(q_grid.nk), gamma)
        return [u for positions, u in stabilizers if positions.size]

    @staticmethod
    def _local_density_matrix(transforms: Sequence[np.ndarray]) -> np.ndarray | None:
        r"""
        Returns the local density matrix :math:`\rho_{12} = \langle c^\dagger_1 c_2 \rangle` of the DMFT
        (:data:`config.sys.occ_dmft_per_ineq`), block diagonal along ``config.dmft.ineq_ordering`` (one inequivalent
        atom when unset) and averaged over the site group, :math:`\rho \to \overline{U^* \rho\, U^T}`, so the
        occupations the symmetry makes equal are exactly equal.

        :param transforms: Orbital unitaries of the site group, each of shape ``[no, no]``.
        :return: The density matrix, shape ``[no, no]``, or ``None`` without DMFT occupations.
        """
        occ = config.sys.occ_dmft_per_ineq
        if not occ:
            return None
        rho = block_diag(*[np.asarray(occ[i - 1]) for i in (config.dmft.ineq_ordering or [1])]).astype(np.complex128)
        if transforms:
            rho = np.mean([u.conj() @ rho @ u.T for u in transforms], axis=0)
        return rho

    @staticmethod
    def _tail_coefficient(rho: np.ndarray) -> np.ndarray:
        r"""
        Returns the :math:`1/(i\omega)` coefficient of the susceptibility in the compound layout, for the operator
        ordering :math:`\langle T c_1 c^\dagger_2 c_3 c^\dagger_4 \rangle` of the susceptibility:
        :math:`C_{1234} = \langle [c_1 c^\dagger_2, c_3 c^\dagger_4] \rangle = \delta_{14} \rho_{23} - \delta_{23}
        \rho_{41}`. Eigenvalues of :math:`\rho` closer than :data:`_OCC_DEGENERACY_TOL` are first merged to their mean.
        A mass with :math:`C \Lambda C = 0` leaves the :math:`1/(i\omega)^2` moment of the corrected susceptibility
        unchanged; in the eigenbasis of :math:`\rho` this sets :math:`\Lambda_{1234} = 0` whenever
        :math:`n_1 \neq n_2` and :math:`n_3 \neq n_4`.

        :param rho: The local density matrix, shape ``[no, no]``.
        :return: The coefficient :math:`C`, shape ``[no^2, no^2]``.
        """
        n_bands = rho.shape[0]
        occupations, vectors = np.linalg.eigh(0.5 * (rho + rho.conj().T))
        merged, first = occupations.copy(), 0
        for i in range(1, n_bands + 1):
            if i == n_bands or occupations[i] - occupations[i - 1] > MultiOrbitalLambdaCorrection._OCC_DEGENERACY_TOL:
                merged[first:i] = occupations[first:i].mean()
                first = i
        rho = (vectors * merged) @ vectors.conj().T
        delta = np.eye(n_bands)
        four = np.einsum("ad,bc->abcd", delta, rho) - np.einsum("bc,da->abcd", delta, rho)
        return four.transpose(0, 1, 3, 2).reshape(n_bands**2, n_bands**2)

    @staticmethod
    def _exchange(lambda_mat: np.ndarray) -> np.ndarray:
        r"""
        Returns the exchanged mass :math:`\Lambda_{1234} \to \Lambda_{3412}`, the reversal of all four orbital axes
        of the compound layout. A mass equal to its exchange keeps the operator-exchange symmetry
        :math:`\chi^{(\mathbf{q},\omega)}_{1234} = \chi^{(-\mathbf{q},-\omega)}_{3412}` of the corrected susceptibility.

        :param lambda_mat: The mass matrix :math:`\Lambda`, shape ``[no^2, no^2]``.
        :return: The exchanged mass, same shape.
        """
        n_bands = int(round(np.sqrt(lambda_mat.shape[0])))
        return lambda_mat.reshape((n_bands,) * 4).transpose(3, 2, 1, 0).reshape(lambda_mat.shape)

    @staticmethod
    def _allowed_basis(
        no2: int, on_site: np.ndarray, transforms: Sequence[np.ndarray] = (), tail: np.ndarray | None = None
    ) -> np.ndarray:
        r"""
        Returns an orthonormal basis, under :math:`\mathrm{Re}\,\mathrm{tr}(A^\dagger B)`, of the masses that keep the
        corrected susceptibility physical: Hermitian (:math:`\Lambda_{1234} = \Lambda^*_{4321}`), equal to their
        exchange (:meth:`_exchange`), supported on the ``on_site`` entries, invariant under every orbital unitary in
        ``transforms`` (:meth:`_transform`) and, when ``tail`` is given, with :math:`C \Lambda C = 0`. The basis spans
        the null space of these linear constraints within the Hermitian on-site matrices.

        :param no2: Compound dimension :math:`n_{\mathrm{o}}^2`.
        :param on_site: Boolean mask of the entries the mass may populate, shape ``[no^2, no^2]``.
        :param transforms: Orbital unitaries of the site group, each of shape ``[no, no]``.
        :param tail: The high-frequency coefficient :math:`C` of the susceptibility, shape ``[no^2, no^2]``.
        :return: The basis as columns of flattened compound matrices, shape ``[no^2 * no^2, m]``, complex.
        """
        coords = []
        for i in range(no2):
            for j in range(i, no2):
                if not on_site[i, j]:
                    continue
                e = np.zeros((no2, no2), dtype=np.complex128)
                if i == j:
                    e[i, i] = 1.0
                    coords.append(e)
                    continue
                e[i, j] = e[j, i] = np.sqrt(0.5)
                coords.append(e)
                e = np.zeros((no2, no2), dtype=np.complex128)
                e[i, j], e[j, i] = 1j * np.sqrt(0.5), -1j * np.sqrt(0.5)
                coords.append(e)

        def violations(lam: np.ndarray) -> np.ndarray:
            parts = [lam - MultiOrbitalLambdaCorrection._exchange(lam)]
            parts += [lam - MultiOrbitalLambdaCorrection._transform(lam, u) for u in transforms]
            if tail is not None:
                parts.append(tail @ lam @ tail)
            flat = np.concatenate([part.reshape(-1) for part in parts])
            return np.concatenate([flat.real, flat.imag])

        hermitian = np.stack([e.reshape(-1) for e in coords], axis=1)
        # ponytail: one thin SVD of the stacked 2 n_ops no^4 x no^4 constraints (~300 MB for 5 orbitals under O_h)
        constraints = np.stack([violations(e) for e in coords], axis=1)
        singular, vh = np.linalg.svd(constraints, full_matrices=False)[1:]
        rank = int(np.sum(singular > 1e-10 * singular.max()))
        return hermitian @ vh[rank:].conj().T

    @staticmethod
    def _residual(chi_qw: np.ndarray, lambda_mat: np.ndarray, s_r: np.ndarray, beta: float, nk_tot: int, q_grid=None):
        r"""
        Returns the Hermitian sum-rule residual :math:`G(\Lambda) = (\beta n_{\mathbf{q}})^{-1}\sum_{\mathrm{q}}
        (\chi^{\mathrm{q}}_{r}{}^{-1} + \Lambda)^{-1} - S_r` (Hermitian part), with the corrected susceptibility
        evaluated in resolvent form :math:`(\mathbb{1} + \chi^{\mathrm{q}}_{r}\Lambda)^{-1}\chi^{\mathrm{q}}_{r}` so
        :math:`\chi^{-1}` is never formed. Bosonic frequencies are looped so the transients never exceed a single
        frequency slice; when ``q_grid`` is given the cached susceptibility lives on the irreducible wedge and each
        slice is expanded to the full BZ on the fly.

        :param chi_qw: Compound susceptibility, shape ``[nq, nw, no^2, no^2]`` over the full BZ, or over the
            irreducible wedge when ``q_grid`` is given.
        :param lambda_mat: Current mass matrix :math:`\Lambda`, shape ``[no^2, no^2]``.
        :param s_r: Local (AIM) sum-rule target :math:`S_r`, shape ``[no^2, no^2]``.
        :param beta: Inverse temperature :math:`\beta`.
        :param nk_tot: Number of full-BZ momenta :math:`n_{\mathbf{q}}`.
        :param q_grid: The momentum grid for the per-slice full-BZ expansion (``None`` for a full-BZ input).
        :return: The residual matrix ``G`` (complex Hermitian), shape ``[no^2, no^2]``.
        """
        no2 = lambda_mat.shape[0]
        identity = np.eye(no2)
        g_sum = np.zeros((no2, no2), dtype=np.complex128)
        for w in range(chi_qw.shape[1]):
            chi_w = chi_qw[:, w]
            if q_grid is not None:
                chi_w = MultiOrbitalLambdaCorrection._expand_compound_slice_to_full_bz(chi_w, q_grid)
            g_sum += (np.linalg.inv(identity + chi_w @ lambda_mat) @ chi_w).sum(axis=0)
        g = g_sum / (beta * nk_tot) - s_r
        return 0.5 * (g + np.conj(g.T))

    @staticmethod
    def residual_and_jacobian(
        chi_qw: np.ndarray, lambda_mat: np.ndarray, s_r: np.ndarray, beta: float, nk_tot: int, q_grid=None
    ):
        r"""
        Returns the sum-rule residual and its closed-form Newton Jacobian. With the compound
        :math:`n_{\mathrm{o}}^2\times n_{\mathrm{o}}^2` object :math:`\chi^{\Lambda,\mathrm{q}} =
        (\chi^{\mathrm{q}}{}^{-1} + \Lambda)^{-1}`, evaluated in resolvent form :math:`(\mathbb{1} +
        \chi^{\mathrm{q}}\Lambda)^{-1}\chi^{\mathrm{q}}` (so :math:`\chi^{-1}` is never formed), and
        :math:`\delta\chi^{\Lambda,\mathrm{q}} = -\chi^{\Lambda,\mathrm{q}}\,\delta\Lambda\,\chi^{\Lambda,\mathrm{q}}`,

        .. math::
            (J)_{1234} = \frac{\partial G_{12}}{\partial \Lambda_{34}}
                       = -\frac{1}{\beta n_{\mathbf{q}}}\sum_{\mathrm{q}} \chi^{\Lambda,\mathrm{q}}_{13}\,
                       \chi^{\Lambda,\mathrm{q}}_{42}.

        The bosonic-frequency loop bounds the transients to a single frequency slice; when ``q_grid`` is given the
        cached susceptibility lives on the irreducible wedge and each slice is expanded to the full BZ on the fly.

        :param chi_qw: Compound susceptibility, shape ``[nq, nw, no^2, no^2]`` over the full BZ, or over the
            irreducible wedge when ``q_grid`` is given.
        :param lambda_mat: Current mass matrix :math:`\Lambda`, shape ``[no^2, no^2]``.
        :param s_r: Local (AIM) sum-rule target :math:`S_r`, shape ``[no^2, no^2]``.
        :param beta: Inverse temperature :math:`\beta`.
        :param nk_tot: Number of full-BZ momenta :math:`n_{\mathbf{q}}`.
        :param q_grid: The momentum grid for the per-slice full-BZ expansion (``None`` for a full-BZ input).
        :return: A tuple ``(G, J)`` of the complex Hermitian residual (``[no^2, no^2]``) and the complex Jacobian
            tensor (``[no^2, no^2, no^2, no^2]``).
        """
        no2 = lambda_mat.shape[0]
        identity = np.eye(no2)
        factor = 1.0 / (beta * nk_tot)
        g_sum = np.zeros((no2, no2), dtype=np.complex128)
        jac = np.zeros((no2, no2, no2, no2), dtype=np.complex128)
        for w in range(chi_qw.shape[1]):
            chi_w = chi_qw[:, w]
            if q_grid is not None:
                chi_w = MultiOrbitalLambdaCorrection._expand_compound_slice_to_full_bz(chi_w, q_grid)
            chi_lam = np.linalg.inv(identity + chi_w @ lambda_mat) @ chi_w
            g_sum += chi_lam.sum(axis=0)
            jac += np.einsum("qac,qdb->abcd", chi_lam, chi_lam, optimize=True)
        g = g_sum * factor - s_r
        g = 0.5 * (g + np.conj(g.T))
        jac *= -factor
        return g, jac

    @staticmethod
    def find_lambda_matrix(
        chi_qw: np.ndarray,
        s_r: np.ndarray,
        beta: float,
        nk_tot: int,
        delta: float = None,
        eps: float = None,
        maxiter: int = None,
        q_grid=None,
        atoms: list[int] | np.ndarray | None = None,
        transforms: Sequence[np.ndarray] = (),
        tail: np.ndarray | None = None,
    ) -> np.ndarray:
        r"""
        Solves the matrix sum rule :math:`G(\Lambda_r) = 0` for the mass :math:`\Lambda_r` by a damped Newton iteration
        on the allowed masses (:meth:`_allowed_basis`): Hermitian, equal to their exchange, on-site (the compound
        entries :math:`(12),(43)` whose four orbitals sit on one atom), invariant under the site-group ``transforms``
        and, with ``tail``, free of the inter-orbital entries that would change the :math:`1/(i\omega)^2` moment. The
        Newton system :math:`H\,\delta\lambda = -g` is the Jacobian and residual projected onto that basis
        (real coordinates under :math:`\mathrm{Re}\,\mathrm{tr}(A^\dagger B)`), so the solve matches the components
        of the sum rule the allowed masses reach: unknowns and equations span the same space. Each step is
        line-searched to keep the static gap positive (feasibility) and to decrease the projected residual. The gap
        is taken on the inverse of the on-site slice of the susceptibility, :math:`\chi_{RR}^{-1}` over the pairs
        :math:`(12)` whose two orbitals sit on one atom: the interaction contracts only those pairs, and the on-site
        block of :math:`(\chi^{-1} + \Lambda)^{-1}` is :math:`(\chi_{RR}^{-1} + \Lambda_{RR})^{-1}`, so a soft mode
        leaking into the pairs between atoms, which no mass reaches and nothing reads, does not block the solve. Starts
        from :math:`(\lambda_{\mathrm{start}} + \delta)` times the projection of the on-site identity onto the
        allowed masses, with :math:`\lambda_{\mathrm{start}}` the feasibility bound of a full identity shift. All
        sum-rule evaluations use the resolvent form :math:`(\mathbb{1} + \chi\Lambda)^{-1}\chi`, so the only
        inversion of the susceptibility itself is the single static slice the feasibility/gap machinery needs. When
        ``q_grid`` is given, ``chi_qw`` holds only the irreducible wedge and every sum-rule evaluation expands the
        slices to the full BZ on the fly (:meth:`_expand_compound_slice_to_full_bz`) - same result, ``nq/nq_irr``
        times less resident memory. On convergence the on-site residual left outside the allowed masses (the entries
        the tail constraint excludes, and any symmetry breaking of the susceptibility or the target) is logged. When the
        start is infeasible its offset above the feasibility bound is doubled until the static gap opens. Before the
        iteration the feasibility bound and the smallest and largest number of negative eigenvalues of the static
        on-site susceptibility over the momenta are logged. A mass is returned only at a root: an iteration that ends
        without one (out of steps, or pinned to the feasibility boundary with no admissible step left) raises, as
        happens when an eigenvalue of the static on-site susceptibility passes through zero between momenta, where
        :math:`\chi_{RR}^{-1}` is unbounded and the feasibility bound follows the momentum grid.

        :param chi_qw: Compound susceptibility, shape ``[nq, nw, no^2, no^2]`` (complex128) over the full BZ, or
            over the irreducible wedge when ``q_grid`` is given.
        :param s_r: Local (AIM) sum-rule target :math:`S_r`, shape ``[no^2, no^2]``.
        :param beta: Inverse temperature :math:`\beta`.
        :param nk_tot: Number of full-BZ momenta :math:`n_{\mathbf{q}}`.
        :param delta: Offset of the initial guess above the feasibility bound (default :data:`_DELTA`).
        :param eps: Convergence tolerance on the norm of the projected residual (default :data:`_EPS`).
        :param maxiter: Maximum number of Newton iterations (default :data:`_MAXITER`).
        :param q_grid: The momentum grid for the per-slice full-BZ expansion (``None`` for a full-BZ input).
        :param atoms: The atom of every orbital, e.g. ``[0, 0, 1, 1]`` for two two-orbital atoms (``None`` puts every
            orbital on one atom).
        :param transforms: Orbital unitaries of the site group the mass must be invariant under.
        :param tail: The high-frequency coefficient :math:`C` of the susceptibility; ``None`` drops the constraint
            :math:`C\Lambda C = 0`.
        :return: The converged mass matrix :math:`\Lambda_r`, shape ``[no^2, no^2]``, complex Hermitian.
        :raises ValueError: If the start leaves the static gap non-positive, i.e. a static pole in a sector no allowed
            mass lifts (a crystal-field-split (polarized) inter-orbital sector with ``tail``).
        :raises RuntimeError: If the Newton iteration ends without a sum-rule root.
        """
        delta = MultiOrbitalLambdaCorrection._DELTA if delta is None else delta
        eps = MultiOrbitalLambdaCorrection._EPS if eps is None else eps
        maxiter = MultiOrbitalLambdaCorrection._MAXITER if maxiter is None else maxiter

        no2 = s_r.shape[0]
        atoms = np.zeros(int(round(np.sqrt(no2))), dtype=int) if atoms is None else np.asarray(atoms)
        # atom of every compound pair (12), -1 for a pair between atoms; on-site entries join two pairs of one atom
        pair_atom = np.where(atoms[:, None] == atoms[None, :], atoms[:, None], -1).reshape(-1)
        on_site = (pair_atom[:, None] == pair_atom[None, :]) & (pair_atom[:, None] >= 0)
        basis = MultiOrbitalLambdaCorrection._allowed_basis(no2, on_site, transforms, tail)

        def coords(mat: np.ndarray) -> np.ndarray:
            return (basis.conj().T @ mat.reshape(-1)).real

        chi_static = chi_qw[:, chi_qw.shape[1] // 2]  # omega=0 slice, the binding frequency
        if q_grid is not None:
            # the static feasibility/gap machinery keeps seeing the full BZ (one small slice, resident once)
            chi_static = MultiOrbitalLambdaCorrection._expand_compound_slice_to_full_bz(chi_static, q_grid)
        on_site_pairs = np.ix_(pair_atom >= 0, pair_atom >= 0)  # the pairs the interaction contracts
        chi_on_site = chi_static[(slice(None), *on_site_pairs)]
        chi_inv_static = np.linalg.inv(chi_on_site)
        start = MultiOrbitalLambdaCorrection.get_lambda_start_matrix(chi_inv_static)
        hermitian = 0.5 * (chi_on_site + np.conj(np.swapaxes(chi_on_site, -1, -2)))
        negative = (np.linalg.eigvalsh(hermitian) < 0.0).sum(axis=1)
        inertia = (
            f"the static on-site susceptibility has {negative.min()} to {negative.max()} negative eigenvalues across "
            "the momenta"
        )
        config.logger.info(f"Multi-orbital lambda correction: feasibility bound {start:.6f}; {inertia}.")
        identity = (basis @ coords(np.diag(pair_atom >= 0).astype(np.complex128))).reshape(no2, no2)
        offset = delta
        for _ in range(MultiOrbitalLambdaCorrection._MAX_START_DOUBLINGS):
            lambda_mat = (start + offset) * identity
            gap = MultiOrbitalLambdaCorrection._static_gap(chi_inv_static, lambda_mat[on_site_pairs])
            if gap > MultiOrbitalLambdaCorrection._GAP_TOL:
                break
            offset *= 2.0
        else:
            raise ValueError(
                f"Multi-orbital lambda correction: the start leaves the static gap at {gap:.3e}, a static pole that "
                "no allowed mass lifts (a crystal-field-split (polarized) inter-orbital sector)."
            )

        for _ in range(maxiter):
            g, jac = MultiOrbitalLambdaCorrection.residual_and_jacobian(chi_qw, lambda_mat, s_r, beta, nk_tot, q_grid)
            grad = coords(g)
            res = float(np.linalg.norm(grad))
            if res < eps:
                outside = g - (basis @ grad).reshape(no2, no2)
                config.logger.info(
                    "Multi-orbital lambda correction converged; on-site sum-rule residual outside the allowed masses "
                    "(excluded tail entries, symmetry breaking of chi or the target) "
                    f"{np.linalg.norm(outside * on_site):.3e}."
                )
                return lambda_mat

            hess = (basis.conj().T @ jac.reshape(no2 * no2, no2 * no2) @ basis).real
            try:
                step = np.linalg.solve(hess, -grad)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(hess, -grad, rcond=None)[0]
            d_lambda = (basis @ step).reshape(no2, no2)

            step_length = 1.0
            for _ in range(MultiOrbitalLambdaCorrection._MAX_LINE_SEARCH):
                candidate = lambda_mat + step_length * d_lambda
                gap = MultiOrbitalLambdaCorrection._static_gap(chi_inv_static, candidate[on_site_pairs])
                if (
                    gap > MultiOrbitalLambdaCorrection._GAP_TOL
                    and float(
                        np.linalg.norm(
                            coords(MultiOrbitalLambdaCorrection._residual(chi_qw, candidate, s_r, beta, nk_tot, q_grid))
                        )
                    )
                    < res
                ):
                    break
                step_length *= 0.5
            else:
                break  # no admissible step (feasible and residual-decreasing) was found
            lambda_mat = lambda_mat + step_length * d_lambda

        gap = MultiOrbitalLambdaCorrection._static_gap(chi_inv_static, lambda_mat[on_site_pairs])
        hint = (
            " If one of them changes sign through zero between momenta, the bound follows the momentum grid and no "
            "mass restores the sum rule."
            if negative.min() != negative.max()
            else ""
        )
        raise RuntimeError(
            f"Multi-orbital lambda correction did not converge: last sum-rule residual {res:.3e} (tolerance {eps:.1e}) "
            f"at a static gap of {gap:.3e} (feasibility bound {start:.6f}); {inertia}.{hint} No mass is applied."
        )

    @staticmethod
    def apply_lambda_matrix(chi_compound: np.ndarray, lambda_mat: np.ndarray) -> np.ndarray:
        r"""
        Applies the matrix correction :math:`\chi_r \to (\chi_r^{-1} + \Lambda_r)^{-1}` to a stack of compound
        susceptibility blocks. The mass is broadcast over all leading (momentum/frequency) axes.

        :param chi_compound: Compound susceptibility blocks, shape ``[..., no^2, no^2]`` (complex).
        :param lambda_mat: The mass matrix :math:`\Lambda_r`, shape ``[no^2, no^2]``.
        :return: The corrected compound susceptibility, same shape as ``chi_compound``.
        """
        # resolvent form (1 + chi Lambda)^-1 chi: chi^-1 is never formed, so zero crossings of chi are harmless
        identity = np.eye(chi_compound.shape[-1])
        return np.linalg.inv(identity + chi_compound @ lambda_mat) @ chi_compound

    @staticmethod
    def perform_single(chi_r: FourPoint, s_r: np.ndarray) -> tuple[FourPoint, np.ndarray]:
        r"""
        Performs the matrix :math:`\lambda`-correction on the physical susceptibility for a single spin channel. The
        sum rule is evaluated over the FULL Brillouin zone (per-slice expansion carrying the orbital rotations of
        symmetry-related momenta, see :meth:`find_lambda_matrix`) from an irreducible-wedge-resident complex128
        cache; the converged (point-group-invariant) mass is then applied to the irreducible-BZ representatives,
        consistent with the downstream full-BZ mapping. The atom of every orbital comes from
        ``config.dmft.ineq_ordering`` and ``config.dmft.n_bands_per_ineq`` (one atom when they are unset), so the mass
        lives on the on-site blocks of each atom. The mass commutes with the site group of the momentum grid
        (:meth:`_site_transforms`) and, when DMFT occupations are known, keeps the :math:`1/(i\omega)^2` moment
        (:meth:`_local_density_matrix`, :meth:`_tail_coefficient`).

        :param chi_r: Physical susceptibility :math:`\chi^{\mathrm{q}}_{r}` in the irreducible BZ (no fermionic
            frequencies, compressed momentum dimension). Consumed in place.
        :param s_r: Local (AIM) sum-rule target :math:`S_r = \beta^{-1}\sum_\omega \chi_{r,\mathrm{loc}}(i\omega)`,
            a compound :math:`n_{\mathrm{o}}^2\times n_{\mathrm{o}}^2` matrix.
        :return: A tuple of (i) the corrected susceptibility in the irreducible BZ and half bosonic frequency range,
            and (ii) the determined mass matrix :math:`\Lambda_r`.
        """
        beta = config.sys.beta
        q_grid = config.lattice.k_grid
        chi_r = chi_r.to_full_niw_range_by_conjugation()

        # The complex128 susceptibility is cached on the irreducible wedge only (never inverted - the calibration
        # runs in resolvent form); the Newton expands the slices to the full BZ on the fly.
        chi_irr = chi_r.copy().to_compound_indices()
        chi_qw = chi_irr.mat.astype(np.complex128)
        chi_irr.free()

        dmft = config.dmft
        atoms = (
            np.repeat(np.arange(len(dmft.ineq_ordering)), [dmft.n_bands_per_ineq[i - 1] for i in dmft.ineq_ordering])
            if dmft.n_bands_per_ineq
            else None
        )
        transforms = MultiOrbitalLambdaCorrection._site_transforms(q_grid)
        rho = MultiOrbitalLambdaCorrection._local_density_matrix(transforms)
        lambda_r = MultiOrbitalLambdaCorrection.find_lambda_matrix(
            chi_qw,
            s_r,
            beta,
            q_grid.nk_tot,
            q_grid=q_grid,
            atoms=atoms,
            transforms=transforms,
            tail=None if rho is None else MultiOrbitalLambdaCorrection._tail_coefficient(rho),
        )
        del chi_qw

        chi_r = chi_r.to_compound_indices()
        chi_r.mat = MultiOrbitalLambdaCorrection.apply_lambda_matrix(chi_r.mat.astype(np.complex128), lambda_r)
        return chi_r.to_full_indices().to_half_niw_range(), lambda_r

    @staticmethod
    def _local_sum_rule(channel: SpinChannel) -> np.ndarray:
        r"""
        Returns the local (AIM) sum-rule target :math:`S_r = \beta^{-1}\sum_\omega \chi^{\omega}_{r,\mathrm{loc}}` of a
        channel from the saved local susceptibility.

        :param channel: Spin channel of the susceptibility, i.e. density or magnetic.
        :return: The target as a compound matrix, shape ``[no^2, no^2]``, complex128.
        """
        chi_r_loc = LocalFourPoint.load(
            output_files.npy_path(config.output.output_path, output_files.local_name("chi", channel)),
            channel,
            num_vn_dimensions=0,
        ).to_full_niw_range_by_conjugation()
        s_r = chi_r_loc.to_compound_indices().mat.astype(np.complex128).sum(axis=0) / config.sys.beta
        chi_r_loc.free()
        return s_r

    @staticmethod
    def perform(chi_phys_q_r: FourPoint, quiet: bool = False) -> FourPoint:
        r"""
        Performs the multi-orbital matrix :math:`\lambda`-correction on the physical susceptibility of the object's
        channel, in the scheme of the configured lambda-correction type. With 'spch' each channel is calibrated
        against its own local susceptibility sum rule. With 'sp' only the magnetic channel is corrected, against the
        sum rule of both channels together: its target is the local magnetic sum rule minus the sum-rule residual of
        the saved, uncorrected density susceptibility, :math:`S_m - \big((\beta n_{\mathbf{q}})^{-1}
        \sum_{\mathrm{q}} \chi^{\mathrm{q}}_{d} - S_d\big)`, and the density susceptibility is returned unchanged. The
        determined mass's Frobenius norm is appended to a text file (unless ``quiet``). Unlike the single-band
        :meth:`LambdaCorrection.perform` this works for any number of orbitals.

        :param chi_phys_q_r: The momentum-dependent physical susceptibility :math:`\chi^{\mathrm{q}}_{r}` to correct.
        :param quiet: If ``True``, the determined mass is not appended to the lambda text file (no file writes
            outside the run's regular per-iteration output). The 'sp' type reads the saved density susceptibility
            from file, so quiet evaluations use the last saved one.
        :return: The :math:`\lambda`-corrected physical susceptibility (unchanged for 'sp' in the density channel).
        :raises ValueError: If the configured lambda-correction type is neither 'spch' nor 'sp'.
        """
        logger = config.logger
        channel = chi_phys_q_r.channel
        lambda_type = config.lambda_correction.type.lower()
        if lambda_type not in ["spch", "sp"]:
            raise ValueError("Lambda correction type must be either 'spch' or 'sp'.")
        if lambda_type == "sp" and channel != SpinChannel.MAGN:
            logger.info(f"Lambda correction type 'sp': the {channel.value} channel stays uncorrected.")
            return chi_phys_q_r

        logger.info(f"Performing multi-orbital lambda correction for {channel.value} channel.")
        s_r = MultiOrbitalLambdaCorrection._local_sum_rule(channel)
        if lambda_type == "sp":
            chi_dens = FourPoint.load(
                output_files.npy_path(
                    config.output.output_path, output_files.channel_name(output_files.CHI_PHYS_Q, SpinChannel.DENS)
                ),
                SpinChannel.DENS,
                num_vn_dimensions=0,
                has_compressed_q_dimension=True,
                nq=chi_phys_q_r.nq,
            )
            chi_dens = chi_dens.to_full_niw_range_by_conjugation().to_compound_indices()
            q_grid = config.lattice.k_grid
            # ponytail: the density residual at zero mass reuses _residual (one needless batched inverse per
            # frequency); sum the expanded slices directly if that shows up in a profile
            s_r -= MultiOrbitalLambdaCorrection._residual(
                chi_dens.mat,
                np.zeros_like(s_r),
                MultiOrbitalLambdaCorrection._local_sum_rule(SpinChannel.DENS),
                config.sys.beta,
                q_grid.nk_tot,
                q_grid,
            )
            chi_dens.free()

        chi_phys_q_r, lambda_r = MultiOrbitalLambdaCorrection.perform_single(chi_phys_q_r, s_r)
        lambda_norm = float(np.linalg.norm(lambda_r))
        logger.info(
            f"Multi-orbital lambda correction for the {channel.value} channel applied "
            f"(||Lambda|| = {lambda_norm:.6f})."
        )

        if not quiet:
            with open(os.path.join(config.output.output_path, "lambda_trial.txt"), "a") as f:
                f.write(f"lambda_{channel.value}_fro: {lambda_norm}\n")
            if channel == SpinChannel.MAGN:
                MultiOrbitalLambdaCorrection._log_pauli_diagnostic(chi_phys_q_r)

        return chi_phys_q_r

    @staticmethod
    def _density_diagonal_sum(chi_r: FourPoint) -> np.ndarray:
        r"""
        Returns the density-diagonal, momentum- and frequency-summed corrected susceptibility per orbital,
        :math:`C_{r;1} = (\beta n_{\mathbf{q}})^{-1} \sum_{\mathrm{q}} \chi^{\mathrm{q}}_{r;1111}` (the
        compound-diagonal entries :math:`(11)(11)`), evaluated over the FULL BZ. Operates on a copy, so ``chi_r`` is not
        mutated.

        :param chi_r: The corrected physical susceptibility :math:`\chi^{\mathrm{q}}_{r}` in the irreducible BZ.
        :return: The real array :math:`C_{r;a}`, shape ``[n_bands]``.
        """
        n_bands = chi_r.n_bands
        q_grid = config.lattice.k_grid
        full = chi_r.copy().to_full_niw_range_by_conjugation().map_to_full_bz(q_grid)
        summed = full.to_compound_indices().mat.sum(axis=(0, 1)) / (config.sys.beta * q_grid.nk_tot)
        return np.array([summed[a * n_bands + a, a * n_bands + a].real for a in range(n_bands)])

    @staticmethod
    def _log_pauli_diagnostic(chi_magn: FourPoint) -> None:
        r"""
        Logs the largest-magnitude diagonal deviation - over all inequivalent atoms and orbitals - of the corrected
        susceptibility's density-diagonal sum from the exact Pauli value,
        :math:`\tfrac12 (C_d + C_m)_{1} - \tfrac{n_1}{2}\big(1 - \tfrac{n_1}{2}\big)`, with :math:`n_1` the
        (spin-summed) DMFT orbital occupation (:data:`config.sys.occ_dmft_per_ineq`, per inequivalent atom - the
        assembled ``occ_dmft`` is only the last atom's). This is a lattice-vs-AIM density (chemical-potential)
        consistency cross-check - a drift flags a mu problem, not a solver failure (see the design note) - so it is
        a log only, never a constraint. Called once, on the magnetic channel, where the density susceptibility
        (corrected for type 'spch', uncorrected for 'sp') has already been saved. Skipped when the occupation metadata
        or the saved density susceptibility is unavailable.

        :param chi_magn: The freshly corrected magnetic susceptibility :math:`\chi^{\mathrm{q}}_{m}` (irreducible BZ).
        :return: None.
        """
        dens_path = output_files.npy_path(
            config.output.output_path, output_files.channel_name(output_files.CHI_PHYS_Q, SpinChannel.DENS)
        )
        if not (config.sys.occ_dmft_per_ineq and config.dmft.ineq_ordering and os.path.exists(dens_path)):
            return

        chi_dens = FourPoint.load(
            dens_path, SpinChannel.DENS, num_vn_dimensions=0, has_compressed_q_dimension=True, nq=chi_magn.nq
        )
        c_d = MultiOrbitalLambdaCorrection._density_diagonal_sum(chi_dens)
        c_m = MultiOrbitalLambdaCorrection._density_diagonal_sum(chi_magn)

        worst_deviation, worst_ineq, worst_orbital = 0.0, None, None
        n_start = 0
        for ineq in config.dmft.ineq_ordering:
            occ = config.sys.occ_dmft_per_ineq[ineq - 1]
            for j in range(config.dmft.n_bands_per_ineq[ineq - 1]):
                a = n_start + j
                n_a = float(np.real(occ[j, j]))
                deviation = 0.5 * (c_d[a] + c_m[a]) - 0.5 * n_a * (1.0 - 0.5 * n_a)
                if worst_ineq is None or abs(deviation) > abs(worst_deviation):
                    worst_deviation, worst_ineq, worst_orbital = deviation, ineq, a
            n_start += config.dmft.n_bands_per_ineq[ineq - 1]

        if worst_ineq is not None:
            config.logger.info(
                f"Pauli check (largest diagonal deviation, ineq {worst_ineq}, orbital {worst_orbital}): "
                f"1/2(C_d+C_m) - n/2(1-n/2) = {worst_deviation:+.6e}"
            )


class LambdaAnnealer:
    r"""
    Lambda-annealing scaffold: a SINGLE shared bosonic mass :math:`\lambda` added to the inverse physical
    susceptibility of every channel to damp it and keep the Bethe-Salpeter pole at bay - the multi-orbital-safe
    counterpart of the single-band sum-rule :class:`LambdaCorrection` (the identity shift is basis independent
    and needs no calibration).

    One shared mass (rather than one per channel) is deliberate: the channels are coupled through the self-energy,
    so a large mass on one channel distorts :math:`\Sigma` and can drive another channel's gap negative; per-
    channel masses then chase each other to unphysically large values. A single mass sized from the worst channel
    protects all of them at once and cannot ratchet. It is a pure convergence scaffold - :meth:`update` anneals
    it to exactly zero between converged phases, so the final result is always pure self-consistency.

    This object owns the complete scaffold state and schedule, so the self-consistency loop never reaches into a
    global mailbox: it is created by :func:`dgamore.nonlocal_sde.calculate_self_energy_q`, threaded into the
    proposal/kernel where it measures each channel's gap and applies the shared mass (:meth:`apply`), and
    advanced once per iteration from the loop (:meth:`update`).

    The gap is measured on the STATIC (:math:`\omega=0`) compound blocks only: the physical positivity statement
    (and the pole danger) lives there, while the full-frequency spectrum of the inverse carries the large
    negative shell-truncation baseline that would inflate the mass by orders of magnitude. It is measured on
    every iteration (also when the mass is zero) so a pole opening mid-run re-arms the scaffold.

    The mass is raised toward its target with damping :data:`_BUMP_DAMPING` per iteration rather than jumped, so
    it changes on the self-energy's own relaxation timescale and each measured gap tracks a settled
    :math:`\Sigma`; it is clamped at :data:`_MAX_LAMBDA`, past which the pole is too deep for the scaffold and a
    warmer start (higher-T continuation) is the only remedy.
    """

    _START_FACTOR = 1.5  # bump target: this times the static pole violation
    _BUMP_DAMPING = 0.5  # fraction of the distance to the target the mass moves per bump iteration
    # Below this a halved mass snaps to exactly zero. Set at the shell-truncation scale of the static gap
    # (healthy runs sit near -1e-2), so smaller masses are noise-level and only stretch the annealing tail.
    _LAMBDA_FLOOR = 1e-2
    _MAX_LAMBDA = 1e3  # ceiling: past this the pole is too deep for the scaffold (warm-start instead)

    def __init__(self, channels: tuple = (SpinChannel.DENS, SpinChannel.MAGN)):
        """
        Initializes an inert scaffold: zero shared mass, no gap measured yet.

        :param channels: The spin channels the scaffold protects (density and magnetic by default).
        """
        self._gaps = {channel.value: None for channel in channels}
        self._mass = 0.0
        self._initialized = False
        self._capped = False

    @property
    def active(self) -> bool:
        """Whether the scaffold is currently shaping the map (still measuring on init, or a mass is present)."""
        return not self._initialized or self.mass_present

    @property
    def mass_present(self) -> bool:
        """Whether the shared boson mass is currently nonzero."""
        return self._mass > 0.0

    def apply(self, chi_phys_q_r: FourPoint, mpi_dist_irrq: MpiDistributor, measure: bool = True) -> FourPoint:
        r"""
        Measures the channel's static boson gap (unless ``measure`` is False) and, if the shared mass is nonzero,
        adds it to the compound diagonal of the inverse susceptibility at all bosonic frequencies, evaluated as
        :math:`\chi(1 + \lambda\chi)^{-1}` so that :math:`\chi^{-1}` is never formed.

        :param chi_phys_q_r: The physical susceptibility :math:`\chi^{\mathrm{q}}_{r;1234}` (no fermionic frequency
            dimensions).
        :param mpi_dist_irrq: The irreducible-BZ distributor (the measured gap is reduced over ranks).
        :param measure: If ``True``, (re-)measure and store the static gap; ``False`` applies the mass only.
        :return: The (possibly mass-shifted) physical susceptibility as a :class:`FourPoint`.
        """
        channel = chi_phys_q_r.channel.value

        if measure:
            self._gaps[channel] = self._static_gap(chi_phys_q_r, mpi_dist_irrq)

        if self._mass == 0.0:
            return chi_phys_q_r

        # the resolvent form keeps a nearly singular chi (the tail-corrected bubble at q = 0) at its precision
        chi = chi_phys_q_r.to_half_niw_range().to_compound_indices()
        mass = self._mass * np.eye(chi.mat.shape[-1])
        chi.mat = MultiOrbitalLambdaCorrection.apply_lambda_matrix(chi.mat, mass).astype(chi.mat.dtype)
        if measure:
            config.logger.info(
                f"Lambda annealing ({channel}): shared boson mass lambda={self._mass:.6f} applied "
                f"(static gap of 1/chi: {self._gaps[channel]:.6f})."
            )
        return chi.to_full_indices()

    @staticmethod
    def _static_gap(chi_phys_q_r: FourPoint, mpi_dist_irrq: MpiDistributor) -> float:
        r"""
        Returns the smallest eigenvalue of the Hermitian part of the static inverse compound susceptibility
        :math:`(\chi^{(\mathbf{q},\omega=0)}_{r;1234})^{-1}` over all momenta, reduced with ``MPI.MIN`` across ranks.
        """
        w0 = chi_phys_q_r.niw if chi_phys_q_r.full_niw_range else 0
        n = chi_phys_q_r.n_bands**2
        static = chi_phys_q_r.mat[..., w0].transpose(0, 1, 2, 4, 3).reshape(-1, n, n)
        static_inv = np.linalg.inv(static.astype(np.complex64, copy=False))
        herm = 0.5 * (static_inv + np.conj(np.swapaxes(static_inv, -1, -2)))
        # a rank without momenta enters the reduction neutrally
        min_eig = float(np.linalg.eigvalsh(herm).min()) if herm.shape[0] else np.inf
        if mpi_dist_irrq.comm.size > 1:
            min_eig = mpi_dist_irrq.comm.allreduce(min_eig, op=MPI.MIN)
        return min_eig

    def _bump(self, mass: float, worst_gap: float) -> float:
        r"""
        Raises the shared mass toward its target :math:`1.5\,|g|` (``g`` the worst static gap) by the damping
        fraction, clamped at :data:`_MAX_LAMBDA`. Warns once when the ceiling is hit (the pole is too deep for
        the scaffold).
        """
        target = self._START_FACTOR * (-worst_gap)
        new_mass = mass + self._BUMP_DAMPING * (target - mass)
        if new_mass >= self._MAX_LAMBDA:
            new_mass = self._MAX_LAMBDA
            if not self._capped:
                self._capped = True
                config.logger.warning(
                    f"Lambda annealing: the shared boson mass hit the ceiling ({self._MAX_LAMBDA:g}) but the "
                    f"static gap is still {worst_gap:.6f}. The pole is too deep for the scaffold to hold - "
                    f"continue from a warmer start (higher-T continuation); the result may be unphysical."
                )
        else:
            self._capped = False
        return new_mass

    def update(self, converged: bool) -> bool:
        r"""
        Advances the schedule once per iteration from the loop, after the convergence decision. The shared mass is
        sized from the worst (most negative) static gap across channels. Exactly one action applies: initialization
        (first measured iteration - a damped bump if any channel is poled, else stay inert at zero); a bump (the
        *shifted* worst gap :math:`g + \lambda` is still negative, so the mass is raised toward its target with
        damping; this takes precedence over a halving, and also re-arms a zeroed scaffold whose pole reopened); or
        a halving (phase converged with a healthy shifted gap; below :data:`_LAMBDA_FLOOR` the mass snaps to zero).
        Any change alters the iterated map, so the caller must reset the accelerated-mixing history.

        :param converged: Whether this iteration satisfied the (relaxed) convergence criterion.
        :return: Whether the shared mass changed.
        """
        gaps = [g for g in self._gaps.values() if g is not None]
        if not gaps:
            return False  # nothing measured yet (e.g. a rank with an empty q-slice never populated a gap)
        worst_gap = min(gaps)
        old_mass = self._mass

        if not self._initialized:
            self._initialized = True
            if worst_gap >= 0.0:
                config.logger.info("Lambda annealing: healthy boson gap - the scaffold stays inert.")
                return False
            new_mass, reason = self._bump(old_mass, worst_gap), "initialized"
        elif worst_gap + old_mass < 0.0:
            new_mass, reason = self._bump(old_mass, worst_gap), "bumped (shifted static gap still negative)"
        elif converged and old_mass > 0.0:
            new_mass = 0.5 * old_mass if 0.5 * old_mass >= self._LAMBDA_FLOOR else 0.0
            reason = "halved (phase converged)"
        else:
            return False  # steady state (healthy, or capped): no change to the map

        if new_mass == old_mass:
            return False  # e.g. the mass is pinned at the ceiling

        self._mass = new_mass
        if new_mass == 0.0:
            config.logger.info(
                "Lambda annealed to zero - continuing with pure self-consistency at full epsilon "
                "(only that result counts as converged)."
            )
        else:
            config.logger.info(
                f"Lambda annealing: shared boson mass {old_mass:.6f} -> {new_mass:.6f}, {reason} "
                f"(worst static gap of 1/chi: {worst_gap:.6f})."
            )
        return True
