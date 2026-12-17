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
from scipy.linalg.blas import zsyrk

from dgamore import config, output_files
from dgamore.four_point import FourPoint
from dgamore.interaction import LocalInteraction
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

    _BRACKET_OFFSET = 1e-6  # relative offset of the scan's start above the static bound
    _BRACKET_DELTA = 0.1  # offset above the static bound of the no-root fallback when zero lies below the bound
    _BRACKET_XTOL = 1e-7  # absolute tolerance of Brent's method on lambda
    _SCAN_FINE_POINTS = 200  # geometric scan offsets from 1e-6 to 1 above the start
    _SCAN_STEP = 0.005  # equal scan steps beyond offset 1, finer than the sign windows a complex chi leaves
    _SCAN_REACH = 40.0  # largest scan offset above the start before the no-root fallback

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
        ``chi_r_loc_sum``: the first sign change of the sum-rule residual above the static bound
        (:meth:`get_lambda_start`), the root the Newton search of :meth:`find_lambda` walks towards from that bound.
        The residual is evaluated in double precision from a relative ``1e-6`` above the bound on, at offsets that grow
        geometrically from ``1e-6`` to ``1`` in ``_SCAN_FINE_POINTS`` points and then in steps of ``_SCAN_STEP`` up to
        ``_SCAN_REACH``; Brent's method solves on the first step that turns it negative. A complex entry only bends the
        residual around :math:`-\mathrm{Re}(1/\chi^{\mathrm{q}}_{r})` without a pole, so the scan passes it.

        :param chi_r_mat: Physical susceptibility in the irreducible BZ, shape ``[q, w]``.
        :param chi_r_loc_sum: Target value: the local susceptibility sum (already divided by :math:`\beta`).
        :param lambda_previous: The previous iteration's :math:`\lambda`, a genuine sum-rule root, kept when the scan
            finds no sign change.
        :return: A tuple of (i) the :math:`\lambda` solving the sum rule, or, when the residual has no sign change
            within the scan, the no-root fallback, and (ii) whether that fallback was taken. The fallback is
            ``lambda_previous`` when it lies above the static bound, else zero when zero does, else the bound plus
            ``_BRACKET_DELTA``.
        """
        chi_r_mat = chi_r_mat.astype(np.complex128, copy=False)
        factor = 1 / config.sys.beta / config.lattice.k_grid.nk_tot
        counts = config.lattice.k_grid.irrk_count[:, None]

        def residual(lambda_: float) -> float:
            return ((counts * LambdaCorrection.apply_lambda(chi_r_mat, lambda_)).sum() * factor - chi_r_loc_sum).real

        lambda_lo = float(LambdaCorrection.get_lambda_start(chi_r_mat))
        lower = lambda_lo + LambdaCorrection._BRACKET_OFFSET * max(1.0, abs(lambda_lo))
        if residual(lower) > 0.0:
            fine = np.geomspace(1e-6, 1.0, LambdaCorrection._SCAN_FINE_POINTS)
            coarse = np.arange(1.0, LambdaCorrection._SCAN_REACH, LambdaCorrection._SCAN_STEP)
            previous = lower
            for trial in lower + np.concatenate([fine, coarse]):
                if residual(trial) < 0.0:
                    return float(opt.brentq(residual, previous, trial, xtol=LambdaCorrection._BRACKET_XTOL)), False
                previous = trial

        if lambda_previous is not None and lambda_previous > lower:
            fallback, which = lambda_previous, f"the previous iteration's lambda {lambda_previous:.6f}"
        elif lower < 0.0:
            fallback, which = 0.0, "zero (no correction)"
        else:
            fallback, which = lambda_lo + LambdaCorrection._BRACKET_DELTA, "the lower end plus delta"
        config.logger.warning(
            f"Lambda correction found no sum-rule root above the static bound {lambda_lo:.6f}; keeping {which}."
        )
        return fallback, True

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
            value: when given, :meth:`find_lambda_bounded` runs with this channel's entry as its no-root fallback and
            the determined :math:`\lambda` is written back into the dict only when it is a genuine sum-rule root, so a
            fallback value never becomes a later iteration's fallback; ``None`` runs :meth:`find_lambda`.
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
            chi_phys_q_r, lambda_r = LambdaCorrection.perform_single(
                chi_phys_q_r, chi_r_loc.mat.sum() / config.sys.beta, lambda_previous
            )
            chi_r_loc.free()
            logger.info(
                f"Lambda correction for the {chi_phys_q_r.channel.value} channel applied with lambda = "
                f"{lambda_r:.6f}."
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
        chi_phys_q_r, lambda_r = LambdaCorrection.perform_single(
            chi_phys_q_r, chi_magn_loc_sum / config.sys.beta, lambda_previous
        )
        logger.info(f"Lambda correction 'sp' applied. Lambda for magn channel is: {lambda_r:.6f}.")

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
    _GAP_TOL = 1e-6  # floor of |eigenvalue| of Herm(chi^-1 + Lambda) on the static slice; set above the complex64
    # input noise (~1e-7): a smaller one is unresolvable given the single-precision susceptibility feeding the calibration
    _MAX_START_DOUBLINGS = 40  # doublings of the start offset above the feasibility bound before giving up
    _ARC_STEP = 0.1  # first pseudo-arclength step, in units of the median static eigenvalue magnitude at zero mass;
    # steps double after an accepted one, up to one unit
    _ARC_MIN_STEP = 1e-4  # smallest arclength step, same units, before an orientation is given up
    _ARC_STEPS = 40  # arclength steps per orientation before it is given up
    _ARC_CORRECTIONS = 4  # Newton corrections per arclength step; a step that needs more is halved
    _ARC_TOL = 1e-3  # corrector tolerance relative to the residual at zero mass (the final root gets _EPS)
    _OCC_DEGENERACY_TOL = 1e-2  # occupation splits below this count as degenerate: above the DMFT QMC noise
    # (1e-4 .. 1e-3), far below crystal-field splits; the 1/(iw)^2 moment shift scales with the split squared

    @staticmethod
    def _static_spectrum(chi_inv_static: np.ndarray, lambda_mat: np.ndarray | float = 0.0) -> np.ndarray:
        r"""
        Returns the eigenvalues of :math:`\mathrm{Herm}((\chi^{(\mathbf{q},\omega=0)}_{r})^{-1} + \Lambda)` per momentum,
        whose signs decide where the corrected susceptibility is well defined. Only the STATIC (:math:`\omega=0`) blocks
        enter: the domain constraint binds at :math:`\omega=0` (:math:`\mathrm{Herm}(\chi^{-1})` grows like
        :math:`\omega^2`), while the high-frequency ladder tails, where :math:`\chi` is small and its inverse blows up,
        are not genuine poles of the collective mode and must not constrain the mass. Minus its smallest value at zero
        mass is the feasibility bound, the smallest identity shift that makes every static block positive definite (the
        matrix generalization of :meth:`LambdaCorrection.get_lambda_start`).

        :param chi_inv_static: Inverse compound susceptibility at :math:`\omega=0`, shape ``[nq, n, n]``.
        :param lambda_mat: The mass matrix :math:`\Lambda`, shape ``[n, n]`` (zero by default).
        :return: The eigenvalues per momentum in ascending order, shape ``[nq, n]``.
        """
        shifted = chi_inv_static + lambda_mat
        return np.linalg.eigvalsh(0.5 * (shifted + np.conj(np.swapaxes(shifted, -1, -2))))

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
    def _first_row(comm, n_local: int) -> int:
        """
        Returns the first wedge momentum of this rank's share when the momenta are spread over the ranks of ``comm`` in
        contiguous runs in rank order (collective), ``0`` without ``comm``.

        :param comm: The MPI communicator, or ``None``.
        :param n_local: Number of momenta this rank holds.
        :return: The index of this rank's first momentum in the wedge.
        """
        return int(sum(comm.allgather(n_local)[: comm.rank])) if comm is not None and comm.size > 1 else 0

    @staticmethod
    def _momentum_star(q_grid, nq: int, start: int = 0) -> list[tuple]:
        r"""
        Returns the full-BZ momentum sum of a wedge-resident compound quantity as a sum over the orbital
        transformation groups of the grid (:meth:`~dgamore.brillouin_zone.KGrid.auto_orbital_groups`): one entry
        ``(A, conj, irr, weight)`` per group. The group's full-BZ momenta carry :math:`A\,\chi^{[*]}_{\mathrm{irr}}
        A^\dagger` (:meth:`_expand_compound_slice_to_full_bz`), with :math:`A = U \otimes U^*` the compound rotation of
        the group's orbital unitary (``None`` for the identity) and ``conj`` its anti-unitary flag; ``irr`` lists the
        distinct wedge momenta they map to and ``weight`` how many map to each. Named symmetries rotate no orbitals and
        give one identity group. Without ``q_grid`` the ``nq`` momenta are the full BZ themselves. With ``start`` the
        quantity holds only the ``nq`` wedge momenta from ``start`` on (a rank's share): every group keeps the momenta
        of that run, counted from its start, and possibly none.

        :param q_grid: The momentum grid of the wedge (``None`` for a full-BZ quantity).
        :param nq: Number of momenta of the quantity.
        :param start: The first wedge momentum the quantity holds.
        :return: The groups as ``(A, conj, irr, weight)`` tuples.
        """
        if q_grid is None:
            return [(None, False, np.arange(nq), np.ones(nq))]
        reps = q_grid.irrk_inv.ravel()
        if q_grid.is_auto:
            from dgamore import symmetry_reduction

            us, _ = q_grid._auto_us_and_sigmas(np.complex128, 4)  # the sign enters squared
            conjs = q_grid._auto_conjs.reshape(-1)
            groups = []
            for idx in q_grid.auto_orbital_groups(np.complex128, 4):
                u, conj = us[idx[0]], bool(conjs[idx[0]])
                unchanged = symmetry_reduction.leaves_unchanged(u, 1.0, False)
                groups.append((None if unchanged else np.kron(u, u.conj()), conj, idx))
        else:
            groups = [(None, False, np.arange(reps.size))]
        star = []
        for a, conj, idx in groups:
            irr, weight = np.unique(reps[idx], return_counts=True)
            kept = (irr >= start) & (irr < start + nq)
            star.append((a, conj, irr[kept] - start, weight[kept].astype(float)))
        return star

    @staticmethod
    def residual_and_jacobian(
        chi_qw: np.ndarray,
        lambda_mat: np.ndarray,
        s_r: np.ndarray,
        beta: float,
        nk_tot: int,
        star: list | None = None,
        jacobian: bool = True,
        half_range: bool = False,
        comm=None,
    ):
        r"""
        Returns the Hermitian sum-rule residual :math:`G(\Lambda) = \mathrm{Herm}\big((\beta n_{\mathbf{q}})^{-1}
        \sum_{\mathrm{q}} \chi^{\Lambda,\mathrm{q}} - S_r\big)` and its closed-form Newton Jacobian. With the compound
        object :math:`\chi^{\Lambda,\mathrm{q}} = (\chi^{\mathrm{q}}{}^{-1} + \Lambda)^{-1}`, evaluated in resolvent form
        :math:`(\mathbb{1} + \chi^{\mathrm{q}}\Lambda)^{-1}\chi^{\mathrm{q}}` (so :math:`\chi^{-1}` is never formed),
        and :math:`\delta\chi^{\Lambda,\mathrm{q}} = -\chi^{\Lambda,\mathrm{q}}\,\delta\Lambda\,\chi^{\Lambda,\mathrm{q}}`,

        .. math::
            (J)_{1234} = \frac{\partial G_{12}}{\partial \Lambda_{34}}
                       = -\frac{1}{\beta n_{\mathbf{q}}}\sum_{\mathrm{q}} \chi^{\Lambda,\mathrm{q}}_{13}\,
                       \chi^{\Lambda,\mathrm{q}}_{42}.

        The momentum sum runs over the groups of ``star`` (:meth:`_momentum_star`). A group's momenta carry
        :math:`\chi = A\,\chi_{\mathrm{irr}}^{[*]} A^\dagger`, so their corrected susceptibility is :math:`A f A^\dagger`
        with :math:`f = (\mathbb{1} + \chi_{\mathrm{irr}}^{[*]} \Lambda_A)^{-1} \chi_{\mathrm{irr}}^{[*]}` and the
        rotated mass :math:`\Lambda_A = A^\dagger \Lambda A`: only wedge blocks are inverted, once per distinct rotated
        mass (once for a mass invariant under the group), and only the per-group sums are rotated, exact for any mass.
        The Jacobian sum :math:`\sum f_{13} f_{42}` is a complex symmetric matrix over the pairs (13) and (42), built as
        one rank-k update per slice and group. The bosonic-frequency loop bounds the transients to one slice.

        With ``half_range`` the stack holds only :math:`\omega \geq 0` (static slice first), and every
        :math:`\omega > 0` slice stands for its partner :math:`\chi(-\omega) = \chi(\omega)^\dagger` too (the
        completion of :meth:`~dgamore.local_four_point.LocalFourPoint.to_full_niw_range_by_conjugation`). For a
        Hermitian mass the partner's corrected susceptibility is :math:`f^\dagger`, so the residual and Jacobian of the
        full range follow from the half at half the cost.

        :param chi_qw: Compound susceptibility, shape ``[nq, nw, np, np]``, on the momenta of ``star``, cut to the pairs
            the mass lives on (the block of :math:`(\chi^{-1} + \Lambda)^{-1}` on them is
            :math:`(\chi_{PP}^{-1} + \Lambda_{PP})^{-1}`).
        :param lambda_mat: Current mass matrix :math:`\Lambda` (``[np, np]``); Hermitian with ``half_range``.
        :param s_r: Local (AIM) sum-rule target :math:`S_r`, on the pairs.
        :param beta: Inverse temperature :math:`\beta`.
        :param nk_tot: Number of full-BZ momenta :math:`n_{\mathbf{q}}`.
        :param star: The momentum groups of :meth:`_momentum_star`, with rotations on the pairs (``None``: the
            momenta of ``chi_qw`` are the full BZ).
        :param jacobian: Whether to form the Jacobian.
        :param half_range: Whether ``chi_qw`` holds only :math:`\omega \geq 0` (static slice first), its negative
            frequencies being the Hermitian conjugates.
        :param comm: The MPI communicator when the momenta are spread over its ranks (``chi_qw`` and ``star`` hold the
            rank's share, see :meth:`_momentum_star`): collective, the sums are reduced over the ranks; ``None`` on one
            process.
        :return: A tuple ``(G, J)`` of the complex Hermitian residual (``[np, np]``) and the complex Jacobian tensor
            (``[np, np, np, np]``), ``None`` without ``jacobian``; ``(None, None)`` on the ranks other than 0 of
            ``comm``.
        """
        cls = MultiOrbitalLambdaCorrection
        star = cls._momentum_star(None, chi_qw.shape[0]) if star is None else star
        n = lambda_mat.shape[0]
        # groups whose rotated masses agree (to rounding) share one evaluation on the union of their wedge momenta
        tol = 1e-12 * max(1.0, float(np.abs(lambda_mat).max()))
        masses, members = [], []
        for i, (a, conj, _, _) in enumerate(star):
            lam = lambda_mat if a is None else a.conj().T @ lambda_mat @ a
            lam = lam.conj() if conj else lam
            known = next((c for c, other in enumerate(masses) if np.abs(other - lam).max() <= tol), None)
            if known is None:
                masses.append(lam)
                members.append([i])
            else:
                members[known].append(i)
        momenta = [np.unique(np.concatenate([star[i][2] for i in group])) for group in members]
        rows = {i: np.searchsorted(momenta[c], star[i][2]) for c, group in enumerate(members) for i in group}
        roots = [np.sqrt(weight) for *_, weight in star]

        g_parts = [np.zeros((n, n), dtype=np.complex128) for _ in star]
        # upper triangles of the complex symmetric sums of f_13 f_42 in the layout [(13), (42)]
        p_parts = [np.zeros((n * n, n * n), dtype=np.complex128) for _ in star] if jacobian else None

        def accumulate(slices) -> None:
            for w in slices:
                for lam, group, qs in zip(masses, members, momenta):
                    if qs.size == 0:
                        continue  # a rank's share can miss a group
                    f_all = cls.apply_lambda_matrix(chi_qw[qs, w], lam)
                    for i in group:
                        f = f_all[rows[i]]
                        flat = (f.conj() if star[i][1] else f).reshape(-1, n * n)
                        g_parts[i] += (star[i][3] @ flat).reshape(n, n)
                        if jacobian:
                            p_parts[i] += zsyrk(1.0, (flat * roots[i][:, None]).T)

        def symmetric(upper: np.ndarray) -> np.ndarray:
            return upper + np.triu(upper, 1).T

        if half_range:
            accumulate(range(1, chi_qw.shape[1]))
            for i in range(len(star)):
                # the partner slices carry f^dagger: (f^dagger)_13 (f^dagger)_42 = (f_31 f_24)^*
                g_parts[i] += g_parts[i].conj().T
                if jacobian:
                    p = symmetric(p_parts[i]).reshape(n, n, n, n)
                    p_parts[i] = np.triu((p + p.transpose(1, 0, 3, 2).conj()).reshape(n * n, n * n))
            accumulate([0])
        else:
            accumulate(range(chi_qw.shape[1]))

        g_sum = np.zeros((n, n), dtype=np.complex128)
        jac = np.zeros((n * n, n * n), dtype=np.complex128) if jacobian else None
        for i, (a, *_) in enumerate(star):
            g_sum += g_parts[i] if a is None else a @ g_parts[i] @ a.conj().T
            if jacobian:
                p = symmetric(p_parts[i])
                # (A f A^+)_13 (A f A^+)_42 rotates the summed f_13 f_42 with A (x) A^* on the pairs (13) and (42)
                rotation = None if a is None else np.kron(a, a.conj())
                jac += p if a is None else rotation @ p @ rotation.T
        if comm is not None and comm.size > 1:
            local = np.concatenate([g_sum.ravel(), jac.ravel()]) if jacobian else g_sum.ravel()
            total = np.empty_like(local)
            comm.Allreduce(local, total)
            if comm.rank != 0:
                return None, None
            g_sum = total[: n * n].reshape(n, n)
            jac = total[n * n :].reshape(n * n, n * n) if jacobian else None
        factor = 1.0 / (beta * nk_tot)
        g = g_sum * factor - s_r
        g = 0.5 * (g + np.conj(g.T))
        if jacobian:
            # accumulated in the layout [(13), (42)]
            jac = -factor * jac.reshape(n, n, n, n).transpose(0, 3, 1, 2)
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
        positive: bool = True,
        warm: dict | None = None,
        half_range: bool = False,
        comm=None,
    ) -> np.ndarray:
        r"""
        Solves the matrix sum rule :math:`G(\Lambda_r) = 0` for the mass :math:`\Lambda_r` on the allowed masses
        (:meth:`_allowed_basis`): Hermitian, equal to their exchange, on-site (the compound entries :math:`(12),(43)`
        whose four orbitals sit on one atom), invariant under the site-group ``transforms`` and, with ``tail``, free of
        the inter-orbital entries that would change the :math:`1/(i\omega)^2` moment. The Newton system
        :math:`H\,\delta\lambda = -g` is the Jacobian and residual projected onto that basis (real coordinates under
        :math:`\mathrm{Re}\,\mathrm{tr}(A^\dagger B)`), so the solve matches the components of the sum rule the allowed
        masses reach: unknowns and equations span the same space.

        Every step keeps the static inertia of the start: at every momentum the number of negative eigenvalues of
        :math:`\mathrm{Herm}(\chi_{RR}^{-1} + \Lambda)` stays that of the start and none comes closer to zero than
        :data:`_GAP_TOL` (:meth:`_static_spectrum`), so the mass moves no static pole of the corrected susceptibility.
        The spectrum is taken on the inverse of the on-site slice :math:`\chi_{RR}` over those pairs, since the on-site
        block of :math:`(\chi^{-1} + \Lambda)^{-1}` is :math:`(\chi_{RR}^{-1} + \Lambda_{RR})^{-1}`: a soft mode leaking
        into the pairs between atoms, which no mass reaches and nothing reads, does not block the solve.

        With ``positive`` the start is :math:`(\lambda_{\mathrm{start}} + \delta)` times the projection of the on-site
        identity onto the allowed masses, with :math:`\lambda_{\mathrm{start}}` the feasibility bound of a full identity
        shift, its offset doubled until the static blocks are positive definite. The kept inertia is then the open
        static gap, where the sum rule is monotone in the mass (one root): a damped Newton iteration from the start,
        line-searched to stay admissible and to decrease the projected residual, finds it. Without ``positive`` the
        start is zero mass, and the static inertia of the uncorrected susceptibility is kept also where it has
        negative eigenvalues (a static pole the ladder has crossed). There the sum rule need not be monotone and a
        Newton iteration from zero can stall at a fold, so the root is continued from zero mass along the target
        homotopy :math:`G(\Lambda) = (1 - t)\, G(0)` from :math:`t = 0` to :math:`t = 1` by pseudo-arclength
        continuation, which passes folds in :math:`t`: first in the orientation along which :math:`t` grows, then in
        the opposite one. An orientation ends at its crossing of :math:`t = 1`, refined there by the damped Newton
        iteration, or when :math:`t` falls back below zero after having passed it, when its step falls below
        :data:`_ARC_MIN_STEP` or after :data:`_ARC_STEPS` steps. The arclength steps are measured in units of the
        median static eigenvalue magnitude at zero mass.

        All sum-rule evaluations use the resolvent form :math:`(\mathbb{1} + \chi\Lambda)^{-1}\chi`, so the only
        inversion of the susceptibility itself is the single static slice the inertia machinery needs. When ``q_grid``
        is given, ``chi_qw`` holds only the irreducible wedge, and every evaluation sums the full BZ group by group on
        the wedge blocks (:meth:`residual_and_jacobian`, :meth:`_momentum_star`). The blocks are cut once to the on-site
        pairs of all atoms together, the only ones the mass populates, unless a symmetry rotation mixes them with the
        pairs between atoms. With ``half_range`` the evaluations sum only :math:`\omega \geq 0` and take the negative
        frequencies as the Hermitian conjugates. With ``comm`` the momenta are spread over its ranks, each holding a
        contiguous run of the wedge in rank order: rank 0 gathers the static slice and runs the iteration, while the
        other ranks evaluate their share of every sum (:meth:`residual_and_jacobian`) and return rank 0's mass, or
        raise with its error.

        With ``warm`` (a self-consistency cycle's state of this channel, holding the previous root) a later solve
        starts from the previous root only where that provably lands on the root of the cold start: where the kept
        inertia is positive definite the root is unique (see above), so a damped Newton iteration from the previous
        mass finds it when that mass is admissible, else the cold start runs. With indefinite kept inertia the roots
        are not unique and the continuation from zero mass always runs.

        On convergence the on-site residual left outside the allowed masses (the entries the tail constraint excludes,
        and any symmetry breaking of the susceptibility or the target) and the number of sum-rule evaluations are
        logged. Before the iteration the
        feasibility bound and the smallest and largest number of negative eigenvalues of the static on-site
        susceptibility over the momenta are logged. A mass is returned only at a root: an iteration that ends without
        one raises, as happens with ``positive`` when an eigenvalue of the static on-site susceptibility passes through
        zero between momenta, where :math:`\chi_{RR}^{-1}` is unbounded and the feasibility bound follows the momentum
        grid.

        :param chi_qw: Compound susceptibility, shape ``[nq, nw, no^2, no^2]`` (complex128) over the full BZ, or
            over the irreducible wedge when ``q_grid`` is given.
        :param s_r: Local (AIM) sum-rule target :math:`S_r`, shape ``[no^2, no^2]``.
        :param beta: Inverse temperature :math:`\beta`.
        :param nk_tot: Number of full-BZ momenta :math:`n_{\mathbf{q}}`.
        :param delta: Offset of the ``positive`` start above the feasibility bound (default :data:`_DELTA`).
        :param eps: Convergence tolerance on the norm of the projected residual (default :data:`_EPS`).
        :param maxiter: Maximum number of damped Newton iterations (default :data:`_MAXITER`).
        :param q_grid: The momentum grid for the per-slice full-BZ expansion (``None`` for a full-BZ input).
        :param atoms: The atom of every orbital, e.g. ``[0, 0, 1, 1]`` for two two-orbital atoms (``None`` puts every
            orbital on one atom).
        :param transforms: Orbital unitaries of the site group the mass must be invariant under.
        :param tail: The high-frequency coefficient :math:`C` of the susceptibility; ``None`` drops the constraint
            :math:`C\Lambda C = 0`.
        :param positive: Whether the mass must make the static on-site blocks positive definite (start above the
            feasibility bound); otherwise it keeps their inertia at zero mass (start at zero, continuation).
        :param warm: The previous solve's state of this channel within one self-consistency cycle, ``{}`` before the
            first; ``None`` solves cold.
        :param half_range: Whether ``chi_qw`` holds only :math:`\omega \geq 0` (static slice first), its negative
            frequencies being the Hermitian conjugates (see :meth:`residual_and_jacobian`); otherwise the full range
            with the static slice in the middle.
        :param comm: The MPI communicator when the momenta are spread over its ranks (collective); ``None`` on one
            process.
        :return: The converged mass matrix :math:`\Lambda_r`, shape ``[no^2, no^2]``, complex Hermitian.
        :raises ValueError: If the start is not admissible: with ``positive`` a static pole that no allowed mass lifts
            (a crystal-field-split (polarized) inter-orbital sector with ``tail``), without it a static eigenvalue
            within :data:`_GAP_TOL` of zero at zero mass.
        :raises RuntimeError: If no sum-rule root is reached.
        """
        cls = MultiOrbitalLambdaCorrection
        delta = cls._DELTA if delta is None else delta
        eps = cls._EPS if eps is None else eps
        maxiter = cls._MAXITER if maxiter is None else maxiter
        distributed = comm is not None and comm.size > 1
        first = cls._first_row(comm, chi_qw.shape[0])

        no2 = s_r.shape[0]
        atoms = np.zeros(int(round(np.sqrt(no2))), dtype=int) if atoms is None else np.asarray(atoms)
        # atom of every compound pair (12), -1 for a pair between atoms; on-site entries join two pairs of one atom
        pair_atom = np.where(atoms[:, None] == atoms[None, :], atoms[:, None], -1).reshape(-1)
        on_site = (pair_atom[:, None] == pair_atom[None, :]) & (pair_atom[:, None] >= 0)
        basis = cls._allowed_basis(no2, on_site, transforms, tail)
        on_site_pairs = np.ix_(pair_atom >= 0, pair_atom >= 0)  # the pairs the interaction contracts

        star = cls._momentum_star(q_grid, chi_qw.shape[0], first)
        site, between = np.flatnonzero(pair_atom >= 0), np.flatnonzero(pair_atom < 0)
        separate = all(
            a is None
            or max(np.abs(a[np.ix_(site, between)]).max(initial=0.0), np.abs(a[np.ix_(between, site)]).max(initial=0.0))
            < 1e-12
            for a, *_ in star
        )
        pairs = site if separate and between.size else np.arange(no2)
        cut = np.ix_(pairs, pairs)
        star = [(None if a is None else a[cut], conj, irr, weight) for a, conj, irr, weight in star]
        chi_cut = chi_qw if pairs.size == no2 else chi_qw[:, :, pairs[:, None], pairs[None, :]]
        basis_cut = basis.reshape(no2, no2, -1)[cut].reshape(pairs.size**2, -1)
        evaluations = [0]

        def coords(mat: np.ndarray) -> np.ndarray:
            return (basis.conj().T @ mat.reshape(-1)).real

        def mass(x: np.ndarray) -> np.ndarray:
            return (basis @ x).reshape(no2, no2)

        def evaluate(lam: np.ndarray, jacobian: bool = True) -> tuple:
            evaluations[0] += 1
            if distributed:
                comm.bcast((lam[cut], jacobian), root=0)
            g_cut, jac = cls.residual_and_jacobian(
                chi_cut, lam[cut], s_r[cut], beta, nk_tot, star, jacobian, half_range, comm
            )
            g = np.zeros((no2, no2), dtype=np.complex128)
            g[cut] = g_cut
            n2 = pairs.size**2
            return g, None if jac is None else (basis_cut.conj().T @ jac.reshape(n2, n2) @ basis_cut).real

        chi_static = chi_qw[:, 0 if half_range else chi_qw.shape[1] // 2]  # omega=0 slice, the binding frequency
        if distributed:
            parts = comm.gather(chi_static, root=0)
            if comm.rank != 0:
                # serve rank 0's sum-rule evaluations on this rank's momenta until it stops, then take its outcome
                while (request := comm.bcast(None, root=0)) is not None:
                    cls.residual_and_jacobian(
                        chi_cut, request[0], s_r[cut], beta, nk_tot, star, request[1], half_range, comm
                    )
                outcome = comm.bcast(None, root=0)
                if isinstance(outcome, Exception):
                    raise outcome
                return outcome
            chi_static = np.concatenate(parts)

        def release(outcome):
            # ends the other ranks' service and hands them the outcome: the mass, or the error they raise as well
            if distributed:
                comm.bcast(None, root=0)
                comm.bcast(outcome, root=0)
            return outcome

        if q_grid is not None:
            # the static inertia machinery keeps seeing the full BZ (one small slice, resident once)
            chi_static = cls._expand_compound_slice_to_full_bz(chi_static, q_grid)
        chi_on_site = chi_static[(slice(None), *on_site_pairs)]
        chi_inv_static = np.linalg.inv(chi_on_site)
        spectrum = cls._static_spectrum(chi_inv_static)
        bound = -float(spectrum.min())
        hermitian = 0.5 * (chi_on_site + np.conj(np.swapaxes(chi_on_site, -1, -2)))
        negative = (np.linalg.eigvalsh(hermitian) < 0.0).sum(axis=1)
        inertia = (
            f"the static on-site susceptibility has {negative.min()} to {negative.max()} negative eigenvalues across "
            "the momenta"
        )
        config.logger.info(f"Multi-orbital lambda correction: feasibility bound {bound:.6f}; {inertia}.")

        def spectrum_at(lam: np.ndarray) -> np.ndarray:
            return cls._static_spectrum(chi_inv_static, lam[on_site_pairs])

        def gap(lam: np.ndarray) -> float:
            return float(np.abs(spectrum_at(lam)).min())

        if positive:
            reference = np.zeros(len(spectrum), dtype=int)
            identity = mass(coords(np.diag(pair_atom >= 0).astype(np.complex128)))
            offset = delta
            for _ in range(cls._MAX_START_DOUBLINGS):
                lambda_mat = (bound + offset) * identity
                lowest = float(spectrum_at(lambda_mat).min())
                if lowest > cls._GAP_TOL:
                    break
                offset *= 2.0
            else:
                raise release(
                    ValueError(
                        f"Multi-orbital lambda correction: the start leaves the static gap at {lowest:.3e}, a static pole "
                        "that no allowed mass lifts (a crystal-field-split (polarized) inter-orbital sector)."
                    )
                )
        else:
            reference = (spectrum < 0.0).sum(axis=1)
            lambda_mat = np.zeros((no2, no2), dtype=np.complex128)
            if gap(lambda_mat) <= cls._GAP_TOL:
                raise release(
                    ValueError(
                        f"Multi-orbital lambda correction: a static eigenvalue {gap(lambda_mat):.3e} at zero mass, closer to "
                        "zero than the floor; its sign, which the mass must keep, is not resolved."
                    )
                )

        def admissible(lam: np.ndarray) -> bool:
            values = spectrum_at(lam)
            return float(np.abs(values).min()) > cls._GAP_TOL and np.array_equal((values < 0.0).sum(axis=1), reference)

        def newton(lam: np.ndarray, target: np.ndarray | float) -> tuple:
            # damped Newton iteration on coords(G(lam)) = target; returns (lam, G, residual norm, converged)
            for _ in range(maxiter):
                g, hess = evaluate(lam)
                grad = coords(g) - target
                res = float(np.linalg.norm(grad))
                if res < eps:
                    return lam, g, res, True
                try:
                    step = np.linalg.solve(hess, -grad)
                except np.linalg.LinAlgError:
                    step = np.linalg.lstsq(hess, -grad, rcond=None)[0]
                d_lambda = mass(step)
                step_length = 1.0
                for _ in range(cls._MAX_LINE_SEARCH):
                    candidate = lam + step_length * d_lambda
                    if admissible(candidate) and np.linalg.norm(coords(evaluate(candidate, False)[0]) - target) < res:
                        break
                    step_length *= 0.5
                else:
                    break  # no admissible step (inertia kept and residual decreasing) was found
                lam = lam + step_length * d_lambda
            return lam, g, res, False

        def continuation() -> tuple:
            # pseudo-arclength continuation of H(x, t) = coords(G(mass(x))) - (1 - t) coords(G(0)) = 0 from (0, 0);
            # returns (lam, G, residual norm, converged, largest t reached)
            g, hess = evaluate(lambda_mat)
            g0 = coords(g)
            if np.linalg.norm(g0) < eps:
                return lambda_mat, g, float(np.linalg.norm(g0)), True, 1.0
            scale = float(np.median(np.abs(spectrum)))
            tol = max(eps, cls._ARC_TOL * float(np.linalg.norm(g0)))
            dim = g0.size
            state = (lambda_mat, g, float(np.linalg.norm(g0)), 0.0)  # last accepted point and its t

            def tangent(hess: np.ndarray, previous: np.ndarray) -> np.ndarray:
                tau = np.linalg.svd(np.column_stack([hess, g0]))[2][-1]
                return tau if tau @ previous > 0 else -tau

            for orientation in (1.0, -1.0):
                y, h, passed = np.zeros(dim + 1), cls._ARC_STEP * scale, False
                tau = tangent(hess, np.append(np.zeros(dim), orientation))
                for _ in range(cls._ARC_STEPS):
                    predicted = y + h * tau
                    point, accepted = predicted, False
                    for _ in range(cls._ARC_CORRECTIONS):
                        g_point, hess_point = evaluate(mass(point[:-1]))
                        r = np.append(coords(g_point) - (1.0 - point[-1]) * g0, tau @ (point - predicted))
                        if np.linalg.norm(r) < tol:
                            accepted = admissible(mass(point[:-1]))
                            break
                        system = np.vstack([np.column_stack([hess_point, g0]), tau])
                        point = point + np.linalg.lstsq(system, -r, rcond=None)[0]
                    if not accepted:
                        h *= 0.5
                        if h < cls._ARC_MIN_STEP * scale:
                            break
                        continue
                    state = (mass(point[:-1]), g_point, float(np.linalg.norm(coords(g_point))), point[-1])
                    if point[-1] >= 1.0:
                        # the crossing of t = 1: secant estimate, refined by the damped Newton iteration
                        x = y[:-1] + (1.0 - y[-1]) / (point[-1] - y[-1]) * (point[:-1] - y[:-1])
                        start = mass(x) if admissible(mass(x)) else mass(point[:-1])
                        lam, g_root, res, converged = newton(start, 0.0)
                        if converged:
                            return lam, g_root, res, True, 1.0
                        break
                    passed = passed or point[-1] > 0.0
                    if passed and point[-1] < 0.0:
                        break  # folded back below the start level
                    tau = tangent(hess_point, tau)
                    y, h = point, min(2.0 * h, scale)
            return (*state[:3], False, state[3])

        found, reached = None, ""
        previous = None if warm is None else warm.get("mass")
        if previous is not None and not reference.any() and admissible(previous):
            # a positive definite kept inertia makes the root unique: the iteration from the previous mass finds the
            # root of the cold start
            found, start = newton(previous, 0.0), "Newton from the previous mass"
        if found is None or not found[3]:
            if positive:
                found, start = newton(lambda_mat, 0.0), "positive start"
            else:
                start = "continuation"
                *found, t_reached = continuation()
                reached = f" The continuation from zero mass reached t = {t_reached:.3f} of the target homotopy."
        lambda_mat, g, res, converged = found
        if converged:
            outside = g - mass(coords(g))
            config.logger.info(
                f"Multi-orbital lambda correction converged after {evaluations[0]} sum-rule evaluations ({start}); "
                "on-site sum-rule residual outside the allowed masses (excluded tail entries, symmetry breaking of chi "
                f"or the target) {np.linalg.norm(outside * on_site):.3e}."
            )
            if warm is not None:
                warm["mass"] = lambda_mat
            return release(lambda_mat)

        hint = (
            " If one of them changes sign through zero between momenta, the bound follows the momentum grid and no "
            "mass restores the sum rule."
            if positive and negative.min() != negative.max()
            else ""
        )
        raise release(
            RuntimeError(
                f"Multi-orbital lambda correction did not converge: last sum-rule residual {res:.3e} (tolerance "
                f"{eps:.1e}) at a static gap of {gap(lambda_mat):.3e} (feasibility bound {bound:.6f}); {inertia}.{hint}"
                f"{reached} No mass is applied."
            )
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
    def perform_single(
        chi_r: FourPoint, s_r: np.ndarray, positive: bool = True, warm: dict | None = None, comm=None
    ) -> tuple[FourPoint, np.ndarray]:
        r"""
        Performs the matrix :math:`\lambda`-correction on the physical susceptibility for a single spin channel. The
        sum rule is evaluated over the FULL Brillouin zone (group by group, carrying the orbital rotations of
        symmetry-related momenta, see :meth:`find_lambda_matrix`) from an irreducible-wedge-resident complex128
        cache; the converged (point-group-invariant) mass is then applied to the irreducible-BZ representatives,
        consistent with the downstream full-BZ mapping. The atom of every orbital comes from
        ``config.dmft.ineq_ordering`` and ``config.dmft.n_bands_per_ineq`` (one atom when they are unset), so the mass
        lives on the on-site blocks of each atom. The mass commutes with the site group of the momentum grid
        (:meth:`_site_transforms`) and, when DMFT occupations are known, keeps the :math:`1/(i\omega)^2` moment
        (:meth:`_local_density_matrix`, :meth:`_tail_coefficient`).

        :param chi_r: Physical susceptibility :math:`\chi^{\mathrm{q}}_{r}` in the irreducible BZ (no fermionic
            frequencies, compressed momentum dimension), with ``comm`` this rank's contiguous run of it. Consumed in
            place.
        :param s_r: Local (AIM) sum-rule target :math:`S_r = \beta^{-1}\sum_\omega \chi_{r,\mathrm{loc}}(i\omega)`,
            a compound :math:`n_{\mathrm{o}}^2\times n_{\mathrm{o}}^2` matrix.
        :param positive: Whether the mass must make the static inverse susceptibility positive definite, see
            :meth:`find_lambda_matrix`.
        :param warm: The channel's warm-start state within a self-consistency cycle, see :meth:`find_lambda_matrix`.
        :param comm: The MPI communicator when the momenta are spread over its ranks (collective, see
            :meth:`find_lambda_matrix`); ``None`` on one process.
        :return: A tuple of (i) the corrected susceptibility (this rank's momenta) in the half bosonic frequency range,
            and (ii) the determined mass matrix :math:`\Lambda_r`.
        """
        beta = config.sys.beta
        q_grid = config.lattice.k_grid
        # a susceptibility is its own partner under the reversal of its legs, chi(-w) = chi(w)^dagger as compound
        # blocks (see to_full_niw_range_by_conjugation): the solve and the correction need only w >= 0
        chi_r = chi_r.to_half_niw_range().to_compound_indices()

        # The complex128 susceptibility is cached on the irreducible wedge only (never inverted - the calibration
        # runs in resolvent form); the solve sums the full BZ group by group on the wedge blocks.
        chi_qw = chi_r.mat.astype(np.complex128)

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
            positive=positive,
            warm=warm,
            half_range=True,
            comm=comm,
        )
        chi_r.mat = MultiOrbitalLambdaCorrection.apply_lambda_matrix(chi_qw, lambda_r)
        del chi_qw
        return chi_r.to_full_indices(), lambda_r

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
    def perform(
        chi_phys_q_r: FourPoint, quiet: bool = False, lambda_previous: dict | None = None, comm=None
    ) -> tuple[FourPoint, LocalInteraction | None]:
        r"""
        Performs the multi-orbital matrix :math:`\lambda`-correction on the physical susceptibility of the object's
        channel, in the scheme of the configured lambda-correction type. With 'spch' each channel is calibrated
        against its own local susceptibility sum rule: the magnetic mass above the static feasibility bound, the
        density mass at the root continued from zero mass that keeps the static inertia of the uncorrected density
        susceptibility (see ``positive`` of :meth:`find_lambda_matrix`). With 'sp' only the magnetic channel is
        corrected, against the sum rule of both channels together: its target is the local magnetic sum rule minus the
        sum-rule residual of the saved, uncorrected density susceptibility, :math:`S_m - \big((\beta
        n_{\mathbf{q}})^{-1} \sum_{\mathrm{q}} \chi^{\mathrm{q}}_{d} - S_d\big)`, and the density susceptibility is
        returned unchanged. The determined mass's Frobenius norm is appended to a text file (unless ``quiet``). Unlike
        the single-band :meth:`LambdaCorrection.perform` this works for any number of orbitals.

        The mass is also returned as a channel interaction, so the vertex can take it over: the ladder of
        :math:`\Gamma_r + \Lambda_r` (the mass a frequency-constant shift of the irreducible vertex) has exactly the
        corrected susceptibility :math:`(\chi_r^{-1} + \Lambda_r)^{-1}` (see
        :func:`~dgamore.sde_kernels.create_kernel_middle`).

        :param chi_phys_q_r: The momentum-dependent physical susceptibility :math:`\chi^{\mathrm{q}}_{r}` to correct.
        :param quiet: If ``True``, the determined mass is not appended to the lambda text file (no file writes
            outside the run's regular per-iteration output). The 'sp' type reads the saved density susceptibility
            from file, so quiet evaluations use the last saved one.
        :param lambda_previous: The self-consistency cycle's dict of per-channel states, keyed by the channel value:
            each channel's solve starts from its previous one (``warm`` of :meth:`find_lambda_matrix`); ``None`` (the
            one-shot correction) solves cold.
        :param comm: The MPI communicator when the momenta are spread over its ranks: collective, every rank corrects
            its own momenta with the common mass, rank 0 alone reads the target and writes the lambda file (see
            :meth:`find_lambda_matrix`); ``None`` on one process.
        :return: A tuple of (i) the :math:`\lambda`-corrected physical susceptibility (unchanged for 'sp' in the
            density channel) and (ii) the mass :math:`\Lambda_r` as a :class:`~dgamore.interaction.LocalInteraction` in
            the channel, ``None`` for an uncorrected channel.
        :raises ValueError: If the configured lambda-correction type is neither 'spch' nor 'sp'.
        """
        logger = config.logger
        channel = chi_phys_q_r.channel
        lambda_type = config.lambda_correction.type.lower()
        if lambda_type not in ["spch", "sp"]:
            raise ValueError("Lambda correction type must be either 'spch' or 'sp'.")
        if lambda_type == "sp" and channel != SpinChannel.MAGN:
            logger.info(f"Lambda correction type 'sp': the {channel.value} channel stays uncorrected.")
            return chi_phys_q_r, None

        logger.info(f"Performing multi-orbital lambda correction for {channel.value} channel.")
        root = comm is None or comm.rank == 0
        s_r = MultiOrbitalLambdaCorrection._local_sum_rule(channel) if root else None
        if root and lambda_type == "sp":
            chi_dens = FourPoint.load(
                output_files.npy_path(
                    config.output.output_path, output_files.channel_name(output_files.CHI_PHYS_Q, SpinChannel.DENS)
                ),
                SpinChannel.DENS,
                num_vn_dimensions=0,
                has_compressed_q_dimension=True,
                nq=chi_phys_q_r.nq,
            )
            chi_dens = chi_dens.to_half_niw_range().to_compound_indices()
            q_grid = config.lattice.k_grid
            # ponytail: the density residual at zero mass reuses residual_and_jacobian (one needless batched inverse
            # per frequency); sum the wedge slices directly if that shows up in a profile
            s_r -= MultiOrbitalLambdaCorrection.residual_and_jacobian(
                chi_dens.mat,
                np.zeros_like(s_r),
                MultiOrbitalLambdaCorrection._local_sum_rule(SpinChannel.DENS),
                config.sys.beta,
                q_grid.nk_tot,
                MultiOrbitalLambdaCorrection._momentum_star(q_grid, chi_dens.mat.shape[0]),
                jacobian=False,
                half_range=True,
            )[0]
            chi_dens.free()
        if comm is not None:
            s_r = comm.bcast(s_r, root=0)

        warm = None if lambda_previous is None else lambda_previous.setdefault(channel.value, {})
        chi_phys_q_r, lambda_r = MultiOrbitalLambdaCorrection.perform_single(
            chi_phys_q_r, s_r, positive=channel != SpinChannel.DENS, warm=warm, comm=comm
        )
        lambda_norm = float(np.linalg.norm(lambda_r))
        logger.info(
            f"Multi-orbital lambda correction for the {channel.value} channel applied "
            f"(||Lambda|| = {lambda_norm:.6f})."
        )

        if not quiet:
            if root:
                with open(os.path.join(config.output.output_path, "lambda_trial.txt"), "a") as f:
                    f.write(f"lambda_{channel.value}_fro: {lambda_norm}\n")
            if channel == SpinChannel.MAGN:
                MultiOrbitalLambdaCorrection._log_pauli_diagnostic(chi_phys_q_r, comm)

        n_bands = chi_phys_q_r.n_bands
        # compound rows pair (o1 o2), columns (o4 o3)
        mass = LocalInteraction(lambda_r.reshape((n_bands,) * 4).transpose(0, 1, 3, 2), channel)
        return chi_phys_q_r, mass

    @staticmethod
    def _density_diagonal_sum(chi_r: FourPoint, comm=None) -> np.ndarray | None:
        r"""
        Returns the density-diagonal, momentum- and frequency-summed corrected susceptibility per orbital,
        :math:`C_{r;1} = (\beta n_{\mathbf{q}})^{-1} \sum_{\mathrm{q}} \chi^{\mathrm{q}}_{r;1111}` (the
        compound-diagonal entries :math:`(11)(11)`), evaluated over the FULL BZ and both frequency signs as the sum rule
        at zero mass (:meth:`residual_and_jacobian`), so the full BZ is never built. Operates on a copy, so ``chi_r`` is
        not mutated.

        :param chi_r: The corrected physical susceptibility :math:`\chi^{\mathrm{q}}_{r}` in the irreducible BZ, with
            ``comm`` this rank's contiguous run of it.
        :param comm: The MPI communicator when the momenta are spread over its ranks (collective); ``None`` on one
            process.
        :return: The real array :math:`C_{r;a}`, shape ``[n_bands]``, on rank 0 of ``comm``; ``None`` elsewhere.
        """
        cls = MultiOrbitalLambdaCorrection
        n_bands = chi_r.n_bands
        q_grid = config.lattice.k_grid
        chi = chi_r.copy().to_half_niw_range().to_compound_indices().mat.astype(np.complex128)
        zero = np.zeros((n_bands**2, n_bands**2), dtype=np.complex128)
        star = cls._momentum_star(q_grid, chi.shape[0], cls._first_row(comm, chi.shape[0]))
        summed = cls.residual_and_jacobian(
            chi, zero, zero, config.sys.beta, q_grid.nk_tot, star, jacobian=False, half_range=True, comm=comm
        )[0]
        return (
            None
            if summed is None
            else np.array([summed[a * n_bands + a, a * n_bands + a].real for a in range(n_bands)])
        )

    @staticmethod
    def _log_pauli_diagnostic(chi_magn: FourPoint, comm=None) -> None:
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

        :param chi_magn: The freshly corrected magnetic susceptibility :math:`\chi^{\mathrm{q}}_{m}` (irreducible BZ),
            with ``comm`` this rank's contiguous run of it.
        :param comm: The MPI communicator when the momenta are spread over its ranks (collective; rank 0 reads the
            density susceptibility and logs); ``None`` on one process.
        :return: None.
        """
        dens_path = output_files.npy_path(
            config.output.output_path, output_files.channel_name(output_files.CHI_PHYS_Q, SpinChannel.DENS)
        )
        root = comm is None or comm.rank == 0
        ready = root and bool(config.sys.occ_dmft_per_ineq and config.dmft.ineq_ordering and os.path.exists(dens_path))
        if comm is not None:
            ready = comm.bcast(ready, root=0)
        if not ready:
            return

        c_m = MultiOrbitalLambdaCorrection._density_diagonal_sum(chi_magn, comm)
        if not root:
            return
        chi_dens = FourPoint.load(
            dens_path, SpinChannel.DENS, num_vn_dimensions=0, has_compressed_q_dimension=True, nq=chi_magn.nq
        )
        c_d = MultiOrbitalLambdaCorrection._density_diagonal_sum(chi_dens)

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
