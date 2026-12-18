#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025-2026 Julian Peil <julian.peil@tuwien.ac.at>
# SPDX-License-Identifier: MIT
#
# DGAmore - Multi-Orbital Ladder Dynamical Vertex Approximation (LDGA) &
#           Eliashberg Equation Solver for Strongly Correlated Electron Systems
"""
Main entry point and top-level driver of a DGAmore run (installed on the PATH as ``DGAmore``). The
:func:`main` orchestrates the full pipeline: parse the config, load the DMFT input, run the local
Schwinger-Dyson step per inequivalent atom and assemble the full multi-band quantities, run the non-local ladder
DGA self-energy, optionally analytically continue to real frequencies, and optionally solve the Eliashberg
equation -- saving and plotting results along the way. Rank 0 owns the file I/O, local assembly and plotting; the
configuration and the assembled local quantities are broadcast to the other MPI ranks.
"""

import dataclasses
import functools
import gc
import itertools as it
import logging
import os
import pickle
import sys
import traceback

# OpenMPI: exclude the UCX one-sided (RMA) component before MPI init. Some OpenMPI 5.x builds fail its own
# component-query and print a benign "OSC UCX component priority set inside component query failed" warning otherwise.
os.environ.setdefault("OMPI_MCA_osc", "^ucx")

import numpy as np
import psutil
from mpi4py import MPI

import dgamore.config as config
import dgamore.dga_io as dga_io
import dgamore.eliashberg_solver as eliashberg_solver
import dgamore.local_sde as local_sde
import dgamore.memory_estimator as memory_estimator
import dgamore.mpi_utils as mpi_utils
import dgamore.nonlocal_sde as nonlocal_sde
from dgamore import gap_classification, max_ent, output_files
from dgamore.brillouin_zone import is_auto_symmetries
from dgamore.config_parser import ConfigParser
from dgamore.greens_function import GreensFunction, non_interacting_mu
from dgamore.interaction import LocalInteraction
from dgamore.local_four_point import LocalFourPoint
from dgamore.n_point_base import SpinChannel
from dgamore.self_energy import SelfEnergy
from dgamore.symmetry_reduction import check_interaction_group

logging.getLogger("matplotlib").setLevel(logging.WARNING)

# Fraction of a node's memory budget a run may occupy at any branch's peak. The remainder is the sole overhead
# margin (OS/allocator/transients); the estimator's OVERHEAD_FACTOR is 1.0, so the two do not compound.
NODE_MEMORY_FRACTION: float = 0.95


def main():
    """
    Console-script entry point. Runs :func:`run_dga_routine` on every rank and exits with its status; when any rank
    leaves it through an exception, that rank logs its traceback, deletes the per-rank intermediates of every rank (see
    :func:`~dgamore.eliashberg_solver.delete_rank_files`), flushes the log and aborts the whole MPI job, so the other
    ranks cannot block forever in a collective the failed rank never joins. Rank 0, the only rank that plots or
    reads the hr and umatrix files, first imports :mod:`dgamore.plotting` (with matplotlib) and pandas, and aborts the
    job when that fails. The imported libraries are then frozen out of the garbage collector's sweeps, so the
    ``gc.collect()`` of every n-point release (see :meth:`~dgamore.n_point_base.IHaveMat.free`) walks only the objects
    the run creates. A normal end stops the rank-file watchdog rank 0 starts in :func:`run_dga_routine` (see
    :func:`~dgamore.eliashberg_solver.start_rank_file_watchdog`), which otherwise deletes the per-rank intermediates.

    :return: None.
    """
    comm = MPI.COMM_WORLD
    if comm.rank == 0:
        # deferred: only rank 0 plots and reads the hr and umatrix files; a failed import aborts the job, since the
        # other ranks would wait for rank 0 in the config broadcast forever
        try:
            import dgamore.plotting
            import pandas
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            comm.Abort(1)
    gc.collect()
    gc.freeze()
    try:
        status = run_dga_routine(comm)
    except BaseException:
        config.logger.error(
            f"Rank {comm.rank} failed, aborting all ranks.\n{traceback.format_exc()}", allowed_ranks=(comm.rank,)
        )
        eliashberg_solver.delete_rank_files()
        sys.stdout.flush()
        logging.shutdown()
        comm.Abort(1)
    eliashberg_solver.stop_rank_file_watchdog()
    MPI.Finalize()
    sys.exit(status)


def run_dga_routine(comm: MPI.Comm) -> int:
    """
    Runs the complete DGA pipeline end to end: config parsing and folder setup, DMFT input loading, the local
    Schwinger-Dyson step (per inequivalent atom, assembled into full multi-band quantities), the non-local
    ladder-DGA self-energy and Green's function, optional analytic continuation, and the optional Eliashberg
    solution -- saving and plotting results throughout. With ``max_iter`` below 1 it logs an error and returns right
    after reading the config, before any input is loaded or folder created. With more processes than momenta in the
    irreducible BZ it logs an error and returns right after the config reaches every rank. With the Eliashberg step
    enabled, rank 0 starts the rank-file watchdog (see :func:`~dgamore.eliashberg_solver.start_rank_file_watchdog`)
    once the folders exist.

    :param comm: The MPI communicator.
    :return: The exit status: 1 when ``max_iter`` is below 1 or there are more processes than momenta in the
        irreducible BZ, else 0.
    """
    config_parser = ConfigParser().parse_config(comm)
    logger = config.logger
    if config.self_consistency.max_iter < 1:
        logger.error(f"max_iter is {config.self_consistency.max_iter}, so there is nothing to run: exiting.")
        return 1
    logger.info("Starting DGA routine.")
    logger.info(f"Running on {str(comm.size)} {"process" if comm.size == 1 else "processes"}.")

    if comm.rank == 0:
        with mpi_utils.served_slices(comm):  # leaving the block releases the other ranks
            g_dmft_per_ineq, sigma_dmft_per_ineq, g2_dens_per_ineq, g2_magn_per_ineq = (
                dga_io.load_from_dmft_file_and_update_config()
            )
        if config.eliashberg.perform_eliashberg:
            eliashberg_solver.start_rank_file_watchdog()
        # rank 0 alone evaluates e(k) (cached in the Hamiltonian) and the auto symmetries; the broadcast below ships
        # them to every rank
        ek = config.lattice.hamiltonian.get_ek(config.lattice.k_grid)
        if is_auto_symmetries(config.lattice.k_grid.symmetries):
            config.lattice.k_grid.specify_auto_symmetries(ek, orbitals=config.sys.correlated_orbitals)
            # the group comes from H(k) alone, and every irreducible-zone object also carries U and V(q)
            check_interaction_group(
                config.lattice.k_grid._auto_group,
                config.lattice.hamiltonian.get_local_u().mat,
                config.lattice.hamiltonian.get_vq(config.lattice.k_grid).mat,
            )
    else:
        # rank 0 alone loads the DMFT input; the other ranks read bosonic frequencies of the two-particle file for it
        mpi_utils.serve_slices(comm)
        g_dmft_per_ineq, sigma_dmft_per_ineq, g2_dens_per_ineq, g2_magn_per_ineq = None, None, None, None

    if comm.size > 1:
        # pickled and broadcast in sub-2 GB pieces: e(k) and the symmetry maps outgrow one message on large grids
        payload = (
            config.dmft,
            config.lattice,
            config.box,
            config.output,
            config.sys,
            config.self_consistency,
            config.stabilization,
            config.eliashberg,
            config.lambda_correction,
            config.misc,
            config.self_energy_interpolation,
            config.ana_cont,
        )
        blob = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL) if comm.rank == 0 else b""
        blob = mpi_utils.bcast_rows(comm, np.frombuffer(blob, np.uint8), 0)
        if comm.rank != 0:
            (
                config.dmft,
                config.lattice,
                config.box,
                config.output,
                config.sys,
                config.self_consistency,
                config.stabilization,
                config.eliashberg,
                config.lambda_correction,
                config.misc,
                config.self_energy_interpolation,
                config.ana_cont,
            ) = pickle.loads(blob)
        del payload, blob

    # every rank holds the same grid now, so all of them leave together
    nk_irr = config.lattice.k_grid.nk_irr
    if comm.size > nk_irr:
        logger.error(
            f"Running on {comm.size} processes, but the irreducible BZ holds only {nk_irr} momenta. Increase the "
            f"k-grid or reduce the number of processes to at most {nk_irr}."
        )
        return 1

    setup_misc_settings()
    setup_lambda_correction_settings()
    if config.eliashberg.perform_eliashberg:
        # RPA mode reads no DMFT self-energy, so only the other modes test it
        sigma_dmft_test = None if config.misc.do_rpa else sigma_dmft_per_ineq
        eliashberg_solver.check_parity_sectors(comm, sigma_dmft_test, log=False)

    if comm.rank == 0:
        config_parser.save_config_file(path=config.output.output_path, name="dga_config.yaml")

    logger.info("Config init and folder setup done.")
    logger.info("Loaded data from w2dyn file.")

    g_dmft_per_ineq = comm.bcast(g_dmft_per_ineq, root=0)
    sigma_dmft_per_ineq = comm.bcast(sigma_dmft_per_ineq, root=0)

    if comm.rank == 0:
        # the one-particle input is broadcast to every rank, the two-particle one is only ever held by rank 0
        logger.log_memory_usage("g_dmft & sigma_dmft", g_dmft_per_ineq + sigma_dmft_per_ineq, comm.size)
        logger.log_memory_usage("g2_dens & g2_magn", g2_dens_per_ineq + g2_magn_per_ineq)

    logger.info("Preprocessing done.")

    ek = config.lattice.hamiltonian.get_ek(config.lattice.k_grid)
    if config.sys.correlated_orbitals is not None:
        logger.info(
            f"H(k) holds {ek.shape[-1]} orbitals; the correlated ones are {config.sys.correlated_orbitals.tolist()}, "
            f"the others are uncorrelated and enter only the Dyson equation, the filling and the kinetic energy."
        )

    if is_auto_symmetries(config.lattice.k_grid.symmetries):
        logger.info(
            f"Automatically determined symmetries for the k-grid. The irreducible BZ has "
            f"{config.lattice.k_grid.nk_irr}/{config.lattice.k_grid.nk_tot} elements."
        )

    chunk_budgets = autodetect_memory_settings(comm)

    u_loc = config.lattice.hamiltonian.get_local_u()
    # rank 0 alone holds the full-grid interaction; the other ranks receive their irreducible momenta from it
    v_nonloc = config.lattice.hamiltonian.get_vq(config.lattice.k_grid) if comm.rank == 0 else None

    if comm.rank != 0:
        # rank 0 alone holds the two-particle input; the other ranks take bosonic slices of its local step
        mpi_utils.serve_slices(comm)
    if comm.rank == 0:
        sigma_loc_full, sigma_dmft_full, g_dmft_full = (None,) * 3
        offsets = []
        offset = 0

        for ineq in config.dmft.ineq_ordering:
            offsets.append(offset)
            offset += config.dmft.n_bands_per_ineq[ineq - 1]

        first_block = {}
        for k, ineq in enumerate(config.dmft.ineq_ordering):
            if ineq not in first_block:
                first_block[ineq] = k

        def write_to_full_4pt_quantity(obj_full, obj_ineq: LocalFourPoint, sl: slice):
            """
            Writes a single inequivalent atom's four-point quantity into the orbital-diagonal block of the assembled
            full multi-band quantity (allocating the full object on the first call; an atom spanning every orbital
            is the full object itself).

            :param obj_full: The full multi-band object, or None to allocate it from ``obj_ineq``.
            :param obj_ineq: The per-atom :class:`LocalFourPoint` to insert.
            :param sl: The orbital slice (block) of this atom in the full object.
            :return: The full object with this atom's block filled in.
            """
            if obj_full is None:
                if obj_ineq.n_bands == config.sys.n_bands:
                    return obj_ineq
                obj_full = obj_ineq._clone_without_mat()
                obj_full.mat = np.zeros(
                    (config.sys.n_bands,) * 4 + obj_ineq.current_shape[4:], dtype=obj_ineq.mat.dtype
                )
                obj_full.update_original_shape()
            obj_full[sl, sl, sl, sl] = obj_ineq.mat
            return obj_full

        def save_full_4pt_quantity(obj_per_ineq: list, name: str) -> LocalFourPoint:
            """
            Assembles a four-point quantity from its per-atom objects in the order of the atoms in the unit cell and
            saves it.

            :param obj_per_ineq: The per-atom :class:`LocalFourPoint` objects, one per inequivalent atom.
            :param name: File name (without extension) in the output folder.
            :return: The assembled full multi-band object.
            """
            obj_full = None
            for idx, ineq in enumerate(config.dmft.ineq_ordering):
                sl = slice(offsets[idx], offsets[idx] + config.dmft.n_bands_per_ineq[ineq - 1])
                obj_full = write_to_full_4pt_quantity(obj_full, obj_per_ineq[ineq - 1], sl)
            obj_full.save(name=name, output_dir=config.output.output_path)
            return obj_full

        # g2 is only written out, so it is saved (and plotted) before the local step builds the susceptibilities
        # in its arrays
        for g2_per_ineq, channel in [(g2_dens_per_ineq, "dens"), (g2_magn_per_ineq, "magn")]:
            for g2 in g2_per_ineq:
                g2.to_half_niw_range()
            g2_full = save_full_4pt_quantity(g2_per_ineq, output_files.local_name("g2", SpinChannel(channel)))
            if config.output.do_plotting:
                from dgamore import plotting

                for omega in [0, 10] if g2_full.niw >= 10 else [0]:
                    plotting.plot_nu_nup(
                        g2_full, omega=omega, name=f"G2_{channel}", output_dir=config.output.plotting_path
                    )
            del g2_full
        del g2, g2_per_ineq
        if config.output.do_plotting:
            logger.info(f"Plotted g2 (dens) and g2 (magn).")

        per_ineq = [[] for _ in range(11)]
        with mpi_utils.served_slices(comm):  # leaving the block releases the other ranks
            for ineq in range(1, config.dmft.n_ineq + 1):
                k = first_block[ineq]
                n_start = offsets[k]
                n_end = n_start + config.dmft.n_bands_per_ineq[ineq - 1]

                config.sys.occ_dmft = config.sys.occ_dmft_per_ineq[ineq - 1]

                u_loc_ineq = LocalInteraction(
                    u_loc.mat[n_start:n_end, n_start:n_end, n_start:n_end, n_start:n_end].copy()
                )

                logger.info(f"Starting local Schwinger-Dyson equation (SDE) for atom {ineq}.")

                outputs = local_sde.perform_local_schwinger_dyson(
                    g_dmft_per_ineq[ineq - 1], g2_dens_per_ineq[ineq - 1], g2_magn_per_ineq[ineq - 1], u_loc_ineq
                )
                for obj_per_ineq, obj in zip(per_ineq, outputs, strict=True):
                    obj_per_ineq.append(obj)
                del outputs, obj

                logger.info(f"Local Schwinger-Dyson equation (SDE) for atom {ineq} done.")

        # the g2 arrays now hold the generalized susceptibilities
        del g2_dens_per_ineq, g2_magn_per_ineq
        (
            gamma_d_per_ineq,
            gamma_m_per_ineq,
            chi_d_per_ineq,
            chi_m_per_ineq,
            vrg_d_per_ineq,
            vrg_m_per_ineq,
            f_d_per_ineq,
            f_m_per_ineq,
            gchi_d_per_ineq,
            gchi_m_per_ineq,
            sigma_loc_per_ineq,
        ) = per_ineq

        def write_to_full_2pt_quantity(obj_full, obj_ineq: SelfEnergy | GreensFunction, sl: slice):
            """
            Writes a single inequivalent atom's two-point quantity into the orbital-diagonal block of the assembled
            full multi-band quantity (allocating the full object on the first call), resetting the self-energy moments.
            The local two-point quantities descend from :class:`TwoPoint`, so they carry a single-momentum dimension
            and the block layout is ``[1, 1, 1, o1, o2, v]``.

            :param obj_full: The full multi-band object, or None to allocate it from ``obj_ineq``.
            :param obj_ineq: The per-atom :class:`SelfEnergy` or :class:`GreensFunction` to insert.
            :param sl: The orbital slice (block) of this atom in the full object.
            :return: The full object with this atom's block filled in.
            """
            if obj_full is None:
                obj_full = obj_ineq.copy()
                obj_full.mat = np.zeros(
                    (1, 1, 1) + (config.sys.n_bands,) * 2 + (obj_ineq.current_shape[-1],), dtype=obj_ineq.mat.dtype
                )
                obj_full.update_original_shape()
                if isinstance(obj_full, SelfEnergy):
                    obj_full._smom0 = np.zeros((config.sys.n_bands,) * 2, dtype=obj_ineq._smom0.dtype)
                    obj_full._smom1 = np.zeros((config.sys.n_bands,) * 2, dtype=obj_ineq._smom1.dtype)
            obj_full[0, 0, 0, sl, sl, :] = obj_ineq.mat
            return obj_full

        def write_smom(obj_full: SelfEnergy, obj_ineq: SelfEnergy, sl: slice):
            """
            Writes a single inequivalent atom's self-energy high-frequency moments into the orbital-diagonal block of
            the assembled full self-energy.

            :param obj_full: The full multi-band :class:`SelfEnergy`.
            :param obj_ineq: The per-atom :class:`SelfEnergy` whose moments are copied.
            :param sl: The orbital slice (block) of this atom in the full object.
            :return: The full self-energy with this atom's moment block filled in.
            """
            obj_full._smom0[sl, sl] = obj_ineq._smom0
            obj_full._smom1[sl, sl] = obj_ineq._smom1
            return obj_full

        for idx, ineq in enumerate(config.dmft.ineq_ordering):
            if comm.rank != 0:
                continue

            n_start = sum([config.dmft.n_bands_per_ineq[i - 1] for i in config.dmft.ineq_ordering[:idx]])
            n_end = n_start + config.dmft.n_bands_per_ineq[ineq - 1]
            s = slice(n_start, n_end)

            sigma_dmft_full = write_to_full_2pt_quantity(sigma_dmft_full, sigma_dmft_per_ineq[ineq - 1], s)
            g_dmft_full = write_to_full_2pt_quantity(g_dmft_full, g_dmft_per_ineq[ineq - 1], s)
            sigma_loc_full = write_to_full_2pt_quantity(sigma_loc_full, sigma_loc_per_ineq[ineq - 1], s)

            sigma_loc_full = write_smom(sigma_loc_full, sigma_loc_per_ineq[ineq - 1], s)
            sigma_dmft_full = write_smom(sigma_dmft_full, sigma_dmft_per_ineq[ineq - 1], s)

    if comm.rank == 0:
        # one quantity at a time is assembled, saved (and plotted) and dropped with its per-atom objects: the later
        # steps read the files, so no local vertex stays on rank 0. chi_*_loc.npy is read by both lambda corrections.
        for obj_per_ineq, name in [
            (chi_d_per_ineq, output_files.local_name("chi", SpinChannel.DENS)),
            (chi_m_per_ineq, output_files.local_name("chi", SpinChannel.MAGN)),
            (vrg_d_per_ineq, output_files.local_name("vrg", SpinChannel.DENS)),
            (vrg_m_per_ineq, output_files.local_name("vrg", SpinChannel.MAGN)),
        ]:
            save_full_4pt_quantity(obj_per_ineq, name)
            obj_per_ineq.clear()

        for gchi_per_ineq, channel in [(gchi_d_per_ineq, "dens"), (gchi_m_per_ineq, "magn")]:
            gchi_full = save_full_4pt_quantity(gchi_per_ineq, output_files.local_name("gchi", SpinChannel(channel)))
            gchi_per_ineq.clear()
            if config.output.do_plotting:
                from dgamore import plotting

                plotting.plot_nu_nup(gchi_full, omega=0, name=f"Gchi_{channel}", output_dir=config.output.plotting_path)
            del gchi_full
        if config.output.do_plotting:
            logger.info(f"Local generalized susceptibilities dens & magn plotted.")

        for gamma_per_ineq, channel in [(gamma_d_per_ineq, "dens"), (gamma_m_per_ineq, "magn")]:
            gamma_full = save_full_4pt_quantity(gamma_per_ineq, output_files.local_name("gamma", SpinChannel(channel)))
            gamma_per_ineq.clear()
            if config.output.do_plotting:
                from dgamore import plotting

                gamma_plot = gamma_full.cut_niv(min(config.box.niv_core, 2 * int(config.sys.beta)))
                for omega in [0, 10] if gamma_plot.niw >= 10 else [0]:
                    plotting.plot_nu_nup(
                        gamma_plot, omega=omega, name=f"Gamma_{channel}", output_dir=config.output.plotting_path
                    )
                logger.info(f"Plotted gamma ({channel}).")
                del gamma_plot
            del gamma_full

        # only the double-counting kernel needs one fermionic index on the full box (the summed nu' is read off the
        # stored first axis via the compound symmetry); channel files stay square (Eliashberg: niv_pp <= niv_core // 2)
        f_d_core_per_ineq, f_m_core_per_ineq = [], []
        for f_d, f_m in zip(f_d_per_ineq, f_m_per_ineq):
            f_d_core_per_ineq.append(f_d.cut_niv(config.box.niv_core))
            f_m_core_per_ineq.append(f_m.cut_niv(config.box.niv_core))
            local_sde.double_counting_vertex(f_d, f_m, copy=False)
        del f_d, f_m
        f_d_per_ineq.clear()
        for obj_per_ineq, name in [
            (f_m_per_ineq, output_files.F_DC_LOC),
            (f_d_core_per_ineq, output_files.local_name("f", SpinChannel.DENS)),
            (f_m_core_per_ineq, output_files.local_name("f", SpinChannel.MAGN)),
        ]:
            save_full_4pt_quantity(obj_per_ineq, name)
            obj_per_ineq.clear()
        logger.info("Saved all relevant quantities as numpy files.")

    if config.output.do_plotting and comm.rank == 0:
        from dgamore import plotting

        sigma_list = []
        sigma_names = []
        for i, j in it.product(range(config.sys.n_bands), repeat=2):
            try:
                sigma_list.append(sigma_loc_full[0, 0, 0, i, j])
                sigma_list.append(sigma_dmft_full[0, 0, 0, i, j])
                sigma_names.append(f"SDE{i}{j}")
                sigma_names.append(f"Input{i}{j}")
            except IndexError:
                break

        plotting.sigma_loc_checks(
            sigma_list,
            sigma_names,
            config.sys.beta,
            show=False,
            save=True,
            xmax=config.box.niv_core,
            name="DMFT",
            output_dir=config.output.plotting_path,
        )
        logger.info("Plotted local self-energies for comparison.")
        logger.info("Finished plotting.")

    logger.info("Local DGA routine finished.")

    if comm.rank == 0:
        sigma_dmft_full.save(name="sigma_dmft", output_dir=config.output.output_path)
        g_dmft_full.save(name=output_files.G_DMFT, output_dir=config.output.output_path)
        sigma_loc_full.save(name="siw_dga_local", output_dir=config.output.output_path)

    if comm.rank != 0:
        sigma_loc_full, sigma_dmft_full, g_dmft_full = (None,) * 3

    # there is no need to broadcast the other quantities
    sigma_loc_full = comm.bcast(sigma_loc_full, root=0)
    sigma_dmft_full = comm.bcast(sigma_dmft_full, root=0)
    g_dmft_full = comm.bcast(g_dmft_full, root=0)

    logger.info("Starting non-local ladder-DGA routine.")
    sigma_dga = nonlocal_sde.calculate_self_energy_q(
        comm, u_loc, v_nonloc, sigma_dmft_full, sigma_loc_full, chunk_budgets
    )
    del sigma_dmft_full, sigma_loc_full
    logger.info("Non-local ladder-DGA routine finished.")

    # only rank 0 reads the DGA self-energy and Green's function after the loop (files, plots, MaxEnt, pp bubble);
    # every rank inverts its share of the momenta for it
    giwk_dga = GreensFunction.get_g_full_on_root(
        comm, sigma_dga, config.sys.mu, ek, config.sys.beta, config.sys.correlated_orbitals
    )

    if config.ana_cont.do_spectrum_dga:
        spectrum = max_ent.perform_maxent_giwk(giwk_dga, "DGA", comm)

        if config.ana_cont.plot_spectrum and comm.rank == 0:
            from dgamore import plotting

            plotting.plot_spectrum(
                spectrum,
                config.lattice.k_grid.kx,
                config.lattice.k_grid.ky,
                config.lattice.k_grid.kz,
                config.ana_cont.k_path,
                config.ana_cont.energy_window,
                config.sys.beta,
                r"$\mathrm{D}\Gamma\mathrm{A Spectrum}",
                output_dir=config.output.plotting_path,
                name="dga",
            )
            logger.info("Plotted DGA spectrum.")
        del spectrum

    if config.ana_cont.do_spectrum_dmft:
        g_latt = None
        if comm.rank == 0:
            g_latt = GreensFunction(
                np.load(output_files.npy_path(config.output.output_path, output_files.G_LATT_DMFT)),
                nk=config.lattice.nk,
                beta=config.sys.beta,
            ).cut_niv(config.box.niv_core)
        spectrum = max_ent.perform_maxent_giwk(g_latt, "DMFT", comm)

        if config.ana_cont.plot_spectrum and comm.rank == 0:
            from dgamore import plotting

            plotting.plot_spectrum(
                spectrum,
                config.lattice.k_grid.kx,
                config.lattice.k_grid.ky,
                config.lattice.k_grid.kz,
                config.ana_cont.k_path,
                config.ana_cont.energy_window,
                config.sys.beta,
                r"$\mathrm{DMFT Spectrum}$",
                output_dir=config.output.plotting_path,
                name="dmft",
            )
            logger.info("Plotted DMFT spectrum.")
        del spectrum

    if comm.rank == 0:
        giwk_dga.save(name=f"giwk_dga", output_dir=config.output.output_path)
        logger.info("Saved non-local Green's function as numpy file.")

    if config.output.do_plotting and comm.rank == 0:
        from dgamore import plotting

        kx, ky = config.lattice.k_grid.kx_shift_closed, config.lattice.k_grid.ky_shift_closed
        plotting.plot_two_point_kx_ky(
            sigma_dga,
            kx,
            ky,
            title=r"\Sigma",
            name="Sigma_dga_kz0",
            output_dir=config.output.plotting_path,
        )
        plotting.plot_two_point_kx_ky_real_and_imag(
            sigma_dga,
            kx,
            ky,
            title=r"\Sigma",
            name="Sigma_dga_kz0",
            output_dir=config.output.plotting_path,
        )
        logger.info("Plotted non-local self-energy as a function of kx and ky.")

        plotting.plot_two_point_kx_ky(
            giwk_dga,
            kx,
            ky,
            title="G",
            name="Giwk_dga_kz0",
            output_dir=config.output.plotting_path,
        )
        plotting.plot_two_point_kx_ky_real_and_imag(
            giwk_dga,
            kx,
            ky,
            title="G",
            name="Giwk_dga_kz0",
            output_dir=config.output.plotting_path,
        )
        logger.info("Plotted non-local Green's function as a function of kx and ky.")

    logger.info("DGA routine finished.")

    if config.eliashberg.perform_eliashberg:
        logger.info("Starting with Eliashberg equation.")
        # sigma_dga is already saved to disk and never consumed by the Eliashberg step - drop rank 0's copy before
        # the memory-heavy vertex construction
        if comm.rank == 0:
            giwk_dga = _eliashberg_green_function(giwk_dga, sigma_dga, ek)
        results, inversion = eliashberg_solver.solve(giwk_dga, g_dmft_full, u_loc, v_nonloc, comm, chunk_budgets)

        def gap_stem(channel, parity):
            base = f"gap_{channel.value}"
            return base if parity == "none" else f"{base}_{parity}"

        if comm.rank == 0:
            if eliashberg_solver.even_sectors_degenerate(results):
                logger.warning(
                    "The leading even-frequency singlet and triplet Eliashberg eigenvalues agree to within "
                    f"{eliashberg_solver.EVEN_SECTOR_DEGENERACY:.0%}. Such a coincidence can mark an unphysical fixed "
                    "point of the self-consistency; it is expected for an SU(2N)-symmetric interaction."
                )
            with open(os.path.join(config.output.eliashberg_path, "eigenvalues.txt"), "w") as eig_file:
                for (channel, parity), (lambdas, _gaps) in results.items():
                    eig_file.write(
                        f"{_readable_label(channel, parity)}: "
                        + ",".join(f"{lam:.9f}" for lam in np.asarray(lambdas).real)
                        + "\n"
                    )

            for (channel, parity), (_lambdas, gaps) in results.items():
                for i, gap in enumerate(gaps):
                    gap.save(name=f"{gap_stem(channel, parity)}_{i+1}", output_dir=config.output.eliashberg_path)
            logger.info("Saved singlet and triplet gap functions to files.")
            _write_gap_parity(results, ek, inversion)

        if config.output.do_plotting and comm.rank == 0:
            from dgamore import plotting

            kx, ky = config.lattice.k_grid.kx_shift_closed, config.lattice.k_grid.ky_shift_closed
            for (channel, parity), (_lambdas, gaps) in results.items():
                for i, gap in enumerate(gaps):
                    plotting.plot_gap_function(
                        gap, kx, ky, name=f"{gap_stem(channel, parity)}_{i+1}", output_dir=config.output.eliashberg_path
                    )
            logger.info("Plotted singlet and triplet gap functions.")

    logger.info("Exiting ...")
    return 0


def _eliashberg_green_function(giwk_dga: GreensFunction, sigma_dga: SelfEnergy, ek: np.ndarray) -> GreensFunction:
    r"""
    Returns the Green's function the Eliashberg step pairs on and frees the self-energy: one-shot RPA pairs on the
    non-interacting lattice, at the chemical potential at which it holds the DMFT filling, so its self-energy stays out
    of the pp bubble; every other run pairs on the DGA Green's function.

    :param giwk_dga: The converged DGA :class:`GreensFunction`.
    :param sigma_dga: The DGA :class:`SelfEnergy`.
    :param ek: The band dispersion :math:`\varepsilon(\mathbf{k})`.
    :return: The Green's function of the pp bubble.
    """
    if not (config.misc.do_rpa and config.self_consistency.max_iter == 1):
        sigma_dga.free()
        return giwk_dga
    giwk_dga.free()
    # a momentum-local zero, which get_g_full broadcasts over the grid
    zero = SelfEnergy(
        np.zeros((1, 1, 1) + sigma_dga.mat.shape[-3:], dtype=sigma_dga.mat.dtype),
        full_niv_range=sigma_dga.full_niv_range,
        beta=config.sys.beta,
    )
    sigma_dga.free()
    g0 = GreensFunction.get_g_full(
        zero, config.sys.mu_non_interacting, ek, config.sys.beta, config.sys.correlated_orbitals
    )
    zero.free()
    return g0


def _readable_label(channel: SpinChannel, parity: str) -> str:
    """
    Returns the label of a solved sector in the output files, e.g. ``singlet even``, or ``singlet`` without sectors.

    :param channel: Pairing channel, i.e. singlet or triplet.
    :param parity: The parity label of the sector, ``"none"`` without sectors.
    :return: The label.
    """
    name = {"sing": "singlet", "trip": "triplet"}.get(channel.value, channel.value)
    return name if parity == "none" else f"{name} {parity}"


def _write_gap_parity(results: dict, ek: np.ndarray, inversion: np.ndarray | None) -> None:
    r"""
    Writes ``gap_parity.txt``, one line per gap: its label (see
    :func:`~dgamore.gap_classification.classify_gap_symmetry`, whose s+- test reads the bare bands at the run's
    filling), the parity Rayleigh quotients of T, P, O and PO (see
    :func:`~dgamore.eliashberg_solver.gap_parity_diagnostics`), led by those of the sector operators TOU and PU where
    the sectors were solved, and its even-frequency weight.

    :param results: The results of :func:`~dgamore.eliashberg_solver.solve`.
    :param ek: The band dispersion :math:`\varepsilon(\mathbf{k})`.
    :param inversion: The orbital action of the inversion the sectors were projected with.
    :return: None.
    """
    mu_bare = (
        config.sys.mu_non_interacting if config.misc.do_rpa else non_interacting_mu(ek, config.sys.n, config.sys.beta)
    )
    bands = gap_classification.fermi_surface_bands(ek, mu_bare, config.sys.correlated_orbitals)
    keys = ("TOU", "PU", "T", "P", "O", "PO") if config.eliashberg.resolve_parity_sectors else ("T", "P", "O", "PO")
    with open(os.path.join(config.output.eliashberg_path, "gap_parity.txt"), "w") as parity_file:
        for (channel, parity), (_lambdas, gaps) in results.items():
            for i, gap in enumerate(gaps):
                label = gap_classification.classify_gap_symmetry(gap.mat, bands=bands)
                diagnostics = eliashberg_solver.gap_parity_diagnostics(gap.mat.flatten(), gap.mat.shape, inversion)
                parity_file.write(
                    f"{label} {_readable_label(channel, parity)} {i+1}: "
                    + ", ".join(f"{key}={diagnostics[key].real:+.3f}" for key in keys)
                    + f", freq_even={(1 + diagnostics['T'].real) / 2:.3f}\n"
                )


def autodetect_memory_settings(comm: MPI.Comm) -> memory_estimator.ChunkBudgets:
    """
    Verifies from the host memory available on every node the job runs on, together with an analytic estimate of
    each heavy step's peak, that the run fits: the FFT bubble, the per-slice auxiliary-susceptibility sum, the
    Schwinger-Dyson contraction, the local Schwinger-Dyson pass, the occupation at the start of the non-local routine
    (fresh or warm start, and the DMFT lattice Green's function of the DMFT spectrum), the self-consistency mixing
    step, chemical-potential update and occupation and energy step, the final self-energy interpolation, the
    pairing-vertex construction and the Eliashberg solver (which alone has two variants on a multi-rank job, the
    node-shared team solve versus its node-distributed fallback), and sizes the chunk budgets of the two chunked builds
    from the same estimate.
    Must be called only after the irreducible BZ is known (i.e. after auto-symmetry discovery), as the estimate depends on ``k_grid.nk_irr``.

    The budget is a **node total** (see :func:`dgamore.memory_estimator.node_total`): every rank of a node holds the
    branch's persistent baseline and its *distributed* transient at the rank's own task counts (ranks with equal
    irreducible and full-BZ counts and equal column tasks and slabs of the Schwinger-Dyson contraction share one
    estimate), the node holding rank 0 adds the *single-rank* transient
    rank 0 builds while the others idle, every other node the branch's ``remote_single`` (all of the single-rank
    transient when the branch sets none), and the node-shared windows count once; this must not exceed
    ``NODE_MEMORY_FRACTION`` times the node budget - ``psutil.virtual_memory().available``, capped by the cgroup
    memory limit when the scheduler sets one (see :func:`dgamore.mpi_utils.cgroup_memory_limit`). A node is the group
    of ranks that share memory (``comm.Split_type(MPI.COMM_TYPE_SHARED)``, the groups the node-shared windows are
    built on), not a hostname, and its available memory is the minimum over its ranks (see
    :func:`~dgamore.mpi_utils.node_groups`); a branch's path is judged to "fit" only if it fits on **every**
    node (the flags are process-wide, so the tightest node governs). On a multi-rank job the in-memory Eliashberg
    solve is judged by the team solve's node formula, with rank 0's full-grid interaction on rank 0's node. A
    :class:`MemoryError` is raised only if the path that would actually run does not fit.

    The two chunked builds get the memory their residents leave below the node budget: for every chunked branch
    :func:`dgamore.memory_estimator.max_chunk_budget` searches the largest per-rank chunk budget whose modeled node
    total stays inside every node's line of available memory (identical on every rank, as the estimate is). The
    results of both builds do not depend on their chunking. The fit checks then model exactly the budgets the
    builds receive.
    The exact Jacobian (``stabilization.use_exact_jacobian``) gets its own budgets
    (:func:`dgamore.memory_estimator.exact_jacobian_budgets`); when even one column in its leanest residency does not
    fit, it is disabled with a warning instead of raising and the other branches are re-checked without it.

    :param comm: The MPI communicator (used to group ranks by node).
    :return: The per-rank chunk byte budgets of the chunked builds and the exact Jacobian's block width
        (:class:`~dgamore.memory_estimator.ChunkBudgets`).
    :raises MemoryError: If the code path selected for some branch overflows some node's budget.
    """
    logger = config.logger

    # one entry per node of ranks sharing memory: its ranks (in rank order), hostname and (minimum) available memory
    node_available = psutil.virtual_memory().available
    cgroup_limit = mpi_utils.cgroup_memory_limit()
    if cgroup_limit is not None:
        node_available = min(node_available, cgroup_limit)
    node_comm = comm.Split_type(MPI.COMM_TYPE_SHARED)
    node_ranks, node_host, node_free = mpi_utils.node_groups(comm, node_comm, node_available)
    node_comm.Free()
    nodes = {root: [ranks, node_free[root]] for root, ranks in node_ranks.items()}
    nk_irr, nk_tot = config.lattice.k_grid.nk_irr, config.lattice.k_grid.nk_tot
    niw, niv = config.box.niw_core, config.box.niv_core
    sde_tasks = np.diff(memory_estimator.column_sde_schedule(niw, niv, comm.size)[1])
    sde_slabs = memory_estimator.column_sde_rank_slabs(niw, niv, comm.size)

    def counts(rank: int) -> tuple[int, int, int, int]:
        """The rank's irreducible and full-BZ task counts and its self-energy column tasks and slabs, which alone set
        its distributed terms."""
        return *memory_estimator.rank_counts(nk_irr, nk_tot, comm.size, rank), sde_tasks[rank], sde_slabs[rank]

    # per node: [representative rank, number of ranks] per distinct pair of counts, whether it holds rank 0, its line
    node_groups = []
    for ranks, avail in nodes.values():
        groups: dict[tuple[int, int], list[int]] = {}
        for rank in ranks:
            groups.setdefault(counts(rank), [rank, 0])[1] += 1
        node_groups.append((list(groups.values()), 0 in ranks, avail * NODE_MEMORY_FRACTION))

    # the momentum maps of the point group, which every rank builds in the self-energy step anyway
    point_group = config.lattice.k_grid.auto_point_group()
    niv_pp = min(config.box.niw_core // 2, config.box.niv_core // 2)
    # Must mirror the giwk_full window the SDE section starts from in nonlocal_sde.calculate_self_energy_q.
    niv_cut = min(config.box.niw_core + config.box.niv_full + 10, config.box.niv_dmft)
    estimate = functools.partial(
        memory_estimator.estimate_peaks,
        n_bands=config.sys.n_bands,
        n_orbitals=(None if config.sys.correlated_orbitals is None else config.lattice.hamiltonian.get_ek().shape[-1]),
        nk_tot=nk_tot,
        nk_irr=nk_irr,
        niw_core=config.box.niw_core,
        niv_core=config.box.niv_core,
        niv_full=config.box.niv_full,
        niv_cut=niv_cut,
        niv_dmft=config.box.niv_dmft,
        niv_pp=niv_pp,
        n_ranks=comm.size,
        with_eliashberg=config.eliashberg.perform_eliashberg,
        bare_vertex=config.misc.bare_vertex,
        save_pairing_vertex=config.eliashberg.save_pairing_vertex,
        save_fq=config.eliashberg.save_fq,
        n_eig=config.eliashberg.n_eig,
        mixing_pairs=(
            min(config.self_consistency.mixing_history_length + 1, config.self_consistency.max_iter)
            if config.self_consistency.mixing_strategy.lower() in ("pulay", "anderson")
            else 0
        ),
        niv_interp=(
            config.self_energy_interpolation.niv_target if config.self_energy_interpolation.do_interpolation else 0
        ),
        symmetrize_orbitals=bool(config.dmft.symmetrize_orbitals),
        do_spectrum_dmft=config.ana_cont.do_spectrum_dmft,
        warm_start=bool(config.self_consistency.previous_sc_path),
        previous_proposal=config.self_consistency.max_iter > 1,
        with_jacobian_tracker=config.stabilization.use_jacobian_stabilization,
        n_symmetries=len(config.lattice.k_grid._auto_group or ()),
        n_point_operations=0 if point_group is None else len(point_group[0]),
    )
    # the estimates of this call, keyed by the counts, the budgets and the exact-Jacobian flag, which can be disabled
    estimates: dict = {}

    def rank_estimate(rank: int, chunk_budgets: memory_estimator.ChunkBudgets) -> dict:
        """The estimate of ``rank``'s branches at ``chunk_budgets``, shared by every rank with its counts."""
        key = (counts(rank), chunk_budgets, config.stabilization.use_exact_jacobian)
        if key not in estimates:
            estimates[key] = estimate(
                chunk_budgets=chunk_budgets, rank=rank, with_exact_jacobian=config.stabilization.use_exact_jacobian
            )
        return estimates[key]

    def node_totals(key: str, chunk_budgets: memory_estimator.ChunkBudgets) -> list:
        """The pairs ``(node total, line)`` of the branch ``key`` on every node (see
        :func:`dgamore.memory_estimator.node_total`)."""
        return [
            (
                memory_estimator.node_total(
                    [(n, rank_estimate(rank, chunk_budgets)[key]) for rank, n in groups], holds_rank_zero
                ),
                line,
            )
            for groups, holds_rank_zero, line in node_groups
        ]

    def fits_everywhere(key: str, chunk_budgets: memory_estimator.ChunkBudgets) -> bool:
        """Whether the branch ``key`` at ``chunk_budgets`` fits the node budget on every node."""
        return all(total <= line for total, line in node_totals(key, chunk_budgets))

    def worst(totals: list) -> float:
        """The node total of the node that overflows its line the most, from the pairs ``(node total, line)``."""
        return max(totals, key=lambda pair: pair[0] - pair[1])[0]

    # a node's ranks share the self-energy contraction's column work only where some rank would have no column task of
    # its own, or where each rank alone does not fit even at one task per round
    zero_budgets = memory_estimator.ChunkBudgets(0, 0, sde_node=bool((sde_tasks == 0).any()))
    if "sde" in rank_estimate(0, zero_budgets) and not fits_everywhere("sde", zero_budgets):
        zero_budgets = dataclasses.replace(zero_budgets, sde_node=True)

    def sized_budget(key: str) -> int:
        """Largest per-rank chunk budget of the chunked branch ``key`` that keeps every node inside its line of
        available memory."""
        if key not in rank_estimate(0, zero_budgets):
            return memory_estimator.SLICE_CHUNK_BYTES
        return memory_estimator.max_chunk_budget(
            lambda budget: fits_everywhere(key, dataclasses.replace(zero_budgets, **{key: budget}))
        )

    budgets = memory_estimator.ChunkBudgets(
        sde=sized_budget("sde"), fq=sized_budget("fq"), sde_node=zero_budgets.sde_node
    )
    if config.stabilization.use_exact_jacobian:
        budgets = memory_estimator.exact_jacobian_budgets(
            lambda trial: fits_everywhere("exact_jacobian", trial), budgets, config.box.niw_core + 1
        )
    peaks = rank_estimate(0, budgets)

    def team_need(n_ranks: int, holds_rank_zero: bool) -> float:
        """Node peak of the team solve's leanest round (one channel's sectors per node), as its planner models it,
        with rank 0's full-grid interaction on rank 0's node."""
        n_parities = 2 if config.eliashberg.resolve_parity_sectors else 1
        interaction = memory_estimator.interaction_bytes(config.sys.n_bands, nk_tot) if holds_rank_zero else 0.0
        return (
            n_ranks * peaks["lanczos"].baseline
            + interaction
            + memory_estimator.lanczos_team_bytes(
                config.sys.n_bands,
                nk_tot,
                nk_irr,
                niv_pp,
                config.eliashberg.n_eig,
                1,
                n_parities,
                n_ranks,
                eliashberg_solver.wedge_window_points(config.lattice.k_grid),
                eliashberg_solver.block_size(config.lattice.k_grid),
            )
        )

    def distributed_need(n_ranks: int, holds_rank_zero: bool) -> float:
        """Node peak of the node-distributed solve with one column builder per node, as its planner models it, with
        rank 0's full-grid interaction and its share of the solve on rank 0's node."""
        n_sectors = 4 if config.eliashberg.resolve_parity_sectors else 2
        rank_zero = (
            memory_estimator.interaction_bytes(config.sys.n_bands, nk_tot) + peaks["lanczos"].on_single
            if holds_rank_zero
            else 0.0
        )
        return (
            n_ranks * peaks["lanczos"].baseline
            + rank_zero
            + memory_estimator.lanczos_distributed_bytes(
                config.sys.n_bands,
                nk_tot,
                nk_irr,
                niv_pp,
                config.eliashberg.n_eig,
                len(nodes),
                n_sectors,
                eliashberg_solver.wedge_window_points(config.lattice.k_grid),
                eliashberg_solver.block_size(config.lattice.k_grid),
                1,
                holds_rank_zero,
            )
        )

    logger.info(
        f"Auto memory detection (node-total budget): {len(nodes)} node(s): "
        + ", ".join(
            f"{node_host[root]} with {len(ranks)} rank(s) and {avail / 1024**3:.1f} GB available"
            for root, (ranks, avail) in nodes.items()
        )
        + "."
    )

    def budget_label(budget: int) -> str:
        """Human-readable chunk budget: gigabytes, or the whole rank block when the search hit its upper bound."""
        return "whole block" if budget >= memory_estimator.MAX_CHUNK_BUDGET_BYTES else f"{budget / 1024**3:.3f} GB"

    logger.info(
        f"Chunk budgets per rank: self-energy contraction {budget_label(budgets.sde)}"
        f"{' with its column work shared by each node' if budgets.sde_node else ''}, pairing vertex "
        f"{budget_label(budgets.fq)}."
    )

    # The exact Jacobian is optional: a job it does not fit runs without it and keeps the tracker's estimate, whose
    # residents then shrink to the secant tracker's in every other branch.
    if "exact_jacobian" in peaks:
        if not fits_everywhere("exact_jacobian", budgets):
            exact_worst = worst(node_totals("exact_jacobian", budgets))
            config.stabilization.use_exact_jacobian = False
            peaks = rank_estimate(0, budgets)
            logger.warning(
                f"The exact Jacobian needs {exact_worst / 1024**3:.3f} GB on a node, which exceeds "
                f"{NODE_MEMORY_FRACTION:.0%} of that node's available memory; it is disabled and jacobian.npz keeps "
                "the tracker's estimate."
            )
        else:
            logger.info(
                f"Exact-Jacobian products: chunk budget {budget_label(budgets.exact)} per rank, blocks of "
                f"{budgets.exact_block}, windows of {budgets.exact_window} bosonic frequencies"
                + (", local vertices loaded per window" if budgets.exact_vertices_per_window else "")
                + (", three-leg vertices recomputed per window" if budgets.exact_vrg_per_window else "")
                + "."
            )
    # The Schwinger-Dyson contraction always runs the column-distributed real-space path (the q-loop variant is
    # unused - it peaked HIGHER); its single path is still checked so an oversized box fails fast, not mid-run.
    if "sde" in peaks:
        if not fits_everywhere("sde", budgets):
            raise MemoryError(
                f"The Schwinger-Dyson equation needs {worst(node_totals('sde', budgets)) / 1024**3:.3f} GB on a node, "
                "which exceeds "
                f"{NODE_MEMORY_FRACTION:.0%} of that node's available memory. Use more nodes, fewer ranks per node, a "
                f"smaller frequency box or k-grid."
            )
    # The local Schwinger-Dyson step runs on rank 0 before the loop, its slices served by every rank, and has no
    # memory switch either; its peak is checked so an oversized multi-band box fails fast, not minutes into the run.
    if "local" in peaks:
        if not fits_everywhere("local", budgets):
            raise MemoryError(
                f"The local Schwinger-Dyson step needs {worst(node_totals('local', budgets)) / 1024**3:.3f} GB on rank "
                "0's node, "
                "which exceeds "
                f"{NODE_MEMORY_FRACTION:.0%} of that node's available memory. Use a smaller frequency box or fewer bands."
            )
    # Single-path branches: the bubble always runs the FFT evaluation, the pairing vertex the chunked slice build,
    # and the solver falls back from in-memory (a multi-rank job: the team solve's own node formula) to the grid.
    verify_only = (
        ("chi0q", "Bare bubble"),
        ("chiq_aux", "Auxiliary susceptibility"),
        ("sigma_loop", "self-consistency self-energy step"),
        ("mu_update", "chemical-potential update"),
        ("energies", "occupation and energy step"),
        ("occupation", "occupation at the start of the non-local routine"),
        ("sigma_interp", "self-energy interpolation"),
        ("chi0q_core", "Inverse core bubble of the Eliashberg step"),
        ("fq", "Pairing-vertex construction"),
        ("lanczos", "Eliashberg solver"),
    )
    for key, label in verify_only:
        # the bare-vertex modes calculate no auxiliary susceptibility
        if key not in peaks or (key == "chiq_aux" and config.misc.bare_vertex):
            continue
        totals = node_totals(key, budgets)
        fits = all(total <= line for total, line in totals)
        if key == "lanczos" and comm.size > 1:
            # the team solve when one node holds a channel's windows, else the node-distributed solve
            lines = [(ranks, a * NODE_MEMORY_FRACTION) for ranks, a in nodes.values()]
            fits = all(team_need(len(ranks), 0 in ranks) <= line for ranks, line in lines)
            totals = [(distributed_need(len(ranks), 0 in ranks), line) for ranks, line in lines]
            fits = fits or all(total <= line for total, line in totals)
        if not fits:
            raise MemoryError(
                f"The {label} needs {worst(totals) / 1024**3:.3f} GB on a node, which exceeds "
                f"{NODE_MEMORY_FRACTION:.0%} of that node's available memory. Use more nodes, fewer ranks per node, "
                f"a smaller frequency box or k-grid."
            )
    return budgets


def _resolve_option_exclusivity() -> None:
    """
    Resolves the mutual exclusivity of the stabilization options with a fixed precedence. The
    susceptibility-reshaping options - the lambda correction (one-shot or per-iteration),
    ``use_chi_phys_restriction`` and the lambda-annealing scaffold - all modify the physical susceptibility and cannot run
    together (a sum-rule calibration must not see a floored or mass-shifted chi, and the two scaffolds would fight).
    Precedence: lambda correction > use_chi_phys_restriction > lambda annealing. Conflicting options are disabled
    with a warning. Separately, ``use_jacobian_stabilization`` cannot run in a one-shot run, i.e. with the one-shot
    ``perform_lambda_correction`` or with ``max_iter`` 1 (a single iteration has no history), and is disabled with a
    warning there, and ``use_exact_jacobian`` needs ``use_jacobian_stabilization`` (the exact spectrum is written
    through the tracker) and is disabled with a warning without it, as well as in the bare-vertex modes of
    ``config.misc``, whose map it does not linearize.

    :return: None.
    """

    def disable_option(name: str, kept: str) -> None:
        """
        Disables a stabilization option (sets it to ``False`` with a warning) when it was enabled together with a
        higher-precedence, mutually exclusive one.

        :param name: The ``config.stabilization`` attribute to disable.
        :param kept: Human-readable description of the option that is kept and takes precedence.
        :return: None.
        """
        if getattr(config.stabilization, name):
            setattr(config.stabilization, name, False)
            config.logger.warning(
                f"'{name}' was enabled together with {kept} - these are mutually exclusive. Keeping {kept} and "
                f"disabling '{name}'."
            )

    if config.lambda_correction.perform_lambda_correction and config.stabilization.use_jacobian_stabilization:
        disable_option("use_jacobian_stabilization", "the one-shot lambda correction")
    if config.self_consistency.max_iter == 1:
        disable_option("use_jacobian_stabilization", "a one-shot run (max_iter 1)")

    if config.misc.bare_vertex and config.stabilization.use_exact_jacobian:
        config.stabilization.use_exact_jacobian = False
        config.logger.warning(
            "'use_exact_jacobian' linearizes the ladder map, which the bare-vertex modes of 'misc' do not run; the "
            "exact Jacobian is disabled."
        )

    if config.stabilization.use_exact_jacobian and not config.stabilization.use_jacobian_stabilization:
        config.stabilization.use_exact_jacobian = False
        config.logger.warning(
            "'use_exact_jacobian' needs 'use_jacobian_stabilization', which is off; the exact Jacobian is disabled."
        )

    if config.lambda_correction.perform_lambda_correction or config.stabilization.use_lambda_correction:
        disable_option("use_chi_phys_restriction", "the lambda correction")
        disable_option("use_lambda_annealing", "the lambda correction")
        return

    if config.stabilization.use_chi_phys_restriction and config.stabilization.use_lambda_annealing:
        disable_option("use_lambda_annealing", "use_chi_phys_restriction")


def setup_misc_settings() -> None:
    """
    Validates and logs the bare-vertex mode of ``config.misc``; ``do_rpa`` and ``do_flex`` exclude each other.
    RPA mode (``do_rpa``) starts from the non-interacting lattice, one shot with ``max_iter`` 1 and self-consistent
    RPA otherwise: it takes no lambda correction, susceptibility restriction or lambda annealing (each reshapes the
    RPA susceptibility, the lambda corrections with the local DMFT susceptibility) and ignores ``previous_sc_path``.

    :return: None.
    :raises ValueError: If both modes are set, or ``do_rpa`` is set together with a susceptibility scaffold.
    """
    misc, logger = config.misc, config.logger
    if misc.do_rpa and misc.do_flex:
        raise ValueError("'misc.do_rpa' and 'misc.do_flex' exclude each other; set at most one of them.")
    if misc.do_flex:
        logger.info(
            "FLEX mode: particle-hole FLEX of the RPA susceptibilities, started from DMFT; no three-leg vertex is "
            "calculated."
        )
    if not misc.do_rpa:
        return

    scaffolds = {
        "lambda_correction.perform_lambda_correction": config.lambda_correction.perform_lambda_correction,
        "stabilization.use_lambda_correction": config.stabilization.use_lambda_correction,
        "stabilization.use_chi_phys_restriction": config.stabilization.use_chi_phys_restriction,
        "stabilization.use_lambda_annealing": config.stabilization.use_lambda_annealing,
    }
    enabled = [name for name, on in scaffolds.items() if on]
    if enabled:
        raise ValueError(
            f"'misc.do_rpa' is RPA of the non-interacting Green's function and takes no {', '.join(enabled)}."
        )
    if config.self_consistency.previous_sc_path:
        logger.warning("'misc.do_rpa' starts from the non-interacting lattice; 'previous_sc_path' is ignored.")
        config.self_consistency.previous_sc_path = ""
    run = "once" if config.self_consistency.max_iter == 1 else "self-consistently from there"
    logger.info(
        f"RPA mode: the FLEX kernels and pairing vertex on the non-interacting lattice, evaluated {run}; the "
        "self-energy carries no DMFT part."
    )


def setup_lambda_correction_settings() -> None:
    """
    Sets up the lambda-correction and stabilization settings based on the configuration provided by the user. The
    one-shot ``lambda_correction.perform_lambda_correction`` overrides ``max_iter`` to 1 and ``mixing`` to 1.0 and
    takes precedence over the per-iteration ``stabilization.use_lambda_correction`` (which is then disabled with a
    warning). Whenever a lambda correction is active, the band-count dispatch (single-band scalar vs. multi-band
    matrix correction) is logged.

    :return: None.
    """
    _resolve_option_exclusivity()

    if config.lambda_correction.perform_lambda_correction:
        if config.stabilization.use_lambda_correction:
            config.stabilization.use_lambda_correction = False
            config.logger.warning(
                "'use_lambda_correction' was enabled together with the one-shot 'perform_lambda_correction' - the "
                "one-shot takes precedence and 'use_lambda_correction' is disabled."
            )
        config.self_consistency.max_iter = 1
        config.self_consistency.mixing = 1.0
        config.logger.info("Performing one-shot DGA with lambda correction (max_iter and mixing overridden).")
        _log_lambda_correction_dispatch()
        return

    if config.stabilization.use_lambda_correction:
        config.logger.info("Calculating self-consistency with the releasing per-iteration lambda correction.")
        _log_lambda_correction_dispatch()
        return

    if config.self_consistency.max_iter == 1:
        config.self_consistency.mixing = 1.0
        config.logger.info("Performing one-shot DGA without lambda correction.")
        return

    config.logger.info("Calculating self-consistency without lambda correction.")


def _log_lambda_correction_dispatch() -> None:
    """
    Logs which lambda-correction implementation the band count dispatches to: the single-band scalar Moriya
    correction for one band, the multi-orbital matrix correction otherwise.

    :return: None.
    """
    if config.sys.n_bands == 1:
        config.logger.info("Lambda correction: dispatching to the single-band scalar correction (1 band).")
    else:
        config.logger.info(
            f"Lambda correction: dispatching to the multi-orbital matrix correction ({config.sys.n_bands} bands)."
        )


if __name__ == "__main__":
    main()
