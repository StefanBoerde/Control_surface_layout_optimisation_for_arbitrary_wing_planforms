#
# Created on Fri Jan 17 2025
#
# Copyright (c) 2025 Aerospace Structures and Materials, TU Delft Aerospace Engineering
# Created by Stefan de Boer
# Group De Breuker
#

"""Driver script for the parallel steady roll + MLA optimisation (version 3).

Differences w.r.t. ``Run_HQ_MLA_opt_V2.py``: ``main`` takes ``epsilon`` (default 0.5) and
``max_hinge_moment`` arguments; the DLM panels are not reloaded from file and ``create_model`` is
skipped; job name ``LK_params['job_name']``; calls
``Steady_downwash_optimisation_Roll_MLA_parallel``; no result extraction. ``Run_HQ_MLA_opt_V4.py``
only differs in the objective (``'Mx_root_right_middle_of_wing'``).
Cleanup: removed commented-out code (DLM reload, create_model, result extraction) and unused imports.

Usage: the script only defines ``main``; it is imported and called by a top-level case script
(which builds the input dictionaries), e.g. ``main(num_monpoints_per_wing, movable_props, DLM_panels,
analysis_props, LK_params, model_gen_info)``. Nothing runs on import.

Workflow of ``main``:
1) unpack ``model_gen_info`` and generate matrices/cards (the DLM panels are taken from
   ``model_gen_info``, ``create_model`` is skipped);
2) create the ``Optimisation`` object; 3) configure the steady roll ('Bspline_roll') + MLA
   optimisation and launch ``Steady_downwash_optimisation_Roll_MLA_parallel`` (with
   ``max_hinge_moment`` if given). Results are not extracted here.
"""

# Import Packages
import numpy as np

# Import LoadsKernel Optimisation class
from loadskernel.MLA_HQ_optimisation.MLA_HQ_optimisation import Optimisation

# Class to generate the matrices and cards necessary for the LoadsKernel model
from loadskernel.MLA_HQ_optimisation.Generate_matrices_and_cards import GenerateMatricesAndCards


def main(num_monpoints_per_wing, movable_props, DLM_panels, analysis_props, LK_params, model_gen_info, epsilon = 0.5, max_hinge_moment = None):
    """Generate the model (optionally), configure the optimisation object and launch the optimisation.

    1) unpack ``model_gen_info`` and generate matrices/cards (the DLM panels are taken from
       ``model_gen_info``, ``create_model`` is skipped);
    2) create the ``Optimisation`` object; 3) configure the steady roll ('Bspline_roll') + MLA
       optimisation and launch ``Steady_downwash_optimisation_Roll_MLA_parallel`` (with
       ``max_hinge_moment`` if given). Results are not extracted here.

    Parameters
    ----------
    num_monpoints_per_wing : int
        Number of monitoring stations per wing.
    movable_props : dict
        Properties of the movable regions (chord/span fractions, B-spline settings, ...).
    DLM_panels : ndarray
        DLM panel properties. NOTE: overwritten inside the function by ``model_gen_info['DLM_panels']``
        (and possibly by the panels re-loaded from file), so the passed value is not used.
    analysis_props : dict
        Analysis settings; ``'HQ_MLA_question'`` is set in place.
    LK_params : dict
        Loads Kernel paths and job names (``job_name``, ``job_name_steady``, ``job_name_unsteady``,
        ``path_output_history``, ...).
    model_gen_info : dict
        Inputs of ``GenerateMatricesAndCards`` (analysis_id, input_location, nastran_exe_location,
        run_cluster, element id lists, DLM_panels, Vmin, f_max).
    epsilon : float, optional
        Weight between the roll (HQ) and MLA objectives (default 0.5).
    max_hinge_moment : float or None, optional
        Optional hinge-moment limit passed on to the optimisation.

    Returns
    -------
    None
    """
    # 1) Generate the matrices and cards necessary for the LoadsKernel model
    analysis_id = model_gen_info['analysis_id']
    input_location = model_gen_info['input_location']
    nastran_exe_location = model_gen_info['nastran_exe_location']
    run_cluster = model_gen_info['run_cluster']
    ignore_eids = model_gen_info['ignore_eids']
    wing_eids = model_gen_info['wing_eids']
    vtp_eids = model_gen_info['vtp_eids']
    htp_eids = model_gen_info['htp_eids']
    moving_htp_eids = model_gen_info['moving_htp_eids']
    DLM_panels = model_gen_info['DLM_panels']
    Vmin = model_gen_info['Vmin']
    f_max = model_gen_info['f_max']

    matrices = GenerateMatricesAndCards(analysis_id, input_location, nastran_exe_location, run_cluster, ignore_eids,
                                        wing_eids, vtp_eids, htp_eids, moving_htp_eids, num_monpoints_per_wing,
                                        DLM_panels, Vmin, f_max)
    # Create the matrices and cards necessary for the LoadsKernel model and return the DLM panels (updated based on
    # min. velocity and max. frequency and based on span and chord of the CAERO1 cards)
    matrices.run_generate_components()

    print('DLM_panels:', DLM_panels)

    # 2) Initialise the optimisation class used to perform the HQ and MLA optimisation
    # First flap, then aileron. Order of movable regions (flap, flap, aileron_left, aileron_right) when using 4 regions
    flap_ail = True
    # Some of the 40c epsilon cases (0.1, 0.25, 0.5, 0.75, 0.9) have been run with flap_ail = False

    analysis_props['HQ_MLA_question'] = 'True'  # Specify that the HQ (True) or MLA (False) analysis is being run

    Optimisation_MLA_HQ = Optimisation(num_monpoints_per_wing, movable_props, DLM_panels, analysis_props, LK_params, flap_ail)

    Optimisation_MLA_HQ.n_regions = 4

    job_name_trim = LK_params['job_name']

    # 6) Run steady roll + MLA optimisation (parallel)
    Optimisation_MLA_HQ.job_name = job_name_trim
    Optimisation_MLA_HQ.problem_name = job_name_trim
    Optimisation_MLA_HQ.objective = 'summed_hinge_moment'
    Optimisation_MLA_HQ.load_factor = 1  # Reference load factor
    Optimisation_MLA_HQ.constrained_cps = []
    Optimisation_MLA_HQ.manoeuvre = 'Bspline_roll'
    Optimisation_MLA_HQ.dynamic_downwash_key = 'Optimise_downwash_MLA_roll'
    Optimisation_MLA_HQ.objective = 'Mx_root_right'

    if max_hinge_moment is not None:
        Optimisation_MLA_HQ.Steady_downwash_optimisation_Roll_MLA_parallel(epsilon, max_hinge_moment)
    else:
        Optimisation_MLA_HQ.Steady_downwash_optimisation_Roll_MLA_parallel(epsilon)
