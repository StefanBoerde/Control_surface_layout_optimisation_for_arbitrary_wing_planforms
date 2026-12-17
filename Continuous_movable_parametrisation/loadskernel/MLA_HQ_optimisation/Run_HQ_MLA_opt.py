#
# Created on Fri Jan 17 2025
#
# Copyright (c) 2025 Aerospace Structures and Materials, TU Delft Aerospace Engineering
# Created by Stefan de Boer
# Group De Breuker
#

"""Driver script for the HQ optimisation with the newer ``MLA_HQ_optimisation.Optimisation`` class.

Differences w.r.t. ``Run_HQ_opt.py``: the baseline/reference-load computation is not run; the
optimisation object is configured through attributes (job/problem name = unsteady job,
manoeuvre 'pitch', downwash key ``'Optimise_downwash_roll_approach'``) and
``HQ_optimisation(constrained_cps)`` is called; results (incl. AoA and command_eta) are extracted
from the steady job and saved to ``*_HQ_results.npy``.
Cleanup: removed the large commented-out baseline/reference block and the disabled steady-roll
variant (kept as a one-line alternative comment) and unused imports.

Usage: the script only defines ``main``; it is imported and called by a top-level case script
(which builds the input dictionaries), e.g. ``main(num_monpoints_per_wing, movable_props, DLM_panels,
analysis_props, LK_params, model_gen_info)``. Nothing runs on import.

Workflow of ``main``:
1) unpack ``model_gen_info``, generate matrices/cards and reload the DLM panels;
2) create the ``Optimisation`` object and the Loads Kernel models; 3) configure and launch the
optimisation (see module docstring); 4) extract the results of the steady job and save them
to ``<path_output_history>/<job_name>_<suffix>.npy``.
"""

# Import Packages
import numpy as np

# Import LoadsKernel Optimisation class
from loadskernel.MLA_HQ_optimisation.MLA_HQ_optimisation import Optimisation

# Class to generate the matrices and cards necessary for the LoadsKernel model
from loadskernel.MLA_HQ_optimisation.Generate_matrices_and_cards import GenerateMatricesAndCards


def main(num_monpoints_per_wing, movable_props, DLM_panels, analysis_props, LK_params, model_gen_info):
    """Generate the model (optionally), configure the optimisation object and launch the optimisation.

    1) unpack ``model_gen_info``, generate matrices/cards and reload the DLM panels;
    2) create the ``Optimisation`` object and the Loads Kernel models; 3) configure and launch the
    optimisation (see module docstring); 4) extract the results of the steady job and save them
    to ``<path_output_history>/<job_name>_<suffix>.npy``.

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

    # Load the DLM_panels written by the GenerateMatricesAndCards class
    DLM_panels = np.load(input_location + '%s_DLM_panels.npy' %analysis_id)
    print('DLM_panels:', DLM_panels)

    # 2) Initialise the optimisation class used to perform the HQ and MLA optimisation
    # First flap, then aileron. Order of movable regions (flap, flap, aileron_left, aileron_right) when using 4 regions
    flap_ail = True

    analysis_props['HQ_MLA_question'] = 'True'  # Specify that the HQ (True) or MLA (False) analysis is being run

    Optimisation_MLA_HQ = Optimisation(num_monpoints_per_wing, movable_props, DLM_panels, analysis_props, LK_params, flap_ail)

    # 3) Generate the models
    LK_params = Optimisation_MLA_HQ.create_model()

    Optimisation_MLA_HQ.n_regions = 4

    # 4) Set objective and reference load factor (baseline / reference-load generation is not run here)
    Optimisation_MLA_HQ.objective = 'summed_hinge_moment'
    Optimisation_MLA_HQ.load_factor = 1

    job_name_sim = LK_params['job_name_unsteady']
    job_name_trim = LK_params['job_name_steady']

    # 6) Run HQ optimisation (unsteady roll analysis)
    Optimisation_MLA_HQ.job_name = job_name_sim
    Optimisation_MLA_HQ.problem_name = job_name_sim
    Optimisation_MLA_HQ.objective = 'summed_hinge_moment'
    Optimisation_MLA_HQ.load_factor = 1
    Optimisation_MLA_HQ.constrained_cps = []

    Optimisation_MLA_HQ.manoeuvre = 'pitch'
    Optimisation_MLA_HQ.dynamic_downwash_key = 'Optimise_downwash_roll_approach'
    Optimisation_MLA_HQ.HQ_optimisation(Optimisation_MLA_HQ.constrained_cps)
    # Alternative (steady roll + MLA): manoeuvre = 'Bspline_roll', dynamic_downwash_key = 'Optimise_downwash_MLA_roll',
    # objective = 'Mx_root_right', Steady_downwash_optimisation_Roll_MLA(epsilon=1)

    # 7) Extract results
    # NOTE (cleanup): the optimisation above runs the unsteady job (job_name_sim) but the results are
    # extracted from the steady job name (job_name_trim).
    job_name = job_name_trim

    CP_results_dict_HQ, flaperon_single_iter, new_flaperon_key_lst, objective_value, HQ_summed_hinge_moment, \
        steady_state_roll_rate, AoA, command_eta = Optimisation_MLA_HQ.extract_results(job_name)

    # Save the results of the optimisation in a dictionary
    path_output_history = LK_params['path_output_history']
    HQ_results_dict = {'CP_results_dict_HQ': CP_results_dict_HQ, 'flaperon_single_iter': flaperon_single_iter,
                       'new_flaperon_key_lst': new_flaperon_key_lst, 'HQ_summed_hinge_moment': HQ_summed_hinge_moment,
                       'steady_state_roll_rate': steady_state_roll_rate, 'AoA': AoA, 'command_eta': command_eta}
    np.save(path_output_history + '%s_HQ_results.npy' %job_name, HQ_results_dict)
