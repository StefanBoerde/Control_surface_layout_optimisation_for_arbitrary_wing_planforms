#
# Created on Fri Jan 17 2025
#
# Copyright (c) 2025 Aerospace Structures and Materials, TU Delft Aerospace Engineering
# Created by Stefan de Boer
# Group De Breuker
#

"""Driver script for the Handling Qualities (HQ, roll performance) optimisation.

Uses the older ``Optimisation_HQ_MLA.Optimisation`` class (all other Run_HQ_* scripts use
``MLA_HQ_optimisation.Optimisation``): generates the model, computes the baseline and reference
hinge moments, runs ``HQ_optimisation`` (objective ``'summed_hinge_moment'``) and saves the results.
Cleanup: removed unused imports (matplotlib, openmdao) and commented-out lines.

Usage: the script only defines ``main``; it is imported and called by a top-level case script
(which builds the input dictionaries), e.g. ``main(num_monpoints_per_wing, movable_props, DLM_panels,
analysis_props, LK_params, model_gen_info)``. Nothing runs on import.

Workflow of ``main``:
1) unpack ``model_gen_info``, generate matrices/cards (``GenerateMatricesAndCards``) and reload
   the DLM panels from file; 2) create the ``Optimisation`` object and the Loads Kernel models;
3) generate the baseline and reference loads/hinge moments; 4) run the HQ (roll) optimisation
minimising the summed hinge moment; 5) extract the results and save them to
``<path_output_history>/<job_name>_HQ_results.npy``.
"""

# Import Packages
import numpy as np

# Import LoadsKernel Optimisation class
from loadskernel.MLA_HQ_optimisation.Optimisation_HQ_MLA import Optimisation

# Class to generate the matrices and cards necessary for the LoadsKernel model
from loadskernel.MLA_HQ_optimisation.Generate_matrices_and_cards import GenerateMatricesAndCards


def main(num_monpoints_per_wing, movable_props, DLM_panels, analysis_props, LK_params, model_gen_info):
    """Generate the model (optionally), configure the optimisation object and launch the optimisation.

    1) unpack ``model_gen_info``, generate matrices/cards (``GenerateMatricesAndCards``) and reload
       the DLM panels from file; 2) create the ``Optimisation`` object and the Loads Kernel models;
    3) generate the baseline and reference loads/hinge moments; 4) run the HQ (roll) optimisation
    minimising the summed hinge moment; 5) extract the results and save them to
    ``<path_output_history>/<job_name>_HQ_results.npy``.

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

    # 4) Determine movable regions and extract the model properties
    model_props, movable_regions, n_spanwise_DLM_movable_panels, baseline_params, analysis_params = \
        Optimisation_MLA_HQ.generate_baseline(LK_params)

    # 5) Determine baseline hinge moment (calculated using Pk_aero) (for roll at Nz = 1 condition, for MLA at
    # Nz = 2.5 condition) and other reference conditions
    limit_loads, lower_AoA, upper_AoA, lower_eta, upper_eta, reference_conditions, baseline_params = \
        Optimisation_MLA_HQ.calculate_limit_loads_and_reference(movable_regions, analysis_params, LK_params,
                                                                baseline_params)

    hinge_moment_df_lst = reference_conditions['hinge_moment_df_lst']

    hinge_moment_df_roll = hinge_moment_df_lst[1]
    hinge_moment_df_MLA = hinge_moment_df_lst[2]

    # Summed hinge moment (absolute value)
    ref_summed_hinge_moment_roll = np.sum(np.abs(hinge_moment_df_roll['Hinge_moment_max'].to_numpy()))
    ref_summed_hinge_moment_MLA = np.sum(np.abs(hinge_moment_df_MLA['Hinge_moment_max'].to_numpy()))

    baseline_params['hinge_moment_scaling_factor'] = ref_summed_hinge_moment_roll

    # All loads at all monstations: cuttingforces = ['Fx [N]', 'Fy [N]', 'Fz [N]', 'Mx [Nm]', 'My [Nm]', 'Mz [Nm]']
    loads_all = reference_conditions['loads_all']

    monpnt_name_lst = baseline_params['monpnt_name_lst']
    n_monpnt_per_wing = baseline_params['n_monpnt_per_wing']

    unconstrained_cps = []
    # 6) Run HQ optimisation
    Optimisation_MLA_HQ.objective = 'summed_hinge_moment'
    Optimisation_MLA_HQ.HQ_optimisation(unconstrained_cps, movable_regions, analysis_params, LK_params, baseline_params,
                                        n_spanwise_DLM_movable_panels)

    # 7) Extract results
    job_name_sim = LK_params['job_name_unsteady']
    job_name_trim = LK_params['job_name_steady']

    job_name = job_name_sim

    CP_results_dict_HQ, flaperon_single_iter, new_flaperon_key_lst, objective_value, HQ_summed_hinge_moment, \
        steady_state_roll_rate, _, _, _, _ = Optimisation_MLA_HQ.extract_results(job_name)

    # Save the results of the HQ optimisation in a dictionary
    path_output_history = LK_params['path_output_history']
    HQ_results_dict = {'CP_results_dict_HQ': CP_results_dict_HQ, 'flaperon_single_iter': flaperon_single_iter,
                       'new_flaperon_key_lst': new_flaperon_key_lst, 'HQ_summed_hinge_moment': HQ_summed_hinge_moment,
                       'steady_state_roll_rate': steady_state_roll_rate}
    np.save(path_output_history + '%s_HQ_results.npy' %job_name, HQ_results_dict)
