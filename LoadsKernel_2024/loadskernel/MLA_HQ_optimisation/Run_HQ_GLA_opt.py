#
# Created on Fri Jan 17 2025
#
# Copyright (c) 2025 Aerospace Structures and Materials, TU Delft Aerospace Engineering
# Created by Stefan de Boer
# Group De Breuker
#

"""Driver script for the combined Handling Qualities + Gust Load Alleviation (HQ-GLA) optimisation.

Uses ``MLA_HQ_optimisation.Optimisation`` and calls ``HQ_GLA_downwash_optimisation`` with objective
``'delta_Mx_root_right'`` and epsilon = 1. Identical to ``Run_GLA_opt.py`` apart from the called
optimisation method. ``Run_HQ_GLA_opt_V2.py`` skips model generation and runs in parallel.
Cleanup: removed the commented-out result extraction block and unused imports (matplotlib, openmdao).

Usage: the script only defines ``main``; it is imported and called by a top-level case script
(which builds the input dictionaries), e.g. ``main(num_monpoints_per_wing, movable_props, DLM_panels,
analysis_props, LK_params, model_gen_info)``. Nothing runs on import.

Workflow of ``main``:
1) unpack ``model_gen_info`` and generate the Nastran matrices / Loads Kernel cards with
   ``GenerateMatricesAndCards``, then reload the DLM panels from file;
2) create the ``Optimisation`` object; 3) generate the Loads Kernel models (``create_model``);
4) configure a gust ('pitch' manoeuvre, ``'Gust_continuous'`` downwash) FIR-controller
   optimisation with 2 movable regions and launch it.
"""

# Import Packages
import numpy as np

# Import LoadsKernel Optimisation class
from loadskernel.MLA_HQ_optimisation.MLA_HQ_optimisation import Optimisation

# Class to generate the matrices and cards necessary for the LoadsKernel model
from loadskernel.MLA_HQ_optimisation.Generate_matrices_and_cards import GenerateMatricesAndCards


def main(num_monpoints_per_wing, movable_props, DLM_panels, analysis_props, LK_params, model_gen_info):
    """Generate the model (optionally), configure the optimisation object and launch the optimisation.

    1) unpack ``model_gen_info`` and generate the Nastran matrices / Loads Kernel cards with
       ``GenerateMatricesAndCards``, then reload the DLM panels from file;
    2) create the ``Optimisation`` object; 3) generate the Loads Kernel models (``create_model``);
    4) configure a gust ('pitch' manoeuvre, ``'Gust_continuous'`` downwash) FIR-controller
       optimisation with 2 movable regions and launch it.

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

    # 2) Initialise the optimisation class used to perform the HQ and load alleviation optimisation
    # First flap, then aileron. Order of movable regions (flap, flap, aileron_left, aileron_right) when using 4 regions
    flap_ail = True

    # Specify that the HQ (True) or load alleviation (MLA/GLA) (False) analysis is being run.
    # Inside the creation of the optimisation problem it is changed to 'False' to be able to generate unsteady models.
    analysis_props['HQ_MLA_question'] = 'True'

    Optimisation_MLA_HQ = Optimisation(num_monpoints_per_wing, movable_props, DLM_panels, analysis_props, LK_params, flap_ail)

    # 3) Generate the models
    LK_params = Optimisation_MLA_HQ.create_model()

    Optimisation_MLA_HQ.n_regions = 2

    # Number of FIR coefficients
    N_FIR_coefficients = analysis_props['N_FIR_coefficients']

    job_name_sim = LK_params['job_name_unsteady']
    job_name_trim = LK_params['job_name_steady']

    # 6) Run the optimisation
    Optimisation_MLA_HQ.job_name = job_name_sim
    Optimisation_MLA_HQ.problem_name = job_name_sim
    Optimisation_MLA_HQ.load_factor = 1
    Optimisation_MLA_HQ.constrained_cps = []
    Optimisation_MLA_HQ.manoeuvre = 'pitch'
    Optimisation_MLA_HQ.dynamic_downwash_key = 'Gust_continuous'
    epsilon = 1
    # Alternatives: objective = 'Mx_root_right' / 'delta_Mx_root_right' / 'Coupled_objective'
    Optimisation_MLA_HQ.objective = 'delta_Mx_root_right'

    Optimisation_MLA_HQ.HQ_GLA_downwash_optimisation(N_FIR_coefficients, epsilon)
