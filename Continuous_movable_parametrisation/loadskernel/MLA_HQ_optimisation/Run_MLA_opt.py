#
# Created on Fri Jan 17 2025
#
# Copyright (c) 2025 Aerospace Structures and Materials, TU Delft Aerospace Engineering
# Created by Stefan de Boer
# Group De Breuker
#


"""Driver script for the Manoeuvre Load Alleviation (MLA) optimisation and an epsilon DoE around it.

Unlike the other ``Run_*`` scripts this file does not take ``model_gen_info`` and does not generate
Nastran matrices. It uses the older ``Optimisation_HQ_MLA.Optimisation`` class.

Contents
--------
MLA_optimisation
    OpenMDAO ``ExplicitComponent`` wrapping :func:`main`; input ``epsilon`` (weight between hinge
    moment and root bending moment), outputs the objective value, summed hinge moment and
    (normalised) right-wing bending moments.
main
    Runs one MLA optimisation for a given ``epsilon`` (Nz = 2.5 manoeuvre, 2 movable regions) and saves
    ``<path_output_history>/<problem_name>_MLA_results.npy``. For ``epsilon != 1`` the result file of
    the ``epsilon = 1`` case must already exist (it supplies the hinge moment of the maximum
    root-bending-moment reduction).
run_DoE
    Runs an OpenMDAO ``DOEDriver`` over the epsilon values listed in
    ``<path_output_history>/saved_epsilon_cases.csv`` and records all cases to
    ``cases_<job_name>.sql``.

Usage: import and call ``run_DoE(...)`` or ``main(...)`` from a case script; nothing runs on import.
Cleanup: removed unused import (matplotlib), commented-out option declarations and dead comments.
"""

# Import Packages
import numpy as np

# Import openMDAO
import openmdao.api as om

# Import LoadsKernel Optimisation class
from loadskernel.MLA_HQ_optimisation.Optimisation_HQ_MLA import Optimisation


class MLA_optimisation(om.ExplicitComponent):
    """OpenMDAO component that runs a complete MLA optimisation for a given epsilon.

    Each ``compute`` call executes :func:`main` (a full inner optimisation), so this component is
    meant for DoE sweeps over ``epsilon`` (see :func:`run_DoE`), not for gradient-based outer loops.

    Options
    -------
    LK_params, analysis_props, movable_props : dict
        Passed to :func:`main`.
    num_monpoints_per_wing : int
        Number of monitoring points per wing.
    DLM_panels : ndarray
        Properties of the DLM panels.
    """

    def initialize(self):
        """Declare the component options (global parameters used inside ``compute``).

        Returns
        -------
        None
        """
        # Global parameters
        self.options.declare('LK_params', types=dict, desc='LoadsKernel parameters')
        self.options.declare('analysis_props', types=dict, desc='Analysis parameters')
        self.options.declare('movable_props', types=dict, desc='Properties of the movable regions')
        self.options.declare('num_monpoints_per_wing', types=int, desc='Number of monitoring points per wing')
        self.options.declare('DLM_panels', types=np.ndarray, desc='Properties of the DLM panels')

    def setup(self):
        """Declare inputs and outputs.

        Input: ``epsilon`` (scalar, objective weight). Outputs (scalars): ``objective_value``,
        ``MLA_summed_hinge_moment``, ``Mx_RW`` and ``Mx_RW_norm`` (summed Mx of the right wing in the
        Nz = 2.5 g manoeuvre, absolute and normalised), ``Mx_root_right`` and ``Mx_root_right_norm``
        (right wing root Mx, absolute and normalised).

        Returns
        -------
        None
        """
        # inputs
        self.add_input('epsilon', val=0.0, desc='Objective function weight for the hinge moment constraint')

        # outputs
        self.add_output('objective_value', val=0.0, desc='Objective value of the optimisation')
        self.add_output('MLA_summed_hinge_moment', val=0.0, desc='Summed hinge moment of the MLA optimisation')
        self.add_output('Mx_RW', val=0.0, desc='Summed Mx in the right wing during the Nz = 2.5g manoeuvre')
        self.add_output('Mx_RW_norm', val=0.0, desc='Summed Mx in the right wing during the Nz = 2.5g manoeuvre normalised with the reference value')

        self.add_output('Mx_root_right', val=0.0, desc='Mx at the root of the right wing during the Nz = 2.5g manoeuvre')
        self.add_output('Mx_root_right_norm', val=0.0, desc='Mx at the root of the right wing during the Nz = 2.5g manoeuvre normalised with the reference value')

    def setup_partials(self):
        """Declare finite-difference partials of all outputs w.r.t. all inputs.

        Returns
        -------
        None
        """
        self.declare_partials('*', '*', method='fd', step_calc = 'rel_avg') # all outputs are dependent on all inputs, uses finite difference to calculate the partial derivatives

    def compute(self, inputs, outputs):
        """Run :func:`main` for the current ``epsilon`` and write its results to the outputs.

        Parameters
        ----------
        inputs : openmdao Vector
            Contains ``epsilon`` (array of shape (1,)).
        outputs : openmdao Vector
            Filled with the six outputs declared in :meth:`setup`.

        Returns
        -------
        None
        """
        # Get the global parameters
        analysis_props = self.options['analysis_props']
        LK_params = self.options['LK_params']

        # Get the properties needed to run the optimisation
        num_monpoints_per_wing = self.options['num_monpoints_per_wing']
        movable_props = self.options['movable_props']
        DLM_panels = self.options['DLM_panels']

        epsilon = inputs['epsilon']

        objective_value, summed_hinge_moment, Mx_right_wing, Mx_right_wing_norm, Mx_root_right, Mx_root_right_norm = \
            main(epsilon, num_monpoints_per_wing, movable_props, DLM_panels, analysis_props, LK_params)

        outputs['objective_value'] = objective_value
        outputs['MLA_summed_hinge_moment'] = summed_hinge_moment
        outputs['Mx_RW'] = Mx_right_wing
        outputs['Mx_RW_norm'] = Mx_right_wing_norm

        outputs['Mx_root_right'] = Mx_root_right
        outputs['Mx_root_right_norm'] = Mx_root_right_norm


def main(epsilon, num_monpoints_per_wing, movable_props, DLM_panels, analysis_props, LK_params):
    """Run one MLA optimisation for a given objective weight ``epsilon`` and save the results.

    Steps: set the problem/job name from Mach number, altitude, chord/span fractions and epsilon;
    create the ``Optimisation`` object and models (2 regions, load factor 2.5); generate the baseline
    and the reference loads / hinge moments; compute the reference summed right-wing Mx; choose the
    objective (``'Mx_root_right_norm'`` for epsilon = 1, otherwise ``'MLA'`` using the hinge moment of
    the epsilon = 1 result as reference); run ``MLA_optimisation``; extract and save the results to
    ``<path_output_history>/<problem_name>_MLA_results.npy``.

    Parameters
    ----------
    epsilon : float or ndarray (1,)
        Objective weight in [0, 1].
    num_monpoints_per_wing : int
        Number of monitoring points per wing.
    movable_props : dict
        Movable region properties (``chord_fraction``, ``span_fraction_root``, ``span_fraction_tip``, ...).
    DLM_panels : ndarray
        DLM panel properties.
    analysis_props : dict
        Analysis settings (``Mach_number``, ``Altitude_key``, ...); ``'HQ_MLA_question'`` is set to False.
    LK_params : dict
        Loads Kernel parameters; ``problem_name`` and ``job_name`` are set in place.

    Returns
    -------
    objective_value, summed_hinge_moment, Mx_right_wing, Mx_right_wing_norm, Mx_root_right, Mx_root_right_norm
        Results of the optimisation as returned by ``Optimisation.extract_results``.
    """
    # 1) Initialise the optimisation class used to perform the HQ and MLA optimisation
    # First flap, then aileron. Order of movable regions (flap, flap, aileron_left, aileron_right) when using 4 regions
    flap_ail = True

    analysis_props['HQ_MLA_question'] = False  # Specify that the HQ (True) or MLA (False) analysis is being run

    # Update the problem name
    Mach_num = analysis_props['Mach_number']
    Altitude_key = analysis_props['Altitude_key']

    chord_fraction = movable_props['chord_fraction']
    span_fraction_start = movable_props['span_fraction_root']
    span_fraction_stop = movable_props['span_fraction_tip']

    # TODO: add optimiser driver and optimiser name to problem name and results file name
    problem_name = 'Optimisation_MLA_M_%i_%s_%ic_start_%i_stop_%i_epsilon_%i' %(Mach_num*100, Altitude_key, chord_fraction*100, span_fraction_start*100, span_fraction_stop*100, epsilon*100)

    LK_params['problem_name'] = problem_name
    LK_params['job_name'] = problem_name

    Optimisation_MLA_HQ = Optimisation(num_monpoints_per_wing, movable_props, DLM_panels, analysis_props, LK_params, flap_ail)

    # 2) Generate the models
    LK_params = Optimisation_MLA_HQ.create_model()

    Optimisation_MLA_HQ.n_regions = 2

    Optimisation_MLA_HQ.load_factor = 2.5  # Load factor for the MLA optimisation

    # 3) Determine movable regions and extract the model properties
    model_props, movable_regions, n_spanwise_DLM_movable_panels, baseline_params, analysis_params = \
        Optimisation_MLA_HQ.generate_baseline(LK_params)

    # 4) Determine baseline hinge moment (calculated using Pk_aero) (for roll at Nz = 1 condition, for MLA at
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

    baseline_params['hinge_moment_scaling_factor'] = ref_summed_hinge_moment_MLA

    # All loads at all monstations: cuttingforces = ['Fx [N]', 'Fy [N]', 'Fz [N]', 'Mx [Nm]', 'My [Nm]', 'Mz [Nm]']
    loads_all = reference_conditions['loads_all']

    monpnt_name_lst = baseline_params['monpnt_name_lst']
    n_monpnt_per_wing = baseline_params['n_monpnt_per_wing']

    # Bending moments (Mx) at the right wing monitoring points during the Nz = 2.5g manoeuvre
    Mx_RW_lst = []
    Nz_25_idx = 2
    idx = 1
    for monpnt in monpnt_name_lst:
        Mx = loads_all[monpnt][Nz_25_idx][3]

        # NOTE (cleanup): idx starts at 1, so 'idx >= n_monpnt_per_wing' also includes the last monitoring
        # point of the first wing (n_monpnt_per_wing + 1 points in total); possible off-by-one.
        if idx >= n_monpnt_per_wing:
            Mx_RW_lst.append(Mx)

        idx += 1

    Mx_RW_lst = np.asarray(Mx_RW_lst)
    # Scaling value used inside optimisation. One of the objectives is the summed Mx in the right wing scaled with this value
    summed_Mx_RW_ref = np.sum(Mx_RW_lst)

    # Save the reference values
    baseline_params['summed_Mx_RW_ref'] = summed_Mx_RW_ref

    unconstrained_cps = []
    # 5) Run MLA optimisation
    path_output_history = LK_params['path_output_history']

    if epsilon == 1:
        Optimisation_MLA_HQ.objective = 'Mx_root_right_norm'
    else:
        # Reference hinge moment taken from the epsilon = 1 result (maximum root bending moment reduction)
        Optimisation_MLA_HQ.objective = 'MLA'
        problem_name_epsilon_1 = 'Optimisation_MLA_M_%i_%s_%ic_start_%i_stop_%i_epsilon_%i' %(Mach_num*100, Altitude_key, chord_fraction*100, span_fraction_start*100, span_fraction_stop*100, 1*100)

        results_dict_epsilon_1 = np.load(path_output_history + '%s_MLA_results.npy' %problem_name_epsilon_1, allow_pickle=True).item()

        summed_hinge_moment_max_RBM_reduction = results_dict_epsilon_1['MLA_summed_hinge_moment']
        Optimisation_MLA_HQ.summed_hinge_moment_max_RBM_reduction = summed_hinge_moment_max_RBM_reduction

    Optimisation_MLA_HQ.MLA_optimisation(epsilon, unconstrained_cps, movable_regions, analysis_params, LK_params,
                                         baseline_params, n_spanwise_DLM_movable_panels)

    # 6) Extract results
    job_name_sim = LK_params['job_name_unsteady']
    job_name_trim = LK_params['job_name_steady']

    CP_results_dict, flaperon_single_iter, new_flaperon_key_lst, objective_value, summed_hinge_moment, _, \
        Mx_right_wing, Mx_right_wing_norm, Mx_root_right, Mx_root_right_norm = \
        Optimisation_MLA_HQ.extract_results(problem_name)

    # Save all the results in a dictionary
    results_dict = {'CP_results_dict': CP_results_dict, 'flaperon_single_iter': flaperon_single_iter,
                    'new_flaperon_key_lst': new_flaperon_key_lst, 'MLA_summed_hinge_moment': summed_hinge_moment,
                    'objective_value': objective_value, 'Mx_right_wing': Mx_right_wing,
                    'Mx_right_wing_norm': Mx_right_wing_norm, 'Mx_root_right': Mx_root_right,
                    'Mx_root_right_norm': Mx_root_right_norm, 'summed_Mx_RW_ref': summed_Mx_RW_ref,
                    'ref_summed_hinge_moment_MLA': ref_summed_hinge_moment_MLA,
                    'ref_summed_hinge_moment_roll': ref_summed_hinge_moment_roll}
    np.save(path_output_history + '%s_MLA_results.npy' %problem_name, results_dict)

    return objective_value, summed_hinge_moment, Mx_right_wing, Mx_right_wing_norm, Mx_root_right, Mx_root_right_norm


def run_DoE(num_monpoints_per_wing, movable_props, DLM_panels, analysis_props, LK_params):
    """Run a DoE over epsilon using the :class:`MLA_optimisation` component.

    Builds an OpenMDAO problem named ``LK_params['job_name']`` with ``epsilon`` in [0, 1] as design
    variable and ``objective_value`` as objective, uses a ``DOEDriver`` with the cases from
    ``<path_output_history>/saved_epsilon_cases.csv`` and records everything to
    ``<path_output_history>/cases_<job_name>.sql``.

    Parameters
    ----------
    num_monpoints_per_wing : int
        Number of monitoring points per wing.
    movable_props : dict
        Movable region properties.
    DLM_panels : ndarray
        DLM panel properties.
    analysis_props : dict
        Analysis settings.
    LK_params : dict
        Loads Kernel parameters (``job_name``, ``path_output_history``, ...).

    Returns
    -------
    None
    """
    chord_fraction = movable_props['chord_fraction']

    print('Start DoE')

    job_name = LK_params['job_name']

    path_output_history = LK_params['path_output_history']
    # Create a new optimisation problem
    prob = om.Problem(name = job_name)
    # Add the component, promoting all inputs and outputs
    promotes_input_lst = ['*']
    promotes_output_lst = ['*']

    prob.model.add_subsystem('MLA_optimisation', MLA_optimisation(LK_params=LK_params, analysis_props=analysis_props, movable_props=movable_props, num_monpoints_per_wing=num_monpoints_per_wing, DLM_panels=DLM_panels), promotes_inputs=promotes_input_lst, promotes_outputs=promotes_output_lst)

    # Add the design variables
    prob.model.add_design_var('epsilon', lower=0.0, upper=1.0)

    # Add the objective
    prob.model.add_objective('objective_value')

    # Setup the problem
    prob.setup()

    # Use predefined cases (in the .csv file)
    prob.driver = om.DOEDriver(om.CSVGenerator(path_output_history + 'saved_epsilon_cases.csv'))

    # Add the recorder
    prob.driver.recording_options['includes'] = ['*']
    prob.driver.recording_options['record_objectives'] = True
    prob.driver.recording_options['record_constraints'] = True
    prob.driver.recording_options['record_desvars'] = True
    prob.driver.recording_options['record_inputs'] = True
    prob.driver.recording_options['record_outputs'] = True
    prob.driver.recording_options['record_residuals'] = True
    prob.driver.add_recorder(om.SqliteRecorder(path_output_history+"cases_%s.sql" %(job_name)))

    # Run the DoE
    fail = prob.run_driver()
    # Reset all optimisation properties and allow for new optimisation
    prob.cleanup()

    return
