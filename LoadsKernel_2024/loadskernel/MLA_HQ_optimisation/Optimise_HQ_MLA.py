#
# Created on Thu Dec 05 2024
#
# Copyright (c) 2024 Aerospace Structures and Materials, TU Delft Aerospace Engineering
# Created by Stefan de Boer
# Group De Breuker
#

"""
OpenMDAO components for the (outer-loop) positioning optimisation / DoE of the movable regions.

Each evaluation of a component places the movable region at the requested spanwise start/stop
fractions, then runs the inner optimisations through
:class:`loadskernel.MLA_HQ_optimisation.MLA_HQ_optimisation.Optimisation`:
the Handling Qualities (HQ, roll performance) optimisation and, for
:class:`PositionOptimisation`, also the Manoeuvre Load Alleviation (MLA) optimisations at
Nz = 2.5g and Nz = -1g. The results are saved as a ``.npy`` dictionary in
``LK_params['path_output_history']`` and returned as component outputs.

Inputs (both components)
    - ``span_fraction_start`` : span fraction where the movable region starts (root side)
    - ``span_fraction_stop``  : span fraction where the movable region stops (tip side)
    (The chord fraction is not an input; it is taken from ``movable_props['chord_fraction']``.)

Outputs of :class:`PositionOptimisation`
    - RBM reduction (Mx_MLA/Mx_clean) for Nz = 2.5g and Nz = -1g
    - actuation effort (summed hinge moment, Nm/m2) for roll, for MLA and in total
    - RBM reduction plus actuation effort (objective candidates)
    - steady-state roll rate (constraint)

Outputs of :class:`HQ_PositionOptimisation` (HQ only)
    - actuation effort roll and steady-state roll rate

Classes
-------
PositionOptimisation
    HQ + MLA (Nz = 2.5g and -1g) evaluation for a given movable position.
HQ_PositionOptimisation
    HQ-only variant (MLA part disabled); problem name depends on ``n_regions_roll``.

Partial derivatives are computed by finite differences (``method='fd'``,
``step_calc='rel_avg'``). Unused imports (matplotlib, os, shutil, contextlib_chdir) and a
commented-out block that deleted report/history files were removed during cleanup. ``mpi4py``
is still imported (MPI initialisation side effect) although ``MPI`` is not used.
"""

import numpy as np

# Import openMDAO
import openmdao.api as om

# Import HQ and MLA optimisation
from loadskernel.MLA_HQ_optimisation.MLA_HQ_optimisation import Optimisation

# To determine rank of the process (currently unused; imported for MPI initialisation)
from mpi4py import MPI


class PositionOptimisation(om.ExplicitComponent):
    """OpenMDAO component evaluating HQ and MLA performance for a movable region position.

    Options (see :meth:`initialize`) carry the global Loads Kernel / analysis / movable
    settings. Note that ``movable_props`` and ``LK_params`` are modified in place by
    :meth:`compute` (span fractions, chord fraction, problem/job name).
    """

    def initialize(self):
        """Declare the component options (global parameters used inside compute).

        Options: ``LK_params`` (dict, Loads Kernel parameters), ``analysis_props`` (dict,
        analysis parameters), ``movable_props`` (dict, movable region properties),
        ``num_monpoints_per_wing`` (int) and ``DLM_panels`` (numpy.ndarray).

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
        """Declare the inputs and outputs of the component.

        Inputs: ``span_fraction_start`` and ``span_fraction_stop`` (scalars, fraction of the
        semi-span). Outputs (scalars): ``RBM_reduction_Nz_25``, ``RBM_reduction_Nz_m1``
        (Mx_MLA/Mx_clean, to be minimised), ``actuation_effort`` (roll + both MLA cases),
        ``actuation_effort_roll``, ``actuation_effort_MLA_Nz_25``,
        ``actuation_effort_MLA_Nz_m1``, ``RBM_red_and_actuation_effort_Nz_25``,
        ``RBM_red_and_actuation_effort_Nz_m1``, ``RBM_red_and_actuation_effort`` (objective
        candidates) and ``steady_state_roll_rate`` (constraint).

        Returns
        -------
        None
        """
        # inputs
        self.add_input('span_fraction_start', val=0.0, desc='Span fraction where the movable region starts')
        self.add_input('span_fraction_stop', val=0.0, desc='Span fraction where the movable region stops')

        # outputs
        # Mx_MLA/Mx_clean --> minimise (the smaller this value the more reduction)
        self.add_output('RBM_reduction_Nz_25', val=0.0, desc='Reduction in the root bending moment during Nz = 2.5g due to the movable region')
        self.add_output('RBM_reduction_Nz_m1', val=0.0, desc='Reduction in the root bending moment during Nz = -1g due to the movable region')

        # Actuation effort in Nm/m2 (TODO: convert to Nm). Consists of actuation effort for roll and for MLA
        self.add_output('actuation_effort', val=0.0, desc='Actuation effort required to move the movable region')

        self.add_output('actuation_effort_roll', val=0.0, desc='Actuation effort required to move the movable region in roll')
        # NOTE (cleanup): desc says 'Nz = 1.5g' but this output belongs to the Nz = 2.5g MLA case.
        self.add_output('actuation_effort_MLA_Nz_25', val=0.0, desc='Actuation effort required to move the MLA at Nz = 1.5g')
        self.add_output('actuation_effort_MLA_Nz_m1', val=0.0, desc='Actuation effort required to move the MLA at Nz = -1g')

        # Objective function candidates (to be minimised)
        self.add_output('RBM_red_and_actuation_effort_Nz_25', val=0.0, desc='Sum of the RBM reduction and the actuation efforts for Nz = 2.5g')
        self.add_output('RBM_red_and_actuation_effort_Nz_m1', val=0.0, desc='Sum of the RBM reduction and the actuation efforts for Nz = -1g')
        self.add_output('RBM_red_and_actuation_effort', val=0.0, desc='Sum of the RBM reduction and the actuation efforts for both Nz = 2.5g and Nz = -1g')

        # Constraints
        self.add_output('steady_state_roll_rate', val=0.0, desc='Steady state roll rate constraint')

    def setup_partials(self):
        """Declare all partials (all outputs w.r.t. all inputs) via finite differences.

        Returns
        -------
        None
        """
        self.declare_partials('*', '*', method='fd', step_calc = 'rel_avg') # all outputs are dependent on all inputs, uses finite difference to calculate the partial derivatives

    def compute(self, inputs, outputs, **kwargs):
        """Run the HQ and MLA optimisations for the given movable position.

        Steps:

        1. Round chord fraction and span fractions to 2 decimals and store them in
           ``movable_props`` (``span_fraction_root`` = start, ``span_fraction_tip`` = stop).
        2. Set ``LK_params['problem_name']``/``['job_name']`` from Mach, altitude, chord and
           span fractions.
        3. Create an ``Optimisation`` object (``flap_ail=True``) and run the HQ optimisation,
           then the MLA optimisations for Nz = 2.5g and -1g (objective ``'Mx_root_right'``,
           ``epsilon = 0.5``) seeded with the HQ flaperon result.
        4. Save a results dictionary to
           ``<path_output_history>results_dict_M<M*100>_<alt>_<c>c_start_<s>_stop_<e>.npy``.
        5. Fill the outputs (see :meth:`setup`).

        Parameters
        ----------
        inputs : openmdao Vector
            ``span_fraction_start`` and ``span_fraction_stop``.
        outputs : openmdao Vector
            Outputs declared in :meth:`setup` (written in place).
        **kwargs
            Unused (discrete inputs/outputs placeholder).

        Returns
        -------
        None
        """
        # Get the global parameters
        analysis_props = self.options['analysis_props']
        LK_params = self.options['LK_params']

        # Get the inputs
        span_fraction_start = inputs['span_fraction_start'][0]
        span_fraction_stop = inputs['span_fraction_stop'][0]

        # Get the properties needed to run the optimisation
        num_monpoints_per_wing = self.options['num_monpoints_per_wing']
        movable_props = self.options['movable_props']
        DLM_panels = self.options['DLM_panels']

        chord_fraction = movable_props['chord_fraction']

        # --- Update movable_props ---
        n_round = 2
        movable_props['chord_fraction'] = np.round(chord_fraction, n_round)
        movable_props['span_fraction_root'] = np.round(span_fraction_start, n_round)
        movable_props['span_fraction_tip'] = np.round(span_fraction_stop, n_round)

        # --- Update the problem name ---
        Mach_num = analysis_props['Mach_number']
        Altitude_key = analysis_props['Altitude_key']

        # TODO: add optimiser driver and optimiser name to problem name and results file name
        problem_name = 'Optimisation_anti_sym_M_%i_%s_%ic_start_%i_stop_%i' % (Mach_num*100, Altitude_key, chord_fraction*100, span_fraction_start*100, span_fraction_stop*100)

        LK_params['problem_name'] = problem_name
        LK_params['job_name'] = problem_name

        # 1) Initialise the optimisation class used to perform the HQ and MLA optimisation
        # flap_ail: first flap, then aileron. Order of movable regions (flap, flap, aileron_left,
        # aileron_right) when using 4 movable regions. For M > 0.2 only 2 movable regions
        # (aileron_left, aileron_right) could be used, as the flap is not used there.
        flap_ail = True
        Optimisation_MLA_HQ = Optimisation(num_monpoints_per_wing, movable_props, DLM_panels, analysis_props, LK_params, flap_ail)

        # 2) Run the HQ optimisation; its results are passed to the MLA optimisations.
        # Inside run_HQ_optimisation the movable regions are defined using the input values.
        CP_results_dict_HQ, flaperon_single_iter, new_flaperon_key_lst, objective_value_HQ, HQ_summed_hinge_moment, steady_state_roll_rate = Optimisation_MLA_HQ.run_HQ_optimisation()

        # For HQ: objective_value_HQ == HQ_summed_hinge_moment
        # TODO: Add the objective_value output to the outputs in the run_HQ_optimisation*.py files

        # 3) Run the MLA optimisation for Nz = 2.5g
        # epsilon links coupled_MLA_output = (1-epsilon)*summed_hinge_moment + epsilon*(Mx_mla/Mx_clean);
        # a dummy value unless coupled_MLA_output is the objective
        epsilon = 0.5
        objective = 'Mx_root_right'  # minimise Mx_MLA/Mx_clean for the right wing root
        CP_results_dict_MLA_Nz_25, flaperon_single_iter_MLA_Nz_25, new_flaperon_key_lst_MLA_Nz_25, objective_value_MLA_Nz_25, MLA_summed_hinge_moment_Nz_25 = Optimisation_MLA_HQ.run_MLA_optimisation_Nz_25(epsilon, flaperon_single_iter, objective)

        # Run the MLA optimisation for Nz = -1g
        CP_results_dict_MLA_Nz_m1, flaperon_single_iter_MLA_Nz_m1, new_flaperon_key_lst_MLA_Nz_m1, objective_value_MLA_Nz_m1, MLA_summed_hinge_moment_Nz_m1 = Optimisation_MLA_HQ.run_MLA_optimisation_Nz_m1(epsilon, flaperon_single_iter, objective)

        # --- Save the results of the optimisation to a .npy file ---
        path_output_history = LK_params['path_output_history']

        HQ_results_dict = {'CP_results_dict': CP_results_dict_HQ, 'flaperon_single_iter': flaperon_single_iter, 'new_flaperon_key_lst': new_flaperon_key_lst, 'objective_value': objective_value_HQ, 'HQ_summed_hinge_moment': HQ_summed_hinge_moment, 'steady_state_roll_rate': steady_state_roll_rate}
        MLA_results_dict_Nz_25 = {'CP_results_dict': CP_results_dict_MLA_Nz_25, 'flaperon_single_iter': flaperon_single_iter_MLA_Nz_25, 'new_flaperon_key_lst': new_flaperon_key_lst_MLA_Nz_25, 'objective_value': objective_value_MLA_Nz_25, 'MLA_summed_hinge_moment': MLA_summed_hinge_moment_Nz_25}
        MLA_results_dict_Nz_m1 = {'CP_results_dict': CP_results_dict_MLA_Nz_m1, 'flaperon_single_iter': flaperon_single_iter_MLA_Nz_m1, 'new_flaperon_key_lst': new_flaperon_key_lst_MLA_Nz_m1, 'objective_value': objective_value_MLA_Nz_m1, 'MLA_summed_hinge_moment': MLA_summed_hinge_moment_Nz_m1}

        chord_frac = movable_props['chord_fraction']
        span_frac_root = movable_props['span_fraction_root']
        span_frac_tip = movable_props['span_fraction_tip']
        spanwise_spacing = movable_props['spanwise_spacing']

        results_dict = {'HQ_results_dict': HQ_results_dict, 'MLA_results_dict_Nz_25': MLA_results_dict_Nz_25, 'MLA_results_dict_Nz_m1': MLA_results_dict_Nz_m1, 'chord_frac': chord_frac, 'span_frac_root': span_frac_root, 'span_frac_tip': span_frac_tip, 'spanwise_spacing': spanwise_spacing, 'Mach_number': Mach_num, 'Altitude_key': Altitude_key, }

        np.save(path_output_history + 'results_dict_M%i_%s_%ic_start_%i_stop_%i.npy' % (Mach_num*100, Altitude_key, chord_fraction*100, span_fraction_start*100, span_fraction_stop*100), results_dict)

        # --- Specify the outputs ---
        # RBM reduction
        outputs['RBM_reduction_Nz_25'] = objective_value_MLA_Nz_25
        outputs['RBM_reduction_Nz_m1'] = objective_value_MLA_Nz_m1

        # Actuation effort
        outputs['actuation_effort_roll'] = HQ_summed_hinge_moment
        outputs['actuation_effort_MLA_Nz_25'] = MLA_summed_hinge_moment_Nz_25
        outputs['actuation_effort_MLA_Nz_m1'] = MLA_summed_hinge_moment_Nz_m1
        outputs['actuation_effort'] = HQ_summed_hinge_moment + MLA_summed_hinge_moment_Nz_25 + MLA_summed_hinge_moment_Nz_m1

        # Sum of the RBM reduction and the actuation efforts
        outputs['RBM_red_and_actuation_effort_Nz_25'] = objective_value_MLA_Nz_25 + HQ_summed_hinge_moment + MLA_summed_hinge_moment_Nz_25
        outputs['RBM_red_and_actuation_effort_Nz_m1'] = objective_value_MLA_Nz_m1 + HQ_summed_hinge_moment + MLA_summed_hinge_moment_Nz_m1
        outputs['RBM_red_and_actuation_effort'] = objective_value_MLA_Nz_25 + objective_value_MLA_Nz_m1 + HQ_summed_hinge_moment + MLA_summed_hinge_moment_Nz_25 + MLA_summed_hinge_moment_Nz_m1

        # Constraints
        outputs['steady_state_roll_rate'] = steady_state_roll_rate


class HQ_PositionOptimisation(om.ExplicitComponent):
    """OpenMDAO component evaluating only the HQ (roll) performance for a movable position.

    HQ-only variant of :class:`PositionOptimisation`: the MLA optimisations are disabled, and
    only ``actuation_effort_roll`` and ``steady_state_roll_rate`` are output. The problem name
    and results file name encode the roll-surface layout (``n_regions_roll`` = 2 aileron,
    4 flaperon, 6 flap and flaperon). ``movable_props`` and ``LK_params`` are modified in place.
    """

    def initialize(self):
        """Declare the component options (global parameters used inside compute).

        Options: ``LK_params`` (dict), ``analysis_props`` (dict), ``movable_props`` (dict),
        ``num_monpoints_per_wing`` (int) and ``DLM_panels`` (numpy.ndarray).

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
        """Declare the inputs and outputs of the component.

        Inputs: ``span_fraction_start`` and ``span_fraction_stop`` (scalars). Outputs
        (scalars): ``actuation_effort_roll`` (summed roll hinge moment, to be minimised) and
        ``steady_state_roll_rate`` (constraint).

        Returns
        -------
        None
        """
        # inputs
        self.add_input('span_fraction_start', val=0.0, desc='Span fraction where the movable region starts')
        self.add_input('span_fraction_stop', val=0.0, desc='Span fraction where the movable region stops')

        # outputs (the MLA-related outputs of PositionOptimisation are disabled here)
        self.add_output('actuation_effort_roll', val=0.0, desc='Actuation effort required to move the movable region in roll')

        # Constraints
        self.add_output('steady_state_roll_rate', val=0.0, desc='Steady state roll rate constraint')

    def setup_partials(self):
        """Declare all partials (all outputs w.r.t. all inputs) via finite differences.

        Returns
        -------
        None
        """
        self.declare_partials('*', '*', method='fd', step_calc = 'rel_avg') # all outputs are dependent on all inputs, uses finite difference to calculate the partial derivatives

    def compute(self, inputs, outputs, **kwargs):
        """Run the HQ optimisation for the given movable position.

        Same as :meth:`PositionOptimisation.compute` but without the MLA optimisations. The
        problem name depends on ``movable_props['n_regions_roll']`` (2, 4 or 6) and the results
        are saved to
        ``<path_output_history>results_dict_flap_and_flaperon_M<M*100>_<alt>_<c>c_start_<s>_stop_<e>.npy``.

        Parameters
        ----------
        inputs : openmdao Vector
            ``span_fraction_start`` and ``span_fraction_stop``.
        outputs : openmdao Vector
            ``actuation_effort_roll`` and ``steady_state_roll_rate`` (written in place).
        **kwargs
            Unused.

        Returns
        -------
        None
        """
        # Get the global parameters
        analysis_props = self.options['analysis_props']
        LK_params = self.options['LK_params']

        # Get the inputs
        span_fraction_start = inputs['span_fraction_start'][0]
        span_fraction_stop = inputs['span_fraction_stop'][0]

        # Get the properties needed to run the optimisation
        num_monpoints_per_wing = self.options['num_monpoints_per_wing']
        movable_props = self.options['movable_props']
        DLM_panels = self.options['DLM_panels']

        chord_fraction = movable_props['chord_fraction']

        # --- Update movable_props ---
        n_round = 2
        movable_props['chord_fraction'] = np.round(chord_fraction, n_round)
        movable_props['span_fraction_root'] = np.round(span_fraction_start, n_round)
        movable_props['span_fraction_tip'] = np.round(span_fraction_stop, n_round)

        # --- Update the problem name ---
        Mach_num = analysis_props['Mach_number']
        Altitude_key = analysis_props['Altitude_key']

        n_regions_roll = movable_props['n_regions_roll']

        # TODO: add optimiser driver and optimiser name to problem name and results file name
        # NOTE (cleanup): problem_name is undefined (NameError) if n_regions_roll is not 2, 4 or 6.
        if n_regions_roll == 2:
            problem_name = 'Optimisation_aileron_anti_sym_M_%i_%s_%ic_start_%i_stop_%i' % (Mach_num*100, Altitude_key, chord_fraction*100, span_fraction_start*100, span_fraction_stop*100)
        elif n_regions_roll == 4:
            problem_name = 'Optimisation_flaperon_anti_sym_M_%i_%s_%ic_start_%i_stop_%i' % (Mach_num*100, Altitude_key, chord_fraction*100, span_fraction_start*100, span_fraction_stop*100)
        elif n_regions_roll == 6:
            problem_name = 'Optimisation_flap_and_flaperon_anti_sym_M_%i_%s_%ic_start_%i_stop_%i' % (Mach_num*100, Altitude_key, chord_fraction*100, span_fraction_start*100, span_fraction_stop*100)

        LK_params['problem_name'] = problem_name
        LK_params['job_name'] = problem_name

        # 1) Initialise the optimisation class (flap_ail: first flap, then aileron)
        flap_ail = True
        Optimisation_MLA_HQ = Optimisation(num_monpoints_per_wing, movable_props, DLM_panels, analysis_props, LK_params, flap_ail)

        # 2) Run the HQ optimisation (movable regions are defined from the input values)
        CP_results_dict_HQ, flaperon_single_iter, new_flaperon_key_lst, objective_value_HQ, HQ_summed_hinge_moment, steady_state_roll_rate = Optimisation_MLA_HQ.run_HQ_optimisation()

        # For HQ: objective_value_HQ == HQ_summed_hinge_moment
        # TODO: Add the objective_value output to the outputs in the run_HQ_optimisation*.py files

        # --- Save the results of the optimisation to a .npy file ---
        path_output_history = LK_params['path_output_history']

        HQ_results_dict = {'CP_results_dict': CP_results_dict_HQ, 'flaperon_single_iter': flaperon_single_iter, 'new_flaperon_key_lst': new_flaperon_key_lst, 'objective_value': objective_value_HQ, 'HQ_summed_hinge_moment': HQ_summed_hinge_moment, 'steady_state_roll_rate': steady_state_roll_rate}

        chord_frac = movable_props['chord_fraction']
        span_frac_root = movable_props['span_fraction_root']
        span_frac_tip = movable_props['span_fraction_tip']
        spanwise_spacing = movable_props['spanwise_spacing']

        results_dict = {'HQ_results_dict': HQ_results_dict, 'chord_frac': chord_frac, 'span_frac_root': span_frac_root, 'span_frac_tip': span_frac_tip, 'spanwise_spacing': spanwise_spacing, 'Mach_number': Mach_num, 'Altitude_key': Altitude_key, }

        # NOTE (cleanup): the file name always says 'flap_and_flaperon' regardless of
        # n_regions_roll, so results of different layouts at the same position overwrite each other.
        np.save(path_output_history + 'results_dict_flap_and_flaperon_M%i_%s_%ic_start_%i_stop_%i.npy' % (Mach_num*100, Altitude_key, chord_fraction*100, span_fraction_start*100, span_fraction_stop*100), results_dict)

        # --- Specify the outputs ---
        outputs['actuation_effort_roll'] = HQ_summed_hinge_moment

        # Constraints
        outputs['steady_state_roll_rate'] = steady_state_roll_rate
