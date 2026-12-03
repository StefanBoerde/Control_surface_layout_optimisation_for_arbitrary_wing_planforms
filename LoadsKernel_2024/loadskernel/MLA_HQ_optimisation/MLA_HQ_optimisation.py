#
# Created on Wed Oct 23 2024
#
# Copyright (c) 2024 Aerospace Structures and Materials, TU Delft Aerospace Engineering
# Created by Stefan de Boer
# Group De Breuker
#


"""
Optimisation driver for handling qualities (HQ), manoeuvre load alleviation (MLA) and gust load
alleviation (GLA) with arbitrary (morphing) movable control-surface regions in Loads Kernel.

Workflow
--------
The single class :class:`Optimisation` is instantiated by the top-level optimisation scripts in
``MLA_HQ_optimisation/`` with dictionaries describing the movable regions, the DLM mesh, the
analysis settings and the Loads Kernel paths. Its ``run_*`` / ``*_optimisation`` methods then

1. create the Loads Kernel models (``create_LK_model``; unsteady model for roll/gust time
   simulations and a steady model for trim analyses),
2. extract the wing geometry (``get_model_props``) and define the movable regions as B-spline
   control-point grids (``define_movable_regions`` / ``get_movable_regions`` ->
   ``create_movable_regions_dict(_V2)``),
3. determine limit loads, AoA / elevator limits and reference conditions with a baseline analysis
   (``baseline_analysis`` via ``determine_limit_loads``), cached in
   ``<path_output_history>/limits_<job>.npy``,
4. GENERATE code: an OpenMDAO component file is written by copying a template
   (``loadskernel_sim_arbitrary_movable_baseline.py`` and similar, read from
   ``path_output_baseline_class``) line by line and inserting extra lines (inputs per control point,
   hinge-moment / flaperon / monitoring-point outputs, finite-difference partials) whenever a line
   contains one of the marker substrings; plus an ``Optimise_<job>.py`` script containing a
   ``run_Optimisation(...)`` function that builds the ``om.Problem`` (driver, design variables,
   constraints, objective, initial guess),
5. import the generated script dynamically (``importlib.util``) and run it; results are recorded in
   ``<path_output_history>/cases_<problem_name>.sql`` and read back by ``extract_results``.

All string literals written to the generated files, and the marker strings used to detect template
lines, must be kept character-for-character identical (see the template files in
``Movable_Parameterisation/openMDAO_scripts``).

Notes
-----
- The repeated control-point loops of the code generators use the shared helpers
  ``_region_control_points`` and ``_mirrors_previous_region`` (refactoring step 0, see
  ``MERGE_PROPOSAL.md``). Each rewritten loop was checked by executing the old and new version
  on synthetic region layouts; the generated text is identical. Loops whose two branches were not
  identical (or that contain extra statements) were left unchanged.
- The original file was about 29k lines; most methods after ``HQ_optimisation`` are long
  variants of the same generate-and-run procedure for different problem set-ups (steady MLA,
  roll + MLA, gust, combined HQ/GLA/MLA, NASTRAN-based, parallel finite differences, Pareto runs).
- ``determine_limit_loads`` was defined twice in the class; the first (shadowed, never used)
  definition has been removed during cleanup. It additionally clipped a stabiliser limit, which the
  remaining definition does not compute.
- ``run_optimisation`` and ``get_movable_regions`` contain stale call signatures (see the
  ``NOTE (cleanup)`` comments).
"""

## Import necessary packages
import numpy as np

# For generation of the movable regions and running the baseline analysis to get the limit loads
from loadskernel.Movable_Parameterisation.openMDAO_scripts.Create_LK_model import create_LK_model
from loadskernel.Movable_Parameterisation.openMDAO_scripts.Create_baseline_parameters import baseline_analysis
from loadskernel.Movable_Parameterisation.Create_Movable_regions import get_model_props, create_movable_regions_dict, create_movable_regions_dict_V2

import openmdao.api as om

# For importing of packages using arbitrary locations and names (use util to specify the path to the package)
from importlib import util

# File handling (copying history / result files)
import os
import shutil


# TODO: Update function which copies the results to the result directory. This is necessary to allow for the extraction of the results from the optimisation for the HQ and use them in the MLA optimisation

class Optimisation():
    """Set up, generate and run HQ / MLA / GLA control-surface optimisations with Loads Kernel.

    The class stores all user settings (movable-region layout, downwash limits, DLM mesh sizes,
    flight/trim conditions, simulation and optimiser settings, Loads Kernel paths) as attributes in
    ``__init__``. The optimisation methods create the Loads Kernel models, define the movable
    regions (B-spline control points whose values are the design variables, interpreted as
    downwash), generate an OpenMDAO component and optimisation script from templates, import the
    generated script and run it.

    Important attributes
    --------------------
    load_types : ndarray of str
        Load components constrained at the monitoring points (currently Fz, Mx, My).
    wj_lower, wj_upper, wj_upper_flap, wj_lower_flap : float
        Downwash limits of the movable regions (aileron up / down and flap down).
    n_regions_roll, n_regions_MLA, n_regions : int
        Number of movable regions for the roll (HQ) and MLA problems; ``n_regions`` is the active one.
    job_name, problem_name : str
        Loads Kernel job name and OpenMDAO problem name; suffixed per analysis (``_HQ``, ``_MLA`` ...).
    path_* , global_file_location : str
        Loads Kernel input/output, JCL, history, report and generated-class folders.
    CP_names : list of str
        Control-point names of the first movable region (set by ``define_movable_regions``).
    wj_lower_dict, wj_upper_dict : dict
        Per-control-point downwash limits for MLA (set by ``update_downwash_limits``).

    Methods
    -------
    Set-up and helper methods:
        __init__, run_HQ_optimisation, run_MLA_optimisation (any load factor via ``load_factor``
        / ``job_suffix``), run_MLA_optimisation_Nz_25 and run_MLA_optimisation_Nz_m1 (thin
        wrappers), create_model, generate_baseline, run_optimisation, define_movable_regions,
        get_movable_regions, generate_CP_initial_guess, determine_limit_loads, extract_results,
        update_downwash_limits, copy_results.
    Combined HQ + MLA optimisation (merge A):
        HQ_MLA_optimisation (flags ``load_cases``, ``use_nastran``, ``template``; default template
        from _HQ_MLA_template). HQ_MLA_opt_multiple_HQ_conditions_parallel,
        HQ_MLA_opt_NASTRAN_multiple_HQ_conditions_parallel, HQ_MLA_opt_NASTRAN_multiple_HQ_conditions,
        HQ_MLA_opt_NASTRAN_cruise_HQ_conditions and HQ_MLA_GLA_opt_NASTRAN_multiple_HQ_conditions
        are thin wrappers around it.
    Combined HQ + GLA (+ MLA) FIR-downwash optimisation (merge B):
        FIR_downwash_optimisation (flags ``region_sets``, ``parallel``, ``use_nastran``,
        ``MLA_value``, ``template``; default template from _FIR_template).
        HQ_GLA_downwash_optimisation, HQ_GLA_downwash_optimisation_parallel,
        HQ_GLA_NASTRAN_downwash_optimisation, HQ_GLA_MLA_downwash_optimisation_parallel and
        HQ_GLA_MLA_downwash_optimisation_pareto_parallel are thin wrappers around it.
    Shared code-generation helpers:
        _region_control_points : yields (cp_index, cp_name) for the independent control points
            of one region (chordwise morphing or one per spanwise station).
        _mirrors_previous_region : True if a region mirrors the previous one (symmetric /
            flaperon / anti-symmetric roll pair) so no code is generated for it.
    Roll-performance optimisation:
        HQ_optimisation (roll-performance optimisation with hinge-moment objective).
    Steady (trim) downwash optimisation (merge C):
        steady_downwash_optimisation (flags ``case`` = 'roll' / 'MLA' / 'roll_MLA', ``parallel``,
        ``template``; default template from _steady_template). Steady_downwash_optimisation,
        MLA_optimisation, Steady_downwash_optimisation_Roll_MLA and
        Steady_roll_downwash_optimisation_parallel are thin wrappers around it.
    Further generate-and-run optimisation methods (later in the file):
        Gust_downwash_optimisation : GLA optimisation with FIR-filter control laws.
        Steady_downwash_optimisation_Roll_MLA_parallel : roll + MLA, parallel finite differences.
        GLA_downwash_optimisation_parallel : GLA-only optimisation on given GLA movable regions.
    """
    def __init__(self, n_monpnt_per_wing, movable_props, DLM_panels, analysis_props, LK_params, flap_ail):
        """Store all optimisation, model and Loads Kernel settings as attributes.

        Optional dictionary entries are read inside ``try/except`` blocks and fall back to default
        values when missing. No files are read or written.

        Parameters
        ----------
        n_monpnt_per_wing : int
            Number of monitoring points per wing half (the wing-root point has index
            ``n_monpnt_per_wing`` on the right wing and ``n_monpnt_per_wing - 1`` on the left).
        movable_props : dict
            Movable-region settings: span/chord fractions, B-spline orders and sample size, number of
            regions (``n_regions_roll``, ``n_regions_MLA``), downwash limits (``wj_lower``,
            ``wj_upper``, ``wj_upper_flap``), hinge-moment limits and optional entries (split
            movables, LE movables, FIR-filter limits, rate limits, time delays, ...).
        DLM_panels : sequence of int (6,)
            [spanwise wing panels per half, chordwise wing panels, spanwise HTP, chordwise HTP,
            spanwise VTP, chordwise VTP].
        analysis_props : dict
            Analysis settings: manoeuvre, load factors, Mach numbers / altitude keys (trajectory
            point, cruise, approach), mass key, trim rates, gust / turbulence / simulation settings,
            dynamic downwash keys, optimiser driver/name, scaling and roll-rate constraint.
        LK_params : dict
            Loads Kernel job name and paths (input, output, JCL, history, reports, destination,
            baseline class templates, generated class output, global file location) and the
            OpenMDAO problem name.
        flap_ail : bool
            Region order in the 4-region symmetric case: True = (flap, flap, ail, ail),
            False = (ail, ail, flap, flap).

        Returns
        -------
        None
        """

        # TODO: Create all the different initialisation variables (which are used as self. variables) in the other functions

        # Types of loads to be considered at the monitoring points
        # Alternative: load_types = np.array(['Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz'])
        load_types = np.array(['Fz', 'Mx', 'My'])
        self.load_types = load_types

        # Specify what the order is of the movable regions in the symmetric case (flap, flap, ail, ail) or (ail, ail, flap, flap)
        self.flap_ail = flap_ail

        # AoA and Command eta upper limits (max. limits, if the limit loads determination has a lower value, that value is used)
        # Limited during all (HQ, MLA, GLA) optimisations
        try:
            self.AoA_upper_limit = analysis_props['AoA_upper_limit']
            self.eta_upper_limit = analysis_props['eta_upper_limit']
        except Exception:
            self.AoA_upper_limit = 10.0
            self.eta_upper_limit = 15.0

        try:
            self.stabiliser_upper_limit = analysis_props['stabiliser_upper_limit']
        except Exception:
            self.stabiliser_upper_limit = 15.0

        # Upper and lower limits of allowable fractions of the downwash applied to the movable regions
        self.alpha_lower = -1
        self.alpha_upper = 1
        self.beta_upper = 1

        self.fir_coef_initial_guess = 0 # initial guess for the FIR filter coefficients

        self.cp_initial = 1.0  # initial guess for the control points (for the rolling movables (ailerons))

        # Are we interested in HQ or MLA
        try:
            self.HQ_MLA_question = analysis_props['HQ_MLA_question']
        except Exception:
            self.HQ_MLA_question = True

        print('HQ_MLA_question:', self.HQ_MLA_question)

        # For extracting of number of processes available for parallel finite difference
        try:
            self.num_par_fd = analysis_props['num_par_fd']
        except Exception:
            self.num_par_fd = 1

        # For determining number of models for parallel finite difference
        self.multiple_models_steady = False
        self.multiple_models_unsteady = False

        # Determine if we need to create the unsteady model
        self.unsteady_model = True

        ## Movable properties and boundaries
        self.span_fraction_tip =  movable_props['span_fraction_tip']
        self.span_fraction_root =  movable_props['span_fraction_root']
        self.chord_fraction =  movable_props['chord_fraction']
        self.fixed_spanwise_positions =  movable_props['fixed_spanwise_positions']
        self.n_spanwise_positions_user =  movable_props['n_spanwise_positions_user']
        self.spanwise_spacing =  movable_props['spanwise_spacing']
        self.n_chordwise_positions =  movable_props['n_chordwise_positions']
        self.sample_size =  movable_props['sample_size']
        self.polyOrderX =  movable_props['polyOrderX']
        self.polyOrderY =  movable_props['polyOrderY']
        self.chordwise_morphing =  movable_props['chordwise_morphing']
        # For specifying if we can describe the movable region using 4 corner points (False) or if we need to use the DLM mesh points (True)
        try:
            self.arbit_wing = movable_props['arbit_wing']
        except Exception:
            self.arbit_wing = False

        try:
            self.n_spanwise_panels_outboard = movable_props['n_spanwise_panels_outboard']
            self.n_chordwise_panels_outboard = movable_props['n_chordwise_panels_outboard']
            self.n_spanwise_panels_inboard = movable_props['n_spanwise_panels_inboard']
            self.n_chordwise_panels_inboard = movable_props['n_chordwise_panels_inboard']
        except Exception:
            self.n_spanwise_panels_outboard = None
            self.n_chordwise_panels_outboard = None
            self.n_spanwise_panels_inboard = None
            self.n_chordwise_panels_inboard = None

        try:
            self.use_elevator = movable_props['use_elevator']
        except Exception:
            self.use_elevator = True

        # Upper and lower limits of the FIR filter coefficients
        try:
            self.lower_FIR_coef = movable_props['lower_FIR_coef']
            self.upper_FIR_coef = movable_props['upper_FIR_coef']
        except Exception:
            self.lower_FIR_coef = -1
            self.upper_FIR_coef = 1

        ## Rate limits on HTP and movables
        try:
            self.max_command_rate_xi_delta = movable_props['max_command_rate_xi_delta']
            self.max_command_rate_eta_delta = movable_props['max_command_rate_eta_delta']
            self.max_control_point_rate = movable_props['max_control_point_rate']
        except Exception:
            self.max_command_rate_xi_delta = np.nan
            self.max_command_rate_eta_delta = np.nan
            self.max_control_point_rate = np.nan

        ## Controller time delays
        try:
            self.elev_time_delay = movable_props['elev_time_delay']
            self.downwash_time_delay = movable_props['downwash_time_delay']
        except Exception:
            self.elev_time_delay = None
            self.downwash_time_delay = None

        try:
            # Split movable regions informations
            self.split_movables = movable_props['split_movables']
            # HQ information. We can consider overlapping surfaces, as we trim in steady state and perform the roll in an unsteady analysis
            self.start_pos_HQ = movable_props['start_pos_HQ']
            self.stop_pos_HQ = movable_props['stop_pos_HQ']
            self.movable_type_HQ = movable_props['movable_type_HQ']
            self.rigid_list_HQ = movable_props['rigid_list_HQ']
            self.chordwise_morphing_HQ = movable_props['chordwise_morphing_HQ']

            # MLA information. For MLA we do not consider overlapping surfaces, as the analysis is based on the steady state (trimmed) condition
            self.start_pos_MLA = movable_props['start_pos_MLA']
            self.stop_pos_MLA = movable_props['stop_pos_MLA']
            self.movable_type_MLA = movable_props['movable_type_MLA']
            self.rigid_list_MLA = movable_props['rigid_list_MLA']
            self.chordwise_morphing_MLA = movable_props['chordwise_morphing_MLA']
        except Exception:
            self.split_movables = False

        try:
            self.LE_movables = movable_props['LE_movables']
            self.LE_movable_chord_fraction = movable_props['LE_movable_chord_fraction']
        except Exception:
            self.LE_movables = False

        try:
            self.discrete_movable_regions = movable_props['discrete_movable_regions']
        except Exception:
            self.discrete_movable_regions = None

        # For telling loadskernel which equations to use
        self.dynamic_downwash_key_roll = analysis_props['dynamic_downwash_key_roll'] # dynamic_downwash_key = 'Optimise_downwash_roll_approach'
        self.dynamic_downwash_key_MLA = analysis_props['dynamic_downwash_key_MLA'] # dynamic_downwash_key = 'Optimise_downwash_steady'
        self.avail_control_points = ''

        ## Movable downwash limits
        self.wj_lower = movable_props['wj_lower']
        self.wj_upper = movable_props['wj_upper']
        self.wj_upper_flap = movable_props['wj_upper_flap']
        try:
            self.wj_lower_flap = movable_props['wj_lower_flap']
        except Exception:
            self.wj_lower_flap = 0

        # Specify bounds of optimisation. Use the downwash limits as bounds for the optimisation
        self.lower_downwash = self.wj_lower*1.0
        self.upper_downwash = self.wj_upper*1.0

        self.upper_downwash_flap = self.wj_upper_flap*1.0

        # Number of movable regions
        self.n_regions_roll = movable_props['n_regions_roll']
        self.n_regions_MLA = movable_props['n_regions_MLA']

        # Constraint on hinge moment
        self.lower_hinge_moment = movable_props['lower_hinge_moment']
        self.upper_hinge_moment = movable_props['upper_hinge_moment']

        # Flaperon deflection limits: lower = wj_lower, upper = wj_upper_flap

        # Number of monitoring points per wing
        self.n_monpnt_per_wing = n_monpnt_per_wing

        ## DLM mesh properties
        self.n_spanwise_panels = DLM_panels[0]*2 # For each wing half. Multiply by 2 to get the total number of panels on the wing
        self.n_chordwise_panels = DLM_panels[1]
        self.n_wing_panels = self.n_spanwise_panels*self.n_chordwise_panels # number of panels on wing
        self.n_spanwise_panels_HTP = DLM_panels[2]
        self.n_chordwise_panels_HTP = DLM_panels[3]
        self.n_spanwise_panels_VTP = DLM_panels[4]
        self.n_chordwise_panels_VTP = DLM_panels[5]

        ## Analysis properties
        # Trim analysis properties
        self.manoeuvre = analysis_props['manoeuvre']
        self.load_factor_MLA = analysis_props['load_factor_MLA'] # Load factor for the MLA optimisation --> based on trajectory point and load envelope
        self.load_factor_roll = 1 # roll is always at 1g

        self.Mach_number = analysis_props['Mach_number'] #--> Trajectory point
        self.Altitude_key = analysis_props['Altitude_key'] #--> Trajectory point

        # Cruise properties, used for the limit loads analysis
        self.Mach_number_cruise = analysis_props['Mach_number_cruise'] # Mach number at cruise --> Limit loads analysis
        self.altitude_FL_cruise = analysis_props['Altitude_FL_cruise'] # Altitude at cruise --> Limit loads analysis

        try:
            self.Mach_number_approach = analysis_props['Mach_number_approach']
            self.Altitude_key_approach = analysis_props['Altitude_key_approach']
        except Exception:
            self.Mach_number_approach = 0.2
            self.Altitude_key_approach = 'FL000'

        self.Mass_key = analysis_props['Mass_key']
        # Trim analysis properties --> We assume them all to be zero as we always start at steady level flight
        self.roll_rate = analysis_props['roll_rate']
        self.pitch_rate = analysis_props['pitch_rate']
        self.yaw_rate = analysis_props['yaw_rate']
        self.roll_acceleration = analysis_props['roll_acceleration']
        self.pitch_acceleration = analysis_props['pitch_acceleration']
        self.yaw_acceleration = analysis_props['yaw_acceleration']

        ## GLA analysis properties in the trim initialisation
        try:
            self.roll_rate_GLA = analysis_props['roll_rate_GLA']
            self.pitch_rate_GLA = analysis_props['pitch_rate_GLA']
            self.yaw_rate_GLA = analysis_props['yaw_rate_GLA']
            self.roll_acceleration_GLA = analysis_props['roll_acceleration_GLA']
            self.pitch_acceleration_GLA = analysis_props['pitch_acceleration_GLA']
            self.yaw_acceleration_GLA = analysis_props['yaw_acceleration_GLA']
        except Exception:
            self.roll_rate_GLA = None
            self.pitch_rate_GLA = None
            self.yaw_rate_GLA = None
            self.roll_acceleration_GLA = None
            self.pitch_acceleration_GLA = None
            self.yaw_acceleration_GLA = None

        self.baseline_file = analysis_props['baseline_file']

        # Optimiser properties
        self.optimiser_driver = analysis_props['optimiser_driver']
        self.optimiser_name = analysis_props['optimiser_name']

        # Scaling properties
        self.hinge_moment_scaling_factor = analysis_props['hinge_moment_scaling_factor']

        ## Roll rate constraint
        self.lower_steady_state_roll_rate = analysis_props['lower_steady_state_roll_rate']

        # Simulation properties
        self.dt = analysis_props['dt']
        self.dt_integration = analysis_props['dt_integration'] # Time step used for the integration of the equations of motion in LoadsKernel
        self.t_final = analysis_props['t_final']
        self.gust = analysis_props['gust']
        self.gust_gradient = analysis_props['gust_gradient']
        self.gust_orientation = analysis_props['gust_orientation']
        self.gust_para = analysis_props['gust_para']
        self.turbulence = analysis_props['turbulence']
        self.limit_turbulence = analysis_props['limit_turbulence']
        self.cs_signal = analysis_props['cs_signal']
        self.controller = analysis_props['controller']
        self.landinggear = analysis_props['landinggear']
        self.derivatives = analysis_props['derivatives']
        self.flutter = analysis_props['flutter']
        self.flutter_para = analysis_props['flutter_para']

        self.anti_symmetric_roll = True  # always anti-symmetric roll (not read from analysis_props)

        ## Properties necessary to run LoadsKernel
        self.job_name = LK_params['job_name']
        self.path_input = LK_params['path_input']
        self.path_output = LK_params['path_output']
        self.path_input_JCL = LK_params['path_input_JCL']
        self.path_output_history = LK_params['path_output_history']
        self.path_destination = LK_params['path_destination']
        self.reports_folder = LK_params['reports_folder']
        self.destination_folder = LK_params['destination_folder']
        self.path_output_baseline_class = LK_params['path_output_baseline_class']
        self.path_output_new_baseline_class = LK_params['path_output_new_baseline_class']
        self.global_file_location = LK_params['global_file_location']

        self.problem_name_0 = LK_params['problem_name']

        # For passing of the unsteady and steady job names after creation of models
        self.job_name_unsteady = 'test_unsteady'
        self.job_name_steady = 'test_steady'

        # Only run the main inside LoadsKernel. The pre and post are not necessary for the optimisation
        self.pre = False
        self.main = True
        self.post = False

    def run_HQ_optimisation(self, constrained_cps):
        """Run the handling-qualities (roll performance) optimisation and extract its results.

        Appends ``_HQ`` to ``self.job_name`` and ``self.problem_name``, selects the roll settings
        (``n_regions_roll``, 1 g load factor, roll dynamic downwash key) with the summed hinge
        moment as objective, calls :meth:`HQ_optimisation` and reads the final case from the
        recorder file with :meth:`extract_results`.

        Parameters
        ----------
        constrained_cps : array_like of int
            Indices of aileron control points (left wing, tip to root) that are fixed to zero.

        Returns
        -------
        CP_results_dict_HQ : dict
            Final design-variable values per control point.
        flaperon_single_iter : dict
            Final flaperon-constraint outputs per control-point letter key.
        new_flaperon_key_lst : list of str
            Keys present in ``flaperon_single_iter``.
        objective_value : float
            Final objective value.
        HQ_summed_hinge_moment : float
            Final summed hinge moment.
        steady_state_roll_rate_HQ : float or None
            Final steady-state roll rate.
        AoA_HQ, command_eta_HQ : float or None
            Final trim angle of attack and elevator command.
        """
        # Update job name to specify which analysis is being run'
        self.job_name_old = self.job_name
        self.job_name = self.job_name_old + '_HQ'

        self.problem_name = self.problem_name_0 + '_HQ'

        # Specify the number of movable regions
        self.n_regions = self.n_regions_roll

        # Specify objective function (handling qualities) (where we want to minimise the actuation effort)
        self.objective = 'summed_hinge_moment'

        # Specify the load factor
        self.load_factor = self.load_factor_roll
        # Specify the dynamic downwash key
        self.dynamic_downwash_key = self.dynamic_downwash_key_roll
        # Run the HQ optimisation with constraints
        self.HQ_optimisation(constrained_cps)

        print('HQ optimisation completed')

        # Extract HQ results
        CP_results_dict_HQ, flaperon_single_iter, new_flaperon_key_lst, objective_value, HQ_summed_hinge_moment, steady_state_roll_rate_HQ, AoA_HQ, command_eta_HQ = self.extract_results(self.problem_name)

        # The names of the control points are saved in the flaperon_single_iter dictionary, together with the results associated with the flaperon. These names are used to update the downwash limits for the MLA optimisation

        return CP_results_dict_HQ, flaperon_single_iter, new_flaperon_key_lst, objective_value, HQ_summed_hinge_moment, steady_state_roll_rate_HQ, AoA_HQ, command_eta_HQ

    def run_MLA_optimisation(self, epsilon, flaperon_single_iter, objective, constrained_cps,
                             load_factor=None, job_suffix='_MLA'):
        """Run the manoeuvre load alleviation (MLA) optimisation at a given load factor.

        Appends ``job_suffix`` to the job and problem names, selects the MLA settings (number of
        regions, objective, constrained control points, load factor, MLA downwash key), calls
        ``self.MLA_optimisation(epsilon, flaperon_single_iter)`` and extracts the final results
        of the problem from its recorder file.

        This method replaces the former near-identical ``run_MLA_optimisation``,
        ``run_MLA_optimisation_Nz_25`` and ``run_MLA_optimisation_Nz_m1``, which only differed in
        the load factor and job suffix (the last two are kept as thin wrappers).

        Parameters
        ----------
        epsilon : float
            Passed through to ``MLA_optimisation`` (dummy value in current use).
        flaperon_single_iter : dict
            Flaperon results of the HQ optimisation (see :meth:`run_HQ_optimisation`).
        objective : str
            Name of the OpenMDAO output used as objective.
        constrained_cps : array_like of int
            Control-point indices fixed to zero (stored in ``self.constrained_cps``).
        load_factor : float or None, optional
            Manoeuvre load factor. None (default) uses ``self.load_factor_MLA``; 2.5 gives the
            pull-up and -1 the push-over case.
        job_suffix : str, optional
            Suffix appended to ``self.job_name`` and ``self.problem_name_0`` (default ``'_MLA'``),
            which determines the names of the result files and folders.

        Returns
        -------
        CP_results_dict_MLA, flaperon_single_iter_MLA, new_flaperon_key_lst_MLA : dict, dict, list
            Final design variables and flaperon outputs (see :meth:`extract_results`).
        objective_value : float
            Final objective value.
        MLA_summed_hinge_moment : float
            Final summed hinge moment.
        AoA, command_eta : float or None
            Final trim angle of attack and elevator command.

        Notes
        -----
        The former ``run_MLA_optimisation`` unpacked only 6 of the 8 values returned by
        ``extract_results`` (a ValueError) and returned 5 values; it now behaves like the
        ``_Nz_25`` / ``_Nz_m1`` variants and returns 7 values.
        """
        # Specify number of movable regions
        self.n_regions = self.n_regions_MLA

        # Specify objective function (manoeuvre load alleviation)
        self.objective = objective
        # Update job name to specify which analysis is being run
        self.job_name_old = self.job_name
        self.job_name = self.job_name_old + job_suffix
        self.problem_name = self.problem_name_0 + job_suffix
        self.constrained_cps = constrained_cps

        # Specify the load factor
        self.load_factor = self.load_factor_MLA if load_factor is None else load_factor
        # Specify the dynamic downwash key
        self.dynamic_downwash_key = self.dynamic_downwash_key_MLA
        # Run the MLA optimisation with constraints
        self.MLA_optimisation(epsilon, flaperon_single_iter)

        print('MLA optimisation completed')

        # Extract MLA results
        CP_results_dict_MLA, flaperon_single_iter_MLA, new_flaperon_key_lst_MLA, objective_value, MLA_summed_hinge_moment, _, AoA, command_eta = self.extract_results(self.problem_name)

        return CP_results_dict_MLA, flaperon_single_iter_MLA, new_flaperon_key_lst_MLA, objective_value, MLA_summed_hinge_moment, AoA, command_eta

    def run_MLA_optimisation_Nz_25(self, epsilon, flaperon_single_iter, objective, constrained_cps):
        """Run the MLA optimisation for a 2.5 g pull-up (wrapper, kept for existing scripts).

        Equivalent to ``run_MLA_optimisation(..., load_factor=2.5, job_suffix='_MLA_Nz_25')``;
        see :meth:`run_MLA_optimisation` for parameters and return values.
        """
        return self.run_MLA_optimisation(epsilon, flaperon_single_iter, objective, constrained_cps,
                                         load_factor=2.5, job_suffix='_MLA_Nz_25')

    def run_MLA_optimisation_Nz_m1(self, epsilon, flaperon_single_iter, objective, constrained_cps):
        """Run the MLA optimisation for a -1 g push-over (wrapper, kept for existing scripts).

        Equivalent to ``run_MLA_optimisation(..., load_factor=-1, job_suffix='_MLA_Nz_m1')``;
        see :meth:`run_MLA_optimisation` for parameters and return values.
        """
        return self.run_MLA_optimisation(epsilon, flaperon_single_iter, objective, constrained_cps,
                                         load_factor=-1, job_suffix='_MLA_Nz_m1')

    # Model creation
    def create_model(self):
        """Create the Loads Kernel model(s) used by the optimisation.

        Builds the Loads Kernel parameter dictionary and calls ``create_LK_model`` for the unsteady
        model (JCL ``'unsteady_' + baseline_file``, only if ``self.unsteady_model``) and for the
        steady trim model (``baseline_file``). The trim job gets the suffix ``_trim`` only when
        ``self.multiple_models_unsteady`` is True. Sets ``self.job_name_unsteady`` and
        ``self.job_name_steady``.

        Returns
        -------
        LK_params : dict
            Loads Kernel settings including ``job_name_unsteady`` and ``job_name_steady``.
        """
        print('Creating model')
        # LoadsKernel run settings (i.e., which parts of the code to run)
        # During the optimisation only main is run
        pre=False
        main=True
        post=False
        test=False
        LK_params = {'job_name': self.job_name,
                    'path_input': self.path_input,
                    'path_output': self.path_output,
                    'path_input_JCL': self.path_input_JCL,
                    'num_par_fd': self.num_par_fd,
                    'pre': pre,
                    'main': main,
                    'post': post,
                    'test': test,
                    'path_output_history': self.path_output_history,
                    'path_destination': self.path_destination,
                    'reports_folder': self.reports_folder,
                    'destination_folder': self.destination_folder,
                    'job_name_report': self.job_name,
                    'path_output_baseline_class': self.path_output_baseline_class,
                    'path_output_new_baseline_class': self.path_output_new_baseline_class,
                    'Ma_analysis': self.Mach_number,
                    }

        # Set baseline JCL files which are used to generate the models
        baseline_file_steady = self.baseline_file

        if self.unsteady_model:
            # Only create unsteady model when we want to run an unsteady analysis (HQ or gust)
            baseline_file = 'unsteady_' + self.baseline_file

            LK_params['unsteady'] = self.multiple_models_unsteady
            ## Step 1: Create the model (by running pre=True in LoadsKernel) --> Create unsteady model
            # First a trim analysis is performed, after which the time simulation is performed (done automatically by LoadsKernel in the time simulation), as the AoA, Cl, Cd, ... all come from the trim analysis a separate trim analysis is not needed
            # The separate trim analysis is only needed to perform a trimmed steady-state roll analysis. In this case we are interested in the steady-state roll rate which can be achieved from a trimmed level flight state
            create_LK_model(LK_params, baseline_file)
            LK_params['unsteady'] = False

        # Create steady model used for trim analysis to find trimmed roll
        job_name_sim = LK_params['job_name']
        # Job name used in trim analysis
        if self.multiple_models_unsteady:
            job_name_trim = job_name_sim + '_trim'
        else:
            job_name_trim = job_name_sim

        LK_params['job_name'] = job_name_trim
        LK_params['unsteady'] = self.multiple_models_steady
        create_LK_model(LK_params, baseline_file_steady)
        LK_params['unsteady'] = False

        # Reset everything to simulate the unsteady model
        LK_params['job_name'] = job_name_sim
        LK_params['Ma_analysis'] = self.Mach_number

        LK_params['job_name_unsteady'] = job_name_sim
        LK_params['job_name_steady'] = job_name_trim

        # For passing of the unsteady and steady job names after creation of models
        self.job_name_unsteady = job_name_sim
        self.job_name_steady = job_name_trim

        print('Model created')

        return LK_params

    # Generate baseline properties
    def generate_baseline(self, LK_params):
        """Collect analysis settings, baseline parameters and the movable regions.

        Builds the ``analysis_params`` dictionary, the ``baseline_params`` dictionary (downwash
        limits, HQ switch, scaling, monitoring-point names from ``<path_input>/monpnt_name_lst.npy``
        without the two wing-tip points), selects the unsteady (HQ) or steady (MLA) job, extracts the
        model geometry with ``get_model_props`` and defines the movable regions.

        Parameters
        ----------
        LK_params : dict
            Loads Kernel settings returned by :meth:`create_model` (``job_name`` is updated in place).

        Returns
        -------
        model_props : dict
            Model geometry (LE/TE coordinates, panel information, ...).
        movable_regions : dict
            Movable-region definitions (see :meth:`define_movable_regions`).
        n_spanwise_DLM_movable_panels : int
            Number of spanwise DLM panels within the movable regions (per wing half).
        baseline_params : dict
            Baseline parameters for the OpenMDAO component.
        analysis_params : dict
            Analysis settings including ``model_props``.
        """
        ## Dictionary containing all analysis settings
        analysis_params = {
                        'n_spanwise_panels': self.n_spanwise_panels,
                        'n_chordwise_panels': self.n_chordwise_panels,
                        'manoeuvre': self.manoeuvre,
                        'load_factor': self.load_factor,
                        'Mach_number': self.Mach_number,
                        'Mach_number_cruise': self.Mach_number_cruise,
                        'Altitude_key': self.Altitude_key,
                        'Altitude_FL_cruise': self.altitude_FL_cruise,
                        'Mass_key': self.Mass_key,
                        'roll_rate': self.roll_rate,
                        'pitch_rate': self.pitch_rate,
                        'yaw_rate': self.yaw_rate,
                        'roll_acceleration': self.roll_acceleration,
                        'pitch_acceleration': self.pitch_acceleration,
                        'yaw_acceleration': self.yaw_acceleration,
                        'dynamic_downwash_key': self.dynamic_downwash_key,
                        'avail_control_points': self.avail_control_points,
                        'n_wing_panels': self.n_wing_panels,
                        'dt': self.dt,
                        'dt_integration': self.dt_integration,
                        't_final': self.t_final,
                        'gust': self.gust,
                        'gust_gradient': self.gust_gradient,
                        'gust_orientation': self.gust_orientation,
                        'gust_para': self.gust_para,
                        'turbulence': self.turbulence,
                        'limit_turbulence': self.limit_turbulence,
                        'cs_signal': self.cs_signal,
                        'controller': self.controller,
                        'landinggear': self.landinggear,
                        'derivatives': self.derivatives,
                        'flutter': self.flutter,
                        'flutter_para': self.flutter_para,
                        }
        ## Step 2: Collect baseline parameters
        baseline_params = {}
        baseline_params['wj_upper'] = self.wj_upper
        baseline_params['wj_lower'] = self.wj_lower
        baseline_params['wj_upper_flap'] = self.wj_upper_flap
        baseline_params['HQ'] = self.HQ_MLA_question # Specify that the HQ (True) or MLA (False) analysis is being run

        baseline_params['hinge_moment_scaling_factor'] = self.hinge_moment_scaling_factor
        baseline_params['anti_symmetric_roll'] = self.anti_symmetric_roll

        print('Baseline parameters found')

        # Switch to determine type of analysis which is being run
        job_name_sim = LK_params['job_name_unsteady']
        job_name_trim = LK_params['job_name_steady']

        print('Job names: ', job_name_sim, job_name_trim)
        HQ = baseline_params['HQ']
        print(HQ)
        if HQ:
            LK_params['job_name'] = job_name_sim

        else:
            LK_params['job_name'] = job_name_trim

        job_name = LK_params['job_name']
        print('Job name: ', job_name, ' dt_integration', self.dt_integration)
        ## Step 3: Create the movable regions

        # Extract the model properties
        model_props = get_model_props(job_name, self.path_output, self.n_spanwise_panels, self.n_chordwise_panels, self.n_spanwise_panels_VTP, self.n_chordwise_panels_VTP, self.n_spanwise_panels_HTP, self.n_chordwise_panels_HTP, self.n_spanwise_panels_outboard, self.n_chordwise_panels_outboard, self.n_spanwise_panels_inboard, self.n_chordwise_panels_inboard)
        model_props['arbit_wing'] = self.arbit_wing
        analysis_params['model_props'] = model_props
        print('Model properties extracted')

        movable_regions, n_spanwise_DLM_movable_panels = self.define_movable_regions(model_props, baseline_params)
        print('Movable regions created')

        # Read the monitoring points names from the monpnt_name_lst.npy file inside the input folder
        monpnt_name_lst = np.load(self.path_input + 'monpnt_name_lst.npy', allow_pickle=True)

        # Remove first and last entry in the monpnt_name_lst. These are the names of the wingtip monitoring points, where the forces and moments are zero
        monpnt_name_lst = monpnt_name_lst[1:-1]

        # Add the monitoring points names to the baseline_params
        baseline_params['monpnt_name_lst'] = monpnt_name_lst
        baseline_params['n_monpnt_per_wing'] = self.n_monpnt_per_wing

        return model_props, movable_regions, n_spanwise_DLM_movable_panels, baseline_params, analysis_params

    def run_optimisation(self):
        """Run the HQ optimisation followed by the MLA optimisation and save both result sets.

        Results are saved to ``<path_output_history>/<job>_HQ_results.npy`` and
        ``<job>_MLA_results.npy``.

        Returns
        -------
        total_objective_value : float
            Sum of the HQ and MLA objective values.
        HQ_results_dict, MLA_results_dict : dict
            Saved result dictionaries.
        """
        # 1) Run the handling qualities optimisation
        # NOTE (cleanup): stale call - run_HQ_optimisation requires constrained_cps and returns 8 values
        #   (6 are unpacked here); run_MLA_optimisation below also requires constrained_cps and returns
        #   5 values (6 unpacked). This method fails as written and appears to be unused.
        CP_results_dict_HQ, flaperon_single_iter, new_flaperon_key_lst, HQ_objective_value, HQ_summed_hinge_moment, steady_state_roll_rate_HQ = self.run_HQ_optimisation()

        job_name = self.job_name

        # 2) Save the HQ results
        HQ_results_dict = {'CP_results_dict_HQ': CP_results_dict_HQ, 'flaperon_single_iter': flaperon_single_iter, 'new_flaperon_key_lst': new_flaperon_key_lst, 'HQ_objective_value': HQ_objective_value}
        np.save(self.path_output_history + '%s_HQ_results.npy' %job_name, HQ_results_dict)

        # 3) Run the manoeuvre load alleviation optimisation
        epsilon = 1 # Currently not using, but we need a dummy value
        objective = 'Coupled_objective_MLA' # Summed hinge moment and root bending moment of the right wing summed together. Both parameters are normalised and summed to get the objective function

        CP_results_dict_MLA, flaperon_single_iter_MLA, new_flaperon_key_lst_MLA, MLA_objective_value, MLA_summed_hinge_moment, steady_state_roll_rate = self.run_MLA_optimisation(epsilon, flaperon_single_iter, objective)

        # 4) Save the MLA results
        MLA_results_dict = {'CP_results_dict_MLA': CP_results_dict_MLA, 'flaperon_single_iter_MLA': flaperon_single_iter_MLA, 'new_flaperon_key_lst_MLA': new_flaperon_key_lst_MLA, 'MLA_objective_value': MLA_objective_value}
        np.save(self.path_output_history + '%s_MLA_results.npy' %job_name, MLA_results_dict)

        # 5) Sum objective values to get the total objective value
        total_objective_value = HQ_objective_value + MLA_objective_value

        return total_objective_value, HQ_results_dict, MLA_results_dict

    ## Helper functions used in the optimisation functions
    def define_movable_regions(self, model_props, baseline_params):
        """Define the movable regions (B-spline control-point grids) on the wing.

        Uses the wing LE/TE from ``model_props`` and the span/chord fractions in ``self`` to build the
        corner points (P1..P4, NASTRAN convention) of the aileron/roll regions and the inboard flap
        regions, or (``arbit_wing``) the DLM-based LE/TE lines of the movable regions. Depending on
        ``self.n_regions`` it sets up:

        - 2 regions: one per wing half; anti-symmetric roll regions for HQ, symmetric for MLA,
        - 4 regions: overlapping flaperon (symmetric) and roll (anti-symmetric) regions, order set by
          ``self.flap_ail``,
        - LE movables on an arbitrary wing: 8 regions (also sets ``self.n_regions = 8``),
        - 6 regions: inboard flap plus outboard flaperon (flap + aileron) regions.

        The regions are created with ``create_movable_regions_dict`` (corner points) or
        ``create_movable_regions_dict_V2`` (DLM LE/TE lines). Sets ``self.CP_names`` to the control
        points of ``'Region_0'``.

        Parameters
        ----------
        model_props : dict
            Model geometry from ``get_model_props`` (``LE_left``, ``LE_right``, ``TE_left``,
            ``TE_right`` arrays of shape (n, 3), ...).
        baseline_params : dict
            Baseline parameters; ``baseline_params['HQ']`` selects anti-symmetric (HQ) or symmetric
            (MLA) regions in the 2-region case.

        Returns
        -------
        movable_regions : dict
            ``'Region_<i>'`` entries plus the number of spanwise DLM movable panels.
        n_spanwise_DLM_movable_panels : int
            Number of spanwise DLM panels associated with the movable regions.
        """

        ## Movable regions properties
        # Get positions of LE and TE of the wing
        LE_left = model_props['LE_left']
        LE_right = model_props['LE_right']
        TE_left = model_props['TE_left']
        TE_right = model_props['TE_right']

        x_LE_left = LE_left[:, 0]
        y_LE_left = LE_left[:, 1]

        x_TE_left = TE_left[:, 0]
        y_TE_left = TE_left[:, 1]

        x_LE_right = LE_right[:, 0]
        y_LE_right = LE_right[:, 1]

        x_TE_right = TE_right[:, 0]
        y_TE_right = TE_right[:, 1]

        print('Spanwise positions: ', y_LE_right)

        # Get movable boundaries
        right_tip = np.max(y_LE_right)
        # Spanwise positions
        right_movable_tip = self.span_fraction_tip*right_tip
        right_movable_root = self.span_fraction_root*right_tip

        # Movable boundary of flap. The flap is placed at the root of the wing and continuous till the root of the aileron/movable
        right_movable_root_flap = 0.0*right_tip

        # Spanwise index of the tip and root of the movable region
        right_tip_idx = np.where(y_LE_right <= right_movable_tip)[0][-1]
        right_root_idx = np.where(y_LE_right >= right_movable_root)[0][0]
        right_flap_root_idx = np.where(y_LE_right >= right_movable_root_flap)[0][0]

        # Spanwise positions
        y_right_tip = y_LE_right[right_tip_idx]
        y_right_root = y_LE_right[right_root_idx]
        y_flap_right_root = y_LE_right[right_flap_root_idx]

        print('y_right_tip: ', y_right_tip)
        print('y_right_root: ', y_right_root)

        # Chord at tip and root
        right_tip_chord = x_TE_right[right_tip_idx] - x_LE_right[right_tip_idx]
        right_root_chord = x_TE_right[right_root_idx] - x_LE_right[right_root_idx]
        right_flap_root_chord = x_TE_right[right_flap_root_idx] - x_LE_right[right_flap_root_idx]

        # Chordwise positions
        x_right_tip = x_LE_right[right_tip_idx] + (1-self.chord_fraction)*right_tip_chord
        x_right_root = x_LE_right[right_root_idx] + (1-self.chord_fraction)*right_root_chord
        x_flap_right_root = x_LE_right[right_flap_root_idx] + (1-self.chord_fraction)*right_flap_root_chord

        # Offset scaling factor. Factor is applied to make sure that the movable region is not placed at the TE of the wing but slightly further in streamwise direction to make sure all panels are included in the movable region
        # and one is not missed because of the TE of the movable region (linear relation between P2 and P3)
        offset_scaling = 1.1

        # Right wing
        P1_right = np.array([x_right_root, y_right_root])
        P2_right = np.array([offset_scaling*x_TE_right[right_root_idx], y_right_root])

        P3_right = np.array([offset_scaling*x_TE_right[right_tip_idx], y_right_tip])
        P4_right = np.array([x_right_tip, y_right_tip])

        # Left wing
        # Use information obtained from the right wing to get the left wing movable region --> This is possible as the wing and corresponding movable regions are symmetric
        P4_left = np.array([x_right_root, -y_right_root])
        P3_left = np.array([offset_scaling*x_TE_right[right_root_idx], -y_right_root])

        P2_left = np.array([offset_scaling*x_TE_right[right_tip_idx], -y_right_tip])
        P1_left = np.array([x_right_tip, -y_right_tip])

        # Right wing flap
        P1_flap_right = np.array([x_flap_right_root, y_flap_right_root])
        P2_flap_right = np.array([offset_scaling*x_TE_right[right_flap_root_idx], y_flap_right_root])

        P3_flap_right = np.array([offset_scaling*x_TE_right[right_root_idx], y_right_root])
        P4_flap_right = np.array([x_right_root, y_right_root])

        # Left wing flap
        # Use information obtained from the right wing to get the left wing movable region --> This is possible as the wing and corresponding movable regions are symmetric
        P4_flap_left = np.array([x_flap_right_root, -y_flap_right_root])
        P3_flap_left = np.array([offset_scaling*x_TE_right[right_flap_root_idx], -y_flap_right_root])

        P2_flap_left = np.array([offset_scaling*x_TE_right[right_root_idx], -y_right_root])
        P1_flap_left = np.array([x_right_root, -y_right_root])

        ## Determine the LE and TE of the movable regions using the DLM mesh spanwise and chordwise positions. As not all planforms van be described using 4 corner points, e.g., a wing with a kink
        # Extract LE and TE of the model
        LE_left = model_props['LE_left']
        LE_right = model_props['LE_right']
        TE_left = model_props['TE_left']
        TE_right = model_props['TE_right']

        # Determine chord length for each spanwise DLM position (for left and right wing)
        chord_left = TE_left[:, 0] - LE_left[:, 0]
        chord_right = TE_right[:, 0] - LE_right[:, 0]

        movable_LE_left_x = LE_left[:,0] + (1-self.chord_fraction)*chord_left
        movable_LE_left_y = LE_left[:, 1]
        movable_LE_right_x = LE_right[:, 0] + (1-self.chord_fraction)*chord_right
        movable_LE_right_y = LE_right[:, 1]

        movable_LE_left = np.zeros_like(LE_left)
        for idx in range(movable_LE_left.shape[0]):
            movable_LE_left[idx, 0] = movable_LE_left_x[idx]
            movable_LE_left[idx, 1] = movable_LE_left_y[idx]
            movable_LE_left[idx, 2] = LE_left[idx, 2]

        movable_LE_right = np.zeros_like(LE_right)
        for idx in range(movable_LE_right.shape[0]):
            movable_LE_right[idx, 0] = movable_LE_right_x[idx]
            movable_LE_right[idx, 1] = movable_LE_right_y[idx]
            movable_LE_right[idx, 2] = LE_right[idx, 2]

        # The TE of the movable region is at the TE of the wing
        movable_TE_left = TE_left
        movable_TE_right = TE_right

        ## When allowing the use of LE devices
        if self.LE_movables:
            LE_movable_TE_left_x = movable_LE_left[:, 0] + self.LE_movable_chord_fraction*chord_left
            LE_movable_TE_left_y = movable_LE_left[:, 1]
            LE_movable_TE_right_x = movable_LE_right[:, 0] + self.LE_movable_chord_fraction*chord_right
            LE_movable_TE_right_y = movable_LE_right[:, 1]

            LE_movable_TE_left = np.zeros_like(LE_left)
            for idx in range(LE_movable_TE_left.shape[0]):
                LE_movable_TE_left[idx, 0] = LE_movable_TE_left_x[idx]
                LE_movable_TE_left[idx, 1] = LE_movable_TE_left_y[idx]
                LE_movable_TE_left[idx, 2] = LE_left[idx, 2]

            LE_movable_TE_right = np.zeros_like(LE_right)
            for idx in range(LE_movable_TE_right.shape[0]):
                LE_movable_TE_right[idx, 0] = LE_movable_TE_right_x[idx]
                LE_movable_TE_right[idx, 1] = LE_movable_TE_right_y[idx]
                LE_movable_TE_right[idx, 2] = LE_right[idx, 2]

            LE_movable_LE_left = LE_left
            LE_movable_LE_right = LE_right

        # Determine the number of spanwise control points. The number of chordwise control points is fixed (to 4)
        if self.fixed_spanwise_positions:
            n_spanwise_positions = self.n_spanwise_positions_user
            raise ValueError('Fixed spanwise positions not supported yet. Please update the code to include the correct number of spanwise positions')
        else:
            if self.n_regions == 2:
                span = np.abs(y_right_tip - y_right_root)
                print('Semi-span: ', span)
                n_spanwise_positions = int(np.ceil(span/self.spanwise_spacing))
                print('Number of spanwise positions: ', n_spanwise_positions)

                # Create lists to be forwarded to the movable regions dictionary
                # Length of lists should be equal to the number of regions
                P1_lst = np.array([P1_left, P1_right])
                P2_lst = np.array([P2_left, P2_right])
                P3_lst = np.array([P3_left, P3_right])
                P4_lst = np.array([P4_left, P4_right])

                n_spanwise_pos_lst = np.array([n_spanwise_positions, n_spanwise_positions])
                n_chordwise_pos_lst = np.array([self.n_chordwise_positions, self.n_chordwise_positions])

                # Are the regions behaving as a rigid movable (all DLM panels inside the region get the same downwash level) or as a movable influenced by the B-spline (each DLM panel inside the region gets its own downwash level based on the B-spline)
                # If False, the region is influenced by the B-spline
                mov_rigid = False
                rigid_lst = np.array([mov_rigid, mov_rigid])

                # Are the regions symmetric (if the regions have the same key (string), the region is mirrored over the y=0 plane)
                # Symmetric regions are always placed next to each other in the top level dictionary (movable_regions)
                # Switch to determine type of analysis which is being run
                HQ = baseline_params['HQ']

                # Determine type of analysis which is being run. If HQ analysis is being run, the regions are anti-symmetric, and if MLA analysis is being run, the regions are symmetric
                if HQ:
                    symmetric_lst = np.array(['left_roll', 'right_roll'])
                else:
                    symmetric_lst = np.array(['a', 'a'])

                sample_size_lst = np.array([self.sample_size, self.sample_size])
                polyOrderX_lst = np.array([self.polyOrderX, self.polyOrderX])
                polyOrderY_lst = np.array([self.polyOrderY, self.polyOrderY])

                n_spanwise_positions_tot = n_spanwise_positions

                # LE and TE of the movable regions based on the DLM mesh (only allowing full span to be used)
                movable_LE_lst = np.array([movable_LE_left, movable_LE_right])
                movable_TE_lst = np.array([movable_TE_left, movable_TE_right])

                chordwise_morphing_lst = np.array([self.chordwise_morphing, self.chordwise_morphing])

            elif self.n_regions == 4:
                # Now we have 4 regions. The flap regions (inner) are symmetric. The roll regions (outer) are anti-symmetric
                # In this case the regions are overlapping (flap regions are inside the roll regions) --> The flap regions are used to generate lift and the roll regions are used to generate the rolling moment
                # The flap and aileron region both start at the root of the wing and end at the tip of the wing (dependent on start and stop span fraction)

                span = np.abs(y_right_tip - y_right_root)
                print('Semi-span: ', span)
                n_spanwise_positions = int(np.ceil(span/self.spanwise_spacing))
                print('Number of spanwise positions: ', n_spanwise_positions)

                if n_spanwise_positions < self.polyOrderY + 1:
                    n_spanwise_positions = self.polyOrderY + 1

                # Create lists to be forwarded to the movable regions dictionary
                # Length of lists should be equal to the number of regions
                P1_lst = np.array([P1_left, P1_right, P1_left, P1_right])
                P2_lst = np.array([P2_left, P2_right, P2_left, P2_right])
                P3_lst = np.array([P3_left, P3_right, P3_left, P3_right])
                P4_lst = np.array([P4_left, P4_right, P4_left, P4_right])

                n_spanwise_pos_lst = np.array([n_spanwise_positions, n_spanwise_positions, n_spanwise_positions, n_spanwise_positions])
                n_chordwise_pos_lst = np.array([self.n_chordwise_positions, self.n_chordwise_positions, self.n_chordwise_positions, self.n_chordwise_positions])

                # Are the regions behaving as a rigid movable (all DLM panels inside the region get the same downwash level) or as a movable influenced by the B-spline (each DLM panel inside the region gets its own downwash level based on the B-spline)
                # If False, the region is influenced by the B-spline

                flap_rigid = False
                roll_rigid = False

                if self.flap_ail:
                    # Order of regions: flap, flap, left_roll, right_roll
                    rigid_lst = np.array([flap_rigid, flap_rigid, roll_rigid, roll_rigid])

                    # Are the regions symmetric (if the regions have the same key (string), the region is mirrored over the y=0 plane)
                    # Symmetric regions are always placed next to each other in the top level dictionary (movable_regions)
                    symmetric_lst = np.array(['flaperon_left', 'flaperon_right', 'left_roll', 'right_roll'])

                else:
                    # Order of regions: left_roll, right_roll, flap, flap
                    rigid_lst = np.array([roll_rigid, roll_rigid, flap_rigid, flap_rigid])

                    # Are the regions symmetric (if the regions have the same key (string), the region is mirrored over the y=0 plane)
                    # Symmetric regions are always placed next to each other in the top level dictionary (movable_regions)
                    symmetric_lst = np.array(['left_roll', 'right_roll', 'flaperon_left', 'flaperon_right'])

                sample_size_lst = np.array([self.sample_size, self.sample_size, self.sample_size, self.sample_size])
                polyOrderX_lst = np.array([self.polyOrderX, self.polyOrderX, self.polyOrderX, self.polyOrderX])
                polyOrderY_lst = np.array([self.polyOrderY, self.polyOrderY, self.polyOrderY, self.polyOrderY])

                n_spanwise_positions_tot = n_spanwise_positions

                # LE and TE of the movable regions based on the DLM mesh (only allowing full span to be used)
                movable_LE_lst = np.array([movable_LE_left, movable_LE_right, movable_LE_left, movable_LE_right])
                movable_TE_lst = np.array([movable_TE_left, movable_TE_right, movable_TE_left, movable_TE_right])

                chordwise_morphing_lst = np.array([self.chordwise_morphing, self.chordwise_morphing, self.chordwise_morphing, self.chordwise_morphing])

            # NOTE (cleanup): only reached when n_regions is not 2 or 4. P1_lst..P4_lst are not defined in this
            #   branch, which is fine because create_movable_regions_dict_V2 is used when arbit_wing is True.
            #   The 6-region branch below does not define movable_LE_lst / movable_TE_lst /
            #   chordwise_morphing_lst and therefore only works with arbit_wing = False.
            elif self.LE_movables and self.arbit_wing:
                span = np.abs(y_right_tip - y_right_root)
                print('Semi-span: ', span)
                n_spanwise_positions = int(np.ceil(span/self.spanwise_spacing))
                print('Number of spanwise positions: ', n_spanwise_positions)
                self.n_regions = 8

                if n_spanwise_positions < self.polyOrderY + 1:
                    n_spanwise_positions = self.polyOrderY + 1

                n_spanwise_pos_lst = np.array([n_spanwise_positions, n_spanwise_positions, n_spanwise_positions, n_spanwise_positions, n_spanwise_positions, n_spanwise_positions, n_spanwise_positions, n_spanwise_positions])
                n_chordwise_pos_lst = np.array([self.n_chordwise_positions, self.n_chordwise_positions, self.n_chordwise_positions, self.n_chordwise_positions, self.n_chordwise_positions, self.n_chordwise_positions, self.n_chordwise_positions, self.n_chordwise_positions])

                # Are the regions behaving as a rigid movable (all DLM panels inside the region get the same downwash level) or as a movable influenced by the B-spline (each DLM panel inside the region gets its own downwash level based on the B-spline)
                # If False, the region is influenced by the B-spline

                flap_rigid = False
                roll_rigid = False
                flap_LE_rigid = False

                if self.flap_ail:
                    # Order of regions: flap, flap, left_roll, right_roll
                    rigid_lst = np.array([flap_rigid, flap_rigid, roll_rigid, roll_rigid, flap_LE_rigid, flap_LE_rigid, roll_rigid, roll_rigid])

                    # Are the regions symmetric (if the regions have the same key (string), the region is mirrored over the y=0 plane)
                    # Symmetric regions are always placed next to each other in the top level dictionary (movable_regions)
                    symmetric_lst = np.array(['flaperon_left', 'flaperon_right', 'left_roll', 'right_roll', 'flaperon_LE_left', 'flaperon_LE_right', 'flap_LE_left', 'flap_LE_right'])

                else:
                    # Order of regions: left_roll, right_roll, flap, flap
                    rigid_lst = np.array([roll_rigid, roll_rigid, flap_rigid, flap_rigid, flap_LE_rigid, flap_LE_rigid, roll_rigid, roll_rigid])

                    # Are the regions symmetric (if the regions have the same key (string), the region is mirrored over the y=0 plane)
                    # Symmetric regions are always placed next to each other in the top level dictionary (movable_regions)
                    symmetric_lst = np.array(['left_roll', 'right_roll', 'flaperon_left', 'flaperon_right', 'flap_LE_left', 'flap_LE_right', 'flaperon_LE_left', 'flaperon_LE_right'])

                sample_size_lst = np.array([self.sample_size, self.sample_size, self.sample_size, self.sample_size, self.sample_size, self.sample_size, self.sample_size, self.sample_size])
                polyOrderX_lst = np.array([self.polyOrderX, self.polyOrderX, self.polyOrderX, self.polyOrderX, self.polyOrderX, self.polyOrderX, self.polyOrderX, self.polyOrderX])
                polyOrderY_lst = np.array([self.polyOrderY, self.polyOrderY, self.polyOrderY, self.polyOrderY, self.polyOrderY, self.polyOrderY, self.polyOrderY, self.polyOrderY])

                n_spanwise_positions_tot = n_spanwise_positions

                # LE and TE of the movable regions based on the DLM mesh (only allowing full span to be used)
                movable_LE_lst = np.array([movable_LE_left, movable_LE_right, movable_LE_left, movable_LE_right, LE_movable_LE_left, LE_movable_LE_right, LE_movable_LE_left, LE_movable_LE_right])
                movable_TE_lst = np.array([movable_TE_left, movable_TE_right, movable_TE_left, movable_TE_right, LE_movable_TE_left, LE_movable_TE_right, LE_movable_TE_left, LE_movable_TE_right])

                chordwise_morphing_lst = np.array([self.chordwise_morphing, self.chordwise_morphing, self.chordwise_morphing, self.chordwise_morphing, self.chordwise_morphing, self.chordwise_morphing, self.chordwise_morphing, self.chordwise_morphing])

            elif self.n_regions == 6:
                # Now we have 6 regions. The flap regions (inner) are symmetric. The flaperon regions (outer) consist of a flap and aileron region. The aileron regions are anti-symmetric
                # The flaperon regions consists of a flap region which is symmetric and an aileron region which is anti-symmetric. Both these regions are at the same position and have the same control point grid
                span_inner = np.abs(y_right_root - y_flap_right_root)
                span_outer = np.abs(y_right_tip - y_right_root)
                print('Semi-span inner: ', span_inner)
                print('Semi-span outer: ', span_outer)
                n_spanwise_positions_inner = int(np.ceil(span_inner/self.spanwise_spacing))
                n_spanwise_positions_outer = int(np.ceil(span_outer/self.spanwise_spacing))

                # Make sure number of spanwise positions > polyOrderY + 1
                if n_spanwise_positions_inner < self.polyOrderY + 1:
                    n_spanwise_positions_inner = self.polyOrderY + 1

                if n_spanwise_positions_outer < self.polyOrderY + 1:
                    n_spanwise_positions_outer = self.polyOrderY + 1

                print('Number of spanwise positions: ', n_spanwise_positions_inner + n_spanwise_positions_outer)
                print('Number of spanwise positions inner: ', n_spanwise_positions_inner)
                print('Number of spanwise positions outer: ', n_spanwise_positions_outer)

                # Create lists to be forwarded to the movable regions dictionary
                # Length of lists should be equal to the number of regions

                # Flap, flaperon (aileron, flap)
                P1_lst = np.array([P1_flap_left, P1_flap_right, P1_left, P1_right, P1_left, P1_right])
                P2_lst = np.array([P2_flap_left, P2_flap_right, P2_left, P2_right, P2_left, P2_right])
                P3_lst = np.array([P3_flap_left, P3_flap_right, P3_left, P3_right, P3_left, P3_right])
                P4_lst = np.array([P4_flap_left, P4_flap_right, P4_left, P4_right, P4_left, P4_right])

                n_spanwise_pos_lst = np.array([n_spanwise_positions_inner, n_spanwise_positions_inner, n_spanwise_positions_outer, n_spanwise_positions_outer, n_spanwise_positions_outer, n_spanwise_positions_outer])
                n_chordwise_pos_lst = np.array([self.n_chordwise_positions, self.n_chordwise_positions, self.n_chordwise_positions, self.n_chordwise_positions, self.n_chordwise_positions, self.n_chordwise_positions])

                # Are the regions behaving as a rigid movable (all DLM panels inside the region get the same downwash level) or as a movable influenced by the B-spline (each DLM panel inside the region gets its own downwash level based on the B-spline)
                # If False, the region is influenced by the B-spline
                flap_rigid = False
                flaperon_rigid = False

                rigid_lst = np.array([flap_rigid, flap_rigid, flaperon_rigid, flaperon_rigid, flaperon_rigid, flaperon_rigid])

                # Are the regions symmetric (if the regions have the same key (string), the region is mirrored over the y=0 plane)
                # Symmetric regions are always placed next to each other in the top level dictionary (movable_regions)
                symmetric_lst = np.array(['flap', 'flap', 'flaperon', 'flaperon', 'left_roll', 'right_roll'])
                sample_size_lst = np.array([self.sample_size, self.sample_size, self.sample_size, self.sample_size, self.sample_size, self.sample_size])
                polyOrderX_lst = np.array([self.polyOrderX, self.polyOrderX, self.polyOrderX, self.polyOrderX, self.polyOrderX, self.polyOrderX])
                polyOrderY_lst = np.array([self.polyOrderY, self.polyOrderY, self.polyOrderY, self.polyOrderY, self.polyOrderY, self.polyOrderY])

                n_spanwise_positions_tot = n_spanwise_positions_inner + n_spanwise_positions_outer

                # Currently not supporting partial spanwise movable regions for wings that cannot be described using 4 corner points

            else:
                print('Number of regions not supported. Please update the code to include the correct number of regions')
                raise ValueError('Number of regions not supported. Please update the code to include the correct number of regions')

        ## Create the movable regions dictionary
        if not self.arbit_wing:
            movable_regions, n_spanwise_DLM_movable_panels = create_movable_regions_dict(self.n_regions, P1_lst, P2_lst, P3_lst, P4_lst, n_spanwise_pos_lst, n_chordwise_pos_lst, rigid_lst, symmetric_lst, sample_size_lst, polyOrderX_lst, polyOrderY_lst, self.chordwise_morphing, model_props)
        else:
            movable_regions, n_spanwise_DLM_movable_panels = create_movable_regions_dict_V2(self.n_regions, movable_LE_lst, movable_TE_lst, self.chord_fraction, n_spanwise_pos_lst, n_chordwise_pos_lst, rigid_lst, symmetric_lst, sample_size_lst, polyOrderX_lst, polyOrderY_lst, chordwise_morphing_lst, model_props)

        # Save the names of control points. --> only save the names associated with the flaperon regions (i.e., the ailerons which are used to generate the names of the flaperon regions)
        # Get the names of the control points associated with the left wing
        CP_names = movable_regions['Region_0']['control_points']
        self.CP_names = CP_names

        return movable_regions, n_spanwise_DLM_movable_panels

    def get_movable_regions(n_regions, start_pos, stop_pos, chord_fraction, movable_type, rigid_list, chordwise_morphing, spanwise_spacing, n_chordwise_positions, polyOrderX, polyOrderY, sample_size, model_props):
        """Create movable regions from start/stop span fractions of each region (split movables).

        For every (start, stop) pair the corner points of a region on the right wing are computed
        from the DLM leading/trailing edges (the left-wing region is mirrored in y), the number of
        spanwise B-spline positions follows from the spanwise spacing (at least ``polyOrderY + 1``),
        and the region type sets the symmetry key ('flap' -> symmetric, 'aileron' -> 'left_roll' /
        'right_roll', otherwise the given string). The dictionary is created with
        ``create_movable_regions_dict``.

        Parameters
        ----------
        n_regions : int
            Number of movable regions on the whole wing (2 per start/stop pair).
        start_pos, stop_pos : array_like of float
            Start and stop span fractions of each region on the right wing, ordered root to tip.
        chord_fraction : float
            Chord fraction of the movable regions (measured from the trailing edge).
        movable_type : list of str
            'flap', 'aileron' or a custom symmetry key per region. A flaperon is modelled by an
            overlapping flap and aileron region.
        rigid_list : list of bool
            True if all DLM panels of the region get the same downwash (rigid movable).
        chordwise_morphing : list of bool
            True for chordwise and spanwise morphing, False for spanwise morphing only.
        spanwise_spacing : array_like of float
            Spanwise spacing of the B-spline grid per region [m].
        n_chordwise_positions : array_like of int
            Number of chordwise B-spline positions per region.
        polyOrderX, polyOrderY : array_like of int
            B-spline polynomial orders in x and y per region.
        sample_size : array_like of int
            B-spline sample size per region.
        model_props : dict
            Model geometry (``LE_left``, ``LE_right``, ``TE_left``, ``TE_right``).

        Returns
        -------
        movable_regions : dict
            Movable-region dictionary.
        n_spanwise_DLM_movable_panels : int
            Number of spanwise DLM panels inside all movable regions combined.
        """
        # NOTE (cleanup): this method has no ``self`` parameter but is called as
        #   ``self.get_movable_regions(<13 arguments>)`` in this class, which passes 14 arguments and
        #   raises a TypeError. It probably should be a @staticmethod; left unchanged.

        ## Movable regions properties
        # Get positions of LE and TE of the wing
        LE_left = model_props['LE_left']
        LE_right = model_props['LE_right']
        TE_left = model_props['TE_left']
        TE_right = model_props['TE_right']

        print('LE and TE extracted')

        x_LE_left = LE_left[:, 0]
        y_LE_left = LE_left[:, 1]

        x_TE_left = TE_left[:, 0]
        y_TE_left = TE_left[:, 1]

        x_LE_right = LE_right[:, 0]
        y_LE_right = LE_right[:, 1]

        x_TE_right = TE_right[:, 0]
        y_TE_right = TE_right[:, 1]

        print('LE and TE coords extracted')

        # Get movable boundaries
        right_tip = np.max(y_LE_right)

        # Create list to store the information necessary to create the movable regions

        # Lists to store the movable region coordinates. Using NASTRAN convention (P1, P2, P3, P4)
        P1_lst = []
        P2_lst = []
        P3_lst = []
        P4_lst = []

        # List containing information about symmetry of the regions (between left and right wing). Also informs if the region is a flap or aileron
        symmetric_lst = []

        # List containing information if the region is a rigid movable region or not. If rigid, all DLM panels inside the region get the same downwash level. If not rigid, each DLM panel inside the region gets its own downwash level based on the B-spline
        rigid_lst = []

        ## B-spline information
        # List containing the size of the B-spline grid for each region (how many samples we have in the x and y direction)
        sample_size_lst = []

        # List containing the polynomial order of the B-spline in the x and y direction
        polyOrderX_lst = []
        polyOrderY_lst = []

        # List containing the number of spanwise and chordwise positions of the B-spline in the movable region
        n_spanwise_pos_lst = []
        n_chordwise_pos_lst = []

        # Do we have chordwise morphing or not
        chordwise_morphing_lst = []

        idx = 0 # Index to loop over the regions
        for left_fraction, right_fraction in zip(start_pos, stop_pos):
            # Left fraction is the start position of the movable region and the right fraction is the stop position of the movable region

            # Spanwise positions
            right_movable_tip = right_fraction*right_tip
            right_movable_root = left_fraction*right_tip

            # Spanwise index of the tip and root of the movable region
            right_tip_idx = np.where(y_LE_right <= right_movable_tip)[0][-1]
            right_root_idx = np.where(y_LE_right >= right_movable_root)[0][0]

            if right_root_idx != 0:
                right_root_idx -= 1

            # Spanwise positions
            y_right_tip = y_LE_right[right_tip_idx]
            y_right_root = y_LE_right[right_root_idx]

            # Chord at tip and root
            right_tip_chord = x_TE_right[right_tip_idx] - x_LE_right[right_tip_idx]
            right_root_chord = x_TE_right[right_root_idx] - x_LE_right[right_root_idx]

            # Chordwise positions
            x_right_tip = x_LE_right[right_tip_idx] + (1-chord_fraction)*right_tip_chord
            x_right_root = x_LE_right[right_root_idx] + (1-chord_fraction)*right_root_chord

            # Offset scaling factor. Factor is applied to make sure that the movable region is not placed at the TE of the wing but slightly further in streamwise direction to make sure all panels are included in the movable region
            # and one is not missed because of the TE of the movable region (linear relation between P2 and P3)
            offset_scaling = 1.0  # Alternative: 1.1 (places P2/P3 slightly behind the trailing edge)

            # Right wing
            P1_right = np.array([x_right_root, y_right_root])
            P2_right = np.array([offset_scaling*x_TE_right[right_root_idx], y_right_root])

            P3_right = np.array([offset_scaling*x_TE_right[right_tip_idx], y_right_tip])
            P4_right = np.array([x_right_tip, y_right_tip])

            # Left wing
            # Use information obtained from the right wing to get the left wing movable region --> This is possible as the wing and corresponding movable regions are symmetric
            P4_left = np.array([x_right_root, -y_right_root])
            P3_left = np.array([offset_scaling*x_TE_right[right_root_idx], -y_right_root])

            P2_left = np.array([offset_scaling*x_TE_right[right_tip_idx], -y_right_tip])
            P1_left = np.array([x_right_tip, -y_right_tip])

            # Create lists to be forwarded to the movable regions dictionary
            # Length of lists should be equal to the number of regions
            # Everything is ordered from left tip to right tip
            P1_lst.append(P1_left)
            P2_lst.append(P2_left)
            P3_lst.append(P3_left)
            P4_lst.append(P4_left)

            P1_lst.append(P1_right)
            P2_lst.append(P2_right)
            P3_lst.append(P3_right)
            P4_lst.append(P4_right)

            span = np.abs(y_right_tip - y_right_root)

            n_spanwise_positions = int(np.ceil(span/spanwise_spacing[idx]))

            if n_spanwise_positions < polyOrderY[idx] + 1:
                n_spanwise_positions = polyOrderY[idx] + 1

            print('Number of spanwise positions: ', n_spanwise_positions)

            # Number of spanwise and chordwise positions of the B-spline in the movable region
            # Left wing
            n_spanwise_pos_lst.append(n_spanwise_positions)
            n_chordwise_pos_lst.append(n_chordwise_positions[idx])
            # Right wing
            n_spanwise_pos_lst.append(n_spanwise_positions)
            n_chordwise_pos_lst.append(n_chordwise_positions[idx])

            # Are the regions behaving as a rigid movable (all DLM panels inside the region get the same downwash level) or as a movable influenced by the B-spline (each DLM panel inside the region gets its own downwash level based on the B-spline)
            # If False, the region is influenced by the B-spline
            rigid_lst.append(rigid_list[idx])
            rigid_lst.append(rigid_list[idx])

            # Are the regions symmetric (if the regions have the same key (string), the region is mirrored over the y=0 plane)
            # Symmetric regions are always placed next to each other in the top level dictionary (movable_regions)
            if movable_type[idx] == 'flap':
                symmetric_lst.append('flap')
                symmetric_lst.append('flap')
            elif movable_type[idx] == 'aileron':
                symmetric_lst.append('left_roll')
                symmetric_lst.append('right_roll')
            else:
                symmetric_lst.append(movable_type[idx])
                symmetric_lst.append(movable_type[idx])

            # List containing the polynomial order of the B-spline in the x and y direction
            # Left wing
            polyOrderX_lst.append(polyOrderX[idx])
            polyOrderY_lst.append(polyOrderY[idx])
            # Right wing
            polyOrderX_lst.append(polyOrderX[idx])
            polyOrderY_lst.append(polyOrderY[idx])

            # Left wing
            sample_size_lst.append(sample_size[idx])
            # Right wing
            sample_size_lst.append(sample_size[idx])

            # Do we have chordwise morphing or not
            # Left wing
            chordwise_morphing_lst.append(chordwise_morphing[idx])
            # Right wing
            chordwise_morphing_lst.append(chordwise_morphing[idx])

            idx += 1

        # Convert the lists to numpy arrays
        P1_lst = np.array(P1_lst)
        P2_lst = np.array(P2_lst)
        P3_lst = np.array(P3_lst)
        P4_lst = np.array(P4_lst)

        n_spanwise_pos_lst = np.array(n_spanwise_pos_lst)
        n_chordwise_pos_lst = np.array(n_chordwise_pos_lst)

        rigid_lst = np.array(rigid_lst)
        symmetric_lst = np.array(symmetric_lst)

        sample_size_lst = np.array(sample_size_lst)
        polyOrderX_lst = np.array(polyOrderX_lst)
        polyOrderY_lst = np.array(polyOrderY_lst)

        chordwise_morphing_lst = np.array(chordwise_morphing_lst)

        # Define the movable regions dictionary
        movable_regions, n_spanwise_DLM_movable_panels = create_movable_regions_dict(n_regions, P1_lst, P2_lst, P3_lst, P4_lst, n_spanwise_pos_lst, n_chordwise_pos_lst, rigid_lst, symmetric_lst, sample_size_lst, polyOrderX_lst, polyOrderY_lst, chordwise_morphing_lst, model_props)

        return movable_regions, n_spanwise_DLM_movable_panels

    def generate_CP_initial_guess(self, movable_regions, LK_params):
        """Generate the initial guess (zero) for every independent control point.

        Loops over the movable regions (excluding the last two non-region entries) and assigns 0 to
        each design control point, skipping regions that are symmetric to the previous region or
        anti-symmetric roll regions. Without chordwise morphing only one control point per spanwise
        position is used. In the ``try`` branch the history files of ``self.job_name`` are also
        copied to ``<global_file_location>/optimisation_history_previous_files/``; if that fails the
        initial guess is rebuilt in the ``except`` branch without copying.

        Parameters
        ----------
        movable_regions : dict
            Movable-region dictionary.
        LK_params : dict
            Loads Kernel settings (currently unused).

        Returns
        -------
        CP_initial_guess_dict : dict
            Initial value (0) per control-point name.
        """
        ## Extract initial guess from previous optimisation runs (from the history file) or create a new initial guess (all zeros)
        try:
            # Extract the initial guess from the history file

            keys = movable_regions.keys()
            keys = [*keys][:-2]
            # Create a dictionary with the control points as keys and the initial guess as value (0) --> To restart the optimisation everything needs to be the same as the previous optimisation
            CP_initial_guess_dict = {}
            region_number = 0
            for key in keys:
                control_points = movable_regions[key]['control_points']
                n_control_points = len(control_points)

                if region_number == 0:
                    jdx = 0
                    for idx in range(n_control_points):
                        if self.chordwise_morphing:
                            CP_initial_guess_dict[control_points[idx]] = 0
                        else:
                            if (idx+1)%self.n_chordwise_positions == 0:
                                CP_initial_guess_dict[control_points[jdx]] = 0
                                jdx += 1

                    region_number += 1 # Update region number such that in the next loop the symmetry is checked
                else:
                    # Add initial guess in the other regions
                    # NOTE (cleanup): keys[int(key[-1]) - 1] only uses the last character of the region key, so this
                    #   breaks for more than 10 regions (Region_10, ...). Same pattern is used elsewhere in the class.
                    prev_key = keys[int(key[-1]) - 1]
                    if movable_regions[key]['symmetric'] == movable_regions[prev_key]['symmetric']:
                        # The region is symmetric to a previously defined region, no need to update the control points
                        pass
                    elif 'right_roll' in movable_regions[key]['symmetric'] and 'left_roll' in movable_regions[prev_key]['symmetric'] and self.anti_symmetric_roll:
                            # If the regions are symmetric over the roll axis, the control points are also symmetric over the roll axis (only performed if the left_roll movable region has already been assigned)
                            pass

                    else:
                        jdx = 0
                        for idx in range(n_control_points):
                            if self.chordwise_morphing:
                                CP_initial_guess_dict[control_points[idx]] = 0
                            else:
                                if (idx+1)%self.n_chordwise_positions == 0:
                                    CP_initial_guess_dict[control_points[jdx]] = 0
                                    jdx += 1

            # Create destination folder and copy the history files to the new folder (the old files are kept in the original folder)
            history_file_folder_new = self.global_file_location + 'optimisation_history_previous_files/'
            os.makedirs(history_file_folder_new, exist_ok=True)
            # Copy the history files to the new folder
            files_history = os.listdir(self.path_output_history)
            files_history_prev = os.listdir(history_file_folder_new)
            for file in files_history:
                if self.job_name in file:
                    # NOTE (cleanup): the elif and else branches below are identical (both copy to copy_<file>).
                    if (file not in files_history_prev) and (file + '_copy' not in files_history_prev):
                        shutil.copy(self.path_output_history + file, history_file_folder_new + file)
                    elif file + '_copy' not in files_history_prev:
                        shutil.copy(self.path_output_history + file, history_file_folder_new + 'copy_' + file)
                    else:
                        shutil.copy(self.path_output_history + file, history_file_folder_new + 'copy_' + file)

        except Exception:
            keys = movable_regions.keys()
            keys = [*keys][:-2]
            # Create a dictionary with the control points as keys and the initial guess as value (0)
            CP_initial_guess_dict = {}
            region_number = 0
            for key in keys:
                control_points = movable_regions[key]['control_points']
                n_control_points = len(control_points)

                if region_number == 0:
                    jdx = 0
                    for idx in range(n_control_points):
                        if self.chordwise_morphing:
                            CP_initial_guess_dict[control_points[idx]] = 0
                        else:
                            if (idx+1)%self.n_chordwise_positions == 0:
                                CP_initial_guess_dict[control_points[jdx]] = 0
                                jdx += 1

                    region_number += 1 # Update region number such that in the next loop the symmetry is checked
                else:
                    # Add initial guess in the other regions
                    prev_key = keys[int(key[-1]) - 1]
                    if movable_regions[key]['symmetric'] == movable_regions[prev_key]['symmetric']:
                        # The region is symmetric to a previously defined region, no need to update the control points
                        pass
                    elif 'right_roll' in movable_regions[key]['symmetric'] and 'left_roll' in movable_regions[prev_key]['symmetric'] and self.anti_symmetric_roll:
                            # If the regions are symmetric over the roll axis, the control points are also symmetric over the roll axis (only performed if the left_roll movable region has already been assigned)
                            pass

                    else:
                        jdx = 0
                        for idx in range(n_control_points):
                            if self.chordwise_morphing:
                                CP_initial_guess_dict[control_points[idx]] = 0
                            else:
                                if (idx+1)%self.n_chordwise_positions == 0:
                                    CP_initial_guess_dict[control_points[jdx]] = 0
                                    jdx += 1

        return CP_initial_guess_dict

    def determine_limit_loads(self, movable_regions, analysis_params, LK_params, baseline_params):
        """Run the baseline analysis and derive limit loads and AoA / elevator bounds.

        Calls ``baseline_analysis`` (load cases at -1, 1, 2.5 g, ...) and takes the maximum absolute
        AoA and elevator command, rounded to the nearest 5 deg and clipped to
        ``self.AoA_upper_limit`` / ``self.eta_upper_limit``, as symmetric bounds. Adds
        ``baseline_params`` to ``analysis_params`` in place.

        Parameters
        ----------
        movable_regions : dict
            Movable-region dictionary.
        analysis_params : dict
            Analysis settings (modified in place).
        LK_params : dict
            Loads Kernel settings.
        baseline_params : dict
            Baseline parameters.

        Returns
        -------
        limit_loads : dict
            Limit loads for an arbitrary number of monitoring points (``'Limit_loads_arbit'``).
        lower_AoA, upper_AoA : float
            AoA bounds [deg].
        lower_eta, upper_eta : float
            Elevator command bounds [deg].
        reference_conditions : dict
            Reference loads and induced drag of the baseline load cases.
        """
        analysis_params['baseline_params'] = baseline_params
        limit_loads, AoA_lst, command_eta_lst, reference_conditions, stabiliser_lst = baseline_analysis(movable_regions, analysis_params, LK_params)

        # Idea: Use the AoA determined from the limit loads analysis as the limits of the allowable AoA in the optimisation

        # Determine limits of AoA and Eta (elevator deflection angle). They are based on the values largest values of AoA and Eta in the list which was generated for Nz = -1, 1, 2.5g
        base = 5 # Used to round the limits to the nearest 5 degrees

        # Convert the lists to numpy arrays and take the absolute values of the AoA and Eta
        # The limits are determined based on the max. values of AoA and Eta in the list
        AoA_lst = np.array(np.abs(AoA_lst))
        command_eta_lst = np.array(np.abs(command_eta_lst))

        # Take the max. value of the list
        AoA_lim = np.abs(base*np.round(np.max(AoA_lst)/base))
        eta_lim = np.abs(base*np.round(np.max(command_eta_lst)/base))

        # The HQ switch is not used: the AoA and Eta limits are always applied

        # Allow eta_lim to be max. eta_upper_limit degrees
        if eta_lim > self.eta_upper_limit:
            eta_lim = self.eta_upper_limit

        # Allow AoA_lim to be max. AoA_upper_limit degrees
        if AoA_lim > self.AoA_upper_limit:
            AoA_lim = self.AoA_upper_limit

        # Set the limits of the AoA and Eta
        lower_eta = -1*eta_lim
        upper_eta = eta_lim

        lower_AoA = -1*AoA_lim
        upper_AoA = AoA_lim

        # Take the limit loads which are generated for an arbitrary number of monitoring points
        limit_loads = limit_loads['Limit_loads_arbit']

        return limit_loads, lower_AoA, upper_AoA, lower_eta, upper_eta, reference_conditions

    def extract_results(self, job_name):
        """Read the last driver case of an optimisation from its SQLite recorder file.

        Opens ``<path_output_history>/cases_<job_name>.sql`` and extracts the objective, summed hinge
        moment, steady-state roll rate, AoA, elevator command, the design variables, and the flaperon
        outputs ``loads_kernel.Flaperon_cp_<letter>`` for the letter keys 'a' ... 'mmmmm'.

        Parameters
        ----------
        job_name : str
            Problem name used in the recorder file name.

        Returns
        -------
        CP_results_dict : dict
            Final design-variable values (arrays) per control point.
        flaperon_single_iter : dict
            Flaperon outputs per letter key (only keys present in the case).
        new_flaperon_key_lst : list of str
            Letter keys found.
        objective_value : float
            Final objective value.
        summed_hinge_moment : float
            Final summed hinge moment.
        steady_state_roll_rate : float or None
            Final steady-state roll rate (None if not an output).
        AoA, command_eta : float or None
            Final AoA and elevator command (None if not outputs).
        """

        cr = om.CaseReader(self.path_output_history + "cases_%s.sql" %job_name)
        driver_cases = cr.list_cases('driver')
        case = cr.get_case(driver_cases[-1])

        # Get the objective value # Extract values from dictionary and get the first value (the value is stored as a list) --> Also only value in the list
        objective_value = [*case.get_objectives().values()][0][0]

        # Get the summed hinge moments
        summed_hinge_moment = case.outputs['summed_hinge_moment'][0]

        # Get the steady_state_roll_rate
        try:
            steady_state_roll_rate = case.outputs['steady_state_roll_rate'][0]
        except Exception:
            steady_state_roll_rate = None

        # Get AoA and Eta
        try:
            AoA = case.outputs['AoA'][0]
            command_eta = case.outputs['command_eta'][0]
        except Exception:
            AoA = None
            command_eta = None

        # Get design variables at last step
        wj_vals = case.get_design_vars()

        # Get the keys associated with the design variables
        wj_keys = wj_vals.keys()
        wj_keys = [*wj_keys]

        # Create dictionary with the results
        CP_results_dict = {}

        # Fill the dictionary with the results
        for key in wj_keys:
            try:
                CP_results_dict[key] = wj_vals[key]
            except Exception:
                pass

        try:
            # Extract the flaperon constraints
            flaperon_single_iter = {}
            new_flaperon_key_lst = []
            # NOTE (cleanup): the key list below skips 'tttt' (between 'ssss' and 'uuuu'); a control point
            #   with that name would be silently ignored.
            wj_keys = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z', 'aa', 'bb', 'cc', 'dd', 'ee', 'ff', 'gg', 'hh', 'ii', 'jj', 'kk', 'll', 'mm', 'nn', 'oo', 'pp', 'qq', 'rr', 'ss', 'tt', 'uu', 'vv', 'ww', 'xx', 'yy', 'zz', 'aaa', 'bbb', 'ccc', 'ddd', 'eee', 'fff', 'ggg', 'hhh', 'iii', 'jjj', 'kkk', 'lll', 'mmm', 'nnn', 'ooo', 'ppp', 'qqq', 'rrr', 'sss', 'ttt', 'uuu', 'vvv', 'www', 'xxx', 'yyy', 'zzz', 'aaaa', 'bbbb', 'cccc', 'dddd', 'eeee', 'ffff', 'gggg', 'hhhh', 'iiii', 'jjjj', 'kkkk', 'llll', 'mmmm', 'nnnn', 'oooo', 'pppp', 'qqqq', 'rrrr', 'ssss', 'uuuu', 'vvvv', 'wwww', 'xxxx', 'yyyy', 'zzzz', 'aaaaa', 'bbbbb', 'ccccc', 'ddddd', 'eeeee', 'fffff', 'ggggg', 'hhhhh', 'iiiii', 'jjjjj', 'kkkkk', 'lllll', 'mmmmm']
            for key in wj_keys:
                new_key = 'Flaperon_cp_' + key
                try:
                    flaperon_out = case.outputs['loads_kernel.%s' %new_key][0]
                    flaperon_single_iter[key] = flaperon_out
                    new_flaperon_key_lst.append(key)
                except Exception:
                    pass
        except Exception:
            # No flaperon constraints present
            flaperon_single_iter = {}
            new_flaperon_key_lst = []

        return CP_results_dict, flaperon_single_iter, new_flaperon_key_lst, objective_value, summed_hinge_moment, steady_state_roll_rate, AoA, command_eta

    def update_downwash_limits(self, flaperon_single_iter):
        """Reduce the MLA downwash limits by the aileron deflections required for roll (HQ).

        Pairs the left- and right-wing flaperon results of the HQ optimisation per left-wing control
        point (keys sorted 'a', 'b', ..., 'z', 'aa', ...), takes the maximum absolute value of each pair
        and shrinks the limits: ``wj_lower + max`` (capped at 0) and ``wj_upper - max`` (floored at 0).
        Sets ``self.wj_lower_dict`` and ``self.wj_upper_dict``.

        Parameters
        ----------
        flaperon_single_iter : dict
            Flaperon results per letter key (see :meth:`extract_results`).

        Returns
        -------
        wj_lower_dict, wj_upper_dict : dict
            New lower / upper downwash limits per left-wing control-point name.
        """
        # All the control points are ordered from the tip to the root of the wing. If a region is (anti-)symmetric, the control points are mirrored over the y=0 plane

        # Get flaperon keys
        flaperon_keys = flaperon_single_iter.keys()
        flaperon_keys = [*flaperon_keys]

        ## Make sure the flaperon keys are ordered from the tip to the root of the wing (left to right) (i.e., alphabetical order and length of the key)
        # Sort first alphabetically and then by length to created sorted array starting with 'a' and continuing alphabetically and then by length ('a', 'b', 'c', ..., 'z', 'aa', 'bb', ...)
        flaperon_keys = sorted(sorted(flaperon_keys), key=len)

        # Update wj_upper and wj_lower by substracting the flaperon results from the aileron results

        # In the flaperon results we have the full wing. We need to split the results in the left and right wing
        # The limits are based on the left wing control points (the right wing control points are mirrored over the y=0 plane)
        # --> Need to extract the left wing control points from the flaperon results

        # Left wing control points
        control_points = self.CP_names
        n_control_points = len(control_points)

        left_wing_CP = []
        jdx = 0
        for i in range(n_control_points):
            if self.chordwise_morphing:
                ## When using different chordwise values for the same spanwise position
                left_wing_CP.append(control_points[i])
            else:
                ## In case of using the same chordwise values for the same spanwise position
                if (i+1)%self.n_chordwise_positions == 0:
                    left_wing_CP.append(control_points[jdx])
                    jdx += 1

        n_left_wing_CP = len(left_wing_CP) # Number of control points on the left wing

        ## Make sure the left wing control points are ordered from the tip to the root of the wing (left to right) (i.e., alphabetical order and length of the key)
        # Sort first alphabetically and then by length to created sorted array starting with 'a' and continuing alphabetically and then by length ('a', 'b', 'c', ..., 'z', 'aa', 'bb', ...)
        left_wing_CP = sorted(sorted(left_wing_CP), key=len)

        fdx2 = 0 # Index for the flaperon keys, will be used to extract the flaperon results on the right wing
        wj_upper_lower = {} # Dictionary to store the flaperon results from which the downwash limits will be updated
        for fdx, flaperon_key in enumerate(flaperon_keys):
            if fdx < n_left_wing_CP:
                # fdx: Index for the flaperon keys, used to extract the flaperon results on the left wing
                wj_upper_lower[flaperon_key] = flaperon_single_iter[flaperon_key]

            else:
                # fdx2: Index for the flaperon keys, used to extract the flaperon results on the right wing

                # First extract the left wing control point flaperon value
                wj_upper_lower_left = wj_upper_lower[flaperon_keys[fdx2]]
                # Combine the left and right flaperon results to get the full wing results on the left wing control point name
                wj_upper_lower_left_right = [wj_upper_lower_left, flaperon_single_iter[flaperon_key]]

                # Save the results in the dictionary, such that they keys are the left wing control points
                wj_upper_lower[flaperon_keys[fdx2]] = wj_upper_lower_left_right
                fdx2 += 1

        # Determine the min and max values of the flaperon results (wj_upper is downward deflection and wj_lower is the upward deflection)
        # The min value are the max upward deflections and the max values are the max downward deflections --> Use the min values to update wj_lower and the max values to update wj_upper
        # To update wj_lower_new = wj_lower + np.abs(min(wj_upper_lower)) and wj_upper_new = wj_upper - np.abs(max(wj_upper_lower))

        # Extract the flaperon_keys
        wj_upper_lower_keys = wj_upper_lower.keys()
        wj_upper_lower_keys = [*wj_upper_lower_keys]

        wj_lower_dict = {}
        wj_upper_dict = {}
        for idx, key in enumerate(wj_upper_lower_keys):
            # Extract the results
            results = wj_upper_lower[key]
            # Extract the min and max values

            min_results = np.min(np.abs(results))
            max_results = np.max(np.abs(results))

            max_results_all = np.max([min_results, max_results])

            # Get the key associated with the control point used during the optimisation of the symmetric downwash surfaces (e.g., during MLA and cruise optimisation)
            key_opt = left_wing_CP[idx]

            # Determine the new limits

            new_lower = self.wj_lower + np.abs(max_results_all)
            new_upper = self.wj_upper - np.abs(max_results_all)

            # Determine sign of the deflection
            if new_lower < 0:
                new_lower = new_lower
            else:
                # If the downwash value is positive, the lower limit is set to 0, as the deflection is downwards with a positive downwash value. but wj_lower limits the upward deflection
                new_lower = 0

            if new_upper > 0:
                new_upper = new_upper
            else:
                # If the downwash value is negative, the upper limit is set to 0, as the deflection is upwards with a negative downwash value. but wj_upper limits the downward deflection
                new_upper = 0

            # Update the downwash limits
            wj_lower_dict[key_opt] = new_lower
            wj_upper_dict[key_opt] = new_upper

        # Save the upper and lower limits in the self. variables (to be used in the MLA optimisation)
        self.wj_lower_dict = wj_lower_dict
        self.wj_upper_dict = wj_upper_dict

        return wj_lower_dict, wj_upper_dict

    def copy_results(self, LK_params):
        """Move the result files of a job to the destination folder and clean up.

        Copies (and deletes from their source) the Loads Kernel output files, history files, report
        directories, JCL files and ``.npy`` input files of ``job_name`` (and ``job_name + '_trim'``) to
        ``destination_folder``; deletes the job's log files and generated class / optimisation scripts.

        Parameters
        ----------
        LK_params : dict
            Loads Kernel settings (job names and folders).

        Returns
        -------
        None
        """

        # Extract parameters
        job_name = LK_params['job_name']
        job_name_trim = job_name + '_trim'
        job_name_report = LK_params['job_name_report']
        path_output = LK_params['path_output']
        path_output_history = LK_params['path_output_history']
        destination_folder = LK_params['destination_folder']
        reports_folder = LK_params['reports_folder']
        path_input_JCL = LK_params['path_input_JCL']
        path_input = LK_params['path_input']
        path_output_new_baseline_class = LK_params['path_output_new_baseline_class']

        # Create destination folder
        os.makedirs(destination_folder, exist_ok=True)

        # Copy the responses and the history file to the destination folder

        # Determine all files in the output folder
        files = os.listdir(path_output)
        # Determine all files in the history folder
        files_history = os.listdir(path_output_history)

        # Copy the files to the destination folder
        # For the roll simulation two files will be generated. One for the simulation and one for a trim analysis at the steady-state roll rate found using the simulation to get the global aerodynamic properties
        for file in files:
            if job_name in file or job_name_trim in file:
                # Copy the files to the destination folder
                shutil.copy(path_output + file, destination_folder + file)

                # delete the files in the output folder
                os.remove(path_output + file)
        print('Moved files from output and deleted files')

        for file in files_history:
            if job_name in file:
                shutil.copy(path_output_history + file, destination_folder + file)

                # delete the history files in the history folder
                os.remove(path_output_history + file)

        print('Moved files from history and deleted files')

        directories = os.listdir(reports_folder)
        for dir in directories:
            if job_name_report in dir:
                # Get all files in the directory
                files = os.listdir(reports_folder + dir)

                for file in files:
                    shutil.copy(reports_folder + dir + '/' + file, destination_folder + file)

                # After copying of files, delete the directory with the reports
                try:
                    shutil.rmtree(reports_folder + dir)
                except OSError as e:
                    print("Error: %s - %s." % (e.filename, e.strerror))

        # delete all log files (in the output/log directory)
        files_log = os.listdir(path_output + '/log')
        for file in files_log:
            if job_name in file:
                os.remove(path_output + '/log/' + file)

        # Copy JCL file to destination folder and remove the JCL file (both the unsteady and steady JCL file)
        files_JCL = os.listdir(path_input_JCL)
        for file in files_JCL:
            if job_name in file or job_name_trim in file:
                shutil.copy(path_input_JCL + file, destination_folder + file)
                os.remove(path_input_JCL + file)

        # Clean up .npy files in input folder and move to destination folder
        files_input = os.listdir(path_input)
        for file in files_input:
            if job_name in file and '.npy' in file:
                shutil.copy(path_input + file, destination_folder + file)
                os.remove(path_input + file)

        # Delete the class and optimisation scripts
        files_class = os.listdir(path_output_new_baseline_class)
        for file in files_class:
            if job_name in file:
                os.remove(path_output_new_baseline_class + file)

        print('Moved files from report directory and deleted directory')

    ## Optimisation functions
    # ------------------------------------------------------------------------------------------
    # Shared helpers for looping over the control points of the movable regions.
    # They replace the loop structure that was copied many times in the optimisation methods
    # below (code generation of inputs/outputs/design variables/constraints per control point).
    # ------------------------------------------------------------------------------------------

    @staticmethod
    def _region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
        """Yield the independent control points of one movable region.

        With chordwise morphing every control point is an independent design variable. Without
        chordwise morphing all chordwise positions at one spanwise station share one value, so only
        one control point per spanwise station is used: one entry is yielded for every
        ``n_chordwise_positions`` control points, taking the names from the start of
        ``control_points`` (``control_points[0]``, ``control_points[1]``, ...). This reproduces the
        original loop

        ``for i in range(n_control_points):``
        ``    if chordwise_morphing: ... control_points[i] ...``
        ``    elif (i + 1) % n_chordwise_positions == 0: ... control_points[jdx] ...; jdx += 1``

        exactly, including which names are used.

        Parameters
        ----------
        control_points : sequence of str
            Control-point names of the region (``movable_regions[key]['control_points']``).
        n_chordwise_positions : int
            Number of chordwise control-point positions per spanwise station.
        chordwise_morphing : bool
            True if every control point is an independent design variable.

        Yields
        ------
        cp_index : int
            Index of the independent control point within the region: the control-point index
            ``i`` with chordwise morphing, otherwise the spanwise-station counter (0, 1, 2, ...).
            Used for the ``self.constrained_cps`` checks.
        cp_name : str
            Name of the control point (used to build input/output/design-variable names).
        """
        if chordwise_morphing:
            for i in range(len(control_points)):
                yield i, control_points[i]
        else:
            jdx = 0
            for i in range(len(control_points)):
                if (i + 1) % n_chordwise_positions == 0:
                    yield jdx, control_points[jdx]
                    jdx += 1

    def _mirrors_previous_region(self, movable_regions, keys, key, check_flaperon_roll=True, check_LE_pairs=False):
        """Return True if region ``key`` mirrors the previous region and shares its design variables.

        Symmetric regions (left/right wing) share their control-point values, so code is only
        generated for the first region of a mirrored pair. A region is considered mirrored when

        * its ``'symmetric'`` tag equals that of the previous region, or (if ``check_flaperon_roll``)
        * it is the ``'flaperon_right'`` partner of a ``'flaperon_left'`` region, or
        * it is the ``'right_roll'`` partner of a ``'left_roll'`` region and
          ``self.anti_symmetric_roll`` is True (anti-symmetric roll deflection).

        The first region of the list must not be passed here (the callers test ``idx == 0`` first).

        Parameters
        ----------
        movable_regions : dict
            Movable-region dictionary (``'Region_<n>'`` entries with a ``'symmetric'`` tag).
        keys : list of str
            Region keys (``[*movable_regions][:-2]``).
        key : str
            Current region key.
        check_flaperon_roll : bool, optional
            True (default): also apply the flaperon and anti-symmetric roll rules. False: only the
            equal-tag rule (used by some FIR/GLA loops).
        check_LE_pairs : bool, optional
            True: also treat a ``'flap_LE_right'`` / ``'flaperon_LE_right'`` region following its
            ``'..._LE_left'`` partner as mirrored (used by ``HQ_MLA_optimisation``). Only applied
            together with ``check_flaperon_roll``. Default False.

        Returns
        -------
        bool
            True if no code should be generated for this region.
        """
        # NOTE (cleanup): the previous region is found from the last character of the key, so this
        #   only works for region numbers 0-9 (kept to reproduce the original behaviour).
        prev_key = keys[int(key[-1]) - 1]
        tag, prev_tag = movable_regions[key]['symmetric'], movable_regions[prev_key]['symmetric']
        if tag == prev_tag:
            return True
        if check_flaperon_roll:
            if 'flaperon_right' in tag and 'flaperon_left' in prev_tag:
                return True
            if check_LE_pairs and (('flap_LE_right' in tag and 'flap_LE_left' in prev_tag)
                                   or ('flaperon_LE_right' in tag and 'flaperon_LE_left' in prev_tag)):
                return True
            if 'right_roll' in tag and 'left_roll' in prev_tag and self.anti_symmetric_roll:
                return True
        return False

    def HQ_optimisation(self, constrained_cps):
        """Set up, generate and run the handling-qualities (roll performance) optimisation.

        Steps:

        1. Create the unsteady roll model and the steady ``<job>_trim`` model (cruise Mach number).
        2. Collect the baseline parameters (HQ switch on).
        3. Define the movable regions (split movables via :meth:`get_movable_regions` or one region
           set via :meth:`define_movable_regions`) and add the HTP leading-edge x position.
        4. Generate ``<path_output_new_baseline_class>/<job>.py`` from the template
           ``loadskernel_sim_arbitrary_movable_baseline.py``: copy all lines and, at the marker lines,
           insert one input per independent control point, hinge-moment outputs per spanwise DLM
           panel (both wings), ``<cp>_con`` and ``Flaperon_<cp>`` outputs, monitoring-point load
           outputs, finite-difference partials of AoA / command_eta w.r.t. the flap control points
           and the corresponding assignments in ``compute``.
        5. Load (or compute and cache in ``limits_<job>_trim.npy``) the limit loads, AoA/Eta bounds
           and reference conditions, and store the wing-root reference loads in ``baseline_params``.
        6. Write ``Optimise_<job>.py`` with ``run_Optimisation(...)``: driver (pyOptSparse / Scipy /
           DoE), recorder, design variables (flaps 0..upper_downwash_flap, left roll 0..upper_downwash,
           right roll lower_downwash..0, constrained CPs fixed to 0, others lower..upper_downwash),
           flaperon, AoA, elevator, roll-rate and limit-load constraints, objective and initial guess.
        7. Import the generated script and run the optimisation.

        Sets ``self.HQ_MLA_question``, ``self.constrained_cps_left`` and
        ``self.constrained_cps_right``.

        Parameters
        ----------
        constrained_cps : array_like of int
            Indices of the left-wing aileron control points (tip to root) fixed to zero; mirrored to
            the right wing as ``num_aileron_cps - 1 - constrained_cps``.

        Returns
        -------
        None
            Results are written to ``<path_output_history>/cases_<problem_name>.sql``.
        """
        # LoadsKernel run settings (i.e., which parts of the code to run)
        # During the optimisation only main is run
        pre=False
        main=True
        post=False
        test=False

        ## Dictionaries containing all analysis and LoadsKernel settings
        # NOTE (cleanup): unlike generate_baseline, this dictionary has no 'dt_integration' entry.
        analysis_params = {
                        'n_spanwise_panels': self.n_spanwise_panels,
                        'n_chordwise_panels': self.n_chordwise_panels,
                        'manoeuvre': self.manoeuvre,
                        'load_factor': self.load_factor,
                        'Mach_number': self.Mach_number,
                        'Mach_number_cruise': self.Mach_number_cruise,
                        'Altitude_key': self.Altitude_key,
                        'Altitude_FL_cruise': self.altitude_FL_cruise,
                        'Mass_key': self.Mass_key,
                        'roll_rate': self.roll_rate,
                        'pitch_rate': self.pitch_rate,
                        'yaw_rate': self.yaw_rate,
                        'roll_acceleration': self.roll_acceleration,
                        'pitch_acceleration': self.pitch_acceleration,
                        'yaw_acceleration': self.yaw_acceleration,
                        'dynamic_downwash_key': self.dynamic_downwash_key,
                        'avail_control_points': self.avail_control_points,
                        'n_wing_panels': self.n_wing_panels,
                        'dt': self.dt,
                        't_final': self.t_final,
                        'gust': self.gust,
                        'gust_gradient': self.gust_gradient,
                        'gust_orientation': self.gust_orientation,
                        'gust_para': self.gust_para,
                        'turbulence': self.turbulence,
                        'limit_turbulence': self.limit_turbulence,
                        'cs_signal': self.cs_signal,
                        'controller': self.controller,
                        'landinggear': self.landinggear,
                        'derivatives': self.derivatives,
                        'flutter': self.flutter,
                        'flutter_para': self.flutter_para,
                        }

        LK_params = {'job_name': self.job_name,
                    'path_input': self.path_input,
                    'path_output': self.path_output,
                    'path_input_JCL': self.path_input_JCL,
                    'pre': pre,
                    'main': main,
                    'post': post,
                    'test': test,
                    'path_output_history': self.path_output_history,
                    'path_destination': self.path_destination,
                    'reports_folder': self.reports_folder,
                    'destination_folder': self.destination_folder,
                    'job_name_report': self.job_name,
                    'path_output_baseline_class': self.path_output_baseline_class,
                    'path_output_new_baseline_class': self.path_output_new_baseline_class,
                    'Ma_analysis': self.Mach_number,
                    }

        # ----------- Start of analysis procedure -----------
        print('Creating model')

        # Set baseline JCL files which are used to generate the models
        baseline_file_steady = self.baseline_file
        baseline_file = 'unsteady_' + self.baseline_file

        ## Step 1: Create the model (by running pre=True in LoadsKernel) --> Create unsteady model
        # First a trim analysis is performed, after which the time simulation is performed (done automatically by LoadsKernel in the time simulation), as the AoA, Cl, Cd, ... all come from the trim analysis a separate trim analysis is not needed
        # The separate trim analysis is only needed to perform a trimmed steady-state roll analysis. In this case we are interested in the steady-state roll rate which can be achieved from a trimmed level flight state
        create_LK_model(LK_params, baseline_file)

        # Create steady model used for trim analysis to find trimmed roll
        job_name_sim = LK_params['job_name']
        # Job name used in trim analysis
        job_name_trim = job_name_sim + '_trim'
        LK_params['job_name'] = job_name_trim
        # Cruise Mach number used in trim analysis (for updating of trajectory point)
        LK_params['Ma_analysis'] = self.Mach_number_cruise

        create_LK_model(LK_params, baseline_file_steady)

        # Reset everything to simulate the unsteady model
        LK_params['job_name'] = job_name_sim
        LK_params['Ma_analysis'] = self.Mach_number

        print('Model created')

        ## Step 2: Collect baseline parameters
        baseline_params = {}
        baseline_params['wj_upper'] = self.wj_upper
        baseline_params['wj_lower'] = self.wj_lower
        baseline_params['wj_upper_flap'] = self.wj_upper_flap
        baseline_params['HQ'] = True # Specify that the HQ analysis is being run
        self.HQ_MLA_question = True

        baseline_params['hinge_moment_scaling_factor'] = self.hinge_moment_scaling_factor
        baseline_params['anti_symmetric_roll'] = self.anti_symmetric_roll

        print('Baseline parameters found')

        ## Step 3: Create the movable regions

        # Extract the model properties
        model_props = get_model_props(self.job_name, self.path_output, self.n_spanwise_panels, self.n_chordwise_panels, self.n_spanwise_panels_VTP, self.n_chordwise_panels_VTP, self.n_spanwise_panels_HTP, self.n_chordwise_panels_HTP, self.n_spanwise_panels_outboard, self.n_chordwise_panels_outboard, self.n_spanwise_panels_inboard, self.n_chordwise_panels_inboard)
        model_props['arbit_wing'] = self.arbit_wing
        analysis_params['model_props'] = model_props
        print('Model properties extracted')

        if self.split_movables:
            # The movable regions have been split into separate movable regions at specified span fractions

            start_pos = self.start_pos_HQ
            stop_pos = self.stop_pos_HQ

            movable_type = self.movable_type_HQ
            rigid_list = self.rigid_list_HQ
            chordwise_morphing = self.chordwise_morphing_HQ

            n_regions = len(start_pos)*2

            chord_fraction = self.chord_fraction

            global_spanwise_spacing = self.spanwise_spacing  # [m] Spacing between the spanwise positions of the movable regions

            # Number of chordwise control points in the movable region (inputGrid generation uses linspace,
            # so values other than the original fixed 4 are supported)
            n_chordwise_positions = self.n_chordwise_positions

            # Order of B-spline in x and y directions
            global_polyOrderX = self.polyOrderX
            global_polyOrderY = self.polyOrderY

            # Sample size of the B-spline
            global_sample_size = self.n_spanwise_panels*2

            spanwise_spacing = np.array([global_spanwise_spacing]*n_regions)
            polyOrderX = np.array([global_polyOrderX]*n_regions)
            polyOrderY = np.array([global_polyOrderY]*n_regions)
            sample_size = np.array([global_sample_size]*n_regions)

            movable_regions, n_spanwise_DLM_movable_panels = self.get_movable_regions(n_regions, start_pos, stop_pos, chord_fraction, movable_type, rigid_list, chordwise_morphing, spanwise_spacing, n_chordwise_positions, polyOrderX, polyOrderY, sample_size, model_props)
        else:
            # The movable regions are defined as one movable region
            movable_regions, n_spanwise_DLM_movable_panels = self.define_movable_regions(model_props, baseline_params)

        LE_HTP = model_props['LE_HTP']
        x_LE_HTP= LE_HTP[:, 0]
        y_LE_HTP= LE_HTP[:, 1]
        z_LE_HTP= LE_HTP[:, 2]

        # Determine front of the HTP (in chordwise direction, necessary for time delay of FIR filter)
        front_LE_HTP = np.min(x_LE_HTP)
        # Add position of HTP LE to movable_regions
        movable_regions['front_LE_HTP'] = front_LE_HTP
        print('Movable regions created')

        ## Step 4: Update the optimisation class to include all control points
        baseline_class_file = open(self.path_output_baseline_class + 'loadskernel_sim_arbitrary_movable_baseline.py', 'r')

        # List to store the names of the flap and aileron control points
        flap_cp = []
        aileron_cp = []

        new_class_file_name = self.job_name
        new_class_file = open(self.path_output_new_baseline_class + new_class_file_name + '.py', 'w')
        lines = baseline_class_file.readlines()
        # Find the line where the control points are defined
        for line in lines:
            if 'self.add_input(' in line:
                keys = movable_regions.keys()
                keys = [*keys][:-2] # Exclude last two keys. The first is the number of spanwise DLM panels and the second is the front LE position (x) of the HTP
                idx = 0
                for key in keys:
                    control_points = movable_regions[key]['control_points']
                    n_control_points = len(control_points)
                    n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                    chordwise_morphing = movable_regions[key]['chordwise_morphing']

                    if idx != 0:
                        prev_key = keys[int(key[-1]) - 1]
                        if (movable_regions[key]['symmetric'] == movable_regions[prev_key]['symmetric']):
                            # The region is symmetric to a previously defined region, no need to update the control points
                            pass

                        elif 'right_roll' in movable_regions[key]['symmetric'] and 'left_roll' in movable_regions[prev_key]['symmetric'] and self.anti_symmetric_roll:
                            # The aileron component of the flaperon region. The control points are anti-symmetric and hence, we do not need to update the control points
                            pass

                        else:
                            for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                new_CP_line = '        self.add_input(\'%s\', val=0.0, desc= \'Control point %s\') \n' %(cp_name, cp_name)
                                new_class_file.write(new_CP_line)

                                try:
                                    if movable_regions[key]['symmetric'] == 'flap':
                                        flap_cp.append(cp_name)
                                    elif movable_regions[key]['symmetric'] == 'flaperon':
                                        flap_cp.append(cp_name)
                                    elif movable_regions[key]['symmetric'] == 'left_roll' or movable_regions[key]['symmetric'] == 'right_roll':
                                        aileron_cp.append(cp_name)
                                except Exception as e:
                                    print('Error determining flap and ail cps: ', e)

                    else:
                        idx += 1
                        for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                            new_CP_line = '        self.add_input(\'%s\', val=0.0, desc= \'Control point %s\') \n' %(cp_name, cp_name)
                            new_class_file.write(new_CP_line)

                            try:
                                if movable_regions[key]['symmetric'] == 'flap':
                                    flap_cp.append(cp_name)
                                elif movable_regions[key]['symmetric'] == 'flaperon':
                                    flap_cp.append(cp_name)
                                elif movable_regions[key]['symmetric'] == 'left_roll' or movable_regions[key]['symmetric'] == 'right_roll':
                                    aileron_cp.append(cp_name)
                            except Exception as e:
                                print('Error determining flap and ail cps: ', e)

            elif 'self.add_output(\'Hinge_moment\', val=0.0, desc=\'Hinge moment at maximum deflection\')' in line:
                # Add the hinge moment output for each spanwise DLM panel position
                for j in range(n_spanwise_DLM_movable_panels*2):
                    # We need to add the hinge moment for both the left and right wing (hence the *2)
                    # Order is from left tip to the right tip
                    new_hinge_moment_line = '        self.add_output(\'Hinge_moment_%s\', val=0.0, desc=\'Hinge moment at maximum deflection for spanwise DLM panel %s\') \n' %(j, j)
                    new_class_file.write(new_hinge_moment_line)

                new_class_file.write('\n')

                # Add output for the constraints on the control points
                keys = movable_regions.keys()
                keys = [*keys][:-2]
                idx = 0
                for key in keys:
                    control_points = movable_regions[key]['control_points']
                    n_control_points = len(control_points)
                    n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                    chordwise_morphing = movable_regions[key]['chordwise_morphing']

                    if idx == 0 or not self._mirrors_previous_region(movable_regions, keys, key):
                        for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                            new_CP_line = '        self.add_output(\'%s_con\', val=0.0, desc= \'Control point %s\') \n' %(cp_name, cp_name)
                            new_class_file.write(new_CP_line)
                    idx += 1

                new_class_file.write('\n')

                # Add the output which is related to the flapperon behaviour (for the constraints the flapperon region is treated as one region) [Only for 6 regions, the sum of the aileron and flap inside the flaperon region needs to be less than the wj_lower and wj_upper]

                keys = movable_regions.keys()
                keys = [*keys][:-2]
                idx = 0
                for key in keys:
                    control_points = movable_regions[key]['control_points']
                    n_control_points = len(control_points)
                    n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                    chordwise_morphing = movable_regions[key]['chordwise_morphing']

                    if 'left_roll' in movable_regions[key]['symmetric'] or 'right_roll' in movable_regions[key]['symmetric']:
                        # The region is part of a flaperon region. We need to add an output for the flaperon region
                        # These outputs need to be added as they are used in the constraints to make sure the sum of the aileron and flap inside the flaperon region is less than the wj_lower and wj_upper_flap
                        for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                            new_flaperon_line = '        self.add_output(\'Flaperon_%s\', val=0.0, desc=\'Flaperon region %s\') \n' %(cp_name, cp_name)
                            new_class_file.write(new_flaperon_line)

                new_class_file.write('\n')
                ## Add outputs for the limit load constraints

                # Read the monitoring points names from the monpnt_name_lst.npy file inside the input folder
                monpnt_name_lst = np.load(self.path_input + 'monpnt_name_lst.npy', allow_pickle=True)

                # Remove first and last entry in the monpnt_name_lst. These are the names of the wingtip monitoring points, where the forces and moments are zero
                monpnt_name_lst = monpnt_name_lst[1:-1]

                # Add the monitoring points names to the baseline_params
                baseline_params['monpnt_name_lst'] = monpnt_name_lst
                baseline_params['n_monpnt_per_wing'] = self.n_monpnt_per_wing

                # Add the outputs for the limit load constraints

                for monpnt in monpnt_name_lst:
                    for load_type in self.load_types:
                        new_monpnt_line = '        self.add_output(\'%s_%s\', val=0.0, desc=\'Monitoring point %s_%s\') \n' %(load_type, monpnt, load_type, monpnt)
                        new_class_file.write(new_monpnt_line)

            ## Specify the partials and declare w.r.t. which inputs the partials are computed. For AoA and command_eta, the partials are computed w.r.t. the flap control points
            elif 'self.declare_partials(\'AoA\',' in line:
                # Add the partials for the flap control points
                if len(flap_cp) > 0:
                    for cp in flap_cp:
                        new_partials_line = '        self.declare_partials(\'AoA\', \'%s\',  method=\'fd\') # AoA w.r.t. flap inputs \n' %cp
                        new_class_file.write(new_partials_line)
                else:
                    print('No flap control points found')
                    new_partials_line = '        self.declare_partials(\'AoA\', \'*\',  method=\'fd\') # AoA w.r.t. flap inputs \n'
                    new_class_file.write(new_partials_line)

            elif 'self.declare_partials(\'command_eta\',' in line:
                if len(flap_cp) > 0:
                    # Add the partials for the flap control points
                    for cp in flap_cp:
                        new_partials_line = '        self.declare_partials(\'command_eta\', \'%s\',  method=\'fd\') # command_eta w.r.t. flap inputs \n' %cp
                        new_class_file.write(new_partials_line)
                else:
                    print('No flap control points found')
                    new_partials_line = '        self.declare_partials(\'command_eta\', \'*\',  method=\'fd\') # AoA w.r.t. flap inputs \n'
                    new_class_file.write(new_partials_line)

            elif 'outputs[\'Hinge_moment\'] = hinge_moments[0]' in line:
                # Update the hinge moment output for each spanwise DLM panel position
                for j in range(n_spanwise_DLM_movable_panels*2):
                    # We need to add the hinge moment for both the left and right wing (hence the *2)
                    # Order is from left tip to the right tip
                    new_hinge_moment_line = '        outputs[\'Hinge_moment_%s\'] = hinge_moments[%s] \n' %(j, j)
                    new_class_file.write(new_hinge_moment_line)

                new_class_file.write('\n')

                # Add the output which is related to the flapperon behaviour (for the constraints the flapperon region is treated as one region) [Only for 6 regions, the sum of the aileron and flap inside the flaperon region needs to be less than the wj_lower and wj_upper]

                keys = movable_regions.keys()
                keys = [*keys][:-2]

                # Necessary to assign the correct control point to the correct output: idx is used to extract the control point and jdx is used to assign the correct output
                # idx is reset to 0 when a new region is encountered, as the control points are defined for each region
                # jdx is increased by 1 every time a new output is added. This is independent of the region
                idx = 0
                jdx = 0
                for key in keys:
                    control_points = movable_regions[key]['control_points']
                    n_control_points = len(control_points)
                    n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                    chordwise_morphing = movable_regions[key]['chordwise_morphing']

                    # idx is reset to 0 when a new region is encountered
                    idx = 0

                    if 'left_roll' in movable_regions[key]['symmetric'] or 'right_roll' in movable_regions[key]['symmetric']:
                        # The region is part of a flaperon region. We need to add an output for the flaperon region
                        # The flap region of the flaperon is the 2nd entry after the aileron region of the flaperon
                        # ['flap', 'flap', 'left_roll', 'right_roll', 'flaperon_left', 'flaperon_right']

                        for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                            new_flaperon_line = '        outputs[\'Flaperon_%s\'] = flaperon_constraint_lst[%i] \n' %(cp_name, jdx)
                            new_class_file.write(new_flaperon_line)
                            jdx += 1

                    ## Add outputs for the downwash value constraints on the ailerons
                    # Reset kdx
                    kdx = 0
                    if 'left_roll' in movable_regions[key]['symmetric']:
                        # add outputs for the downwash value constraints on the ailerons
                        for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                            new_downwash_line = '        outputs[\'%s_con\'] = inputs[\'%s\'] \n' %(cp_name, cp_name)
                            new_class_file.write(new_downwash_line)

                ## Add outputs for the limit load constraints
                new_class_file.write('\n')

                for monpnt in monpnt_name_lst:
                    for load_type in self.load_types:
                        new_monpnt_line = '        outputs[\'%s_%s\'] = loads_dict_arbit[\'%s_%s\']/limit_loads[\'%s_%s_max\'] \n' %(load_type, monpnt, load_type, monpnt, load_type, monpnt)
                        new_class_file.write(new_monpnt_line)

            else:
                new_class_file.write(line)

        baseline_class_file.close()
        new_class_file.close()

        print('New class file created')

        # Determine the number of spanwise control points
        num_aileron_cps = len(aileron_cp)
        # Specify if we have control points which cannot move (because they are part of the flap during low speed manoeuvres)
        self.constrained_cps_left = np.asarray(constrained_cps)
        self.constrained_cps_right = np.array([num_aileron_cps - 1]*len(constrained_cps)) - constrained_cps

        ## Step 5: Read limit loads file
        # Run the analysis where the limit loads are determined

        # Determine if limit loads file has already been created
        files = os.listdir(self.path_output_history)

        # Use the trim analysis to determine the limit loads

        if 'limits' + '_' + job_name_trim + '.npy' in files:
            # The limit loads have already been determined
            print('Limit loads file already exists')
            file = np.load(self.path_output_history + 'limits' + '_' + job_name_trim + '.npy', allow_pickle=True).item()
            limit_loads = file['limit_loads']
            lower_AoA = file['lower_AoA']
            upper_AoA = file['upper_AoA']
            lower_eta = file['lower_eta']
            upper_eta = file['upper_eta']
            reference_conditions = file['reference_conditions']

        else:
            # The limit loads have not been determined yet
            print('Limit loads file does not exist yet')
            LK_params['job_name'] = job_name_trim

            # Determine the limit loads for the different load cases. Use the Cruise mach number for the limit loads
            print('Determine limit loads')
            analysis_params['manoeuvre'] = 'pitch'
            limit_loads, lower_AoA, upper_AoA, lower_eta, upper_eta, _ = self.determine_limit_loads(movable_regions, analysis_params, LK_params, baseline_params)

            ## Determine the reference conditions for the optimisation. These are the Cd_ind_clean at 1g level flight and the right_wing_root loads at the manoeuvre load factor (-1g, 2g for HLDs deployed, 2.5g for HLDs retracted)
            # Update the Mach number and Flight level used to calculate the reference conditions. The reference conditions are calculated at the cruise Mach number and cruise flight level
            # Save the original Mach numbers
            load_factor = analysis_params['load_factor']
            Mach_number = analysis_params['Mach_number']
            Altitude_key = analysis_params['Altitude_key']

            # For limit load determination use the cruise conditions
            Mach_number_cruise = analysis_params['Mach_number_cruise']
            Altitude_key_cruise = analysis_params['Altitude_FL_cruise']

            # Update the Mach number and Flight level in the analysis conditions to the the trajectory point conditions for reference condition determination
            analysis_params['Mach_number_cruise'] = Mach_number
            analysis_params['Altitude_FL_cruise'] = Altitude_key

            # Determine reference conditions
            print('Determine reference conditions')
            _, _, _, _, _, reference_conditions = self.determine_limit_loads(movable_regions, analysis_params, LK_params, baseline_params)

            # Save the limit loads, lower and upper AoA and Eta, and the reference conditions
            job_name = LK_params['job_name']
            path_output_history = LK_params['path_output_history']
            # Save the limit loads to a file
            file = {'limit_loads': limit_loads, 'lower_AoA': lower_AoA, 'upper_AoA': upper_AoA, 'lower_eta': lower_eta, 'upper_eta': upper_eta, 'reference_conditions': reference_conditions}
            np.save(path_output_history + 'limits' + '_' + job_name + '.npy', file)

            # Change the Mach number and Flight level back to the original values
            analysis_params['Mach_number_cruise'] = Mach_number_cruise
            analysis_params['Altitude_FL_cruise'] = Altitude_key_cruise
            analysis_params['manoeuvre'] = self.manoeuvre

            LK_params['job_name'] = job_name_sim

        # Put the limit loads inside the baseline_params dictionary to be used in the optimisation
        baseline_params['limit_loads'] = limit_loads

        # reference_conditions: array containing the reference loads and induced drag coefficient for all the different load cases analysed to get the limit loads
        try:
            # Determine the load factor for with the optimsiation is performed --> This determined the reference conditions for the optimisation (Mx_right_wing_root)
            load_factor = analysis_params['load_factor']

            ## Extract the clean Cd_ind at 1g level flight (baseline case idx = 1) and Mx right root wing at 2.5g (baseline case idx = 2)
            Cd_ind_clean = reference_conditions['Cd_ind'][1]
            if load_factor == 2.5:
                Mx_right_wing_root_clean = reference_conditions['Mx_right_wing_root_lst'][2]
                My_right_wing_root_clean = reference_conditions['My_right_wing_root_lst'][2]
                Mz_right_wing_root_clean = reference_conditions['Mz_right_wing_root_lst'][2]
                Fx_right_wing_root_clean = reference_conditions['Fx_right_wing_root_lst'][2]
                Fy_right_wing_root_clean = reference_conditions['Fy_right_wing_root_lst'][2]
                Fz_right_wing_root_clean = reference_conditions['Fz_right_wing_root_lst'][2]

                Mx_left_wing_root_clean = reference_conditions['Mx_left_wing_root_lst'][2]
                My_left_wing_root_clean = reference_conditions['My_left_wing_root_lst'][2]
                Mz_left_wing_root_clean = reference_conditions['Mz_left_wing_root_lst'][2]
                Fx_left_wing_root_clean = reference_conditions['Fx_left_wing_root_lst'][2]
                Fy_left_wing_root_clean = reference_conditions['Fy_left_wing_root_lst'][2]
                Fz_left_wing_root_clean = reference_conditions['Fz_left_wing_root_lst'][2]
            elif load_factor == -1:
                Mx_right_wing_root_clean = reference_conditions['Mx_right_wing_root_lst'][0]
                My_right_wing_root_clean = reference_conditions['My_right_wing_root_lst'][0]
                Mz_right_wing_root_clean = reference_conditions['Mz_right_wing_root_lst'][0]
                Fx_right_wing_root_clean = reference_conditions['Fx_right_wing_root_lst'][0]
                Fy_right_wing_root_clean = reference_conditions['Fy_right_wing_root_lst'][0]
                Fz_right_wing_root_clean = reference_conditions['Fz_right_wing_root_lst'][0]

                Mx_left_wing_root_clean = reference_conditions['Mx_left_wing_root_lst'][0]
                My_left_wing_root_clean = reference_conditions['My_left_wing_root_lst'][0]
                Mz_left_wing_root_clean = reference_conditions['Mz_left_wing_root_lst'][0]
                Fx_left_wing_root_clean = reference_conditions['Fx_left_wing_root_lst'][0]
                Fy_left_wing_root_clean = reference_conditions['Fy_left_wing_root_lst'][0]
                Fz_left_wing_root_clean = reference_conditions['Fz_left_wing_root_lst'][0]
            elif load_factor == 2:
                Mx_right_wing_root_clean = reference_conditions['Mx_right_wing_root_lst'][3]
                My_right_wing_root_clean = reference_conditions['My_right_wing_root_lst'][3]
                Mz_right_wing_root_clean = reference_conditions['Mz_right_wing_root_lst'][3]
                Fx_right_wing_root_clean = reference_conditions['Fx_right_wing_root_lst'][3]
                Fy_right_wing_root_clean = reference_conditions['Fy_right_wing_root_lst'][3]
                Fz_right_wing_root_clean = reference_conditions['Fz_right_wing_root_lst'][3]

                Mx_left_wing_root_clean = reference_conditions['Mx_left_wing_root_lst'][3]
                My_left_wing_root_clean = reference_conditions['My_left_wing_root_lst'][3]
                Mz_left_wing_root_clean = reference_conditions['Mz_left_wing_root_lst'][3]
                Fx_left_wing_root_clean = reference_conditions['Fx_left_wing_root_lst'][3]
                Fy_left_wing_root_clean = reference_conditions['Fy_left_wing_root_lst'][3]
                Fz_left_wing_root_clean = reference_conditions['Fz_left_wing_root_lst'][3]
            else:
                # Take the 1g case as the reference case
                Mx_right_wing_root_clean = reference_conditions['Mx_right_wing_root_lst'][1]
                My_right_wing_root_clean = reference_conditions['My_right_wing_root_lst'][1]
                Mz_right_wing_root_clean = reference_conditions['Mz_right_wing_root_lst'][1]
                Fx_right_wing_root_clean = reference_conditions['Fx_right_wing_root_lst'][1]
                Fy_right_wing_root_clean = reference_conditions['Fy_right_wing_root_lst'][1]
                Fz_right_wing_root_clean = reference_conditions['Fz_right_wing_root_lst'][1]

                Mx_left_wing_root_clean = reference_conditions['Mx_left_wing_root_lst'][1]
                My_left_wing_root_clean = reference_conditions['My_left_wing_root_lst'][1]
                Mz_left_wing_root_clean = reference_conditions['Mz_left_wing_root_lst'][1]
                Fx_left_wing_root_clean = reference_conditions['Fx_left_wing_root_lst'][1]
                Fy_left_wing_root_clean = reference_conditions['Fy_left_wing_root_lst'][1]
                Fz_left_wing_root_clean = reference_conditions['Fz_left_wing_root_lst'][1]

            baseline_params['Cd_ind_clean'] = Cd_ind_clean

            # Left wing
            baseline_params['Mx_MP_%i' %(self.n_monpnt_per_wing-1)] = Mx_left_wing_root_clean
            baseline_params['My_MP_%i' %(self.n_monpnt_per_wing-1)] = My_left_wing_root_clean
            baseline_params['Mz_MP_%i' %(self.n_monpnt_per_wing-1)] = Mz_left_wing_root_clean
            baseline_params['Fx_MP_%i' %(self.n_monpnt_per_wing-1)] = Fx_left_wing_root_clean
            baseline_params['Fy_MP_%i' %(self.n_monpnt_per_wing-1)] = Fy_left_wing_root_clean
            baseline_params['Fz_MP_%i' %(self.n_monpnt_per_wing-1)] = Fz_left_wing_root_clean
            # Right wing
            baseline_params['Mx_MP_%i' %self.n_monpnt_per_wing] = Mx_right_wing_root_clean
            baseline_params['My_MP_%i' %self.n_monpnt_per_wing] = My_right_wing_root_clean
            baseline_params['Mz_MP_%i' %self.n_monpnt_per_wing] = Mz_right_wing_root_clean
            baseline_params['Fx_MP_%i' %self.n_monpnt_per_wing] = Fx_right_wing_root_clean
            baseline_params['Fy_MP_%i' %self.n_monpnt_per_wing] = Fy_right_wing_root_clean
            baseline_params['Fz_MP_%i' %self.n_monpnt_per_wing] = Fz_right_wing_root_clean

        except Exception as err:
            print('Error: ', err)
            raise Exception('Error in extracting the clean Cd_ind and Mx_right_wing_root_clean')

        # Generate the initial guess for the control points
        try:
            CP_initial_guess_dict = self.generate_CP_initial_guess(movable_regions, LK_params)
        except Exception as e:
            print('Error in generating the initial guess for the control points: ', e)
            raise Exception('Error in generating the initial guess for the control points')

        print('Initial guess extracted for %s, with the following values:' %self.job_name, CP_initial_guess_dict)

        try:
            ## Step 6: Create a new script containing the optimisation problem
            lines_to_write = []
            lines_to_write.append('# Import necesarry packages and functions \n')
            lines_to_write.append('import numpy as np \n')
            lines_to_write.append('import openmdao.api as om \n')

            lines_to_write.append('# To copy results \n')
            lines_to_write.append('from loadskernel.Movable_Parameterisation.openMDAO_scripts.Create_LK_model import copy_results \n')

            lines_to_write.append('# Import the new class file. The new class file is generated in the class folder which is located inside the optimisation script folder \n')
            lines_to_write.append('import sys \n')
            lines_to_write.append('sys.path.append(\'%s\') \n' %self.path_output_new_baseline_class)

            # Import the new class file. The new class file is generated in the class folder which is located inside the optimisation script folder
            lines_to_write.append('from %s import LoadsKernel_sim_arbitrary_movable \n' %new_class_file_name)

            lines_to_write.append('# Optimisation function \n')
            lines_to_write.append('def run_Optimisation(optimiser_driver, optimiser_name, objective, job_name, problem_name, lower_downwash, upper_downwash, upper_downwash_flap, wj_lower, wj_upper, lower_AoA, upper_AoA, lower_eta, upper_eta, limit_loads, lower_steady_state_roll_rate, lower_hinge_moment, upper_hinge_moment, analysis_params, LK_params, baseline_params, movable_regions, wj_upper_flap):  \n')

            lines_to_write.append('    print(\'Start of optimisation function\')  \n')
            lines_to_write.append('    # Extract necessary properties  \n')
            lines_to_write.append('    path_output_history = LK_params[\'path_output_history\']  \n')
            lines_to_write.append('    #Create the optimisation problem/loop \n')
            lines_to_write.append('    # Create a new optimisation problem \n')
            lines_to_write.append('    prob = om.Problem(name = problem_name) \n')

            lines_to_write.append('    # Add subsystem \n')

            lines_to_write.append('    # Promote all inputs and outputs \n')
            lines_to_write.append('    promotes_input_lst = [\'*\'] \n')
            lines_to_write.append('    promotes_output_lst = [\'*\'] \n')

            lines_to_write.append('    # Look into what promotes_input does inside add_subsystem \n')
            lines_to_write.append('    prob.model.add_subsystem(\'loads_kernel\', LoadsKernel_sim_arbitrary_movable(analysis_params=analysis_params, LK_params=LK_params, baseline_params=baseline_params, movable_regions=movable_regions), promotes_inputs=promotes_input_lst, promotes_outputs=promotes_output_lst); \n')

            lines_to_write.append('    print(\'Subsystem added\')  \n')

            lines_to_write.append('    #### Define the driver and optimization problem \n')

            lines_to_write.append('    # Optimiser properties \n')
            lines_to_write.append('    if optimiser_driver == \'pyOptSparse\': #optimiser_name == \'IPOPT\':  \n')
            lines_to_write.append('        prob.driver = om.pyOptSparseDriver() \n')
            lines_to_write.append('        prob.driver.options[\'optimizer\'] = optimiser_name \n')
            lines_to_write.append('        prob.driver.options[\'gradient_method\'] = \'openmdao\' #\'pyopt_fd\'  \n')
            lines_to_write.append('        prob.driver.options[\'hotstart_file\'] = path_output_history+"opt_hist_%s.out" %problem_name  \n')
            lines_to_write.append('        prob.driver.options[\'hist_file\'] = path_output_history+"opt_hist_%s.out" %problem_name  \n')

            ## IPOPT specific options
            lines_to_write.append('        if optimiser_name == \'IPOPT\':  \n')
            lines_to_write.append('                ## IPOPT specific options  \n')
            lines_to_write.append('                prob.driver.opt_settings[\'hessian_approximation\'] = \'limited-memory\'  \n')
            ## NLP initialisation
            lines_to_write.append('                ## NLP initialisation  \n')
            lines_to_write.append('                prob.driver.opt_settings[\'least_square_init_primal\'] = \'yes\'  \n')
            lines_to_write.append('                prob.driver.opt_settings[\'least_square_init_duals\'] = \'yes\'  \n')

            lines_to_write.append('    elif optimiser_driver ==  \'Scipy\': # optimiser_name == \'SLSQP\':  \n')
            lines_to_write.append('        prob.driver = om.ScipyOptimizeDriver() \n')
            lines_to_write.append('        prob.driver.options[\'optimizer\'] = optimiser_name \n')
            lines_to_write.append('        prob.driver.options[\'tol\'] = 1e-8 \n')

            lines_to_write.append('    elif optimiser_driver == \'DoE\':  \n')
            lines_to_write.append('        prob.driver = om.DOEDriver(om.UniformGenerator(num_samples=1000)) \n')

            lines_to_write.append('    # Recording options \n')
            lines_to_write.append('    prob.driver.recording_options[\'includes\'] = [\'*\']  \n')
            lines_to_write.append('    prob.driver.recording_options[\'record_objectives\'] = True  \n')
            lines_to_write.append('    prob.driver.recording_options[\'record_constraints\'] = True  \n')
            lines_to_write.append('    prob.driver.recording_options[\'record_desvars\'] = True  \n')
            lines_to_write.append('    prob.driver.recording_options[\'record_inputs\'] = True  \n')
            lines_to_write.append('    prob.driver.recording_options[\'record_outputs\'] = True  \n')
            lines_to_write.append('    prob.driver.recording_options[\'record_residuals\'] = True  \n')

            lines_to_write.append('    prob.driver.add_recorder(om.SqliteRecorder(path_output_history+"cases_%s.sql" %(problem_name)))  \n')

            lines_to_write.append('    print(\'Recorder set\')  \n')

            lines_to_write.append('    ## Define the design variables and their constraints  \n')

            lines_to_write.append('    # Lower and upper bounds of the design variables  \n')
            lines_to_write.append('    # lower_downwash: lower bound of design variable  \n')
            lines_to_write.append('    # upper_downwash: upper bund of design variable  \n')

            lines_to_write.append('    # Add downwash constraint  \n')
            lines_to_write.append('    # wj_lower: lower constraint value on design variable \n')
            lines_to_write.append('    # wj_upper: upper constraint value n design variable  \n')

            lines_to_write.append('    # Add design variables and constraints  \n')
            lines_to_write.append('    # The number of design variables and constraints is dependent on the user input (n_spanwise_positions * n_chordwise_positions * n_regions) and dependent on the symmetry of the problem  \n')
            lines_to_write.append('    # Also it depends if the region is rigid or not  \n')

            keys = movable_regions.keys()
            keys = [*keys][:-2]
            region_number = 0
            for key in keys:
                # Get control points
                control_points = movable_regions[key]['control_points']
                n_control_points = len(control_points)
                n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                chordwise_morphing = movable_regions[key]['chordwise_morphing']

                # Determine if the region is a HLD (flap) or an arbitrary movable region
                if movable_regions[key]['symmetric'] == 'flap' or movable_regions[key]['symmetric'] == 'flaperon':
                    # The flap behaviour is symmetric on the left and right wing
                    # The flaperon behaviour is symmetric on the left and right wing
                    # Both the flap and flaperon can only deflect downwards

                    # The region is a flap. I.e., the region can only deflect downwards (constraint)
                    # Hence, the lower constraint and lower bound of the design variable is 0 and the upper bound is the maximum deflection angle (wj_upper)
                    if region_number == 0:
                        # Add design variables and constraints on design variables in first region
                        for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                            lines_to_write.append('    prob.model.add_design_var(\'%s\', lower=0, upper=upper_downwash_flap) \n' %cp_name)

                        region_number += 1 # Update region number such that in the next loop the symmetry is checked

                    else:
                        prev_key = keys[int(key[-1]) - 1]
                        if movable_regions[key]['symmetric'] == movable_regions[prev_key]['symmetric']:
                            # The region is symmetric to a previously defined region, no need to update the control points
                            pass
                        else:
                            # Add design variables and constraints on design variables in first region
                            for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                lines_to_write.append('    prob.model.add_design_var(\'%s\', lower=0, upper=upper_downwash_flap) \n' %cp_name)

                elif 'left_roll' in movable_regions[key]['symmetric']:
                    # Apply a different constraint for the left and right roll regions. The left roll region is only allowed to deflect downwards and the right roll region is only allowed to deflect upwards
                    # --> left_roll region: lower bound is 0 and upper bound is the maximum deflection angle (wj_upper)
                    # --> right_roll region: lower bound is the maximum deflection angle (wj_lower) and upper bound is 0

                    if region_number == 0:
                        # Add design variables and constraints on design variables in first region
                        for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                            if cp_index in self.constrained_cps_left and len(self.constrained_cps_left) > 0:
                                lines_to_write.append('    prob.model.add_design_var(\'%s\', lower=0, upper=0) \n' %cp_name)
                            else:
                                # When using different chordwise values for the same spanwise position
                                lines_to_write.append('    prob.model.add_design_var(\'%s\', lower=0, upper=upper_downwash) \n' %cp_name)

                        region_number += 1 # Update region number such that in the next loop the symmetry is checked
                    else:
                        prev_key = keys[int(key[-1]) - 1]
                        if movable_regions[key]['symmetric'] == movable_regions[prev_key]['symmetric']:
                            # The region is symmetric to a previously defined region, no need to update the control points
                            pass

                        elif 'right_roll' in movable_regions[key]['symmetric'] and 'left_roll' in movable_regions[prev_key]['symmetric'] and self.anti_symmetric_roll:
                            # If the regions are symmetric over the roll axis, the control points are also symmetric over the roll axis
                            # In this case the control points are the same, but their values are anti-symmetric
                            pass

                        else:
                            for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                if cp_index in self.constrained_cps_left and len(self.constrained_cps_left) > 0:
                                    lines_to_write.append('    prob.model.add_design_var(\'%s\', lower=0, upper=0) \n' %cp_name)
                                else:
                                    # When using different chordwise values for the same spanwise position
                                    lines_to_write.append('    prob.model.add_design_var(\'%s\', lower=0, upper=upper_downwash) \n' %cp_name)

                elif 'right_roll' in movable_regions[key]['symmetric']:
                    # Apply a different constraint for the left and right roll regions. The left roll region is only allowed to deflect downwards and the right roll region is only allowed to deflect upwards
                    # --> left_roll region: lower bound is 0 and upper bound is the maximum deflection angle (wj_upper)
                    # --> right_roll region: lower bound is the maximum deflection angle (wj_lower) and upper bound is 0

                    if region_number == 0:
                        # Add design variables and constraints on design variables in first region
                        for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                            if cp_index in self.constrained_cps_right and len(self.constrained_cps_right) > 0:
                                lines_to_write.append('    prob.model.add_design_var(\'%s\', lower=0, upper=0) \n' %cp_name)
                            else:
                                ## When using different chordwise values for the same spanwise position
                                lines_to_write.append('    prob.model.add_design_var(\'%s\', lower=lower_downwash, upper=0) \n' %cp_name)

                        region_number += 1 # Update region number such that in the next loop the symmetry is checked
                    else:
                        prev_key = keys[int(key[-1]) - 1]
                        if movable_regions[key]['symmetric'] == movable_regions[prev_key]['symmetric']:
                            # The region is symmetric to a previously defined region, no need to update the control points
                            pass

                        elif 'right_roll' in movable_regions[key]['symmetric'] and 'left_roll' in movable_regions[prev_key]['symmetric'] and self.anti_symmetric_roll:
                            # If the regions are symmetric over the roll axis, the control points are also symmetric over the roll axis
                            # In this case the control points are the same, but their values are anti-symmetric
                            pass

                        else:
                            for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                if cp_index in self.constrained_cps_right and len(self.constrained_cps_right) > 0:
                                    lines_to_write.append('    prob.model.add_design_var(\'%s\', lower=0, upper=0) \n' %cp_name)
                                else:
                                    lines_to_write.append('    prob.model.add_design_var(\'%s\', lower=lower_downwash, upper=0) \n' %cp_name)

                else:
                    # The region is an arbitrary movable region. I.e., the region can deflect upwards and downwards (constraint)
                    # Hence, the lower constraint and lower bound of the design variable is the maximum deflection angle (wj_lower) and the upper bound is the maximum deflection angle (wj_upper)
                    # To be used during MLA and GLA

                    if region_number == 0:
                        # Add design variables and constraints on design variables in first region
                        jdx = 0
                        for i in range(n_control_points):
                                # Add design variable

                                if chordwise_morphing:
                                    ## When using different chordwise values for the same spanwise position
                                    lines_to_write.append('    prob.model.add_design_var(\'%s\', lower=lower_downwash, upper=upper_downwash) \n' %control_points[i])

                                    # Add constraint on design variable (needs to have the same name)
                                else:

                                    if (i+1)%n_chordwise_positions == 0:
                                        ## In case of using the same chordwise values for the same spanwise position
                                        lines_to_write.append('    prob.model.add_design_var(\'%s\', lower=lower_downwash, upper=upper_downwash) \n' %control_points[jdx])

                                        # Add constraint on design variable (needs to have the same name)
                                        jdx += 1
                                        # The idx is updated when the number of chordwise positions is reached

                                # NOTE (cleanup): unlike the other branches this increment sits inside the loop over the
                                #   control points (increments once per point); harmless as only region_number > 0 matters.
                                region_number += 1 # Update region number such that in the next loop the symmetry is checked
                    else:
                        prev_key = keys[int(key[-1]) - 1]
                        if movable_regions[key]['symmetric'] == movable_regions[prev_key]['symmetric']:
                            # The region is symmetric to a previously defined region, no need to update the control points
                            pass

                        elif 'right_roll' in movable_regions[key]['symmetric'] and 'left_roll' in movable_regions[prev_key]['symmetric'] and self.anti_symmetric_roll:
                            # If the regions are symmetric over the roll axis, the control points are also symmetric over the roll axis
                            pass

                        else:
                            for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                lines_to_write.append('    prob.model.add_design_var(\'%s\', lower=lower_downwash, upper=upper_downwash) \n' %cp_name)

            # Add constraints on the design variables (downwash values in flaperon region)
            keys = movable_regions.keys()
            keys = [*keys][:-2]
            region_number = 0
            for key in keys:
                control_points = movable_regions[key]['control_points']
                n_control_points = len(control_points)
                n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                chordwise_morphing = movable_regions[key]['chordwise_morphing']

                # NOTE (cleanup): prev_key is not used in this loop.
                prev_key = keys[int(key[-1]) - 1]
                if 'left_roll' in movable_regions[key]['symmetric'] or 'right_roll' in movable_regions[key]['symmetric']:
                    # The region is part of a flaperon region. We need to add a constraint on the sum of the aileron and flap inside the flaperon region

                    # Add constraint on the sum of the aileron and flap inside the flaperon region
                    for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                        lines_to_write.append('    prob.model.add_constraint(\'Flaperon_%s\', lower=wj_lower, upper=wj_upper_flap) \n' %cp_name)

            lines_to_write.append('    print(\'Design variables added and constrained\')  \n')

            lines_to_write.append('    # Add constraints based on analysis outputs  \n')
            lines_to_write.append('    prob.model.add_constraint(\'AoA\', lower=lower_AoA, upper=upper_AoA)  \n')
            lines_to_write.append('    prob.model.add_constraint(\'command_eta\', lower=lower_eta, upper=upper_eta) # Elevator deflection angle \n')

            lines_to_write.append('    # Add Roll-rate constraint  \n')
            lines_to_write.append('    prob.model.add_constraint(\'steady_state_roll_rate\', lower=lower_steady_state_roll_rate)  \n')

            lines_to_write.append('    # Add constraint on the limit loads  \n')

            for monpnt in monpnt_name_lst:
                # Run through all the monitoring points
                for load_type in self.load_types:
                    # Run through all the different load types (Fx, Fy, Fz, Mx, My, Mz)
                    lines_to_write.append('    prob.model.add_constraint(\'%s_%s\', lower=limit_loads[\'%s_%s_min\']/limit_loads[\'%s_%s_max\'], upper=limit_loads[\'%s_%s_max\']/limit_loads[\'%s_%s_max\'])  \n' %(load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt))

            lines_to_write.append('    print(\'Constraints added\')  \n')
            lines_to_write.append('    # Specify Objective  \n')
            lines_to_write.append('    prob.model.add_objective(objective)  \n')

            lines_to_write.append('    print(\'Objective added\')  \n')

            lines_to_write.append('    # Call setup  \n')
            lines_to_write.append('    prob.setup()  \n')

            lines_to_write.append('    # Set initial guess. Using initial guesses in list in script used to generate this .py script \n')
            region_number = 0
            for key in keys:
                # Get control points
                control_points = movable_regions[key]['control_points']
                n_control_points = len(control_points)
                chordwise_morphing = movable_regions[key]['chordwise_morphing']
                n_chordwise_positions = movable_regions[key]['n_chordwise_positions']

                if region_number == 0:
                    # Add initial guess in first region
                    jdx = 0
                    for i in range(n_control_points):

                        # Determine if the region is a HLD (flap) or an arbitrary movable region
                        if movable_regions[key]['symmetric'] == 'flap' or movable_regions[key]['symmetric'] == 'flaperon':
                            # The region is a flap, the flap is deployed to the maximum deflection angle as an initial guess

                            if chordwise_morphing:
                                ## When using different chordwise values for the same spanwise position
                                lines_to_write.append('    prob.set_val(\'%s\', %f) \n' %(control_points[i], CP_initial_guess_dict[control_points[i]]))

                            else:

                                if (i+1)%n_chordwise_positions == 0:
                                    ## In case of using the same chordwise values for the same spanwise position
                                    lines_to_write.append('    prob.set_val(\'%s\', %f) \n' %(control_points[jdx], CP_initial_guess_dict[control_points[jdx]]))
                                    jdx += 1
                                    # The idx is updated when the number of chordwise positions is reached

                        elif 'left_roll' in movable_regions[key]['symmetric']:
                            # The region behaves as an aileron. Hence the initial guess is the maximum deflection angle (wj_upper) (upwards on the right wing, multiplied with -1 on the left wing to get downward deflection on the left wing)
                            if chordwise_morphing:
                                ## When using different chordwise values for the same spanwise position
                                lines_to_write.append('    prob.set_val(\'%s\', %f) \n' %(control_points[i], CP_initial_guess_dict[control_points[i]]))

                            else:

                                if (i+1)%n_chordwise_positions == 0:
                                    ## In case of using the same chordwise values for the same spanwise position
                                    lines_to_write.append('    prob.set_val(\'%s\', %f) \n' %(control_points[jdx], CP_initial_guess_dict[control_points[jdx]]))
                                    jdx += 1
                                    # The idx is updated when the number of chordwise positions is reached

                        elif 'flaperon_left' in movable_regions[key]['symmetric']:
                            # The region is a flaperon, the initial guess is 0
                            if chordwise_morphing:
                                ## When using different chordwise values for the same spanwise position
                                lines_to_write.append('    prob.set_val(\'%s\', %f) \n' %(control_points[i], CP_initial_guess_dict[control_points[i]]))

                            else:

                                if (i+1)%n_chordwise_positions == 0:
                                    ## In case of using the same chordwise values for the same spanwise position
                                    lines_to_write.append('    prob.set_val(\'%s\', %f) \n' %(control_points[jdx], CP_initial_guess_dict[control_points[jdx]]))
                                    jdx += 1
                                    # The idx is updated when the number of chordwise positions is reached

                        else:
                            # Arbitrary movable region, initial guess is zero
                            if chordwise_morphing:
                                ## When using different chordwise values for the same spanwise position
                                lines_to_write.append('    prob.set_val(\'%s\', %f) \n' %(control_points[i], CP_initial_guess_dict[control_points[i]]))

                            else:

                                if (i+1)%n_chordwise_positions == 0:
                                    ## In case of using the same chordwise values for the same spanwise position
                                    lines_to_write.append('    prob.set_val(\'%s\', %f) \n' %(control_points[jdx], CP_initial_guess_dict[control_points[jdx]]))
                                    jdx += 1
                                    # The idx is updated when the number of chordwise positions is reached

                        region_number += 1 # Update region number such that in the next loop the symmetry is checked
                else:
                    # Add initial guess in the other regions
                    jdx = 0
                    for i in range(n_control_points):
                        prev_key = keys[int(key[-1]) - 1]
                        if movable_regions[key]['symmetric'] == movable_regions[prev_key]['symmetric']:
                            # The region is symmetric to a previously defined region, no need to update the control points
                            pass
                        elif 'right_roll' in movable_regions[key]['symmetric'] and 'left_roll' in movable_regions[prev_key]['symmetric'] and self.anti_symmetric_roll:
                                # If the regions are symmetric over the roll axis, the control points are also symmetric over the roll axis (only performed if the left_roll movable region has already been assigned)
                                pass

                        elif 'flaperon_right' in movable_regions[key]['symmetric'] and 'flaperon_left' in movable_regions[prev_key]['symmetric']:
                            # If the regions are symmetric over the roll axis, the control points are also symmetric over the roll axis
                            pass

                        else:
                            # Arbitrary movable region, initial guess is zero
                            if chordwise_morphing:
                                ## When using different chordwise values for the same spanwise position
                                lines_to_write.append('    prob.set_val(\'%s\', %f) \n' %(control_points[i], CP_initial_guess_dict[control_points[i]]))

                            else:

                                if (i+1)%n_chordwise_positions == 0:
                                    ## In case of using the same chordwise values for the same spanwise position
                                    lines_to_write.append('    prob.set_val(\'%s\', %f) \n' %(control_points[jdx], CP_initial_guess_dict[control_points[jdx]]))
                                    jdx += 1
                                    # The idx is updated when the number of chordwise positions is reached

            lines_to_write.append('    print(\'Run Optimisation\') \n')
            lines_to_write.append('    # Run the optimisation  \n')
            lines_to_write.append('    try:  \n')
            lines_to_write.append('        fail = prob.run_driver() \n')
            lines_to_write.append('        # Reset all optimisation properties and allow for new optimisation \n')
            lines_to_write.append('        prob.cleanup() \n')

            lines_to_write.append('    except Exception as e:  \n')
            lines_to_write.append('        print(job_name, \': Error in running optimisation: \', e)  \n')
            lines_to_write.append('        raise Exception(\'Error in running optimisation\')  \n')

            # Write new class used for the optimisation
            path_output_optimisation_prob = self.path_output_new_baseline_class
            new_file_name = 'Optimise_%s' %self.job_name
            run_optimisation_script = path_output_optimisation_prob + new_file_name + '.py'
            new_optimisation_file = open(run_optimisation_script, 'w')

            for line in lines_to_write:
                new_optimisation_file.writelines(line)

            new_optimisation_file.close()

            print('Optimisation problem created')
        except Exception as e:
            print('Error in creating optimisation problem: ', e)
            raise ValueError('Error in creating optimisation problem')

        ## Step 6: Dynamically import new class
        # Absolute path where the module (script) can be found

        module_path = run_optimisation_script

        # Name of the function which I want to import
        module_name = new_file_name

        # Dynamically import the module
        spec = util.spec_from_file_location(module_name, module_path)
        module = util.module_from_spec(spec)
        spec.loader.exec_module(module)

        # Get the function
        run_Optimisation = module.run_Optimisation

        print('Optimisation problem imported')

        ## Step 7: Run the optimisation
        try:
            # Run the optimisation problem
            run_Optimisation(self.optimiser_driver, self.optimiser_name, self.objective, self.job_name, self.problem_name, self.lower_downwash, self.upper_downwash, self.upper_downwash_flap, self.wj_lower, self.wj_upper, lower_AoA, upper_AoA, lower_eta, upper_eta, limit_loads, self.lower_steady_state_roll_rate, self.lower_hinge_moment, self.upper_hinge_moment, analysis_params, LK_params, baseline_params, movable_regions, self.wj_upper_flap)
        except Exception as e:
            print('Error in running optimisation: ', e)
            raise ValueError('Error in running optimisation')

    @staticmethod
    def _steady_template(case, parallel):
        """Return the default OpenMDAO template class file for ``steady_downwash_optimisation``.

        Parameters
        ----------
        case : str
            ``'roll'``, ``'MLA'`` or ``'roll_MLA'`` (see ``steady_downwash_optimisation``).
        parallel : bool
            True for the parallel roll template.

        Returns
        -------
        str
            File name of the template in ``self.path_output_baseline_class`` (the file that the
            former method with the same settings used).
        """
        if case == 'MLA':
            return 'loadskernel_trim_arbitrary_movable_baseline.py'
        if case == 'roll_MLA':
            return 'loadskernel_steady_roll_MLA_arbitrary_movable_baseline.py'
        if parallel:
            return 'loadskernel_steady_roll_movable_baseline_parallel.py'
        return 'loadskernel_steady_arbitrary_movable_baseline.py'

    def steady_downwash_optimisation(self, epsilon, flaperon_single_iter=None, case='roll', parallel=False,
                                     template=None):
        """Set up a steady (trim) downwash optimisation for roll, MLA or both, and generate its scripts.

        Merge of the four former methods ``Steady_downwash_optimisation``, ``MLA_optimisation``,
        ``Steady_downwash_optimisation_Roll_MLA`` and ``Steady_roll_downwash_optimisation_parallel``
        (these names still exist as thin wrappers). All use static control-point downwash.

        Main steps (what is generated in each step depends on the flags):

        1. Build ``analysis_params`` / ``LK_params`` and create the Loads Kernel model
           (``create_LK_model`` directly for the serial versions, ``self.create_model()`` for the
           parallel one).
        2. Collect ``baseline_params`` (downwash limits, objective, epsilon goals). For
           ``case='MLA'`` the downwash limits are first reduced by the HQ flaperon results with
           ``update_downwash_limits(flaperon_single_iter)``.
        3. Create the movable regions.
        4. Copy the OpenMDAO template class ``template`` to
           ``self.path_output_new_baseline_class + self.job_name + '.py'`` and insert the generated
           inputs and the flaperon / hinge-moment / monitoring-point outputs at the marker lines
           (with ``case='roll_MLA'`` every roll output is also generated with a ``_roll`` suffix).
        5. Load (or compute and save as ``limits_<job_name>.npy``) the limit loads, AoA / elevator
           limits and reference conditions.
        6. Generate the OpenMDAO driver script ``Optimise_<job_name>.py``. Serial: written as a
           function ``run_Optimisation(...)``, imported and run straight away. Parallel: the
           settings it needs are saved to ``Opt_info_<job_name>.npy`` (in ``self.path_input``) and
           the script must be run separately (e.g. under MPI).

        The code is selected with the flags ``parallel``, ``has_roll`` (``case`` is ``'roll'`` or
        ``'roll_MLA'``), ``has_MLA`` (``case`` is ``'MLA'`` or ``'roll_MLA'``) and ``case``;
        ``script_indent`` is the extra indentation of the generated lines inside
        ``run_Optimisation`` (4 spaces for the serial versions, else empty).

        Side effects: sets the model / job attributes, ``self.objective`` (for 'MLA' /
        'Cruise_perf'), the downwash-limit dictionaries (``case='MLA'``); writes the files listed
        above.

        Parameters
        ----------
        epsilon : float
            Weighting / goal value of the multi-objective formulation (hinge moment vs. loads).
        flaperon_single_iter : dict or None, optional
            Flaperon results of the HQ optimisation per letter key (see :meth:`extract_results`).
            Required for ``case='MLA'``, ignored otherwise.
        case : {'roll', 'MLA', 'roll_MLA'}, optional
            ``'roll'`` (default): steady roll, ``Flaperon_<cp>`` outputs and constraints (former
            ``Steady_downwash_optimisation``). ``'MLA'``: trim template, MLA constraints, HQ-reduced
            downwash limits (former ``MLA_optimisation``). ``'roll_MLA'``: both in one job (former
            ``Steady_downwash_optimisation_Roll_MLA``).
        parallel : bool, optional
            True: parallel finite differences (former ``Steady_roll_downwash_optimisation_parallel``);
            only for ``case='roll'``.
        template : str or None, optional
            File name of the OpenMDAO template class in ``self.path_output_baseline_class``.
            None (default): chosen by ``_steady_template(case, parallel)``. Note that the default
            parallel template, ``loadskernel_steady_roll_movable_baseline_parallel.py``, is not in
            the project.

        Raises
        ------
        ValueError
            For an unknown ``case``, ``parallel=True`` with a case other than ``'roll'``, or
            ``case='MLA'`` without ``flaperon_single_iter``.

        Returns
        -------
        None
        """
        if case not in ('roll', 'MLA', 'roll_MLA'):
            raise ValueError("case must be 'roll', 'MLA' or 'roll_MLA', not %r" % (case,))
        if parallel and case != 'roll':
            raise ValueError("parallel=True is only available for case='roll'")
        if case == 'MLA' and flaperon_single_iter is None:
            raise ValueError("case='MLA' needs flaperon_single_iter (the HQ flaperon results)")
        if template is None:
            template = self._steady_template(case, parallel)
        # Flags selecting the generated code (see docstring)
        has_roll = case in ('roll', 'roll_MLA')
        has_MLA = case in ('MLA', 'roll_MLA')
        # The serial script is written inside 'def run_Optimisation(...)': indent its body lines
        script_indent = '' if parallel else '    '


        # LoadsKernel run settings (i.e., which parts of the code to run)
        # During the optimisation only main is run
        pre=False
        main=True
        post=False
        test=False

        ## Dictionaries containing all analysis and LoadsKernel settings
        analysis_params = {
                        'n_spanwise_panels': self.n_spanwise_panels,
                        'n_chordwise_panels': self.n_chordwise_panels,
                        'manoeuvre': self.manoeuvre,
                        'load_factor': self.load_factor,
                        **({
                            'load_factor_MLA': self.load_factor_MLA,
                        } if case == 'roll_MLA' else {}),
                        'Mach_number': self.Mach_number,
                        'Mach_number_cruise': self.Mach_number_cruise,
                        'Altitude_key': self.Altitude_key,
                        'Altitude_FL_cruise': self.altitude_FL_cruise,
                        'Mass_key': self.Mass_key,
                        'roll_rate': self.roll_rate,
                        'pitch_rate': self.pitch_rate,
                        'yaw_rate': self.yaw_rate,
                        'roll_acceleration': self.roll_acceleration,
                        'pitch_acceleration': self.pitch_acceleration,
                        'yaw_acceleration': self.yaw_acceleration,
                        'dynamic_downwash_key': self.dynamic_downwash_key,
                        'avail_control_points': self.avail_control_points,
                        'n_wing_panels': self.n_wing_panels,
                        }

        LK_params = {
                    'job_name': self.job_name,
                    'path_input': self.path_input,
                    'path_output': self.path_output,
                    'path_input_JCL': self.path_input_JCL,
                    'pre': pre,
                    'main': main,
                    'post': post,
                    'test': test,
                    'path_output_history': self.path_output_history,
                    'path_destination': self.path_destination,
                    'reports_folder': self.reports_folder,
                    'destination_folder': self.destination_folder,
                    'job_name_report': self.job_name,
                    'path_output_baseline_class': self.path_output_baseline_class,
                    'path_output_new_baseline_class': self.path_output_new_baseline_class,
                    'Ma_analysis': self.Mach_number,
                    **({
                        'job_name_unsteady': self.job_name_unsteady,
                        'job_name_steady': self.job_name_steady,
                    } if case == 'roll_MLA' else {}),
        }

        # ----------- Start of analysis procedure -----------

        print('Start model creation')
        if parallel:
            ## Step 1: Create the model (by running pre=True in LoadsKernel)

            # For determining number of models for parallel finite difference
            self.multiple_models_steady = True
            self.multiple_models_unsteady = False

            # Only create steady model
            self.unsteady_model = False

            self.create_model()
        else:
            ## Step 1: Create the model (by running pre=True in LoadsKernel)
            create_LK_model(LK_params, self.baseline_file)
        print('Model created')

        ## Step 2: Collect baseline parameters
        baseline_params = {}
        baseline_params['wj_upper'] = self.wj_upper
        baseline_params['wj_lower'] = self.wj_lower
        baseline_params['wj_upper_flap'] = self.wj_upper_flap
        if not has_roll:
            baseline_params['HQ'] = False # Specify that the MLA analysis is being run
            self.HQ_MLA_question = False
        elif parallel:
            baseline_params['HQ'] = self.HQ_MLA_question # Specify that the MLA analysis is being run
            baseline_params['optimisation_objective'] = self.objective
        else:
            baseline_params['HQ'] = self.HQ_MLA_question # Specify that the MLA analysis is being run
        baseline_params['hinge_moment_scaling_factor'] = self.hinge_moment_scaling_factor
        if not has_roll:
            baseline_params['summed_Mx_RW_ref'] = 1 # Set to one. Do not normalise

        # Save epsilon inside the baseline_params: the generated class uses it in the coupled objective
        # 'Coupled_objective_MLA' = (1-epsilon)*summed_hinge_moment + epsilon*Mx_root_MLA/Mx_root_clean
        baseline_params['epsilon'] = epsilon

        # Save optimisation objective inside the baseline_params
        baseline_params['optimisation_objective'] = self.objective

        # Set the objective function output. Because we are analysing a multi-objective optimisation, the objective function is a dictionary containing the different objectives
        if baseline_params['optimisation_objective'] == 'MLA' or baseline_params['optimisation_objective'] == 'Cruise_perf':
            # Perform multi-objective optimisation
            self.objective = 'Objective_output'
            # epsilon is used as a constraint value to which the specific output needs to be equal. It is a fraction of the baseline value
            # For MLA we want epsilon to be 1 or smaller, and for cruise performance we want epsilon to be 1 or larger

            # Set the epsilon value for the specific output
            if baseline_params['optimisation_objective'] == 'MLA':
                baseline_params['Mx_right_wing_root_goal'] = epsilon
            elif baseline_params['optimisation_objective'] == 'Cruise_perf':
                baseline_params['Cd_ind_goal'] = epsilon

        else:
            # Perform single-objective optimisation
            self.objective = self.objective
            # epsilon is used as a constraint value to which the specific output needs to be equal. It is a fraction of the baseline value
            # For MLA we want epsilon to be 1 or smaller, and for cruise performance we want epsilon to be 1 or larger

        print('Baseline parameters found')

        ## Step 3: Create the movable regions
        # Extract the model properties
        model_props = get_model_props(self.job_name, self.path_output, self.n_spanwise_panels, self.n_chordwise_panels, self.n_spanwise_panels_VTP, self.n_chordwise_panels_VTP, self.n_spanwise_panels_HTP, self.n_chordwise_panels_HTP, self.n_spanwise_panels_outboard, self.n_chordwise_panels_outboard, self.n_spanwise_panels_inboard, self.n_chordwise_panels_inboard)
        model_props['arbit_wing'] = self.arbit_wing
        analysis_params['model_props'] = model_props
        print('Model properties extracted')

        if self.split_movables:
            # The movable regions have been split into separate movable regions at specified span fractions

            start_pos = self.start_pos_MLA
            stop_pos = self.stop_pos_MLA

            movable_type = self.movable_type_MLA
            rigid_list = self.rigid_list_MLA
            chordwise_morphing = self.chordwise_morphing_MLA

            n_regions = len(start_pos)*2

            chord_fraction = self.chord_fraction

            global_spanwise_spacing = self.spanwise_spacing  # [m] Spacing between the spanwise positions of the movable regions

            # Number of chordwise control points in the movable region
            # (inputGrid generation uses linspace, so different numbers of chordwise positions are supported)
            n_chordwise_positions = self.n_chordwise_positions

            # Order of B-spline in x and y directions
            global_polyOrderX = self.polyOrderX
            global_polyOrderY = self.polyOrderY

            # Sample size of the B-spline
            global_sample_size = self.n_spanwise_panels*2

            spanwise_spacing = np.array([global_spanwise_spacing]*n_regions)
            polyOrderX = np.array([global_polyOrderX]*n_regions)
            polyOrderY = np.array([global_polyOrderY]*n_regions)
            sample_size = np.array([global_sample_size]*n_regions)

            movable_regions, n_spanwise_DLM_movable_panels = self.get_movable_regions(n_regions, start_pos, stop_pos, chord_fraction, movable_type, rigid_list, chordwise_morphing, spanwise_spacing, n_chordwise_positions, polyOrderX, polyOrderY, sample_size, model_props)
        else:
            # The movable regions are defined as one movable region
            movable_regions, n_spanwise_DLM_movable_panels = self.define_movable_regions(model_props, baseline_params)

        LE_HTP = model_props['LE_HTP']
        x_LE_HTP= LE_HTP[:, 0]
        y_LE_HTP= LE_HTP[:, 1]
        z_LE_HTP= LE_HTP[:, 2]

        # Determine front of the HTP (in chordwise direction, necessary for time delay of FIR filter)
        front_LE_HTP = np.min(x_LE_HTP)
        # Add position of HTP LE to movable_regions
        movable_regions['front_LE_HTP'] = front_LE_HTP

        print('Movable regions created')

        # Step 4: Update the optimisation class to include all control points
        try:
            baseline_class_file = open(self.path_output_baseline_class + template, 'r')
            print('Baseline class file opened')

            new_class_file_name = self.job_name

            new_class_file = open(self.path_output_new_baseline_class + new_class_file_name + '.py', 'w')

            lines = baseline_class_file.readlines()

            # Copy the template line by line; at the marker lines insert the generated code
            for line in lines:
                if not has_roll:
                    if 'self.add_input(' in line:
                        keys = movable_regions.keys()
                        keys = [*keys][:-2]
                        idx = 0
                        for key in keys:
                            control_points = movable_regions[key]['control_points']
                            n_control_points = len(control_points)
                            n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                            chordwise_morphing = movable_regions[key]['chordwise_morphing']

                            if idx == 0 or not self._mirrors_previous_region(movable_regions, keys, key, check_flaperon_roll=False):
                                for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                    new_CP_line = '        self.add_input(\'%s\', val=0.0, desc= \'Control point %s\') \n' %(cp_name, cp_name)
                                    new_class_file.write(new_CP_line)
                            idx += 1

                        new_class_file.write('\n')

                        # Add the downwash inputs as outputs which can be constrained
                        keys = movable_regions.keys()
                        keys = [*keys][:-2]
                        idx = 0
                        for key in keys:
                            control_points = movable_regions[key]['control_points']
                            n_control_points = len(control_points)
                            n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                            chordwise_morphing = movable_regions[key]['chordwise_morphing']

                            if idx == 0 or not self._mirrors_previous_region(movable_regions, keys, key, check_flaperon_roll=False):
                                for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                    new_CP_line = '        self.add_output(\'%s_con\', val=0.0, desc= \'Control point %s constraint\') \n' %(cp_name, cp_name)
                                    new_class_file.write(new_CP_line)
                            idx += 1

                    elif 'self.add_output(\'Hinge_moment\', val=0.0, desc=\'Hinge moment at maximum deflection\')' in line:
                        # Add the hinge moment output for each spanwise DLM panel position
                        for j in range(n_spanwise_DLM_movable_panels*2):
                            # We need to add the hinge moment for both the left and right wing (hence the *2)
                            # Order is from left tip to right tip
                            new_hinge_moment_line = '        self.add_output(\'Hinge_moment_%s\', val=0.0, desc=\'Hinge moment at maximum deflection for spanwise DLM panel %s\') \n' %(j, j)
                            new_class_file.write(new_hinge_moment_line)

                        new_class_file.write('\n')

                        ## Add outputs for the limit load constraints

                        # Read the monitoring points names from the monpnt_name_lst.npy file inside the input folder
                        monpnt_name_lst = np.load(self.path_input + 'monpnt_name_lst.npy', allow_pickle=True)

                        # Add the monitoring points names to the baseline_params
                        baseline_params['monpnt_name_lst'] = monpnt_name_lst
                        baseline_params['n_monpnt_per_wing'] = self.n_monpnt_per_wing

                        # Add the outputs for the limit load constraints

                        for monpnt in monpnt_name_lst:
                            for load_type in self.load_types:
                                new_monpnt_line = '        self.add_output(\'%s_%s\', val=0.0, desc=\'Monitoring point %s_%s\') \n' %(load_type, monpnt, load_type, monpnt)
                                new_class_file.write(new_monpnt_line)

                        new_class_file.write('\n')

                        ## Add output for left and right root wing loads
                        # Left wing
                        new_class_file.write('        self.add_output(\'Fx_root_left\', val=0.0, desc=\'Fx (fore-aft) left wing root\') \n')
                        new_class_file.write('        self.add_output(\'Fy_root_left\', val=0.0, desc=\'Fy (towards tip) left wing root\') \n')
                        new_class_file.write('        self.add_output(\'Fz_root_left\', val=0.0, desc=\'Vertical force at the root of the wing\') \n')
                        new_class_file.write('        self.add_output(\'Mx_root_left\', val=0.0, desc=\'Bending moment at the root of the wing\') \n')
                        new_class_file.write('        self.add_output(\'My_root_left\', val=0.0, desc=\'Torsion moment at the root of the wing\') \n')
                        new_class_file.write('        self.add_output(\'Mz_root_left\', val=0.0, desc=\'lead-lag moment at the root of the wing\') \n')

                        # Right wing
                        new_class_file.write('        self.add_output(\'Fx_root_right\', val=0.0, desc=\'Fx (fore-aft) right wing root\') \n')
                        new_class_file.write('        self.add_output(\'Fy_root_right\', val=0.0, desc=\'Fy (towards tip) right wing root\') \n')
                        new_class_file.write('        self.add_output(\'Fz_root_right\', val=0.0, desc=\'Vertical force at the root of the wing\') \n')
                        new_class_file.write('        self.add_output(\'Mx_root_right\', val=0.0, desc=\'Bending moment at the root of the wing\') \n')
                        new_class_file.write('        self.add_output(\'My_root_right\', val=0.0, desc=\'Torsion moment at the root of the wing\') \n')
                        new_class_file.write('        self.add_output(\'Mz_root_right\', val=0.0, desc=\'lead-lag moment at the root of the wing\') \n')

                        new_class_file.write('\n')
                        ## Create objective value (used for the optimisation): Summed hinge moment + sum of the right wing root bending moment (Mx_root_right)
                        new_class_file.write('        self.add_output(\'Coupled_objective_MLA\', val=0.0, desc=\'Objective value for the optimisation problem\') \n')

                    elif 'outputs[\'Hinge_moment\'] = hinge_moments[0]' in line:
                        # Update the hinge moment output for each spanwise DLM panel position
                        for j in range(n_spanwise_DLM_movable_panels*2):
                            # We need to add the hinge moment for both the left and right wing (hence the *2)
                            # Order is from left tip to the right tip
                            new_hinge_moment_line = '        outputs[\'Hinge_moment_%s\'] = hinge_moments[%s] \n' %(j, j)
                            new_class_file.write(new_hinge_moment_line)

                        new_class_file.write('\n')

                        ## Add outputs for downwash constraints
                        # Necessary to assign the correct control point to the correct output: idx is used to extract the control point and jdx is used to assign the correct output
                        # idx is reset to 0 when a new region is encountered, as the control points are defined for each region
                        # jdx is increased by 1 every time a new output is added. This is independent of the region
                        idx = 0
                        jdx = 0
                        for key in keys:
                            control_points = movable_regions[key]['control_points']
                            n_control_points = len(control_points)
                            n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                            chordwise_morphing = movable_regions[key]['chordwise_morphing']

                            ## Add outputs for the downwash value constraints on the ailerons
                            if idx != 0:
                                prev_key = keys[int(key[-1]) - 1]
                                if movable_regions[key]['symmetric'] == movable_regions[prev_key]['symmetric']:
                                    # The region is symmetric to a previously defined region, no need to update the control points
                                    pass
                                else:
                                    # Reset kdx when a new region is encountered
                                    for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                        new_downwash_line = '        outputs[\'%s_con\'] = inputs[\'%s\'] \n' %(cp_name, cp_name)
                                        new_class_file.write(new_downwash_line)
                            else:
                                # Reset kdx when a new region is encountered
                                for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                    new_downwash_line = '        outputs[\'%s_con\'] = inputs[\'%s\'] \n' %(cp_name, cp_name)
                                    new_class_file.write(new_downwash_line)

                            idx += 1

                        new_class_file.write('\n')

                        ## Add outputs for the limit load constraints
                        for monpnt in monpnt_name_lst:
                            for load_type in self.load_types:
                                new_monpnt_line = '        outputs[\'%s_%s\'] = loads_dict_arbit[\'%s_%s\']/limit_loads[\'%s_%s_max\'] \n' %(load_type, monpnt, load_type, monpnt, load_type, monpnt)
                                new_class_file.write(new_monpnt_line)

                        new_class_file.write('\n')

                        ## Add output for left and right root wing loads
                        # Left wing
                        new_class_file.write('        outputs[\'Fx_root_left\'] = loads_dict_arbit[\'Fx_MP_%i\']/baseline_params[\'Fx_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                        new_class_file.write('        outputs[\'Fy_root_left\'] = loads_dict_arbit[\'Fy_MP_%i\']/baseline_params[\'Fy_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                        new_class_file.write('        outputs[\'Fz_root_left\'] = loads_dict_arbit[\'Fz_MP_%i\']/baseline_params[\'Fz_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                        new_class_file.write('        outputs[\'Mx_root_left\'] = loads_dict_arbit[\'Mx_MP_%i\']/baseline_params[\'Mx_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                        new_class_file.write('        outputs[\'My_root_left\'] = loads_dict_arbit[\'My_MP_%i\']/baseline_params[\'My_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                        new_class_file.write('        outputs[\'Mz_root_left\'] = loads_dict_arbit[\'Mz_MP_%i\']/baseline_params[\'Mz_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))

                        # Right wing
                        new_class_file.write('        outputs[\'Fx_root_right\'] = loads_dict_arbit[\'Fx_MP_%i\']/baseline_params[\'Fx_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'Fy_root_right\'] = loads_dict_arbit[\'Fy_MP_%i\']/baseline_params[\'Fy_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'Fz_root_right\'] = loads_dict_arbit[\'Fz_MP_%i\']/baseline_params[\'Fz_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'Mx_root_right\'] = loads_dict_arbit[\'Mx_MP_%i\']/baseline_params[\'Mx_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'My_root_right\'] = loads_dict_arbit[\'My_MP_%i\']/baseline_params[\'My_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'Mz_root_right\'] = loads_dict_arbit[\'Mz_MP_%i\']/baseline_params[\'Mz_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))

                        new_class_file.write('\n')
                        ## Create objective value (used for the optimisation): Summed hinge moment + sum of the right wing root bending moment (Mx_root_right)
                        new_class_file.write('        outputs[\'Coupled_objective_MLA\'] = (1-epsilon)*summed_hinge_moment + epsilon*loads_dict_arbit[\'Mx_MP_%i\']/baseline_params[\'Mx_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))

                    else:
                        new_class_file.write(line)
                elif case == 'roll_MLA':
                    if 'self.add_input(\'baseline_key\', val=\'baseline\', desc=\'Key to update the control points\')' in line:
                        keys = movable_regions.keys()
                        keys = [*keys][:-2]
                        idx = 0
                        for key in keys:
                            control_points = movable_regions[key]['control_points']
                            n_control_points = len(control_points)
                            n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                            chordwise_morphing = movable_regions[key]['chordwise_morphing']

                            print(key)  # debug output of the processed region key

                            if idx == 0 or not self._mirrors_previous_region(movable_regions, keys, key):
                                for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                    new_CP_line = '        self.add_input(\'%s\', val=0.0, desc= \'Control point %s\') \n' %(cp_name, cp_name)
                                    new_class_file.write(new_CP_line)
                            idx += 1

                        new_class_file.write('\n')

                        ## Roll flaperon constraints
                        keys = movable_regions.keys()
                        keys = [*keys][:-2]
                        idx = 0
                        for key in keys:
                            control_points = movable_regions[key]['control_points']
                            n_control_points = len(control_points)
                            n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                            chordwise_morphing = movable_regions[key]['chordwise_morphing']

                            if 'left_roll' in movable_regions[key]['symmetric'] or 'right_roll' in movable_regions[key]['symmetric']:
                                # The region is part of a flaperon region. We need to add an output for the flaperon region
                                # These outputs need to be added as they are used in the constraints to make sure the sum of the aileron and flap inside the flaperon region is less than the wj_lower and wj_upper_flap
                                for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                    new_flaperon_line = '        self.add_output(\'Flaperon_%s_roll\', val=0.0, desc=\'Flaperon region %s downwash constraint\') \n' %(cp_name, cp_name)
                                    new_class_file.write(new_flaperon_line)

                            new_class_file.write('\n')

                        ## MLA flaperon constraint
                        keys = movable_regions.keys()
                        keys = [*keys][:-2]
                        idx = 0
                        for key in keys:
                            control_points = movable_regions[key]['control_points']
                            n_control_points = len(control_points)
                            n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                            chordwise_morphing = movable_regions[key]['chordwise_morphing']

                            if 'left_roll' in movable_regions[key]['symmetric'] or 'right_roll' in movable_regions[key]['symmetric']:
                                # The region is part of a flaperon region. We need to add an output for the flaperon region
                                # These outputs need to be added as they are used in the constraints to make sure the sum of the aileron and flap inside the flaperon region is less than the wj_lower and wj_upper_flap
                                for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                    new_flaperon_line = '        self.add_output(\'Flaperon_%s\', val=0.0, desc=\'Flaperon region %s downwash constraint\') \n' %(cp_name, cp_name)
                                    new_class_file.write(new_flaperon_line)

                            new_class_file.write('\n')

                    elif 'self.add_output(\'Hinge_moment_roll\', val=0.0, desc=\'Hinge moment at maximum deflection\')' in line:
                        # Add the hinge moment output for each spanwise DLM panel position
                        for j in range(n_spanwise_DLM_movable_panels*2):
                            # We need to add the hinge moment for both the left and right wing (hence the *2)
                            # Order is from left tip to right tip
                            new_hinge_moment_line = '        self.add_output(\'Hinge_moment_%s_roll\', val=0.0, desc=\'Hinge moment at maximum deflection for spanwise DLM panel %s\') \n' %(j, j)
                            new_class_file.write(new_hinge_moment_line)

                        new_class_file.write('\n')

                        ## Add outputs for the limit load constraints

                        # Read the monitoring points names from the monpnt_name_lst.npy file inside the input folder
                        monpnt_name_lst = np.load(self.path_input + 'monpnt_name_lst.npy', allow_pickle=True)

                        # Add the monitoring points names to the baseline_params
                        baseline_params['monpnt_name_lst'] = monpnt_name_lst
                        baseline_params['n_monpnt_per_wing'] = self.n_monpnt_per_wing

                        # Add the outputs for the limit load constraints

                        for monpnt in monpnt_name_lst:
                            for load_type in self.load_types:
                                new_monpnt_line = '        self.add_output(\'%s_%s_roll\', val=0.0, desc=\'Monitoring point %s_%s\') \n' %(load_type, monpnt, load_type, monpnt)
                                new_class_file.write(new_monpnt_line)

                        new_class_file.write('\n')

                        ## Add output for left and right root wing loads
                        # Left wing
                        new_class_file.write('        self.add_output(\'Fx_root_left_roll\', val=0.0, desc=\'Fx (fore-aft) left wing root\') \n')
                        new_class_file.write('        self.add_output(\'Fy_root_left_roll\', val=0.0, desc=\'Fy (towards tip) left wing root\') \n')
                        new_class_file.write('        self.add_output(\'Fz_root_left_roll\', val=0.0, desc=\'Vertical force at the root of the wing\') \n')
                        new_class_file.write('        self.add_output(\'Mx_root_left_roll\', val=0.0, desc=\'Bending moment at the root of the wing\') \n')
                        new_class_file.write('        self.add_output(\'My_root_left_roll\', val=0.0, desc=\'Torsion moment at the root of the wing\') \n')
                        new_class_file.write('        self.add_output(\'Mz_root_left_roll\', val=0.0, desc=\'lead-lag moment at the root of the wing\') \n')

                        # Right wing
                        new_class_file.write('        self.add_output(\'Fx_root_right_roll\', val=0.0, desc=\'Fx (fore-aft) right wing root\') \n')
                        new_class_file.write('        self.add_output(\'Fy_root_right_roll\', val=0.0, desc=\'Fy (towards tip) right wing root\') \n')
                        new_class_file.write('        self.add_output(\'Fz_root_right_roll\', val=0.0, desc=\'Vertical force at the root of the wing\') \n')
                        new_class_file.write('        self.add_output(\'Mx_root_right_roll\', val=0.0, desc=\'Bending moment at the root of the wing\') \n')
                        new_class_file.write('        self.add_output(\'My_root_right_roll\', val=0.0, desc=\'Torsion moment at the root of the wing\') \n')
                        new_class_file.write('        self.add_output(\'Mz_root_right_roll\', val=0.0, desc=\'lead-lag moment at the root of the wing\') \n')

                        new_class_file.write('\n')

                    elif 'self.add_output(\'Hinge_moment\', val=0.0, desc=\'Hinge moment at maximum deflection\')' in line:
                        # Add the hinge moment output for each spanwise DLM panel position
                        for j in range(n_spanwise_DLM_movable_panels*2):
                            # We need to add the hinge moment for both the left and right wing (hence the *2)
                            # Order is from left tip to right tip
                            new_hinge_moment_line = '        self.add_output(\'Hinge_moment_%s\', val=0.0, desc=\'Hinge moment at maximum deflection for spanwise DLM panel %s\') \n' %(j, j)
                            new_class_file.write(new_hinge_moment_line)

                        new_class_file.write('\n')

                        ## Add outputs for the limit load constraints

                        # Read the monitoring points names from the monpnt_name_lst.npy file inside the input folder
                        monpnt_name_lst = np.load(self.path_input + 'monpnt_name_lst.npy', allow_pickle=True)

                        # Add the monitoring points names to the baseline_params
                        baseline_params['monpnt_name_lst'] = monpnt_name_lst
                        baseline_params['n_monpnt_per_wing'] = self.n_monpnt_per_wing

                        # Add the outputs for the limit load constraints

                        for monpnt in monpnt_name_lst:
                            for load_type in self.load_types:
                                new_monpnt_line = '        self.add_output(\'%s_%s\', val=0.0, desc=\'Monitoring point %s_%s\') \n' %(load_type, monpnt, load_type, monpnt)
                                new_class_file.write(new_monpnt_line)

                        new_class_file.write('\n')

                        ## Add output for left and right root wing loads
                        # Left wing
                        new_class_file.write('        self.add_output(\'Fx_root_left\', val=0.0, desc=\'Fx (fore-aft) left wing root\') \n')
                        new_class_file.write('        self.add_output(\'Fy_root_left\', val=0.0, desc=\'Fy (towards tip) left wing root\') \n')
                        new_class_file.write('        self.add_output(\'Fz_root_left\', val=0.0, desc=\'Vertical force at the root of the wing\') \n')
                        new_class_file.write('        self.add_output(\'Mx_root_left\', val=0.0, desc=\'Bending moment at the root of the wing\') \n')
                        new_class_file.write('        self.add_output(\'My_root_left\', val=0.0, desc=\'Torsion moment at the root of the wing\') \n')
                        new_class_file.write('        self.add_output(\'Mz_root_left\', val=0.0, desc=\'lead-lag moment at the root of the wing\') \n')

                        # Right wing
                        new_class_file.write('        self.add_output(\'Fx_root_right\', val=0.0, desc=\'Fx (fore-aft) right wing root\') \n')
                        new_class_file.write('        self.add_output(\'Fy_root_right\', val=0.0, desc=\'Fy (towards tip) right wing root\') \n')
                        new_class_file.write('        self.add_output(\'Fz_root_right\', val=0.0, desc=\'Vertical force at the root of the wing\') \n')
                        new_class_file.write('        self.add_output(\'Mx_root_right\', val=0.0, desc=\'Bending moment at the root of the wing\') \n')
                        new_class_file.write('        self.add_output(\'My_root_right\', val=0.0, desc=\'Torsion moment at the root of the wing\') \n')
                        new_class_file.write('        self.add_output(\'Mz_root_right\', val=0.0, desc=\'lead-lag moment at the root of the wing\') \n')

                        new_class_file.write('\n')

                    elif 'outputs[\'Hinge_moment_roll\'] = hinge_moments[0]' in line:
                        # Update the hinge moment output for each spanwise DLM panel position
                        for j in range(n_spanwise_DLM_movable_panels*2):
                            # We need to add the hinge moment for both the left and right wing (hence the *2)
                            # Order is from left tip to the right tip
                            new_hinge_moment_line = '        outputs[\'Hinge_moment_%s_roll\'] = hinge_moments[%s] \n' %(j, j)
                            new_class_file.write(new_hinge_moment_line)

                        new_class_file.write('\n')
                        new_class_file.write('\n')

                        # Add the output which is related to the flaperon behaviour (for the constraints the flaperon region is treated as one region) [Only for 6 regions, the sum of the aileron and flap inside the flaperon region needs to be less than the wj_lower and wj_upper]

                        keys = movable_regions.keys()
                        keys = [*keys][:-2]

                        # Necessary to assign the correct control point to the correct output: idx is used to extract the control point and jdx is used to assign the correct output
                        # idx is reset to 0 when a new region is encountered, as the control points are defined for each region
                        # jdx is increased by 1 every time a new output is added. This is independent of the region
                        idx = 0
                        jdx = 0
                        for key in keys:
                            control_points = movable_regions[key]['control_points']
                            n_control_points = len(control_points)
                            n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                            chordwise_morphing = movable_regions[key]['chordwise_morphing']

                            # idx is reset to 0 when a new region is encountered
                            idx = 0

                            if 'left_roll' in movable_regions[key]['symmetric'] or 'right_roll' in movable_regions[key]['symmetric']:
                                # The region is part of a flaperon region. We need to add an output for the flaperon region
                                # The flap region of the flaperon is the 2nd entry after the aileron region of the flaperon,
                                # region order: ['flap', 'flap', 'left_roll', 'right_roll', 'flaperon_left', 'flaperon_right']

                                for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                    new_flaperon_line = '        outputs[\'Flaperon_%s_roll\'] = flaperon_constraint_lst[%i] \n' %(cp_name, jdx)
                                    new_class_file.write(new_flaperon_line)
                                    jdx += 1

                        ## Add outputs for the limit load constraints
                        for monpnt in monpnt_name_lst:
                            for load_type in self.load_types:
                                new_monpnt_line = '        outputs[\'%s_%s_roll\'] = loads_dict_arbit[\'%s_%s\']/limit_loads[\'%s_%s_max\'] \n' %(load_type, monpnt, load_type, monpnt, load_type, monpnt)
                                new_class_file.write(new_monpnt_line)

                        new_class_file.write('\n')

                        ## Add output for left and right root wing loads
                        # Left wing
                        new_class_file.write('        outputs[\'Fx_root_left_roll\'] = loads_dict_arbit[\'Fx_MP_%i\']/baseline_params[\'Fx_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                        new_class_file.write('        outputs[\'Fy_root_left_roll\'] = loads_dict_arbit[\'Fy_MP_%i\']/baseline_params[\'Fy_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                        new_class_file.write('        outputs[\'Fz_root_left_roll\'] = loads_dict_arbit[\'Fz_MP_%i\']/baseline_params[\'Fz_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                        new_class_file.write('        outputs[\'Mx_root_left_roll\'] = loads_dict_arbit[\'Mx_MP_%i\']/baseline_params[\'Mx_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                        new_class_file.write('        outputs[\'My_root_left_roll\'] = loads_dict_arbit[\'My_MP_%i\']/baseline_params[\'My_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                        new_class_file.write('        outputs[\'Mz_root_left_roll\'] = loads_dict_arbit[\'Mz_MP_%i\']/baseline_params[\'Mz_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))

                        # Right wing
                        new_class_file.write('        outputs[\'Fx_root_right_roll\'] = loads_dict_arbit[\'Fx_MP_%i\']/baseline_params[\'Fx_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'Fy_root_right_roll\'] = loads_dict_arbit[\'Fy_MP_%i\']/baseline_params[\'Fy_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'Fz_root_right_roll\'] = loads_dict_arbit[\'Fz_MP_%i\']/baseline_params[\'Fz_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'Mx_root_right_roll\'] = loads_dict_arbit[\'Mx_MP_%i\']/baseline_params[\'Mx_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'My_root_right_roll\'] = loads_dict_arbit[\'My_MP_%i\']/baseline_params[\'My_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'Mz_root_right_roll\'] = loads_dict_arbit[\'Mz_MP_%i\']/baseline_params[\'Mz_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))

                        new_class_file.write('\n')

                    elif 'outputs[\'Hinge_moment\'] = hinge_moments[0]' in line:
                        # Update the hinge moment output for each spanwise DLM panel position
                        for j in range(n_spanwise_DLM_movable_panels*2):
                            # We need to add the hinge moment for both the left and right wing (hence the *2)
                            # Order is from left tip to the right tip
                            new_hinge_moment_line = '        outputs[\'Hinge_moment_%s\'] = hinge_moments[%s] \n' %(j, j)
                            new_class_file.write(new_hinge_moment_line)

                        new_class_file.write('\n')
                        new_class_file.write('\n')

                        # Add the output which is related to the flaperon behaviour (for the constraints the flaperon region is treated as one region) [Only for 6 regions, the sum of the aileron and flap inside the flaperon region needs to be less than the wj_lower and wj_upper]

                        keys = movable_regions.keys()
                        keys = [*keys][:-2]

                        # Necessary to assign the correct control point to the correct output: idx is used to extract the control point and jdx is used to assign the correct output
                        # idx is reset to 0 when a new region is encountered, as the control points are defined for each region
                        # jdx is increased by 1 every time a new output is added. This is independent of the region
                        idx = 0
                        jdx = 0
                        for key in keys:
                            control_points = movable_regions[key]['control_points']
                            n_control_points = len(control_points)
                            n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                            chordwise_morphing = movable_regions[key]['chordwise_morphing']

                            # idx is reset to 0 when a new region is encountered
                            idx = 0

                            if 'left_roll' in movable_regions[key]['symmetric'] or 'right_roll' in movable_regions[key]['symmetric']:
                                # The region is part of a flaperon region. We need to add an output for the flaperon region
                                # The flap region of the flaperon is the 2nd entry after the aileron region of the flaperon,
                                # region order: ['flap', 'flap', 'left_roll', 'right_roll', 'flaperon_left', 'flaperon_right']

                                for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                    new_flaperon_line = '        outputs[\'Flaperon_%s\'] = flaperon_constraint_lst[%i] \n' %(cp_name, jdx)
                                    new_class_file.write(new_flaperon_line)
                                    jdx += 1

                        ## Add outputs for the limit load constraints
                        for monpnt in monpnt_name_lst:
                            for load_type in self.load_types:
                                new_monpnt_line = '        outputs[\'%s_%s\'] = loads_dict_arbit[\'%s_%s\']/limit_loads[\'%s_%s_max\'] \n' %(load_type, monpnt, load_type, monpnt, load_type, monpnt)
                                new_class_file.write(new_monpnt_line)

                        new_class_file.write('\n')

                        ## Add output for left and right root wing loads. Normalise with the 2.5g pull-up manoeuvre loads
                        # Left wing
                        new_class_file.write('        outputs[\'Fx_root_left\'] = loads_dict_arbit[\'Fx_MP_%i\']/baseline_params[\'Fx_MP_%i_pos_MLA\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                        new_class_file.write('        outputs[\'Fy_root_left\'] = loads_dict_arbit[\'Fy_MP_%i\']/baseline_params[\'Fy_MP_%i_pos_MLA\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                        new_class_file.write('        outputs[\'Fz_root_left\'] = loads_dict_arbit[\'Fz_MP_%i\']/baseline_params[\'Fz_MP_%i_pos_MLA\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                        new_class_file.write('        outputs[\'Mx_root_left\'] = loads_dict_arbit[\'Mx_MP_%i\']/baseline_params[\'Mx_MP_%i_pos_MLA\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                        new_class_file.write('        outputs[\'My_root_left\'] = loads_dict_arbit[\'My_MP_%i\']/baseline_params[\'My_MP_%i_pos_MLA\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                        new_class_file.write('        outputs[\'Mz_root_left\'] = loads_dict_arbit[\'Mz_MP_%i\']/baseline_params[\'Mz_MP_%i_pos_MLA\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))

                        # Right wing
                        new_class_file.write('        outputs[\'Fx_root_right\'] = loads_dict_arbit[\'Fx_MP_%i\']/baseline_params[\'Fx_MP_%i_pos_MLA\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'Fy_root_right\'] = loads_dict_arbit[\'Fy_MP_%i\']/baseline_params[\'Fy_MP_%i_pos_MLA\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'Fz_root_right\'] = loads_dict_arbit[\'Fz_MP_%i\']/baseline_params[\'Fz_MP_%i_pos_MLA\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'Mx_root_right\'] = loads_dict_arbit[\'Mx_MP_%i\']/baseline_params[\'Mx_MP_%i_pos_MLA\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'My_root_right\'] = loads_dict_arbit[\'My_MP_%i\']/baseline_params[\'My_MP_%i_pos_MLA\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'Mz_root_right\'] = loads_dict_arbit[\'Mz_MP_%i\']/baseline_params[\'Mz_MP_%i_pos_MLA\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))

                        new_class_file.write('\n')

                    else:
                        new_class_file.write(line)
                elif parallel:
                    if 'self.add_input(\'baseline_key\', val=\'baseline\', desc=\'Key to update the control points\')' in line:
                        keys = movable_regions.keys()
                        keys = [*keys][:-2]
                        idx = 0
                        for key in keys:
                            control_points = movable_regions[key]['control_points']
                            n_control_points = len(control_points)
                            n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                            chordwise_morphing = movable_regions[key]['chordwise_morphing']

                            if idx == 0 or not self._mirrors_previous_region(movable_regions, keys, key):
                                for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                    new_CP_line = '        self.add_input(\'%s\', val=0.0, desc= \'Control point %s\') \n' %(cp_name, cp_name)
                                    new_class_file.write(new_CP_line)
                            idx += 1

                        new_class_file.write('\n')

                        keys = movable_regions.keys()
                        keys = [*keys][:-2]
                        idx = 0
                        for key in keys:
                            control_points = movable_regions[key]['control_points']
                            n_control_points = len(control_points)
                            n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                            chordwise_morphing = movable_regions[key]['chordwise_morphing']

                            if 'left_roll' in movable_regions[key]['symmetric'] or 'right_roll' in movable_regions[key]['symmetric']:
                                # The region is part of a flaperon region. We need to add an output for the flaperon region
                                # These outputs need to be added as they are used in the constraints to make sure the sum of the aileron and flap inside the flaperon region is less than the wj_lower and wj_upper_flap
                                for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                    new_flaperon_line = '        self.add_output(\'Flaperon_%s\', val=0.0, desc=\'Flaperon region %s\') \n' %(cp_name, cp_name)
                                    new_class_file.write(new_flaperon_line)

                            new_class_file.write('\n')

                    elif 'self.add_output(\'Hinge_moment\', val=0.0, desc=\'Hinge moment at maximum deflection\')' in line:
                        # Add the hinge moment output for each spanwise DLM panel position
                        for j in range(n_spanwise_DLM_movable_panels*2):
                            # We need to add the hinge moment for both the left and right wing (hence the *2)
                            # Order is from left tip to right tip
                            new_hinge_moment_line = '        self.add_output(\'Hinge_moment_%s\', val=0.0, desc=\'Hinge moment at maximum deflection for spanwise DLM panel %s\') \n' %(j, j)
                            new_class_file.write(new_hinge_moment_line)

                        new_class_file.write('\n')

                        ## Add outputs for the limit load constraints

                        # Read the monitoring points names from the monpnt_name_lst.npy file inside the input folder
                        monpnt_name_lst = np.load(self.path_input + 'monpnt_name_lst.npy', allow_pickle=True)

                        # Add the monitoring points names to the baseline_params
                        baseline_params['monpnt_name_lst'] = monpnt_name_lst
                        baseline_params['n_monpnt_per_wing'] = self.n_monpnt_per_wing

                        # Add the outputs for the limit load constraints

                        for monpnt in monpnt_name_lst:
                            for load_type in self.load_types:
                                new_monpnt_line = '        self.add_output(\'%s_%s\', val=0.0, desc=\'Monitoring point %s_%s\') \n' %(load_type, monpnt, load_type, monpnt)
                                new_class_file.write(new_monpnt_line)

                        new_class_file.write('\n')

                        ## Add output for left and right root wing loads
                        # Left wing
                        new_class_file.write('        self.add_output(\'Fx_root_left\', val=0.0, desc=\'Fx (fore-aft) left wing root\') \n')
                        new_class_file.write('        self.add_output(\'Fy_root_left\', val=0.0, desc=\'Fy (towards tip) left wing root\') \n')
                        new_class_file.write('        self.add_output(\'Fz_root_left\', val=0.0, desc=\'Vertical force at the root of the wing\') \n')
                        new_class_file.write('        self.add_output(\'Mx_root_left\', val=0.0, desc=\'Bending moment at the root of the wing\') \n')
                        new_class_file.write('        self.add_output(\'My_root_left\', val=0.0, desc=\'Torsion moment at the root of the wing\') \n')
                        new_class_file.write('        self.add_output(\'Mz_root_left\', val=0.0, desc=\'lead-lag moment at the root of the wing\') \n')

                        # Right wing
                        new_class_file.write('        self.add_output(\'Fx_root_right\', val=0.0, desc=\'Fx (fore-aft) right wing root\') \n')
                        new_class_file.write('        self.add_output(\'Fy_root_right\', val=0.0, desc=\'Fy (towards tip) right wing root\') \n')
                        new_class_file.write('        self.add_output(\'Fz_root_right\', val=0.0, desc=\'Vertical force at the root of the wing\') \n')
                        new_class_file.write('        self.add_output(\'Mx_root_right\', val=0.0, desc=\'Bending moment at the root of the wing\') \n')
                        new_class_file.write('        self.add_output(\'My_root_right\', val=0.0, desc=\'Torsion moment at the root of the wing\') \n')
                        new_class_file.write('        self.add_output(\'Mz_root_right\', val=0.0, desc=\'lead-lag moment at the root of the wing\') \n')

                        new_class_file.write('\n')
                        ## Create objective value (used for the optimisation): Summed hinge moment + sum of the right wing root bending moment (Mx_root_right)
                        new_class_file.write('        self.add_output(\'Coupled_objective_MLA\', val=0.0, desc=\'Objective value for the optimisation problem\') \n')

                    elif 'outputs[\'Hinge_moment\'] = hinge_moments[0]' in line:
                        # Update the hinge moment output for each spanwise DLM panel position
                        for j in range(n_spanwise_DLM_movable_panels*2):
                            # We need to add the hinge moment for both the left and right wing (hence the *2)
                            # Order is from left tip to the right tip
                            new_hinge_moment_line = '        outputs[\'Hinge_moment_%s\'] = hinge_moments[%s] \n' %(j, j)
                            new_class_file.write(new_hinge_moment_line)

                        new_class_file.write('\n')

                        keys = movable_regions.keys()
                        keys = [*keys][:-2]

                        # Necessary to assign the correct control point to the correct output: idx is used to extract the control point and jdx is used to assign the correct output
                        # idx is reset to 0 when a new region is encountered, as the control points are defined for each region
                        # jdx is increased by 1 every time a new output is added. This is independent of the region
                        idx = 0
                        jdx = 0
                        for key in keys:
                            control_points = movable_regions[key]['control_points']
                            n_control_points = len(control_points)
                            n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                            chordwise_morphing = movable_regions[key]['chordwise_morphing']

                            # idx is reset to 0 when a new region is encountered
                            idx = 0

                            if 'left_roll' in movable_regions[key]['symmetric'] or 'right_roll' in movable_regions[key]['symmetric']:
                                # The region is part of a flaperon region. We need to add an output for the flaperon region
                                # The flap region of the flaperon is the 2nd entry after the aileron region of the flaperon

                                for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                    new_flaperon_line = '        outputs[\'Flaperon_%s\'] = flaperon_constraint_lst[%i] \n' %(cp_name, jdx)
                                    new_class_file.write(new_flaperon_line)
                                    jdx += 1

                        ## Add outputs for the limit load constraints
                        for monpnt in monpnt_name_lst:
                            for load_type in self.load_types:
                                new_monpnt_line = '        outputs[\'%s_%s\'] = loads_dict_arbit[\'%s_%s\']/limit_loads[\'%s_%s_max\'] \n' %(load_type, monpnt, load_type, monpnt, load_type, monpnt)
                                new_class_file.write(new_monpnt_line)

                        new_class_file.write('\n')

                        ## Add output for left and right root wing loads
                        # Left wing
                        new_class_file.write('        outputs[\'Fx_root_left\'] = loads_dict_arbit[\'Fx_MP_%i\']/baseline_params[\'Fx_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                        new_class_file.write('        outputs[\'Fy_root_left\'] = loads_dict_arbit[\'Fy_MP_%i\']/baseline_params[\'Fy_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                        new_class_file.write('        outputs[\'Fz_root_left\'] = loads_dict_arbit[\'Fz_MP_%i\']/baseline_params[\'Fz_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                        new_class_file.write('        outputs[\'Mx_root_left\'] = loads_dict_arbit[\'Mx_MP_%i\']/baseline_params[\'Mx_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                        new_class_file.write('        outputs[\'My_root_left\'] = loads_dict_arbit[\'My_MP_%i\']/baseline_params[\'My_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                        new_class_file.write('        outputs[\'Mz_root_left\'] = loads_dict_arbit[\'Mz_MP_%i\']/baseline_params[\'Mz_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))

                        # Right wing
                        new_class_file.write('        outputs[\'Fx_root_right\'] = loads_dict_arbit[\'Fx_MP_%i\']/baseline_params[\'Fx_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'Fy_root_right\'] = loads_dict_arbit[\'Fy_MP_%i\']/baseline_params[\'Fy_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'Fz_root_right\'] = loads_dict_arbit[\'Fz_MP_%i\']/baseline_params[\'Fz_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'Mx_root_right\'] = loads_dict_arbit[\'Mx_MP_%i\']/baseline_params[\'Mx_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'My_root_right\'] = loads_dict_arbit[\'My_MP_%i\']/baseline_params[\'My_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'Mz_root_right\'] = loads_dict_arbit[\'Mz_MP_%i\']/baseline_params[\'Mz_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))

                        new_class_file.write('\n')
                        ## Create objective value (used for the optimisation): Summed hinge moment + sum of the right wing root bending moment (Mx_root_right)
                        new_class_file.write('        outputs[\'Coupled_objective_MLA\'] = (1-epsilon)*summed_hinge_moment + epsilon*loads_dict_arbit[\'Mx_MP_%i\']/baseline_params[\'Mx_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))

                    else:
                        new_class_file.write(line)
                else:
                    if 'self.add_input(\'baseline_key\', val=\'baseline\', desc=\'Key to update the control points\')' in line:
                        keys = movable_regions.keys()
                        keys = [*keys][:-2]
                        idx = 0
                        for key in keys:
                            control_points = movable_regions[key]['control_points']
                            n_control_points = len(control_points)
                            n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                            chordwise_morphing = movable_regions[key]['chordwise_morphing']

                            if idx == 0 or not self._mirrors_previous_region(movable_regions, keys, key):
                                for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                    new_CP_line = '        self.add_input(\'%s\', val=0.0, desc= \'Control point %s\') \n' %(cp_name, cp_name)
                                    new_class_file.write(new_CP_line)
                            idx += 1

                        new_class_file.write('\n')

                        # Add the output which is related to the flaperon behaviour (for the constraints the flaperon region is treated as one region) [Only for 6 regions, the sum of the aileron and flap inside the flaperon region needs to be less than the wj_lower and wj_upper]
                        new_class_file.write('\n')

                        keys = movable_regions.keys()
                        keys = [*keys][:-2]
                        idx = 0
                        for key in keys:
                            control_points = movable_regions[key]['control_points']
                            n_control_points = len(control_points)
                            n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                            chordwise_morphing = movable_regions[key]['chordwise_morphing']

                            if 'left_roll' in movable_regions[key]['symmetric'] or 'right_roll' in movable_regions[key]['symmetric']:
                                # The region is part of a flaperon region. We need to add an output for the flaperon region
                                # These outputs need to be added as they are used in the constraints to make sure the sum of the aileron and flap inside the flaperon region is less than the wj_lower and wj_upper_flap
                                for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                    new_flaperon_line = '        self.add_output(\'Flaperon_%s\', val=0.0, desc=\'Flaperon region %s\') \n' %(cp_name, cp_name)
                                    new_class_file.write(new_flaperon_line)

                            new_class_file.write('\n')

                    elif 'self.add_output(\'Hinge_moment\', val=0.0, desc=\'Hinge moment at maximum deflection\')' in line:
                        # Add the hinge moment output for each spanwise DLM panel position
                        for j in range(n_spanwise_DLM_movable_panels*2):
                            # We need to add the hinge moment for both the left and right wing (hence the *2)
                            # Order is from left tip to right tip
                            new_hinge_moment_line = '        self.add_output(\'Hinge_moment_%s\', val=0.0, desc=\'Hinge moment at maximum deflection for spanwise DLM panel %s\') \n' %(j, j)
                            new_class_file.write(new_hinge_moment_line)

                        new_class_file.write('\n')

                        ## Add outputs for the limit load constraints

                        # Read the monitoring points names from the monpnt_name_lst.npy file inside the input folder
                        monpnt_name_lst = np.load(self.path_input + 'monpnt_name_lst.npy', allow_pickle=True)

                        # Add the monitoring points names to the baseline_params
                        baseline_params['monpnt_name_lst'] = monpnt_name_lst
                        baseline_params['n_monpnt_per_wing'] = self.n_monpnt_per_wing

                        # Add the outputs for the limit load constraints

                        for monpnt in monpnt_name_lst:
                            for load_type in self.load_types:
                                new_monpnt_line = '        self.add_output(\'%s_%s\', val=0.0, desc=\'Monitoring point %s_%s\') \n' %(load_type, monpnt, load_type, monpnt)
                                new_class_file.write(new_monpnt_line)

                        new_class_file.write('\n')

                        ## Add output for left and right root wing loads
                        # Left wing
                        new_class_file.write('        self.add_output(\'Fx_root_left\', val=0.0, desc=\'Fx (fore-aft) left wing root\') \n')
                        new_class_file.write('        self.add_output(\'Fy_root_left\', val=0.0, desc=\'Fy (towards tip) left wing root\') \n')
                        new_class_file.write('        self.add_output(\'Fz_root_left\', val=0.0, desc=\'Vertical force at the root of the wing\') \n')
                        new_class_file.write('        self.add_output(\'Mx_root_left\', val=0.0, desc=\'Bending moment at the root of the wing\') \n')
                        new_class_file.write('        self.add_output(\'My_root_left\', val=0.0, desc=\'Torsion moment at the root of the wing\') \n')
                        new_class_file.write('        self.add_output(\'Mz_root_left\', val=0.0, desc=\'lead-lag moment at the root of the wing\') \n')

                        # Right wing
                        new_class_file.write('        self.add_output(\'Fx_root_right\', val=0.0, desc=\'Fx (fore-aft) right wing root\') \n')
                        new_class_file.write('        self.add_output(\'Fy_root_right\', val=0.0, desc=\'Fy (towards tip) right wing root\') \n')
                        new_class_file.write('        self.add_output(\'Fz_root_right\', val=0.0, desc=\'Vertical force at the root of the wing\') \n')
                        new_class_file.write('        self.add_output(\'Mx_root_right\', val=0.0, desc=\'Bending moment at the root of the wing\') \n')
                        new_class_file.write('        self.add_output(\'My_root_right\', val=0.0, desc=\'Torsion moment at the root of the wing\') \n')
                        new_class_file.write('        self.add_output(\'Mz_root_right\', val=0.0, desc=\'lead-lag moment at the root of the wing\') \n')

                        new_class_file.write('\n')
                        ## Create objective value (used for the optimisation): Summed hinge moment + sum of the right wing root bending moment (Mx_root_right)
                        new_class_file.write('        self.add_output(\'Coupled_objective_MLA\', val=0.0, desc=\'Objective value for the optimisation problem\') \n')

                    elif 'outputs[\'Hinge_moment\'] = hinge_moments[0]' in line:
                        # Update the hinge moment output for each spanwise DLM panel position
                        for j in range(n_spanwise_DLM_movable_panels*2):
                            # We need to add the hinge moment for both the left and right wing (hence the *2)
                            # Order is from left tip to the right tip
                            new_hinge_moment_line = '        outputs[\'Hinge_moment_%s\'] = hinge_moments[%s] \n' %(j, j)
                            new_class_file.write(new_hinge_moment_line)

                        new_class_file.write('\n')
                        new_class_file.write('\n')

                        # Add the output which is related to the flaperon behaviour (for the constraints the flaperon region is treated as one region) [Only for 6 regions, the sum of the aileron and flap inside the flaperon region needs to be less than the wj_lower and wj_upper]

                        keys = movable_regions.keys()
                        keys = [*keys][:-2]

                        # Necessary to assign the correct control point to the correct output: idx is used to extract the control point and jdx is used to assign the correct output
                        # idx is reset to 0 when a new region is encountered, as the control points are defined for each region
                        # jdx is increased by 1 every time a new output is added. This is independent of the region
                        idx = 0
                        jdx = 0
                        for key in keys:
                            control_points = movable_regions[key]['control_points']
                            n_control_points = len(control_points)
                            n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                            chordwise_morphing = movable_regions[key]['chordwise_morphing']

                            # idx is reset to 0 when a new region is encountered
                            idx = 0

                            if 'left_roll' in movable_regions[key]['symmetric'] or 'right_roll' in movable_regions[key]['symmetric']:
                                # The region is part of a flaperon region. We need to add an output for the flaperon region
                                # The flap region of the flaperon is the 2nd entry after the aileron region of the flaperon,
                                # region order: ['flap', 'flap', 'left_roll', 'right_roll', 'flaperon_left', 'flaperon_right']

                                for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                    new_flaperon_line = '        outputs[\'Flaperon_%s\'] = flaperon_constraint_lst[%i] \n' %(cp_name, jdx)
                                    new_class_file.write(new_flaperon_line)
                                    jdx += 1

                        ## Add outputs for the limit load constraints
                        for monpnt in monpnt_name_lst:
                            for load_type in self.load_types:
                                new_monpnt_line = '        outputs[\'%s_%s\'] = loads_dict_arbit[\'%s_%s\']/limit_loads[\'%s_%s_max\'] \n' %(load_type, monpnt, load_type, monpnt, load_type, monpnt)
                                new_class_file.write(new_monpnt_line)

                        new_class_file.write('\n')

                        ## Add output for left and right root wing loads
                        # Left wing
                        new_class_file.write('        outputs[\'Fx_root_left\'] = loads_dict_arbit[\'Fx_MP_%i\']/baseline_params[\'Fx_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                        new_class_file.write('        outputs[\'Fy_root_left\'] = loads_dict_arbit[\'Fy_MP_%i\']/baseline_params[\'Fy_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                        new_class_file.write('        outputs[\'Fz_root_left\'] = loads_dict_arbit[\'Fz_MP_%i\']/baseline_params[\'Fz_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                        new_class_file.write('        outputs[\'Mx_root_left\'] = loads_dict_arbit[\'Mx_MP_%i\']/baseline_params[\'Mx_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                        new_class_file.write('        outputs[\'My_root_left\'] = loads_dict_arbit[\'My_MP_%i\']/baseline_params[\'My_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                        new_class_file.write('        outputs[\'Mz_root_left\'] = loads_dict_arbit[\'Mz_MP_%i\']/baseline_params[\'Mz_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))

                        # Right wing
                        new_class_file.write('        outputs[\'Fx_root_right\'] = loads_dict_arbit[\'Fx_MP_%i\']/baseline_params[\'Fx_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'Fy_root_right\'] = loads_dict_arbit[\'Fy_MP_%i\']/baseline_params[\'Fy_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'Fz_root_right\'] = loads_dict_arbit[\'Fz_MP_%i\']/baseline_params[\'Fz_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'Mx_root_right\'] = loads_dict_arbit[\'Mx_MP_%i\']/baseline_params[\'Mx_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'My_root_right\'] = loads_dict_arbit[\'My_MP_%i\']/baseline_params[\'My_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'Mz_root_right\'] = loads_dict_arbit[\'Mz_MP_%i\']/baseline_params[\'Mz_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))

                        new_class_file.write('\n')
                        ## Create objective value (used for the optimisation): Summed hinge moment + sum of the right wing root bending moment (Mx_root_right)
                        new_class_file.write('        outputs[\'Coupled_objective_MLA\'] = (1-epsilon)*summed_hinge_moment + epsilon*loads_dict_arbit[\'Mx_MP_%i\']/baseline_params[\'Mx_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))

                    else:
                        new_class_file.write(line)

            baseline_class_file.close()
            new_class_file.close()
        except Exception as err:
            print('Error: ', err)
            raise Exception('Error in updating the optimisation class')

        ## Step 5: Read limit loads file
        # Determine the limit loads and reference conditions for the optimisation
        job_name = LK_params['job_name']
        path_output_history = LK_params['path_output_history']

        files = os.listdir(path_output_history)
        if 'limits' + '_' + job_name + '.npy' in files:
            # The limit loads have already been determined
            print('Limit loads file already exists')
            file = np.load(path_output_history + 'limits' + '_' + job_name + '.npy', allow_pickle=True).item()
            limit_loads = file['limit_loads']
            lower_AoA = file['lower_AoA']
            upper_AoA = file['upper_AoA']
            lower_eta = file['lower_eta']
            upper_eta = file['upper_eta']
            reference_conditions = file['reference_conditions']

        else:
            # The limit loads have not been determined yet
            print('Limit loads file does not exist yet')

            # Determine the limit loads for the different load cases. Use the Cruise mach number for the limit loads
            print('Determine limit loads')
            analysis_params['manoeuvre'] = 'pitch'
            limit_loads, lower_AoA, upper_AoA, lower_eta, upper_eta, _ = self.determine_limit_loads(movable_regions, analysis_params, LK_params, baseline_params)

            ## Determine the reference conditions for the optimisation. These are the Cd_ind_clean at 1g level flight and the right_wing_root loads at the manoeuvre load factor (-1g, 2g for HLDs deployed, 2.5g for HLDs retracted)
            # Update the Mach number and Flight level used to calculate the reference conditions. The reference conditions are calculated at the cruise Mach number and cruise flight level
            # Save the original Mach numbers
            load_factor = analysis_params['load_factor']
            Mach_number = analysis_params['Mach_number']
            Altitude_key = analysis_params['Altitude_key']

            # For limit load determination use the cruise conditions
            Mach_number_cruise = analysis_params['Mach_number_cruise']
            Altitude_key_cruise = analysis_params['Altitude_FL_cruise']

            # Update the Mach number and Flight level in the analysis conditions to the trajectory point conditions for reference condition determination
            analysis_params['Mach_number_cruise'] = Mach_number
            analysis_params['Altitude_FL_cruise'] = Altitude_key

            # Determine reference conditions
            print('Determine reference conditions')
            _, _, _, _, _, reference_conditions = self.determine_limit_loads(movable_regions, analysis_params, LK_params, baseline_params)

            # Save the limit loads, lower and upper AoA and Eta, and the reference conditions
            job_name = LK_params['job_name']
            path_output_history = LK_params['path_output_history']
            # Save the limit loads to a file
            file = {'limit_loads': limit_loads, 'lower_AoA': lower_AoA, 'upper_AoA': upper_AoA, 'lower_eta': lower_eta, 'upper_eta': upper_eta, 'reference_conditions': reference_conditions}
            np.save(path_output_history + 'limits' + '_' + job_name + '.npy', file)

            # Change the Mach number and Flight level back to the original values
            analysis_params['Mach_number_cruise'] = Mach_number_cruise
            analysis_params['Altitude_FL_cruise'] = Altitude_key_cruise
            analysis_params['manoeuvre'] = self.manoeuvre

        # --- Reference conditions for normalisation ---
        # Put the limit loads inside the baseline_params dictionary to be used in the optimisation
        baseline_params['limit_loads'] = limit_loads

        # reference_conditions: array containing the reference loads and induced drag coefficient for all the different load cases analysed to get the limit loads
        try:
            # Determine the load factor for which the optimisation is performed --> This determines the reference conditions for the optimisation (Mx_right_wing_root)
            load_factor = analysis_params['load_factor']

            ## Extract the clean Cd_ind at 1g level flight (baseline case idx = 1) and Mx right root wing at 2.5g (baseline case idx = 2)
            Cd_ind_clean = reference_conditions['Cd_ind'][1]
            if load_factor == 2.5:
                Mx_right_wing_root_clean = reference_conditions['Mx_right_wing_root_lst'][2]
                My_right_wing_root_clean = reference_conditions['My_right_wing_root_lst'][2]
                Mz_right_wing_root_clean = reference_conditions['Mz_right_wing_root_lst'][2]
                Fx_right_wing_root_clean = reference_conditions['Fx_right_wing_root_lst'][2]
                Fy_right_wing_root_clean = reference_conditions['Fy_right_wing_root_lst'][2]
                Fz_right_wing_root_clean = reference_conditions['Fz_right_wing_root_lst'][2]

                Mx_left_wing_root_clean = reference_conditions['Mx_left_wing_root_lst'][2]
                My_left_wing_root_clean = reference_conditions['My_left_wing_root_lst'][2]
                Mz_left_wing_root_clean = reference_conditions['Mz_left_wing_root_lst'][2]
                Fx_left_wing_root_clean = reference_conditions['Fx_left_wing_root_lst'][2]
                Fy_left_wing_root_clean = reference_conditions['Fy_left_wing_root_lst'][2]
                Fz_left_wing_root_clean = reference_conditions['Fz_left_wing_root_lst'][2]
            elif load_factor == -1:
                Mx_right_wing_root_clean = reference_conditions['Mx_right_wing_root_lst'][0]
                My_right_wing_root_clean = reference_conditions['My_right_wing_root_lst'][0]
                Mz_right_wing_root_clean = reference_conditions['Mz_right_wing_root_lst'][0]
                Fx_right_wing_root_clean = reference_conditions['Fx_right_wing_root_lst'][0]
                Fy_right_wing_root_clean = reference_conditions['Fy_right_wing_root_lst'][0]
                Fz_right_wing_root_clean = reference_conditions['Fz_right_wing_root_lst'][0]

                Mx_left_wing_root_clean = reference_conditions['Mx_left_wing_root_lst'][0]
                My_left_wing_root_clean = reference_conditions['My_left_wing_root_lst'][0]
                Mz_left_wing_root_clean = reference_conditions['Mz_left_wing_root_lst'][0]
                Fx_left_wing_root_clean = reference_conditions['Fx_left_wing_root_lst'][0]
                Fy_left_wing_root_clean = reference_conditions['Fy_left_wing_root_lst'][0]
                Fz_left_wing_root_clean = reference_conditions['Fz_left_wing_root_lst'][0]
            elif load_factor == 2:
                Mx_right_wing_root_clean = reference_conditions['Mx_right_wing_root_lst'][3]
                My_right_wing_root_clean = reference_conditions['My_right_wing_root_lst'][3]
                Mz_right_wing_root_clean = reference_conditions['Mz_right_wing_root_lst'][3]
                Fx_right_wing_root_clean = reference_conditions['Fx_right_wing_root_lst'][3]
                Fy_right_wing_root_clean = reference_conditions['Fy_right_wing_root_lst'][3]
                Fz_right_wing_root_clean = reference_conditions['Fz_right_wing_root_lst'][3]

                Mx_left_wing_root_clean = reference_conditions['Mx_left_wing_root_lst'][3]
                My_left_wing_root_clean = reference_conditions['My_left_wing_root_lst'][3]
                Mz_left_wing_root_clean = reference_conditions['Mz_left_wing_root_lst'][3]
                Fx_left_wing_root_clean = reference_conditions['Fx_left_wing_root_lst'][3]
                Fy_left_wing_root_clean = reference_conditions['Fy_left_wing_root_lst'][3]
                Fz_left_wing_root_clean = reference_conditions['Fz_left_wing_root_lst'][3]
            else:
                # Take the 1g case as the reference case
                Mx_right_wing_root_clean = reference_conditions['Mx_right_wing_root_lst'][1]
                My_right_wing_root_clean = reference_conditions['My_right_wing_root_lst'][1]
                Mz_right_wing_root_clean = reference_conditions['Mz_right_wing_root_lst'][1]
                Fx_right_wing_root_clean = reference_conditions['Fx_right_wing_root_lst'][1]
                Fy_right_wing_root_clean = reference_conditions['Fy_right_wing_root_lst'][1]
                Fz_right_wing_root_clean = reference_conditions['Fz_right_wing_root_lst'][1]

                Mx_left_wing_root_clean = reference_conditions['Mx_left_wing_root_lst'][1]
                My_left_wing_root_clean = reference_conditions['My_left_wing_root_lst'][1]
                Mz_left_wing_root_clean = reference_conditions['Mz_left_wing_root_lst'][1]
                Fx_left_wing_root_clean = reference_conditions['Fx_left_wing_root_lst'][1]
                Fy_left_wing_root_clean = reference_conditions['Fy_left_wing_root_lst'][1]
                Fz_left_wing_root_clean = reference_conditions['Fz_left_wing_root_lst'][1]

            baseline_params['Cd_ind_clean'] = Cd_ind_clean

            # Left wing
            baseline_params['Mx_MP_%i' %(self.n_monpnt_per_wing-1)] = Mx_left_wing_root_clean
            baseline_params['My_MP_%i' %(self.n_monpnt_per_wing-1)] = My_left_wing_root_clean
            baseline_params['Mz_MP_%i' %(self.n_monpnt_per_wing-1)] = Mz_left_wing_root_clean
            baseline_params['Fx_MP_%i' %(self.n_monpnt_per_wing-1)] = Fx_left_wing_root_clean
            baseline_params['Fy_MP_%i' %(self.n_monpnt_per_wing-1)] = Fy_left_wing_root_clean
            baseline_params['Fz_MP_%i' %(self.n_monpnt_per_wing-1)] = Fz_left_wing_root_clean
            # Right wing
            baseline_params['Mx_MP_%i' %self.n_monpnt_per_wing] = Mx_right_wing_root_clean
            baseline_params['My_MP_%i' %self.n_monpnt_per_wing] = My_right_wing_root_clean
            baseline_params['Mz_MP_%i' %self.n_monpnt_per_wing] = Mz_right_wing_root_clean
            baseline_params['Fx_MP_%i' %self.n_monpnt_per_wing] = Fx_right_wing_root_clean
            baseline_params['Fy_MP_%i' %self.n_monpnt_per_wing] = Fy_right_wing_root_clean
            baseline_params['Fz_MP_%i' %self.n_monpnt_per_wing] = Fz_right_wing_root_clean
            if case == 'roll_MLA':

                # NOTE (cleanup): in the three blocks below the left-wing ('MP_<n-1>') reference loads are
                # filled from the *right*-wing lists (e.g. 'Mx_right_wing_root_lst'); for a symmetric
                # reference case this is equivalent, otherwise the left-wing lists were probably intended.
                ## For Roll (Nz = 1g)
                # Left wing
                baseline_params['Mx_MP_%i_roll' %(self.n_monpnt_per_wing-1)] = reference_conditions['Mx_right_wing_root_lst'][1]
                baseline_params['My_MP_%i_roll' %(self.n_monpnt_per_wing-1)] = reference_conditions['My_right_wing_root_lst'][1]
                baseline_params['Mz_MP_%i_roll' %(self.n_monpnt_per_wing-1)] = reference_conditions['Mz_right_wing_root_lst'][1]
                baseline_params['Fx_MP_%i_roll' %(self.n_monpnt_per_wing-1)] = reference_conditions['Fx_right_wing_root_lst'][1]
                baseline_params['Fy_MP_%i_roll' %(self.n_monpnt_per_wing-1)] = reference_conditions['Fy_right_wing_root_lst'][1]
                baseline_params['Fz_MP_%i_roll' %(self.n_monpnt_per_wing-1)] = reference_conditions['Fz_right_wing_root_lst'][1]
                # Right wing
                baseline_params['Mx_MP_%i_roll' %self.n_monpnt_per_wing] = reference_conditions['Mx_right_wing_root_lst'][1]
                baseline_params['My_MP_%i_roll' %self.n_monpnt_per_wing] = reference_conditions['My_right_wing_root_lst'][1]
                baseline_params['Mz_MP_%i_roll' %self.n_monpnt_per_wing] = reference_conditions['Mz_right_wing_root_lst'][1]
                baseline_params['Fx_MP_%i_roll' %self.n_monpnt_per_wing] = reference_conditions['Fx_right_wing_root_lst'][1]
                baseline_params['Fy_MP_%i_roll' %self.n_monpnt_per_wing] = reference_conditions['Fy_right_wing_root_lst'][1]
                baseline_params['Fz_MP_%i_roll' %self.n_monpnt_per_wing] = reference_conditions['Fz_right_wing_root_lst'][1]

                ## For MLA (2.5g pull up manoeuvre)
                # Left wing
                baseline_params['Mx_MP_%i_pos_MLA' %(self.n_monpnt_per_wing-1)] = reference_conditions['Mx_right_wing_root_lst'][2]
                baseline_params['My_MP_%i_pos_MLA' %(self.n_monpnt_per_wing-1)] = reference_conditions['My_right_wing_root_lst'][2]
                baseline_params['Mz_MP_%i_pos_MLA' %(self.n_monpnt_per_wing-1)] = reference_conditions['Mz_right_wing_root_lst'][2]
                baseline_params['Fx_MP_%i_pos_MLA' %(self.n_monpnt_per_wing-1)] = reference_conditions['Fx_right_wing_root_lst'][2]
                baseline_params['Fy_MP_%i_pos_MLA' %(self.n_monpnt_per_wing-1)] = reference_conditions['Fy_right_wing_root_lst'][2]
                baseline_params['Fz_MP_%i_pos_MLA' %(self.n_monpnt_per_wing-1)] = reference_conditions['Fz_right_wing_root_lst'][2]
                # Right wing
                baseline_params['Mx_MP_%i_pos_MLA' %self.n_monpnt_per_wing] = reference_conditions['Mx_right_wing_root_lst'][2]
                baseline_params['My_MP_%i_pos_MLA' %self.n_monpnt_per_wing] = reference_conditions['My_right_wing_root_lst'][2]
                baseline_params['Mz_MP_%i_pos_MLA' %self.n_monpnt_per_wing] = reference_conditions['Mz_right_wing_root_lst'][2]
                baseline_params['Fx_MP_%i_pos_MLA' %self.n_monpnt_per_wing] = reference_conditions['Fx_right_wing_root_lst'][2]
                baseline_params['Fy_MP_%i_pos_MLA' %self.n_monpnt_per_wing] = reference_conditions['Fy_right_wing_root_lst'][2]
                baseline_params['Fz_MP_%i_pos_MLA' %self.n_monpnt_per_wing] = reference_conditions['Fz_right_wing_root_lst'][2]

                ## For MLA (-1g push over manoeuvre)
                # Left wing
                baseline_params['Mx_MP_%i_neg_MLA' %(self.n_monpnt_per_wing-1)] = reference_conditions['Mx_right_wing_root_lst'][0]
                baseline_params['My_MP_%i_neg_MLA' %(self.n_monpnt_per_wing-1)] = reference_conditions['My_right_wing_root_lst'][0]
                baseline_params['Mz_MP_%i_neg_MLA' %(self.n_monpnt_per_wing-1)] = reference_conditions['Mz_right_wing_root_lst'][0]
                baseline_params['Fx_MP_%i_neg_MLA' %(self.n_monpnt_per_wing-1)] = reference_conditions['Fx_right_wing_root_lst'][0]
                baseline_params['Fy_MP_%i_neg_MLA' %(self.n_monpnt_per_wing-1)] = reference_conditions['Fy_right_wing_root_lst'][0]
                baseline_params['Fz_MP_%i_neg_MLA' %(self.n_monpnt_per_wing-1)] = reference_conditions['Fz_right_wing_root_lst'][0]
                # Right wing
                baseline_params['Mx_MP_%i_neg_MLA' %self.n_monpnt_per_wing] = reference_conditions['Mx_right_wing_root_lst'][0]
                baseline_params['My_MP_%i_neg_MLA' %self.n_monpnt_per_wing] = reference_conditions['My_right_wing_root_lst'][0]
                baseline_params['Mz_MP_%i_neg_MLA' %self.n_monpnt_per_wing] = reference_conditions['Mz_right_wing_root_lst'][0]
                baseline_params['Fx_MP_%i_neg_MLA' %self.n_monpnt_per_wing] = reference_conditions['Fx_right_wing_root_lst'][0]
                baseline_params['Fy_MP_%i_neg_MLA' %self.n_monpnt_per_wing] = reference_conditions['Fy_right_wing_root_lst'][0]
                baseline_params['Fz_MP_%i_neg_MLA' %self.n_monpnt_per_wing] = reference_conditions['Fz_right_wing_root_lst'][0]

        except Exception as err:
            print('Error: ', err)
            raise Exception('Error in extracting the clean Cd_ind and Mx_right_wing_root_clean')

        # Generate the initial guess for the control points
        # Creates a dictionary where the initial guess is zero for all the control points
        CP_initial_guess_dict = self.generate_CP_initial_guess(movable_regions, LK_params)
        if not has_roll:

            ## Update the downwash limits for the movable regions using the HQ results
            # Save the upper and lower limits in the self. variables (to be used in the MLA optimisation)
            wj_lower_dict, wj_upper_dict = self.update_downwash_limits(flaperon_single_iter)
            self.wj_lower_dict = wj_lower_dict
            self.wj_upper_dict = wj_upper_dict
        else:

            ## Update the downwash limits for the movable regions using the HQ results
            # Save the upper and lower limits in the self. variables (to be used in the MLA optimisation)
            self.wj_lower_dict = {}
            self.wj_upper_dict = {}

        # NOTE (cleanup): monpnt_name_lst (and keys) are only defined when the corresponding marker
        # lines were found in the template; otherwise the code below raises a NameError.
        # Step 6: Create a new script containing the optimisation problem
        try:
            lines_to_write = []
            if not has_roll:
                lines_to_write.append('# Import necesarry packages and functions \n')
                lines_to_write.append('import numpy as np \n')
                lines_to_write.append('import openmdao.api as om \n')

                lines_to_write.append('# To copy results \n')
                lines_to_write.append('from loadskernel.Movable_Parameterisation.openMDAO_scripts.Create_LK_model import copy_results \n')

                lines_to_write.append('# Import the new class file. The new class file is generated in the class folder which is located inside the optimisation script folder \n')
                lines_to_write.append('import sys \n')
                lines_to_write.append('sys.path.append(\'%s\') \n' %self.path_output_new_baseline_class)

                # Import the new class file. The new class file is generated in the class folder which is located inside the optimisation script folder
                lines_to_write.append('from %s import LoadsKernel_trim_arbitrary_movable \n' %new_class_file_name)

                lines_to_write.append('# Optimisation function \n')
                lines_to_write.append('def run_Optimisation(optimiser_driver, optimiser_name, objective, job_name, problem_name, lower_downwash, upper_downwash, wj_lower_dict, wj_upper_dict, lower_AoA, upper_AoA, lower_eta, upper_eta, limit_loads, lower_hinge_moment, upper_hinge_moment, analysis_params, LK_params, baseline_params, movable_regions, wj_lower, wj_upper):  \n')
            elif case == 'roll_MLA':
                lines_to_write.append('# Import necesarry packages and functions \n')
                lines_to_write.append('import numpy as np \n')
                lines_to_write.append('import openmdao.api as om \n')

                lines_to_write.append('# To copy results \n')
                lines_to_write.append('from loadskernel.Movable_Parameterisation.openMDAO_scripts.Create_LK_model import copy_results \n')

                lines_to_write.append('# Import the new class file. The new class file is generated in the class folder which is located inside the optimisation script folder \n')
                lines_to_write.append('import sys \n')
                lines_to_write.append('sys.path.append(\'%s\') \n' %self.path_output_new_baseline_class)

                # Import the new class file. The new class file is generated in the class folder which is located inside the optimisation script folder
                lines_to_write.append('from %s import LoadsKernel_steady_arbitrary_movable \n' %new_class_file_name)

                lines_to_write.append('# Optimisation function \n')
                lines_to_write.append('def run_Optimisation(optimiser_driver, optimiser_name, objective, job_name, problem_name, lower_downwash, upper_downwash, wj_lower_dict, wj_upper_dict, lower_AoA, upper_AoA, lower_eta, upper_eta, limit_loads, lower_hinge_moment, upper_hinge_moment, analysis_params, LK_params, baseline_params, movable_regions, alpha_lower, alpha_upper, beta_upper, wj_lower, wj_upper, wj_upper_flap):  \n')
            elif parallel:
                lines_to_write.append(script_indent + '# Import necesarry packages and functions \n')
                lines_to_write.append(script_indent + 'import numpy as np \n')
                lines_to_write.append(script_indent + 'import openmdao.api as om \n')

                lines_to_write.append(script_indent + '# To copy results \n')
                lines_to_write.append(script_indent + 'from loadskernel.Movable_Parameterisation.openMDAO_scripts.Create_LK_model import copy_results \n')

                lines_to_write.append(script_indent + '# Import the new class file. The new class file is generated in the class folder which is located inside the optimisation script folder \n')
                lines_to_write.append(script_indent + 'import sys \n')
                lines_to_write.append(script_indent + 'sys.path.append(\'%s\') \n' %self.path_output_new_baseline_class)

                # Import the new class file. The new class file is generated in the class folder which is located inside the optimisation script folder
                lines_to_write.append(script_indent + 'from %s import LoadsKernel_steady_arbitrary_movable \n' %new_class_file_name)

                lines_to_write.append(script_indent + 'optimiser_driver = optimisation_information[\'optimiser_driver\'] \n')
                lines_to_write.append(script_indent + 'optimiser_name = optimisation_information[\'optimiser_name\'] \n')
                lines_to_write.append(script_indent + 'objective = optimisation_information[\'objective\'] \n')
                lines_to_write.append(script_indent + 'job_name = optimisation_information[\'job_name\'] \n')
                lines_to_write.append(script_indent + 'problem_name = optimisation_information[\'problem_name\'] \n')
                lines_to_write.append(script_indent + 'lower_downwash = optimisation_information[\'lower_downwash\'] \n')
                lines_to_write.append(script_indent + 'upper_downwash = optimisation_information[\'upper_downwash\'] \n')
                lines_to_write.append(script_indent + 'wj_lower_dict = optimisation_information[\'wj_lower_dict\'] \n')
                lines_to_write.append(script_indent + 'wj_upper_dict = optimisation_information[\'wj_upper_dict\'] \n')
                lines_to_write.append(script_indent + 'lower_AoA = optimisation_information[\'lower_AoA\'] \n')
                lines_to_write.append(script_indent + 'upper_AoA = optimisation_information[\'upper_AoA\'] \n')
                lines_to_write.append(script_indent + 'lower_eta = optimisation_information[\'lower_eta\'] \n')
                lines_to_write.append(script_indent + 'upper_eta = optimisation_information[\'upper_eta\'] \n')
                lines_to_write.append(script_indent + 'limit_loads = optimisation_information[\'limit_loads\'] \n')
                lines_to_write.append(script_indent + 'lower_hinge_moment = optimisation_information[\'lower_hinge_moment\'] \n')
                lines_to_write.append(script_indent + 'upper_hinge_moment = optimisation_information[\'upper_hinge_moment\'] \n')
                lines_to_write.append(script_indent + 'analysis_params = optimisation_information[\'analysis_params\'] \n')
                lines_to_write.append(script_indent + 'LK_params = optimisation_information[\'LK_params\'] \n')
                lines_to_write.append(script_indent + 'baseline_params = optimisation_information[\'baseline_params\'] \n')
                lines_to_write.append(script_indent + 'movable_regions = optimisation_information[\'movable_regions_roll\'] \n')
                lines_to_write.append(script_indent + 'alpha_lower = optimisation_information[\'alpha_lower\'] \n')
                lines_to_write.append(script_indent + 'alpha_upper = optimisation_information[\'alpha_upper\'] \n')
                lines_to_write.append(script_indent + 'beta_upper = optimisation_information[\'beta_upper\'] \n')
                lines_to_write.append(script_indent + 'wj_lower = optimisation_information[\'wj_lower\'] \n')
                lines_to_write.append(script_indent + 'wj_upper_flap = optimisation_information[\'wj_upper_flap\'] \n')
                lines_to_write.append(script_indent + 'wj_upper = optimisation_information[\'wj_upper\'] \n')

                lines_to_write.append(script_indent + '# Optimisation function \n')
            else:
                lines_to_write.append('# Import necesarry packages and functions \n')
                lines_to_write.append('import numpy as np \n')
                lines_to_write.append('import openmdao.api as om \n')

                lines_to_write.append('# To copy results \n')
                lines_to_write.append('from loadskernel.Movable_Parameterisation.openMDAO_scripts.Create_LK_model import copy_results \n')

                lines_to_write.append('# Import the new class file. The new class file is generated in the class folder which is located inside the optimisation script folder \n')
                lines_to_write.append('import sys \n')
                lines_to_write.append('sys.path.append(\'%s\') \n' %self.path_output_new_baseline_class)

                # Import the new class file. The new class file is generated in the class folder which is located inside the optimisation script folder
                lines_to_write.append('from %s import LoadsKernel_steady_arbitrary_movable \n' %new_class_file_name)

                lines_to_write.append('# Optimisation function \n')
                lines_to_write.append('def run_Optimisation(optimiser_driver, optimiser_name, objective, job_name, problem_name, lower_downwash, upper_downwash, wj_lower_dict, wj_upper_dict, lower_AoA, upper_AoA, lower_eta, upper_eta, limit_loads, lower_hinge_moment, upper_hinge_moment, analysis_params, LK_params, baseline_params, movable_regions, alpha_lower, alpha_upper, beta_upper, wj_lower, wj_upper_flap):  \n')

            lines_to_write.append(script_indent + '# Extract necessary properties  \n')
            lines_to_write.append(script_indent + 'path_output_history = LK_params[\'path_output_history\']  \n')
            lines_to_write.append(script_indent + '#Create the optimisation problem/loop \n')
            lines_to_write.append(script_indent + '# Create a new optimisation problem \n')
            lines_to_write.append(script_indent + 'prob = om.Problem(name = problem_name) \n')

            lines_to_write.append(script_indent + '# Add subsystem \n')

            lines_to_write.append(script_indent + '# Promote all inputs and outputs \n')
            lines_to_write.append(script_indent + 'promotes_input_lst = [\'*\'] \n')
            lines_to_write.append(script_indent + 'promotes_output_lst = [\'*\'] \n')

            lines_to_write.append(script_indent + '# Look into what promotes_input does inside add_subsystem \n')
            if not has_roll:
                lines_to_write.append(script_indent + 'prob.model.add_subsystem(\'loads_kernel\', LoadsKernel_trim_arbitrary_movable(analysis_params=analysis_params, LK_params=LK_params, baseline_params=baseline_params, movable_regions=movable_regions), promotes_inputs=promotes_input_lst, promotes_outputs=promotes_output_lst); \n')
            elif parallel:
                lines_to_write.append(script_indent + 'prob.model.add_subsystem(\'loads_kernel\', LoadsKernel_steady_arbitrary_movable(analysis_params=analysis_params, LK_params=LK_params, baseline_params=baseline_params, movable_regions=movable_regions, num_par_fd=%i), promotes_inputs=promotes_input_lst, promotes_outputs=promotes_output_lst); \n' %self.num_par_fd)
            else:
                lines_to_write.append(script_indent + 'prob.model.add_subsystem(\'loads_kernel\', LoadsKernel_steady_arbitrary_movable(analysis_params=analysis_params, LK_params=LK_params, baseline_params=baseline_params, movable_regions=movable_regions), promotes_inputs=promotes_input_lst, promotes_outputs=promotes_output_lst); \n')

            lines_to_write.append(script_indent + '#### Define the driver and optimization problem \n')

            lines_to_write.append(script_indent + '# Optimiser properties \n')
            lines_to_write.append(script_indent + 'if optimiser_driver == \'pyOptSparse\': #optimiser_name == \'IPOPT\':  \n')
            lines_to_write.append(script_indent + '    prob.driver = om.pyOptSparseDriver() \n')
            lines_to_write.append(script_indent + '    prob.driver.options[\'optimizer\'] = optimiser_name \n')
            lines_to_write.append(script_indent + '    prob.driver.options[\'gradient_method\'] = \'openmdao\' #\'pyopt_fd\'  \n')
            lines_to_write.append(script_indent + '    prob.driver.options[\'hotstart_file\'] = path_output_history+"opt_hist_%s.out" %problem_name  \n')
            lines_to_write.append(script_indent + '    prob.driver.options[\'hist_file\'] = path_output_history+"opt_hist_%s.out" %problem_name  \n')

            lines_to_write.append(script_indent + 'elif optimiser_driver ==  \'Scipy\': # optimiser_name == \'SLSQP\':  \n')
            lines_to_write.append(script_indent + '    prob.driver = om.ScipyOptimizeDriver() \n')
            lines_to_write.append(script_indent + '    prob.driver.options[\'optimizer\'] = optimiser_name \n')
            lines_to_write.append(script_indent + '    prob.driver.options[\'tol\'] = 1e-8 \n')

            lines_to_write.append(script_indent + 'elif optimiser_driver in [\'DoE\', \'DOE\', \'doe\']: \n')
            lines_to_write.append(script_indent + '    prob.driver = om.DOEDriver(om.UniformGenerator(num_samples=1000)) \n')

            lines_to_write.append(script_indent + '# Recording options \n')
            lines_to_write.append(script_indent + 'prob.driver.recording_options[\'includes\'] = [\'*\']  \n')
            lines_to_write.append(script_indent + 'prob.driver.recording_options[\'record_objectives\'] = True  \n')
            lines_to_write.append(script_indent + 'prob.driver.recording_options[\'record_constraints\'] = True  \n')
            lines_to_write.append(script_indent + 'prob.driver.recording_options[\'record_desvars\'] = True  \n')
            lines_to_write.append(script_indent + 'prob.driver.recording_options[\'record_inputs\'] = True  \n')
            lines_to_write.append(script_indent + 'prob.driver.recording_options[\'record_outputs\'] = True  \n')
            lines_to_write.append(script_indent + 'prob.driver.recording_options[\'record_residuals\'] = True  \n')

            lines_to_write.append(script_indent + 'prob.driver.add_recorder(om.SqliteRecorder(path_output_history+"cases_%s.sql" %(problem_name)))  \n')

            lines_to_write.append(script_indent + '## Define the design variables and their constraints  \n')

            lines_to_write.append(script_indent + '# Lower and upper bounds of the design variables  \n')
            lines_to_write.append(script_indent + '# lower_downwash: lower bound of design variable  \n')
            lines_to_write.append(script_indent + '# upper_downwash: upper bund of design variable  \n')

            lines_to_write.append(script_indent + '# Add downwash constraint  \n')
            lines_to_write.append(script_indent + '# wj_lower: lower constraint value on design variable \n')
            lines_to_write.append(script_indent + '# wj_upper: upper constraint value n design variable  \n')

            lines_to_write.append(script_indent + '# Add design variables and constraints  \n')
            lines_to_write.append(script_indent + '# The number of design variables and constraints is dependent on the user input (n_spanwise_positions * n_chordwise_positions * n_regions) and dependent on the symmetry of the problem  \n')
            lines_to_write.append(script_indent + '# Also it depends if the region is rigid or not  \n')

            keys = movable_regions.keys()
            keys = [*keys][:-2]
            region_number = 0
            for key in keys:
                # Get control points
                control_points = movable_regions[key]['control_points']
                n_control_points = len(control_points)
                n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                chordwise_morphing = movable_regions[key]['chordwise_morphing']
                if not has_roll:

                    if region_number == 0:
                        # Add design variables and constraints on design variables in first region
                        jdx = 0
                        for i in range(n_control_points):
                                # Add design variable

                                if chordwise_morphing:
                                    # Add constraint on design variable (only to CPs which cannot move)
                                    if i in self.constrained_cps and len(self.constrained_cps) > 0:
                                        lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s\', lower=0, upper=wj_upper) \n' %(control_points[i]))
                                    else:
                                        lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s\', lower=wj_lower_dict[\'%s\'], upper=wj_upper_dict[\'%s\']) \n' %(control_points[i], control_points[i], control_points[i]))

                                else:

                                    if (i+1)%n_chordwise_positions == 0:
                                        ## In case of using the same chordwise values for the same spanwise position

                                        # Add constraint on design variable (only to CPs which cannot move) --> During MLA, the constrained CPs can only move downwards --> Have flap like behaviour
                                        if jdx in self.constrained_cps and len(self.constrained_cps) > 0:
                                            lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s\', lower=0, upper=wj_upper) \n' %(control_points[jdx]))
                                        else:
                                            lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s\', lower=wj_lower_dict[\'%s\'], upper=wj_upper_dict[\'%s\']) \n' %(control_points[jdx], control_points[jdx], control_points[jdx]))

                                        jdx += 1

                                # NOTE (cleanup): this increment sits inside the CP loop (harmless, region_number only
                                # needs to become non-zero)
                                region_number += 1 # Update region number such that in the next loop the symmetry is checked
                    else:
                        prev_key = keys[int(key[-1]) - 1]
                        if movable_regions[key]['symmetric'] == movable_regions[prev_key]['symmetric']:
                            # The region is symmetric to a previously defined region, no need to update the control points
                            pass
                        else:
                            for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                if cp_index in self.constrained_cps and len(self.constrained_cps) > 0:
                                    lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s\', lower=0, upper=wj_upper) \n' %(cp_name))
                                else:
                                    lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s\', lower=wj_lower_dict[\'%s\'], upper=wj_upper_dict[\'%s\']) \n' %(cp_name, cp_name, cp_name))
                elif case == 'roll_MLA':

                    if region_number == 0 and 'flap' in movable_regions[key]['symmetric']:
                        # Add design variables and constraints on design variables in first region
                        jdx = 0
                        for i in range(n_control_points):
                                # Add design variable

                                if chordwise_morphing:
                                    # Add constraint on design variable (only to CPs which cannot move)
                                    # (both branches currently give the same bounds [0, beta_upper])
                                    if i in self.constrained_cps and len(self.constrained_cps) > 0:
                                        lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s\', lower=0, upper=beta_upper) \n' %(control_points[i]))
                                    else:
                                        lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s\', lower=0, upper=beta_upper) \n' %(control_points[i]))

                                else:

                                    if (i+1)%n_chordwise_positions == 0:
                                        ## In case of using the same chordwise values for the same spanwise position

                                        # Add constraint on design variable (only to CPs which cannot move) --> During MLA, the constrained CPs can only move downwards --> Have flap like behaviour
                                        if jdx in self.constrained_cps and len(self.constrained_cps) > 0:
                                            lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s\', lower=0, upper=beta_upper) \n' %(control_points[jdx]))
                                        else:
                                            lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s\', lower=0, upper=beta_upper) \n' %(control_points[jdx]))

                                        jdx += 1

                                region_number += 1 # Update region number such that in the next loop the symmetry is checked
                    else:
                        prev_key = keys[int(key[-1]) - 1]

                        if (movable_regions[key]['symmetric'] == movable_regions[prev_key]['symmetric']):
                            # The region is symmetric to a previously defined region, no need to update the control points
                            pass
                        elif 'flaperon_right' in movable_regions[key]['symmetric'] and 'flaperon_left' in movable_regions[prev_key]['symmetric']:
                            # The region is the flap component of the flaperon. The control points are symmetric and hence, we do not need to update the control points
                            pass

                        elif 'right_roll' in movable_regions[key]['symmetric'] and 'left_roll' in movable_regions[prev_key]['symmetric'] and self.anti_symmetric_roll:
                            # The aileron component of the flaperon region. The control points are anti-symmetric and hence, we do not need to update the control points
                            pass

                        else:
                            for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                if cp_index in self.constrained_cps and len(self.constrained_cps) > 0:
                                    lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s\', lower=0, upper=beta_upper) \n' %(cp_name))
                                else:
                                    lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s\', lower=0, upper=alpha_upper) \n' %(cp_name))
                else:

                    if region_number == 0 and 'flap' in movable_regions[key]['symmetric']:
                        # Add design variables and constraints on design variables in first region
                        jdx = 0
                        for i in range(n_control_points):
                                # Add design variable

                                if chordwise_morphing:
                                    # Add constraint on design variable (only to CPs which cannot move)
                                    if i in self.constrained_cps and len(self.constrained_cps) > 0:
                                        lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s\', lower=0, upper=beta_upper) \n' %(control_points[i]))
                                    else:
                                        lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s\', lower=0, upper=beta_upper) \n' %(control_points[i]))

                                else:

                                    if (i+1)%n_chordwise_positions == 0:
                                        ## In case of using the same chordwise values for the same spanwise position

                                        # Add constraint on design variable (only to CPs which cannot move) --> During MLA, the constrained CPs can only move downwards --> Have flap like behaviour
                                        if jdx in self.constrained_cps and len(self.constrained_cps) > 0:
                                            lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s\', lower=0, upper=beta_upper) \n' %(control_points[jdx]))
                                        else:
                                            lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s\', lower=0, upper=beta_upper) \n' %(control_points[jdx]))

                                        jdx += 1

                                region_number += 1 # Update region number such that in the next loop the symmetry is checked
                    else:
                        prev_key = keys[int(key[-1]) - 1]

                        if (movable_regions[key]['symmetric'] == movable_regions[prev_key]['symmetric']):
                            # The region is symmetric to a previously defined region, no need to update the control points
                            pass
                        elif 'flaperon_right' in movable_regions[key]['symmetric'] and 'flaperon_left' in movable_regions[prev_key]['symmetric']:
                            # The region is the flap component of the flaperon. The control points are symmetric and hence, we do not need to update the control points
                            pass

                        elif 'right_roll' in movable_regions[key]['symmetric'] and 'left_roll' in movable_regions[prev_key]['symmetric'] and self.anti_symmetric_roll:
                            # The aileron component of the flaperon region. The control points are anti-symmetric and hence, we do not need to update the control points
                            pass

                        else:
                            jdx = 0
                            for i in range(n_control_points):
                                if chordwise_morphing:
                                    ## When using different chordwise values for the same spanwise position. Also use the lower and upper limits of the design variable as the bounds of the design variable

                                    # Add constraint on design variable (only to CPs which cannot move)
                                    if i in self.constrained_cps and len(self.constrained_cps) > 0:
                                        lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s\', lower=0, upper=beta_upper) \n' %(control_points[i]))
                                    else:

                                        # We are only applying the control points on the left wing. For a right roll, we need downward deflection (+wj)
                                        lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s\', lower=0, upper=alpha_upper) \n' %(control_points[i]))

                                else:

                                    if (i+1)%n_chordwise_positions == 0:
                                        ## In case of using the same chordwise values for the same spanwise position

                                        # Add constraint on design variable (only to CPs which cannot move) --> During MLA, the constrained CPs can only move downwards --> Have flap like behaviour
                                        if jdx in self.constrained_cps and len(self.constrained_cps) > 0:
                                            lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s\', lower=0, upper=beta_upper) \n' %(control_points[jdx]))
                                        else:
                                            lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s\', lower=alpha_lower, upper=alpha_upper) \n' %(control_points[jdx]))

                                        jdx += 1
                                    # The idx is updated when the number of chordwise positions is reached

            lines_to_write.append(script_indent + '# Add constraints based on analysis outputs  \n')
            if not has_MLA:
                # Add constraints on the design variables (downwash values in flaperon region)
                keys = movable_regions.keys()
                keys = [*keys][:-2]
                region_number = 0
                for key in keys:
                    control_points = movable_regions[key]['control_points']
                    n_control_points = len(control_points)
                    n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                    chordwise_morphing = movable_regions[key]['chordwise_morphing']

                    prev_key = keys[int(key[-1]) - 1]
                    if 'left_roll' in movable_regions[key]['symmetric'] or 'right_roll' in movable_regions[key]['symmetric']:

                        # The region is part of a flaperon region. We need to add a constraint on the sum of the aileron and flap inside the flaperon region

                        # Add constraint on the sum of the aileron and flap inside the flaperon region
                        # NOTE (cleanup): the generated constraint uses 'wj_upper', but the generated
                        # run_Optimisation() signature has no wj_upper argument (only wj_upper_flap), so the
                        # generated script raises a NameError here unless wj_upper exists globally there.
                        for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                            lines_to_write.append(script_indent + 'prob.model.add_constraint(\'Flaperon_%s\', lower=wj_lower, upper=wj_upper) \n' %cp_name)
            elif case == 'roll_MLA':
                # Add constraints on the design variables (downwash values in flaperon region)
                keys = movable_regions.keys()
                keys = [*keys][:-2]
                region_number = 0
                for key in keys:
                    control_points = movable_regions[key]['control_points']
                    n_control_points = len(control_points)
                    n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                    chordwise_morphing = movable_regions[key]['chordwise_morphing']

                    prev_key = keys[int(key[-1]) - 1]
                    if 'left_roll' in movable_regions[key]['symmetric'] or 'right_roll' in movable_regions[key]['symmetric']:

                        # The region is part of a flaperon region. We need to add a constraint on the sum of the aileron and flap inside the flaperon region

                        # Add constraint on the sum of the aileron and flap inside the flaperon region
                        jdx = 0
                        for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                            lines_to_write.append(script_indent + 'prob.model.add_constraint(\'Flaperon_%s\', lower=wj_lower, upper=wj_upper) \n' %cp_name)

                        # Add constraint on the sum of the aileron and flap inside the flaperon region
                        for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                            lines_to_write.append(script_indent + 'prob.model.add_constraint(\'Flaperon_%s_roll\', lower=wj_lower, upper=wj_upper_flap) \n' %cp_name)

            load_constraints_lst = []
            for monpnt in monpnt_name_lst:
                # Run through all the monitoring points
                for load_type in self.load_types:
                    # Run through all the different load types (Fx, Fy, Fz, Mx, My, Mz)
                    lines_to_write.append(script_indent + 'prob.model.add_constraint(\'%s_%s\', lower=limit_loads[\'%s_%s_min\']/limit_loads[\'%s_%s_max\'], upper=limit_loads[\'%s_%s_max\']/limit_loads[\'%s_%s_max\'])  \n' %(load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt))
                    load_constraints_lst.append('%s_%s' %(load_type, monpnt))
            if not has_roll:

                lines_to_write.append(script_indent + '# Add constraints based on analysis outputs  \n')
            elif case == 'roll_MLA':

                for monpnt in monpnt_name_lst:
                    # Run through all the monitoring points
                    for load_type in self.load_types:
                        # Run through all the different load types (Fx, Fy, Fz, Mx, My, Mz)
                        lines_to_write.append(script_indent + 'prob.model.add_constraint(\'%s_%s_roll\', lower=limit_loads[\'%s_%s_min\']/limit_loads[\'%s_%s_max\'], upper=limit_loads[\'%s_%s_max\']/limit_loads[\'%s_%s_max\'])  \n' %(load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt))
                        load_constraints_lst.append('%s_%s_roll' %(load_type, monpnt))

                # Constraint on the applied aileron downwash: at least approx. 0.1 (approx. 5 degrees deflection),
                # at most the maximum downwash value allowed for the aileron
                lines_to_write.append(script_indent + 'prob.model.add_constraint(\'aileron_downwash_roll\', lower=0.1, upper=upper_downwash)  \n' )

                lines_to_write.append(script_indent + 'prob.model.add_constraint(\'AoA_roll\', lower=lower_AoA, upper=upper_AoA)  \n')
                lines_to_write.append(script_indent + 'prob.model.add_constraint(\'command_eta_roll\', lower=lower_eta, upper=upper_eta) # Elevator deflection angle \n')
            else:

                # Constraint on the applied aileron downwash: at least approx. 0.1 (approx. 5 degrees deflection),
                # at most the maximum downwash value allowed for the aileron
                lines_to_write.append(script_indent + 'prob.model.add_constraint(\'aileron_downwash\', lower=0.1, upper=upper_downwash)  \n' )

            lines_to_write.append(script_indent + 'prob.model.add_constraint(\'AoA\', lower=lower_AoA, upper=upper_AoA)  \n')
            lines_to_write.append(script_indent + 'prob.model.add_constraint(\'command_eta\', lower=lower_eta, upper=upper_eta) # Elevator deflection angle \n')
            if not has_roll:

                optimisation_objective = baseline_params['optimisation_objective']
                if optimisation_objective == 'MLA':
                    # NOTE (cleanup): for 'MLA'/'Cruise_perf' self.objective was set to 'Objective_output' and an
                    # equality constraint on 'Mx_right_wing_root_norm' / 'Cd_in_norm' is added; these outputs are not
                    # generated here, so they must exist in the template class.
                    # Add equality constraint on the right wing root Mx value, as this is used to determine the pareto front
                    # The Mx value is determined at 2.5g loading, and is a fraction of the clean Mx value (outputs['Mx_right_wing_root_norm'] = loads_dict_trim['Mx_right_wing_root']/Mx_right_wing_root_clean)
                    lines_to_write.append(script_indent + 'Mx_right_wing_root_goal = baseline_params[\'Mx_right_wing_root_goal\']  \n')
                    lines_to_write.append(script_indent + 'prob.model.add_constraint(\'Mx_right_wing_root_norm\', equals=Mx_right_wing_root_goal)  \n')
                elif optimisation_objective == 'Cruise_perf':
                    # NOTE (cleanup): the generated constraint is named 'Cd_in_norm' while the comment below
                    # refers to 'Cd_ind_norm'; check the name of the output in the template class.
                    # Add equality constraint on the Cdind, as this is used to determine the pareto front
                    # The Cdind value is determined at 1g level flight, and is a fraction of the clean Cdind value (outputs['Cd_ind_norm'] = Cd_ind/Cd_ind_clean)
                    lines_to_write.append(script_indent + 'Cd_ind_goal = baseline_params[\'Cd_ind_goal\']  \n')
                    lines_to_write.append(script_indent + 'prob.model.add_constraint(\'Cd_in_norm\', equals=Cd_ind_goal)  \n')
                else:
                    lines_to_write.append(script_indent + 'print(\'No multi-objective optimisation objective defined\') \n')

            lines_to_write.append(script_indent + '# Specify Objective  \n')
            lines_to_write.append(script_indent + 'print(objective)  \n')
            lines_to_write.append(script_indent + 'prob.model.add_objective(objective)  \n')

            lines_to_write.append(script_indent + '# Call setup  \n')
            lines_to_write.append(script_indent + 'prob.setup()  \n')

            lines_to_write.append(script_indent + '# Set initial guess. Using initial guesses in list in script used to generate this .py script \n')
            keys = movable_regions.keys()
            keys = [*keys][:-2]
            region_number = 0
            for key in keys:
                # Get control points
                control_points = movable_regions[key]['control_points']
                n_control_points = len(control_points)
                chordwise_morphing = movable_regions[key]['chordwise_morphing']
                n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                if not has_roll:

                    if region_number == 0 or not self._mirrors_previous_region(movable_regions, keys, key, check_flaperon_roll=False):
                        for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                            lines_to_write.append(script_indent + 'prob.set_val(\'%s\', %f) \n' %(cp_name, CP_initial_guess_dict[cp_name]))
                    region_number += 1
                elif case == 'roll_MLA':

                    if region_number == 0 and 'flap' in movable_regions[key]['symmetric']:
                        # Add initial guess in first region
                        for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                            lines_to_write.append(script_indent + 'prob.set_val(\'%s\', %f) \n' %(cp_name, 0))

                        region_number += 1 # Update region number such that in the next loop the symmetry is checked
                    else:
                        prev_key = keys[int(key[-1]) - 1]
                        if (movable_regions[key]['symmetric'] == movable_regions[prev_key]['symmetric']):
                            # The region is symmetric to a previously defined region, no need to update the control points
                            pass
                        elif 'flaperon_right' in movable_regions[key]['symmetric'] and 'flaperon_left' in movable_regions[prev_key]['symmetric']:
                            # The region is the flap component of the flaperon. The control points are symmetric and hence, we do not need to update the control points
                            pass

                        elif 'right_roll' in movable_regions[key]['symmetric'] and 'left_roll' in movable_regions[prev_key]['symmetric'] and self.anti_symmetric_roll:
                            # The aileron component of the flaperon region. The control points are anti-symmetric and hence, we do not need to update the control points
                            pass

                        else:
                            # Add design variables and constraints on design variables in the next region (when no symmetry is present)
                            for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                lines_to_write.append(script_indent + 'prob.set_val(\'%s\', %f) \n' %(cp_name, self.cp_initial))
                else:

                    if region_number == 0 and 'flap' in movable_regions[key]['symmetric']:
                        # Add initial guess in first region
                        for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                            lines_to_write.append(script_indent + 'prob.set_val(\'%s\', %f) \n' %(cp_name, 0))

                        region_number += 1 # Update region number such that in the next loop the symmetry is checked
                    else:
                        prev_key = keys[int(key[-1]) - 1]
                        if (movable_regions[key]['symmetric'] == movable_regions[prev_key]['symmetric']):
                            # The region is symmetric to a previously defined region, no need to update the control points
                            pass
                        elif 'flaperon_right' in movable_regions[key]['symmetric'] and 'flaperon_left' in movable_regions[prev_key]['symmetric']:
                            # The region is the flap component of the flaperon. The control points are symmetric and hence, we do not need to update the control points
                            pass

                        elif 'right_roll' in movable_regions[key]['symmetric'] and 'left_roll' in movable_regions[prev_key]['symmetric'] and self.anti_symmetric_roll:
                            # The aileron component of the flaperon region. The control points are anti-symmetric and hence, we do not need to update the control points
                            pass

                        else:
                            # Add design variables and constraints on design variables in the next region (when no symmetry is present)
                            for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                lines_to_write.append(script_indent + 'prob.set_val(\'%s\', %f) \n' %(cp_name, 0.5))

            lines_to_write.append(script_indent + 'print(\'Run Optimisation\') \n')
            lines_to_write.append(script_indent + '# Run the optimisation  \n')

            lines_to_write.append(script_indent + 'try:  \n')
            lines_to_write.append(script_indent + '    fail = prob.run_driver() \n')
            lines_to_write.append(script_indent + '    # Reset all optimisation properties and allow for new optimisation \n')
            lines_to_write.append(script_indent + '    prob.cleanup() \n')

            lines_to_write.append(script_indent + 'except Exception as e:  \n')
            lines_to_write.append(script_indent + '    print(job_name, \': Error in running optimisation: \', e)  \n')
            lines_to_write.append(script_indent + '    raise Exception(\'Error in running optimisation\')  \n')

            # Write new class used for the optimisation
            path_output_optimisation_prob = self.path_output_new_baseline_class
            new_file_name = 'Optimise_%s' %self.job_name
            run_optimisation_script = path_output_optimisation_prob + new_file_name + '.py'
            new_optimisation_file = open(run_optimisation_script, 'w')

            for line in lines_to_write:
                new_optimisation_file.writelines(line)

            new_optimisation_file.close()

            print('Optimisation problem created')
        except Exception as e:
            print('Error in creating optimisation problem: ', e)
            raise ValueError('Error in creating optimisation problem')
        if not has_roll:

            # Step 7: Dynamically import the generated optimisation script
            # Absolute path where the module (script) can be found
            module_path = run_optimisation_script

            # Name of the module to import
            module_name = new_file_name

            # Dynamically import the module
            spec = util.spec_from_file_location(module_name, module_path)
            module = util.module_from_spec(spec)
            spec.loader.exec_module(module)

            # Get the function
            run_Optimisation = module.run_Optimisation

            try:
                # Step 8: Run the optimisation
                # NOTE (cleanup): errors from the optimisation run are only printed, not re-raised
                run_Optimisation(self.optimiser_driver, self.optimiser_name, self.objective, self.job_name, self.problem_name, self.lower_downwash, self.upper_downwash, self.wj_lower_dict, self.wj_upper_dict, lower_AoA, upper_AoA, lower_eta, upper_eta, limit_loads, self.lower_hinge_moment, self.upper_hinge_moment, analysis_params, LK_params, baseline_params, movable_regions, self.wj_lower, self.wj_upper)
            except Exception as e:
                print('Error in running the optimisation: ', e)
        elif case == 'roll_MLA':

            # Step 7: Dynamically import the generated optimisation script
            # Absolute path where the module (script) can be found
            module_path = run_optimisation_script

            # Name of the module to import
            module_name = new_file_name

            # Dynamically import the module
            spec = util.spec_from_file_location(module_name, module_path)
            module = util.module_from_spec(spec)
            spec.loader.exec_module(module)

            # Get the function
            run_Optimisation = module.run_Optimisation

            try:
                # Step 8: Run the optimisation
                # NOTE (cleanup): errors from the optimisation run are only printed, not re-raised
                run_Optimisation(self.optimiser_driver, self.optimiser_name, self.objective, self.job_name, self.problem_name, self.lower_downwash, self.upper_downwash, self.wj_lower_dict, self.wj_upper_dict, lower_AoA, upper_AoA, lower_eta, upper_eta, limit_loads, self.lower_hinge_moment, self.upper_hinge_moment, analysis_params, LK_params, baseline_params, movable_regions, self.alpha_lower, self.alpha_upper, self.beta_upper, self.wj_lower, self.wj_upper, self.wj_upper_flap)
            except Exception as e:
                print('Error in running the optimisation: ', e)
        elif parallel:

            optimisation_information = {
                'optimiser_driver': self.optimiser_driver,
                'optimiser_name': self.optimiser_name,
                'objective': self.objective,
                'job_name': self.job_name,
                'problem_name': self.problem_name,
                'lower_downwash': self.lower_downwash,
                'upper_downwash': self.upper_downwash,
                'wj_lower_dict': self.wj_lower_dict,
                'wj_upper_dict': self.wj_upper_dict,
                'lower_AoA': lower_AoA,
                'upper_AoA': upper_AoA,
                'lower_eta': lower_eta,
                'upper_eta': upper_eta,
                'limit_loads': limit_loads,
                'lower_hinge_moment': self.lower_hinge_moment,
                'upper_hinge_moment': self.upper_hinge_moment,
                'analysis_params': analysis_params,
                'LK_params': LK_params,
                'baseline_params': baseline_params,
                'movable_regions_roll': movable_regions,
                'alpha_lower': self.alpha_lower,
                'alpha_upper': self.alpha_upper,
                'beta_upper': self.beta_upper,
                'wj_lower': self.wj_lower,
                'wj_upper_flap': self.wj_upper_flap,
                'wj_upper': self.wj_upper
            }

            # save optimisation_information
            path_output_optimisation_prob = self.path_input
            optimisation_information_filename = 'Opt_info_%s' %self.job_name
            optimisation_information_file = path_output_optimisation_prob + optimisation_information_filename + '.npy'
            np.save(optimisation_information_file, optimisation_information)
        else:

            # Step 7: Dynamically import the generated optimisation script
            # Absolute path where the module (script) can be found
            module_path = run_optimisation_script

            # Name of the module to import
            module_name = new_file_name

            # Dynamically import the module
            spec = util.spec_from_file_location(module_name, module_path)
            module = util.module_from_spec(spec)
            spec.loader.exec_module(module)

            # Get the function
            run_Optimisation = module.run_Optimisation

            try:
                # Step 8: Run the optimisation
                # NOTE (cleanup): errors from the optimisation run are only printed, not re-raised
                run_Optimisation(self.optimiser_driver, self.optimiser_name, self.objective, self.job_name, self.problem_name, self.lower_downwash, self.upper_downwash, self.wj_lower_dict, self.wj_upper_dict, lower_AoA, upper_AoA, lower_eta, upper_eta, limit_loads, self.lower_hinge_moment, self.upper_hinge_moment, analysis_params, LK_params, baseline_params, movable_regions, self.alpha_lower, self.alpha_upper, self.beta_upper, self.wj_lower, self.wj_upper_flap)
            except Exception as e:
                print('Error in running the optimisation: ', e)

    def MLA_optimisation(self, epsilon, flaperon_single_iter):
        """Set up and run the (trimmed) manoeuvre load alleviation (MLA) optimisation.

        Thin wrapper (merge C) for ``steady_downwash_optimisation(epsilon, flaperon_single_iter, case='MLA', parallel=False)``;
        see that method for the parameters, the generated files and the side effects.
        """
        return self.steady_downwash_optimisation(epsilon, flaperon_single_iter, case='MLA', parallel=False)

    def Steady_downwash_optimisation(self, epsilon):
        """Set up and run the steady roll (handling-qualities) downwash optimisation.

        Thin wrapper (merge C) for ``steady_downwash_optimisation(epsilon, case='roll', parallel=False)``;
        see that method for the parameters, the generated files and the side effects.
        """
        return self.steady_downwash_optimisation(epsilon, case='roll', parallel=False)

    def Steady_downwash_optimisation_Roll_MLA(self, epsilon):
        """Set up and run the combined steady roll + manoeuvre load alleviation optimisation.

        Thin wrapper (merge C) for ``steady_downwash_optimisation(epsilon, case='roll_MLA', parallel=False)``;
        see that method for the parameters, the generated files and the side effects.
        """
        return self.steady_downwash_optimisation(epsilon, case='roll_MLA', parallel=False)

    @staticmethod
    def _FIR_template(region_sets, parallel, use_nastran):
        """Return the default OpenMDAO template class file for ``FIR_downwash_optimisation``.

        Parameters
        ----------
        region_sets : tuple of str
            Movable-region sets (see ``FIR_downwash_optimisation``).
        parallel : bool
            True for the parallel (``*_parallel.py``) templates.
        use_nastran : bool
            True for the NASTRAN template.

        Returns
        -------
        str
            File name of the template in ``self.path_output_baseline_class`` (the file that the
            former method with the same settings used).
        """
        if use_nastran:
            return 'loadskernel_multiple_HQ_GLA_arbitrary_movable_baseline.py'
        if 'MLA' in region_sets:
            return 'loadskernel_steady_roll_GLA_MLA_arbitrary_movable_baseline_parallel.py'
        if parallel:
            return 'loadskernel_steady_roll_GLA_arbitrary_movable_baseline_parallel.py'
        return 'loadskernel_steady_roll_GLA_arbitrary_movable_baseline.py'

    def FIR_downwash_optimisation(self, N_FIR_coefficients, epsilon, region_sets=('roll', 'GLA'), parallel=True,
                                  use_nastran=False, MLA_value=None, template=None):
        """Set up a combined HQ (roll) + GLA (+ MLA) FIR-downwash optimisation and generate its scripts.

        Merge of the five former methods ``HQ_GLA_downwash_optimisation``,
        ``HQ_GLA_downwash_optimisation_parallel``, ``HQ_GLA_NASTRAN_downwash_optimisation``,
        ``HQ_GLA_MLA_downwash_optimisation_parallel`` and
        ``HQ_GLA_MLA_downwash_optimisation_pareto_parallel`` (these names still exist as thin
        wrappers). The roll (HQ) regions use static control-point downwash, the GLA regions
        FIR-filtered downwash (``<cp>_h<j>``, plus the elevator FIR coefficients if
        ``self.use_elevator``), the optional MLA regions static downwash.

        Main steps (what is generated in each step depends on the flags):

        1. Build ``analysis_params`` / ``LK_params`` and create the Loads Kernel model(s)
           (``create_LK_model`` directly when the script is run in-process, otherwise
           ``self.create_model()``).
        2. Collect ``baseline_params`` (downwash limits, objective, epsilon goals).
        3. Create the movable regions: ``movable_regions_roll`` (``baseline_params['HQ'] = True``),
           ``movable_regions_GLA`` and, with ``'MLA'`` in ``region_sets``, ``movable_regions_MLA``
           (``self.n_regions = 4``).
        4. Copy the OpenMDAO template class ``template`` to
           ``self.path_output_new_baseline_class + self.job_name + '.py'`` and insert the generated
           inputs and the flaperon / hinge-moment / monitoring-point outputs at the marker lines.
        5. Load (or compute and save as ``limits_<job_name>.npy``) the limit loads, AoA / elevator
           limits and reference conditions.
        6. Generate the OpenMDAO driver script ``Optimise_<job_name>.py``. When the script is run
           in-process (``parallel=False`` without NASTRAN) it is written as a function
           ``run_Optimisation(...)``, imported and run straight away; otherwise the settings it
           needs are saved to ``Opt_info_<job_name>.npy`` (in ``self.path_input``) and the script
           must be run separately (e.g. under MPI).

        The code is selected with the flags ``parallel``, ``use_nastran``, ``has_MLA``
        (``'MLA' in region_sets``), ``pareto`` (``MLA_value is not None``) and ``run_in_process``
        (``not parallel and not use_nastran``); ``script_indent`` is the extra indentation of the
        generated lines inside ``run_Optimisation`` (4 spaces when run in-process, else empty).

        Side effects: sets ``self.multiple_models_steady`` / ``self.multiple_models_unsteady`` /
        ``self.unsteady_model``, ``self.objective`` (for 'MLA' / 'Cruise_perf'),
        ``self.n_regions`` (and ``self.flap_ail`` with ``'MLA'``), the downwash-limit
        dictionaries, and temporarily changes ``self.job_name``; writes the files listed above.

        Parameters
        ----------
        N_FIR_coefficients : int
            Number of FIR filter coefficients per control point (and for the elevator).
        epsilon : float
            Weighting / goal value of the multi-objective formulation. Stored in
            ``baseline_params['epsilon']`` and, for the 'MLA' / 'Cruise_perf' objectives, as
            ``Mx_right_wing_root_goal`` / ``Cd_ind_goal``.
        region_sets : tuple of str, optional
            Movable-region sets: ``('roll', 'GLA')`` (default) or ``('roll', 'GLA', 'MLA')``.
            Only the presence of ``'MLA'`` is used.
        parallel : bool, optional
            True (default): parallel finite differences (``num_par_fd`` models), the reduced
            monitoring-point list, ``Opt_info`` saved for a separate run. False: one model;
            without ``use_nastran`` the script is run in-process.
        use_nastran : bool, optional
            True: NASTRAN multiple-load-case version (``_HQ`` control-point names, MONPNT3
            outputs, roll constraints for approach and cruise, no hinge-moment outputs). Used
            with ``parallel=False`` and ``region_sets=('roll', 'GLA')`` (the former NASTRAN method).
        MLA_value : float or None, optional
            None (default): normal operation. A value switches on the Pareto mode (with ``'MLA'``
            in ``region_sets``): equality constraint on the MLA right-wing root bending moment
            ``== MLA_value``, full monitoring-point list, argmax instead of logsumexp, no
            ``abs()`` on the root outputs.
        template : str or None, optional
            File name of the OpenMDAO template class in ``self.path_output_baseline_class``.
            None (default): chosen by ``_FIR_template(region_sets, parallel, use_nastran)``.

        Supported combinations (= the former methods): ``('roll', 'GLA')`` with ``parallel``
        True or False, or with ``parallel=False, use_nastran=True``; ``('roll', 'GLA', 'MLA')``
        with ``parallel=True`` and optionally ``MLA_value``.

        Returns
        -------
        None
        """
        region_sets = tuple(region_sets)
        if template is None:
            template = self._FIR_template(region_sets, parallel, use_nastran)
        # Flags selecting the generated code (see docstring)
        has_MLA = 'MLA' in region_sets
        pareto = MLA_value is not None
        run_in_process = not parallel and not use_nastran
        # The in-process script is written inside 'def run_Optimisation(...)': indent its body lines
        script_indent = '    ' if run_in_process else ''


        # LoadsKernel run settings (i.e., which parts of the code to run)
        # During the optimisation only main is run
        pre=False
        main=True
        post=False
        test=False

        ## Dictionaries containing all analysis and LoadsKernel settings
        analysis_params = {
                        'n_spanwise_panels': self.n_spanwise_panels,
                        'n_chordwise_panels': self.n_chordwise_panels,
                        'manoeuvre': self.manoeuvre,
                        'load_factor': self.load_factor,
                        'Mach_number': self.Mach_number,
                        'Mach_number_cruise': self.Mach_number_cruise,
                        'Altitude_key': self.Altitude_key,
                        'Altitude_FL_cruise': self.altitude_FL_cruise,
                        'Mass_key': self.Mass_key,
                        'roll_rate': self.roll_rate,
                        'pitch_rate': self.pitch_rate,
                        'yaw_rate': self.yaw_rate,
                        'roll_rate_GLA': self.roll_rate_GLA,
                        'pitch_rate_GLA': self.pitch_rate_GLA,
                        'yaw_rate_GLA': self.yaw_rate_GLA,
                        'roll_acceleration': self.roll_acceleration,
                        'pitch_acceleration': self.pitch_acceleration,
                        'yaw_acceleration': self.yaw_acceleration,
                        'roll_acceleration_GLA': self.roll_acceleration_GLA,
                        'pitch_acceleration_GLA': self.pitch_acceleration_GLA,
                        'yaw_acceleration_GLA': self.yaw_acceleration_GLA,
                        'dynamic_downwash_key_roll': None,  # Updated in the baseline file
                        'dynamic_downwash_key_GLA': None,  # Updated in the baseline file
                        'dynamic_downwash_key': self.dynamic_downwash_key,
                        'avail_control_points': self.avail_control_points,
                        'n_wing_panels': self.n_wing_panels,
                        'N_FIR_coefficients': N_FIR_coefficients,  # Number of FIR coefficients per control point
                        'dt': self.dt,
                        'dt_integration': self.dt_integration,
                        't_final': self.t_final,
                        'gust': self.gust,
                        'gust_gradient': self.gust_gradient,
                        'gust_orientation': self.gust_orientation,
                        'gust_para': self.gust_para,
                        'turbulence': self.turbulence,
                        'limit_turbulence': self.limit_turbulence,
                        'cs_signal': self.cs_signal,
                        'controller': self.controller,
                        'landinggear': self.landinggear,
                        'derivatives': self.derivatives,
                        'flutter': self.flutter,
                        'flutter_para': self.flutter_para,
                        'max_command_rate_xi_delta': self.max_command_rate_xi_delta,
                        'max_command_rate_eta_delta': self.max_command_rate_eta_delta,
                        'max_control_point_rate': self.max_control_point_rate,
                        'elev_time_delay': self.elev_time_delay,
                        'downwash_time_delay': self.downwash_time_delay,
                        }

        LK_params = {
                     'job_name': self.job_name,
                     **({
                         'job_name_global': self.job_name,
                         'num_par_fd': self.num_par_fd,
                     } if not run_in_process else {}),
                    'path_input': self.path_input,
                    'path_output': self.path_output,
                    'path_input_JCL': self.path_input_JCL,
                    'pre': pre,
                    'main': main,
                    'post': post,
                    'test': test,
                    'path_output_history': self.path_output_history,
                    'path_destination': self.path_destination,
                    'reports_folder': self.reports_folder,
                    'destination_folder': self.destination_folder,
                    'job_name_report': self.job_name,
                    'path_output_baseline_class': self.path_output_baseline_class,
                    'path_output_new_baseline_class': self.path_output_new_baseline_class,
                    'Ma_analysis': self.Mach_number,
        }

        # ----------- Start of analysis procedure -----------

        print('Start model creation')
        if parallel and not has_MLA:
            ## Step 1: Create the model (by running pre=True in LoadsKernel)

            # For determining number of models for parallel finite difference
            self.multiple_models_steady = False
            self.multiple_models_unsteady = True

            # Create unsteady model and steady model
            self.unsteady_model = True

            self.create_model()
        elif run_in_process:
            ## Step 1: Create the model (by running pre=True in LoadsKernel)
            create_LK_model(LK_params, self.baseline_file)
        elif use_nastran:
            ## Step 1: Create the model (by running pre=True in LoadsKernel)

            # For determining number of models for parallel finite difference
            self.multiple_models_steady = False
            self.multiple_models_unsteady = False

            # Create unsteady model and steady model
            self.unsteady_model = True

            self.create_model()
        else:
            ## Step 1: Create the model (by running pre=True in LoadsKernel)

            # For determining number of models for parallel finite difference
            self.multiple_models_steady = True
            self.multiple_models_unsteady = True

            # Create unsteady model and steady model
            self.unsteady_model = True

            self.create_model()
        print('Model created')

        ## Step 2: Collect baseline parameters
        baseline_params = {}
        baseline_params['wj_upper'] = self.wj_upper
        baseline_params['wj_lower'] = self.wj_lower
        baseline_params['wj_upper_flap'] = self.wj_upper_flap
        baseline_params['HQ'] = False  # Specify that the load alleviation (MLA/GLA) analysis is being run
        baseline_params['optimisation_objective'] = self.objective
        baseline_params['hinge_moment_scaling_factor'] = self.hinge_moment_scaling_factor

        # Currently using different multiobjective output, where 'Coupled_objective_MLA' is the objective value = (1-epsilon)*summed_hinge_moment + epsilon*Mx_root_MLA/Mx_root_clean
        # We need to specify that epsilon is inside the baseline parameters

        # Save epsilon inside the baseline_params
        baseline_params['epsilon'] = epsilon

        # Save optimisation objective inside the baseline_params
        baseline_params['optimisation_objective'] = self.objective
        if not pareto:

            # Set the objective function output. Because we are analysing a multi-objective optimisation, the objective function is a dictionary containing the different objectives
            if baseline_params['optimisation_objective'] == 'MLA' or baseline_params['optimisation_objective'] == 'Cruise_perf':
                # Perform multi-objective optimisation
                self.objective = 'Objective_output'
                # epsilon is used as a constraint value to which the specific output needs to be equal. It is a fraction of the baseline value
                # For MLA we want epsilon to be 1 or smaller, and for cruise performance we want epsilon to be 1 or larger

                # Set the epsilon value for the specific output
                if baseline_params['optimisation_objective'] == 'MLA':
                    baseline_params['Mx_right_wing_root_goal'] = epsilon
                elif baseline_params['optimisation_objective'] == 'Cruise_perf':
                    baseline_params['Cd_ind_goal'] = epsilon

            else:
                # Perform single-objective optimisation
                self.objective = self.objective
            # epsilon is used as a constraint value to which the specific output needs to be equal. It is a fraction of the baseline value
            # For MLA we want epsilon to be 1 or smaller, and for cruise performance we want epsilon to be 1 or larger

        print('Baseline parameters found')

        ## Step 3: Create the movable regions
        # Extract the model properties
        model_props = get_model_props(self.job_name, self.path_output, self.n_spanwise_panels, self.n_chordwise_panels, self.n_spanwise_panels_VTP, self.n_chordwise_panels_VTP, self.n_spanwise_panels_HTP, self.n_chordwise_panels_HTP, self.n_spanwise_panels_outboard, self.n_chordwise_panels_outboard, self.n_spanwise_panels_inboard, self.n_chordwise_panels_inboard)
        model_props['arbit_wing'] = self.arbit_wing
        analysis_params['model_props'] = model_props
        print('Model properties extracted')

        if self.split_movables:
            # The movable regions have been split into separate movable regions at specified span fractions

            start_pos = self.start_pos_MLA
            stop_pos = self.stop_pos_MLA

            movable_type = self.movable_type_MLA
            rigid_list = self.rigid_list_MLA
            chordwise_morphing = self.chordwise_morphing_MLA

            n_regions = len(start_pos)*2

            chord_fraction = self.chord_fraction

            global_spanwise_spacing = self.spanwise_spacing  # [m] Spacing between the spanwise positions of the movable regions

            # Number of chordwise control points in the movable region
            # DO NOT CHANGE THIS. IT WILL BREAK THE inputGrid GENERATION --> Has been updated to allow for different chordwise positions (changed to linspace inside inputGrid generation)
            n_chordwise_positions = self.n_chordwise_positions

            # Order of B-spline in x and y directions
            global_polyOrderX = self.polyOrderX
            global_polyOrderY = self.polyOrderY

            # Sample size of the B-spline
            global_sample_size = self.n_spanwise_panels*2

            spanwise_spacing = np.array([global_spanwise_spacing]*n_regions)
            polyOrderX = np.array([global_polyOrderX]*n_regions)
            polyOrderY = np.array([global_polyOrderY]*n_regions)
            sample_size = np.array([global_sample_size]*n_regions)

            # NOTE (cleanup): only 'movable_regions' is set here, but the rest of the method uses movable_regions_roll / movable_regions_GLA (NameError when split_movables is True).
            movable_regions, n_spanwise_DLM_movable_panels = self.get_movable_regions(n_regions, start_pos, stop_pos, chord_fraction, movable_type, rigid_list, chordwise_morphing, spanwise_spacing, n_chordwise_positions, polyOrderX, polyOrderY, sample_size, model_props)
        elif run_in_process and self.discrete_movable_regions is not None:
            # The movables have been defined as discrete movable regions, which are defined in the input file
            ## HERE THIS DOESN'T WORK YET.
            # NOTE (cleanup): n_spanwise_DLM_movable_panels is not defined in this branch but is used for the hinge-moment outputs.
            movable_regions_roll = self.discrete_movable_regions[0]
            movable_regions_GLA = self.discrete_movable_regions[1]
        else:
            # The movable regions are defined as one movable region
            baseline_params['HQ'] = True  # Specify that the HQ analysis is being run
            if use_nastran:
                self.n_regions = 4  # Have a flap and aileron surface
            movable_regions_roll, n_spanwise_DLM_movable_panels = self.define_movable_regions(model_props, baseline_params)
            baseline_params['HQ'] = False  # Specify that the GLA/MLA analysis is being run
            if use_nastran:
                self.n_regions = 2  # Only have the aileron surface
            movable_regions_GLA, n_spanwise_DLM_movable_panels = self.define_movable_regions(model_props, baseline_params)
            if has_MLA:
                baseline_params['HQ'] = False # Specify that the GLA/MLA analysis is being run
                self.n_regions = 4 # Specify number of regions for the MLA case. I.e., we have a flap and aileron on both wings
                self.flap_ail = False # First have ailerons and then flaps apprear (to be able to use the 2 regions used by HQ and GLA)
                movable_regions_MLA, n_spanwise_DLM_movable_panels = self.define_movable_regions(model_props, baseline_params)

        LE_HTP = model_props['LE_HTP']
        x_LE_HTP= LE_HTP[:, 0]
        y_LE_HTP= LE_HTP[:, 1]
        z_LE_HTP= LE_HTP[:, 2]

        # Determine front of the HTP (in chordwise direction, necessary for time delay of FIR filter)
        front_LE_HTP = np.min(x_LE_HTP)

        movable_regions_roll['front_LE_HTP'] = front_LE_HTP
        movable_regions_GLA['front_LE_HTP'] = front_LE_HTP
        if has_MLA:
            movable_regions_MLA['front_LE_HTP'] = front_LE_HTP

        print('Movable regions created')

        # Step 4: Update the optimisation class to include all control points

        try:
            baseline_class_file = open(self.path_output_baseline_class + template, 'r')
            print('Baseline class file opened')

            new_class_file_name = self.job_name

            new_class_file = open(self.path_output_new_baseline_class + new_class_file_name + '.py', 'w')

            lines = baseline_class_file.readlines()

            # Find the line where the control points are defined
            for line in lines:
                if 'self.add_input(\'baseline_key\', val=\'baseline\', desc=\'Key to update the control points\')' in line:
                    if has_MLA:
                        ## Add HQ control points. We also add the flap control points used by MLA
                        keys = movable_regions_MLA.keys()
                    else:
                        ## Add HQ control points
                        keys = movable_regions_roll.keys()
                    keys = [*keys][:-2]
                    idx = 0
                    for key in keys:
                        if has_MLA:
                            control_points = movable_regions_MLA[key]['control_points']
                        else:
                            control_points = movable_regions_roll[key]['control_points']
                        n_control_points = len(control_points)
                        if use_nastran:
                            n_chordwise_positions = movable_regions_roll[key]['n_chordwise_positions']
                            chordwise_morphing = movable_regions_roll[key]['chordwise_morphing']

                            if idx == 0 or not self._mirrors_previous_region(movable_regions_roll, keys, key):
                                for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                    new_CP_line = '        self.add_input(\'%s_HQ\', val=0.0, desc= \'Control point %s\') \n' %(cp_name, cp_name)
                                    new_class_file.write(new_CP_line)
                        elif has_MLA:
                            n_chordwise_positions = movable_regions_MLA[key]['n_chordwise_positions']
                            chordwise_morphing = movable_regions_MLA[key]['chordwise_morphing']

                            if idx == 0 or not self._mirrors_previous_region(movable_regions_MLA, keys, key):
                                for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                    new_CP_line = '        self.add_input(\'%s_roll\', val=0.0, desc= \'Control point %s\') \n' %(cp_name, cp_name)
                                    new_class_file.write(new_CP_line)
                                    new_CP_line = '        self.add_input(\'%s_MLA\', val=0.0, desc= \'Control point %s\') \n' %(cp_name, cp_name)
                                    new_class_file.write(new_CP_line)
                        else:
                            n_chordwise_positions = movable_regions_roll[key]['n_chordwise_positions']
                            chordwise_morphing = movable_regions_roll[key]['chordwise_morphing']

                            if idx == 0 or not self._mirrors_previous_region(movable_regions_roll, keys, key):
                                for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                    new_CP_line = '        self.add_input(\'%s\', val=0.0, desc= \'Control point %s\') \n' %(cp_name, cp_name)
                                    new_class_file.write(new_CP_line)
                        idx += 1

                    new_class_file.write('\n')

                    ## Add GLA controller parameters
                    # First add the FIR coefficients for the elevator
                    for j in range(N_FIR_coefficients):
                        new_CP_line = '        self.add_input(\'elevator_h%i\', val=0.0, desc=\'FIR coefficient elevator_h%i\') \n' %(j, j)
                        new_class_file.write(new_CP_line)

                    new_class_file.write('\n')

                    keys = movable_regions_GLA.keys()
                    keys = [*keys][:-2]
                    idx = 0
                    for key in keys:
                        control_points = movable_regions_GLA[key]['control_points']
                        n_control_points = len(control_points)
                        n_chordwise_positions = movable_regions_GLA[key]['n_chordwise_positions']
                        chordwise_morphing = movable_regions_GLA[key]['chordwise_morphing']

                        if idx == 0 or not self._mirrors_previous_region(movable_regions_GLA, keys, key):
                            for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                for j in range(N_FIR_coefficients):
                                    new_CP_line = '        self.add_input(\'%s_h%i\', val=0.0, desc= \'FIR coefficient %s_h%i\') \n' %(cp_name, j, cp_name, j)
                                    new_class_file.write(new_CP_line)
                        idx += 1

                    new_class_file.write('\n')

                    ## Add the outputs for the control points (downwash value at each control point)
                    keys = movable_regions_roll.keys()
                    keys = [*keys][:-2]
                    idx = 0
                    kdx = 0
                    mdx = 0
                    for key in keys:
                        control_points = movable_regions_roll[key]['control_points']
                        n_control_points = len(control_points)
                        n_chordwise_positions = movable_regions_roll[key]['n_chordwise_positions']
                        chordwise_morphing = movable_regions_roll[key]['chordwise_morphing']

                        if 'left_roll' in movable_regions_roll[key]['symmetric'] or 'right_roll' in movable_regions_roll[key]['symmetric']:
                            # The region is part of a flaperon region. We need to add an output for the flaperon region
                            # These outputs need to be added as they are used in the constraints to make sure the sum of the aileron and flap inside the flaperon region is less than the wj_lower and wj_upper_flap
                            for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                if has_MLA:
                                    new_flaperon_line = '        self.add_output(\'Flaperon_roll_%s\', val=0.0, desc=\'Flaperon region %s\') \n' %(cp_name, cp_name)
                                else:
                                    new_flaperon_line = '        self.add_output(\'Flaperon_%s\', val=0.0, desc=\'Flaperon region %s\') \n' %(cp_name, cp_name)
                                new_class_file.write(new_flaperon_line)
                                if not has_MLA and not run_in_process:

                                    ## Add output which provides the delta between the GLA and HQ downwash values
                                    new_flaperon_line = '        self.add_output(\'Flaperon_HQ_GLA_%s\', val=0.0, desc=\'Delta between GLA and HQ downwash values for flaperon region %s\') \n' %(cp_name, cp_name)
                                    new_class_file.write(new_flaperon_line)
                                elif has_MLA:

                                    new_flaperon_line = '        self.add_output(\'Flaperon_MLA_%s\', val=0.0, desc=\'Flaperon region %s\') \n' %(cp_name, cp_name)
                                    new_class_file.write(new_flaperon_line)

                                    ## Add output which provides the summed MLA and HQ downwash values
                                    new_flaperon_line = '        self.add_output(\'Flaperon_HQ_MLA_%s\', val=0.0, desc=\'Summed MLA and HQ downwash values for flaperon region %s\') \n' %(cp_name, cp_name)
                                    new_class_file.write(new_flaperon_line)

                                    ## Add output which provides the summed GLA and HQ downwash values
                                    new_flaperon_line = '        self.add_output(\'Flaperon_HQ_GLA_%s\', val=0.0, desc=\'Summed GLA and HQ downwash values for flaperon region %s\') \n' %(cp_name, cp_name)
                                    new_class_file.write(new_flaperon_line)

                            # In case we are in the left roll region, we add the delta output for the left roll region
                            if 'left_roll' in movable_regions_roll[key]['symmetric']:
                                for i in range(n_control_points):
                                    if chordwise_morphing:
                                        ## When using different chordwise values for the same spanwise position
                                        ## Add output which provides the delta between the GLA and HQ downwash values
                                        new_flaperon_line = '        self.add_output(\'Flaperon_delta_%s\', val=0.0, desc=\'Delta between GLA and HQ downwash values for flaperon region %s\') \n' %(control_points[i], control_points[i])
                                        new_class_file.write(new_flaperon_line)

                                        kdx += 1

                                    else:
                                        ## In case of using the same chordwise values for the same spanwise position
                                        if (i)%n_chordwise_positions == 0:
                                            ## Add output which provides the delta between the GLA and HQ downwash values
                                            new_flaperon_line = '        self.add_output(\'Flaperon_delta_%s\', val=0.0, desc=\'Delta between GLA and HQ downwash values for flaperon region %s\') \n' %(control_points[mdx], control_points[mdx])
                                            new_class_file.write(new_flaperon_line)

                                            mdx += 1
                                            kdx += 1

                elif 'self.add_output(\'Hinge_moment_roll\', val=0.0, desc=\'Hinge moment at maximum deflection\')' in line:
                    if not use_nastran and not has_MLA:
                        # Add the hinge moment output for each spanwise DLM panel position
                        for j in range(n_spanwise_DLM_movable_panels*2):
                            # We need to add the hinge moment for both the left and right wing (hence the *2)
                            # Order is from left tip to right tip
                            new_hinge_moment_line = '        self.add_output(\'Hinge_moment_roll_%s\', val=0.0, desc=\'Hinge moment at maximum deflection for spanwise DLM panel %s\') \n' %(j, j)
                            new_class_file.write(new_hinge_moment_line)

                        new_class_file.write('\n')

                        for j in range(n_spanwise_DLM_movable_panels*2):
                            # We need to add the hinge moment for both the left and right wing (hence the *2)
                            # Order is from left tip to right tip
                            new_hinge_moment_line = '        self.add_output(\'Hinge_moment_GLA_%s\', val=0.0, desc=\'Hinge moment at maximum deflection for spanwise DLM panel %s\') \n' %(j, j)
                            new_class_file.write(new_hinge_moment_line)
                    elif has_MLA:
                        # Add the hinge moment output for each spanwise DLM panel position
                        for j in range(n_spanwise_DLM_movable_panels*2):
                            # We need to add the hinge moment for both the left and right wing (hence the *2)
                            # Order is from left tip to right tip
                            new_hinge_moment_line = '        self.add_output(\'Hinge_moment_roll_%s\', val=0.0, desc=\'Hinge moment at maximum deflection for spanwise DLM panel %s\') \n' %(j, j)
                            new_class_file.write(new_hinge_moment_line)

                        new_class_file.write('\n')

                        for j in range(n_spanwise_DLM_movable_panels*2):
                            # We need to add the hinge moment for both the left and right wing (hence the *2)
                            # Order is from left tip to right tip
                            new_hinge_moment_line = '        self.add_output(\'Hinge_moment_GLA_%s\', val=0.0, desc=\'Hinge moment at maximum deflection for spanwise DLM panel %s\') \n' %(j, j)
                            new_class_file.write(new_hinge_moment_line)

                        new_class_file.write('\n')

                        for j in range(n_spanwise_DLM_movable_panels*2):
                            # We need to add the hinge moment for both the left and right wing (hence the *2)
                            # Order is from left tip to right tip
                            new_hinge_moment_line = '        self.add_output(\'Hinge_moment_MLA_%s\', val=0.0, desc=\'Hinge moment at maximum deflection for spanwise DLM panel %s\') \n' %(j, j)
                            new_class_file.write(new_hinge_moment_line)

                        new_class_file.write('\n')

                    ## Add outputs for the limit load constraints

                    # Read the monitoring points names from the monpnt_name_lst.npy file inside the input folder
                    monpnt_name_lst = np.load(self.path_input + 'monpnt_name_lst.npy', allow_pickle=True)
                    if parallel and not pareto:

                        new_monpnt_name_lst = []

                        steps_in_monpnt_lst = 6

                        # Left wing
                        new_mon_name_lst = monpnt_name_lst[:self.n_monpnt_per_wing-1][::steps_in_monpnt_lst]
                        for idx, mon_name in enumerate(new_mon_name_lst):
                            pos_idx = np.argwhere(monpnt_name_lst == mon_name)[0][0]
                            new_monpnt_name_lst.append(mon_name)

                        new_monpnt_name_lst.append(monpnt_name_lst[self.n_monpnt_per_wing-1])

                        # Right wing
                        new_mon_name_lst = monpnt_name_lst[self.n_monpnt_per_wing:][::steps_in_monpnt_lst]
                        for idx, mon_name in enumerate(new_mon_name_lst):
                            pos_idx = np.argwhere(monpnt_name_lst == mon_name)[0][0]
                            new_monpnt_name_lst.append(mon_name)

                        # Convert to numpy array
                        new_monpnt_name_lst = np.array(new_monpnt_name_lst)

                        # Remove first and last entry (left and right tip)
                        new_monpnt_name_lst = new_monpnt_name_lst[1:-1]

                        ## Add the monpnts one entry inboard of the tips
                        # Left wing
                        new_monpnt_name_lst = np.insert(new_monpnt_name_lst, 0, monpnt_name_lst[1])

                        new_monpnt_name_lst = np.insert(new_monpnt_name_lst, len(new_monpnt_name_lst), monpnt_name_lst[-2])

                        monpnt_name_lst = new_monpnt_name_lst
                    elif use_nastran:
                        monpnt3_name_lst = np.load(self.path_input + 'monpnt3_name_lst.npy', allow_pickle=True)

                        new_monpnt_name_lst = []
                        new_monpnt3_name_lst = []

                        steps_in_monpnt_lst = 6

                        # Left wing
                        new_mon_name_lst = monpnt_name_lst[:self.n_monpnt_per_wing-1][::steps_in_monpnt_lst]

                        for idx, mon_name in enumerate(new_mon_name_lst):
                            pos_idx = np.argwhere(monpnt_name_lst == mon_name)[0][0]
                            new_monpnt_name_lst.append(mon_name)

                        new_monp3_name_lst = monpnt3_name_lst[:self.n_monpnt_per_wing-1][::steps_in_monpnt_lst]
                        for idx, monpnt3_name in enumerate(new_monp3_name_lst):
                            pos_idx = np.argwhere(monpnt3_name_lst == monpnt3_name)[0][0]
                            new_monpnt3_name_lst.append(monpnt3_name)

                        new_monpnt_name_lst.append(monpnt_name_lst[self.n_monpnt_per_wing-1])
                        new_monpnt3_name_lst.append(monpnt3_name_lst[self.n_monpnt_per_wing-1])

                        # Right wing
                        new_mon_name_lst = monpnt_name_lst[self.n_monpnt_per_wing:][::steps_in_monpnt_lst]
                        for idx, mon_name in enumerate(new_mon_name_lst):
                            pos_idx = np.argwhere(monpnt_name_lst == mon_name)[0][0]
                            new_monpnt_name_lst.append(mon_name)

                        new_monp3_name_lst = monpnt3_name_lst[self.n_monpnt_per_wing:][::steps_in_monpnt_lst]
                        for idx, monpnt3_name in enumerate(new_monp3_name_lst):
                            pos_idx = np.argwhere(monpnt3_name_lst == monpnt3_name)[0][0]
                            new_monpnt3_name_lst.append(monpnt3_name)

                        # Convert to numpy array
                        new_monpnt_name_lst = np.array(new_monpnt_name_lst)
                        new_monpnt3_name_lst = np.array(new_monpnt3_name_lst)

                        # Remove first and last entry (left and right tip)
                        new_monpnt_name_lst = new_monpnt_name_lst[1:-1]
                        new_monpnt3_name_lst = new_monpnt3_name_lst[1:-1]

                        ## Add the monpnts one entry inboard of the tips
                        # Left wing
                        new_monpnt_name_lst = np.insert(new_monpnt_name_lst, 0, monpnt_name_lst[1])
                        new_monpnt3_name_lst = np.insert(new_monpnt3_name_lst, 0, monpnt3_name_lst[1])

                        new_monpnt_name_lst = np.insert(new_monpnt_name_lst, len(new_monpnt_name_lst), monpnt_name_lst[-2])
                        new_monpnt3_name_lst = np.insert(new_monpnt3_name_lst, len(new_monpnt3_name_lst), monpnt3_name_lst[-2])

                        monpnt_name_lst = new_monpnt_name_lst
                        monpnt3_name_lst = new_monpnt3_name_lst

                    # Add the monitoring points names to the baseline_params
                    baseline_params['monpnt_name_lst'] = monpnt_name_lst
                    baseline_params['n_monpnt_per_wing'] = self.n_monpnt_per_wing
                    if parallel and not has_MLA:

                        # Add the outputs for the limit load constraints

                        for monpnt in new_monpnt_name_lst:
                            for load_type in self.load_types:
                                new_monpnt_line = '        self.add_output(\'%s_%s\', val=0.0, desc=\'Monitoring point %s_%s\') \n' %(load_type, monpnt, load_type, monpnt)
                                new_class_file.write(new_monpnt_line)
                    elif use_nastran:

                        # Add the outputs for the limit load constraints

                        for monpnt in monpnt_name_lst:
                            for load_type in self.load_types:
                                new_monpnt_line = '        self.add_output(\'%s_%s\', val=0.0, desc=\'Monitoring point %s_%s\') \n' %(load_type, monpnt, load_type, monpnt)
                                new_class_file.write(new_monpnt_line)

                        new_class_file.write('\n')

                        for kdx, monpnt3_name in enumerate(monpnt3_name_lst):
                            for load_type in self.load_types:
                                # Add the MONPNT3 outputs
                                monpnt = monpnt_name_lst[kdx]
                                new_monpnt_line = '        self.add_output(\'%s_%s\', val=0.0, desc=\'Monitoring point %s_%s\') \n' %(load_type, monpnt3_name, load_type, monpnt3_name)
                                new_class_file.write(new_monpnt_line)
                    else:

                        # Add the outputs for the limit load constraints

                        for monpnt in monpnt_name_lst:
                            for load_type in self.load_types:
                                new_monpnt_line = '        self.add_output(\'%s_%s\', val=0.0, desc=\'Monitoring point %s_%s\') \n' %(load_type, monpnt, load_type, monpnt)
                                new_class_file.write(new_monpnt_line)

                    new_class_file.write('\n')
                    if has_MLA:
                        # Add GLA load outputs
                        for monpnt in monpnt_name_lst:
                            for load_type in self.load_types:
                                new_monpnt_line = '        self.add_output(\'%s_%s_GLA\', val=0.0, desc=\'Monitoring point %s_%s\') \n' %(load_type, monpnt, load_type, monpnt)
                                new_class_file.write(new_monpnt_line)

                        new_class_file.write('\n')
                        # Add MLA load outputs
                        for monpnt in monpnt_name_lst:
                            for load_type in self.load_types:
                                new_monpnt_line = '        self.add_output(\'%s_%s_MLA\', val=0.0, desc=\'Monitoring point %s_%s\') \n' %(load_type, monpnt, load_type, monpnt)
                                new_class_file.write(new_monpnt_line)

                        new_class_file.write('\n')
                    else:

                        ## Add output for left and right root wing loads
                        # Left wing
                        new_class_file.write('        self.add_output(\'Fx_root_left\', val=0.0, desc=\'Fx (fore-aft) left wing root\') \n')
                        new_class_file.write('        self.add_output(\'Fy_root_left\', val=0.0, desc=\'Fy (towards tip) left wing root\') \n')
                    new_class_file.write('        self.add_output(\'Fz_root_left\', val=0.0, desc=\'Vertical force at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'Mx_root_left\', val=0.0, desc=\'Bending moment at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'My_root_left\', val=0.0, desc=\'Torsion moment at the root of the wing\') \n')
                    if has_MLA and not pareto:

                        new_class_file.write('\n')
                        new_class_file.write('        self.add_output(\'Fz_root_left_all\', val=0.0, desc=\'Vertical force of all analyses at the root of the wing\') \n')
                        new_class_file.write('        self.add_output(\'Mx_root_left_all\', val=0.0, desc=\'Bending moment of all analyses at the root of the wing\') \n')
                        new_class_file.write('        self.add_output(\'My_root_left_all\', val=0.0, desc=\'Torsion moment of all analyses at the root of the wing\') \n')
                        new_class_file.write('\n')
                    elif pareto:
                        # GLA loads
                        new_class_file.write('        self.add_output(\'Fz_root_left_GLA\', val=0.0, desc=\'Vertical force at the root of the wing during GLA\') \n')
                        new_class_file.write('        self.add_output(\'Mx_root_left_GLA\', val=0.0, desc=\'Bending moment at the root of the wing during GLA\') \n')
                        new_class_file.write('        self.add_output(\'My_root_left_GLA\', val=0.0, desc=\'Torsion moment at the root of the wing during GLA\') \n')

                        new_class_file.write('\n')
                        new_class_file.write('        self.add_output(\'Fz_root_left_all\', val=0.0, desc=\'Vertical force of all analyses at the root of the wing\') \n')
                        new_class_file.write('        self.add_output(\'Mx_root_left_all\', val=0.0, desc=\'Bending moment of all analyses at the root of the wing\') \n')
                        new_class_file.write('        self.add_output(\'My_root_left_all\', val=0.0, desc=\'Torsion moment of all analyses at the root of the wing\') \n')
                        new_class_file.write('\n')
                    else:
                        new_class_file.write('        self.add_output(\'Mz_root_left\', val=0.0, desc=\'lead-lag moment at the root of the wing\') \n')

                        # Right wing
                        new_class_file.write('        self.add_output(\'Fx_root_right\', val=0.0, desc=\'Fx (fore-aft) right wing root\') \n')
                        new_class_file.write('        self.add_output(\'Fy_root_right\', val=0.0, desc=\'Fy (towards tip) right wing root\') \n')
                    new_class_file.write('        self.add_output(\'Fz_root_right\', val=0.0, desc=\'Vertical force at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'Mx_root_right\', val=0.0, desc=\'Bending moment at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'My_root_right\', val=0.0, desc=\'Torsion moment at the root of the wing\') \n')
                    if has_MLA and not pareto:
                        new_class_file.write('        self.add_output(\'Mx_root_right_middle_of_wing\', val=0.0, desc=\'Bending moment at the middle of the right wing\') \n')
                    elif pareto:
                        # GLA loads
                        new_class_file.write('        self.add_output(\'Fz_root_right_GLA\', val=0.0, desc=\'Vertical force at the root of the wing during GLA\') \n')
                        new_class_file.write('        self.add_output(\'Mx_root_right_GLA\', val=0.0, desc=\'Bending moment at the root of the wing during GLA\') \n')
                        new_class_file.write('        self.add_output(\'My_root_right_GLA\', val=0.0, desc=\'Torsion moment at the root of the wing during GLA\') \n')

                        new_class_file.write('        self.add_output(\'Mx_root_right_middle_of_wing\', val=0.0, desc=\'Bending moment at the middle of the right wing\') \n')
                    else:
                        new_class_file.write('        self.add_output(\'Mz_root_right\', val=0.0, desc=\'lead-lag moment at the root of the wing\') \n')

                    new_class_file.write('\n')
                    if has_MLA:
                        new_class_file.write('        self.add_output(\'Fz_root_right_all\', val=0.0, desc=\'Vertical force of all analyses at the root of the wing\') \n')
                        new_class_file.write('        self.add_output(\'Mx_root_right_all\', val=0.0, desc=\'Bending moment of all analyses at the root of the wing\') \n')
                        new_class_file.write('        self.add_output(\'My_root_right_all\', val=0.0, desc=\'Torsion moment of all analyses at the root of the wing\') \n')
                        new_class_file.write('\n')

                        new_class_file.write('\n')
                    else:
                        # Add the delta loads for the right wing root
                        new_class_file.write('        self.add_output(\'delta_Fx_root_right\', val=0.0, desc=\'Delta Fx (fore-aft) right wing root\') \n')
                        new_class_file.write('        self.add_output(\'delta_Fy_root_right\', val=0.0, desc=\'Delta Fy (towards tip) right wing root\') \n')
                    new_class_file.write('        self.add_output(\'delta_Fz_root_right\', val=0.0, desc=\'Delta Vertical force at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'delta_Mx_root_right\', val=0.0, desc=\'Delta Bending moment at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'delta_My_root_right\', val=0.0, desc=\'Delta Torsion moment at the root of the wing\') \n')
                    if not has_MLA:
                        new_class_file.write('        self.add_output(\'delta_Mz_root_right\', val=0.0, desc=\'Delta lead-lag moment at the root of the wing\') \n')
                    new_class_file.write('\n')
                    if not use_nastran:

                        ## Create objective value (used for the optimisation): Summed hinge moment + sum of the right wing root bending moment (Mx_root_right)
                        new_class_file.write('        self.add_output(\'Coupled_objective\', val=0.0, desc=\'Objective value for the optimisation problem\') \n')

                elif 'outputs[\'Hinge_moment_roll\'] = hinge_moments[0]' in line:
                    if not use_nastran:
                        # Update the hinge moment output for each spanwise DLM panel position
                        for j in range(n_spanwise_DLM_movable_panels*2):
                            # We need to add the hinge moment for both the left and right wing (hence the *2)
                            # Order is from left tip to the right tip
                            new_hinge_moment_line = '        outputs[\'Hinge_moment_roll_%s\'] = hinge_moments[%s] \n' %(j, j)
                            new_class_file.write(new_hinge_moment_line)

                    new_class_file.write('\n')

                elif 'outputs[\'Hinge_moment_GLA\'] = hinge_moments[0]' in line:
                    if not use_nastran:
                        # Update the hinge moment output for each spanwise DLM panel position
                        for j in range(n_spanwise_DLM_movable_panels*2):
                            # We need to add the hinge moment for both the left and right wing (hence the *2)
                            # Order is from left tip to the right tip
                            new_hinge_moment_line = '        outputs[\'Hinge_moment_GLA_%s\'] = hinge_moments[%s] \n' %(j, j)
                            new_class_file.write(new_hinge_moment_line)

                    new_class_file.write('\n')
                    if parallel and not has_MLA:

                        keys = movable_regions_roll.keys()
                        keys = [*keys][:-2]

                        # Necessary to assign the correct control point to the correct output: idx is used to extract the control point and jdx is used to assign the correct output
                        # idx is reset to 0 when a new region is encountered, as the control points are defined for each region
                        # jdx is increased by 1 every time a new output is added. This is independent of the region
                        idx = 0
                        jdx = 0
                        kdx = 0
                        mdx = 0
                        for key in keys:
                            control_points = movable_regions_roll[key]['control_points']
                            n_control_points = len(control_points)
                            n_chordwise_positions = movable_regions_roll[key]['n_chordwise_positions']
                            chordwise_morphing = movable_regions_roll[key]['chordwise_morphing']

                            # idx is reset to 0 when a new region is encountered
                            idx = 0

                            if 'left_roll' in movable_regions_roll[key]['symmetric'] or 'right_roll' in movable_regions_roll[key]['symmetric']:
                                # The region is part of a flaperon region. We need to add an output for the flaperon region
                                # The flap region of the flaperon is the 2nd entry after the aileron region of the flaperon

                                for i in range(n_control_points):
                                    # The region is part of a flaperon region. We need to add an output for the flaperon region
                                    if chordwise_morphing:
                                            ## When using different chordwise values for the same spanwise position
                                            new_flaperon_line = '        outputs[\'Flaperon_%s\'] = flaperon_constraint_lst[%i] \n' %(control_points[i], jdx)
                                            new_class_file.write(new_flaperon_line)

                                            ## Add output which provides the delta between the GLA and HQ downwash values
                                            new_flaperon_line = '        outputs[\'Flaperon_HQ_GLA_%s\'] = control_point_HQ_GLA[%i] \n' %(control_points[i], jdx)
                                            new_class_file.write(new_flaperon_line)

                                            jdx += 1
                                    else:
                                        ## In case of using the same chordwise values for the same spanwise position
                                        if (i)%n_chordwise_positions == 0:
                                            new_flaperon_line = '        outputs[\'Flaperon_%s\'] = flaperon_constraint_lst[%i] \n' %(control_points[idx], jdx)
                                            new_class_file.write(new_flaperon_line)

                                            ## Add output which provides the delta between the GLA and HQ downwash values
                                            new_flaperon_line = '        outputs[\'Flaperon_HQ_GLA_%s\'] = control_point_HQ_GLA[%i] \n' %(control_points[idx], jdx)
                                            new_class_file.write(new_flaperon_line)

                                            # The idx and jdx are updated when the number of chordwise positions is reached
                                            idx += 1
                                            jdx += 1

                                # In case we are in the left roll region, we add the delta output for the left roll region
                                if 'left_roll' in movable_regions_roll[key]['symmetric']:
                                    for i in range(n_control_points):
                                        if chordwise_morphing:
                                            ## When using different chordwise values for the same spanwise position
                                            ## Add output which provides the delta between the GLA and HQ downwash values
                                            new_flaperon_line = '        outputs[\'Flaperon_delta_%s\'] = control_points_delta[%i] \n' %(control_points[i], kdx)
                                            new_class_file.write(new_flaperon_line)

                                            kdx += 1

                                        else:
                                            ## In case of using the same chordwise values for the same spanwise position
                                            if (i)%n_chordwise_positions == 0:
                                                ## Add output which provides the delta between the GLA and HQ downwash values
                                                new_flaperon_line = '        outputs[\'Flaperon_delta_%s\'] = control_points_delta[%i] \n' %(control_points[mdx], kdx)
                                                new_class_file.write(new_flaperon_line)

                                                mdx += 1
                                            kdx += 1

                        ## Add outputs for the limit load constraints
                        for monpnt in monpnt_name_lst:
                            for load_type in self.load_types:
                                new_monpnt_line = '        outputs[\'%s_%s\'] = loads_dict_arbit[\'%s_%s\']/limit_loads[\'%s_%s_max\'] \n' %(load_type, monpnt, load_type, monpnt, load_type, monpnt)
                                new_class_file.write(new_monpnt_line)

                        new_class_file.write('\n')

                        ## Add output for left and right root wing loads
                        # Left wing
                        new_class_file.write('        outputs[\'Fx_root_left\'] = np.abs(loads_dict_arbit[\'Fx_MP_%s\']/limit_loads[\'Fx_MP_%s_max\']) \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                        new_class_file.write('        outputs[\'Fy_root_left\'] = np.abs(loads_dict_arbit[\'Fy_MP_%s\']/limit_loads[\'Fy_MP_%s_max\']) \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                        new_class_file.write('        outputs[\'Fz_root_left\'] = np.abs(loads_dict_arbit[\'Fz_MP_%s\']/limit_loads[\'Fz_MP_%s_max\']) \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                        new_class_file.write('        outputs[\'Mx_root_left\'] = np.abs(loads_dict_arbit[\'Mx_MP_%s\']/limit_loads[\'Mx_MP_%s_max\']) \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                        new_class_file.write('        outputs[\'My_root_left\'] = np.abs(loads_dict_arbit[\'My_MP_%s\']/limit_loads[\'My_MP_%s_max\']) \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                        new_class_file.write('        outputs[\'Mz_root_left\'] = np.abs(loads_dict_arbit[\'Mz_MP_%s\']/limit_loads[\'Mz_MP_%s_max\']) \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))

                        # Right wing
                        new_class_file.write('        outputs[\'Fx_root_right\'] = np.abs(loads_dict_arbit[\'Fx_MP_%s\']/limit_loads[\'Fx_MP_%s_max\']) \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'Fy_root_right\'] = np.abs(loads_dict_arbit[\'Fy_MP_%s\']/limit_loads[\'Fy_MP_%s_max\']) \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'Fz_root_right\'] = np.abs(loads_dict_arbit[\'Fz_MP_%s\']/limit_loads[\'Fz_MP_%s_max\']) \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'Mx_root_right\'] = np.abs(loads_dict_arbit[\'Mx_MP_%s\']/limit_loads[\'Mx_MP_%s_max\']) \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'My_root_right\'] = np.abs(loads_dict_arbit[\'My_MP_%s\']/limit_loads[\'My_MP_%s_max\']) \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'Mz_root_right\'] = np.abs(loads_dict_arbit[\'Mz_MP_%s\']/limit_loads[\'Mz_MP_%s_max\']) \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))

                        ## add delta output for the right wing root loads
                        new_class_file.write('        outputs[\'delta_Fx_root_right\'] = (loads_dict_arbit[\'Fx_MP_%i\'] - baseline_params[\'Fx_MP_%i\'])/baseline_params[\'Fx_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'delta_Fy_root_right\'] = (loads_dict_arbit[\'Fy_MP_%i\'] - baseline_params[\'Fy_MP_%i\'])/baseline_params[\'Fy_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'delta_Fz_root_right\'] = (loads_dict_arbit[\'Fz_MP_%i\'] - baseline_params[\'Fz_MP_%i\'])/baseline_params[\'Fz_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'delta_Mx_root_right\'] = (loads_dict_arbit[\'Mx_MP_%i\'] - baseline_params[\'Mx_MP_%i\'])/baseline_params[\'Mx_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'delta_My_root_right\'] = (loads_dict_arbit[\'My_MP_%i\'] - baseline_params[\'My_MP_%i\'])/baseline_params[\'My_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'delta_Mz_root_right\'] = (loads_dict_arbit[\'Mz_MP_%i\'] - baseline_params[\'Mz_MP_%i\'])/baseline_params[\'Mz_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing, self.n_monpnt_per_wing))

                        new_class_file.write('        print(\'Mx right wing root: \', outputs[\'Mx_root_right\']) \n')
                        new_class_file.write('        print(\'delta Mx right wing root: \', outputs[\'delta_Mx_root_right\']) \n')

                        new_class_file.write('\n')
                        ## Create objective value (used for the optimisation): Summed hinge moment + sum of the right wing root bending moment (Mx_root_right)
                        new_class_file.write('        outputs[\'Coupled_objective\'] = (1-epsilon)*summed_hinge_moment + epsilon*loads_dict_arbit[\'Mx_MP_%i\']/baseline_params[\'Mx_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        print(\'Coupled_objective: \', outputs[\'Coupled_objective\']) \n')
                    elif run_in_process:

                        keys = movable_regions_roll.keys()
                        keys = [*keys][:-2]

                        # Necessary to assign the correct control point to the correct output: idx is used to extract the control point and jdx is used to assign the correct output
                        # idx is reset to 0 when a new region is encountered, as the control points are defined for each region
                        # jdx is increased by 1 every time a new output is added. This is independent of the region
                        idx = 0
                        jdx = 0
                        kdx = 0
                        mdx = 0
                        for key in keys:
                            control_points = movable_regions_roll[key]['control_points']
                            n_control_points = len(control_points)
                            n_chordwise_positions = movable_regions_roll[key]['n_chordwise_positions']
                            chordwise_morphing = movable_regions_roll[key]['chordwise_morphing']

                            # idx is reset to 0 when a new region is encountered
                            idx = 0

                            if 'left_roll' in movable_regions_roll[key]['symmetric'] or 'right_roll' in movable_regions_roll[key]['symmetric']:
                                # The region is part of a flaperon region. We need to add an output for the flaperon region
                                # The flap region of the flaperon is the 2nd entry after the aileron region of the flaperon

                                for i in range(n_control_points):
                                    # The region is part of a flaperon region. We need to add an output for the flaperon region
                                    if chordwise_morphing:
                                            ## When using different chordwise values for the same spanwise position
                                            new_flaperon_line = '        outputs[\'Flaperon_%s\'] = flaperon_constraint_lst[%i] \n' %(control_points[i], jdx)
                                            new_class_file.write(new_flaperon_line)

                                            jdx += 1
                                    else:
                                        ## In case of using the same chordwise values for the same spanwise position
                                        if (i)%n_chordwise_positions == 0:
                                            new_flaperon_line = '        outputs[\'Flaperon_%s\'] = flaperon_constraint_lst[%i] \n' %(control_points[idx], jdx)
                                            new_class_file.write(new_flaperon_line)

                                            # The idx and jdx are updated when the number of chordwise positions is reached
                                            idx += 1
                                            jdx += 1

                                # In case we are in the left roll region, we add the delta output for the left roll region
                                if 'left_roll' in movable_regions_roll[key]['symmetric']:
                                    for i in range(n_control_points):
                                        if chordwise_morphing:
                                            ## When using different chordwise values for the same spanwise position
                                            ## Add output which provides the delta between the GLA and HQ downwash values
                                            new_flaperon_line = '        outputs[\'Flaperon_delta_%s\'] = control_points_delta[%i] \n' %(control_points[i], kdx)
                                            new_class_file.write(new_flaperon_line)

                                            kdx += 1

                                        else:
                                            ## In case of using the same chordwise values for the same spanwise position
                                            if (i)%n_chordwise_positions == 0:
                                                ## Add output which provides the delta between the GLA and HQ downwash values
                                                new_flaperon_line = '        outputs[\'Flaperon_delta_%s\'] = control_points_delta[%i] \n' %(control_points[mdx], kdx)
                                                new_class_file.write(new_flaperon_line)

                                                mdx += 1
                                            kdx += 1

                        ## Add outputs for the limit load constraints
                        for monpnt in monpnt_name_lst:
                            for load_type in self.load_types:
                                new_monpnt_line = '        outputs[\'%s_%s\'] = loads_dict_arbit[\'%s_%s\']/limit_loads[\'%s_%s_max\'] \n' %(load_type, monpnt, load_type, monpnt, load_type, monpnt)
                                new_class_file.write(new_monpnt_line)

                        new_class_file.write('\n')

                        ## Add output for left and right root wing loads
                        # Left wing
                        new_class_file.write('        outputs[\'Fx_root_left\'] = loads_dict_arbit[\'Fx_MP_%i\']/baseline_params[\'Fx_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                        new_class_file.write('        outputs[\'Fy_root_left\'] = loads_dict_arbit[\'Fy_MP_%i\']/baseline_params[\'Fy_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                        new_class_file.write('        outputs[\'Fz_root_left\'] = loads_dict_arbit[\'Fz_MP_%i\']/baseline_params[\'Fz_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                        new_class_file.write('        outputs[\'Mx_root_left\'] = loads_dict_arbit[\'Mx_MP_%i\']/baseline_params[\'Mx_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                        new_class_file.write('        outputs[\'My_root_left\'] = loads_dict_arbit[\'My_MP_%i\']/baseline_params[\'My_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                        new_class_file.write('        outputs[\'Mz_root_left\'] = loads_dict_arbit[\'Mz_MP_%i\']/baseline_params[\'Mz_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))

                        # Right wing
                        new_class_file.write('        outputs[\'Fx_root_right\'] = loads_dict_arbit[\'Fx_MP_%i\']/baseline_params[\'Fx_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'Fy_root_right\'] = loads_dict_arbit[\'Fy_MP_%i\']/baseline_params[\'Fy_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'Fz_root_right\'] = loads_dict_arbit[\'Fz_MP_%i\']/baseline_params[\'Fz_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'Mx_root_right\'] = loads_dict_arbit[\'Mx_MP_%i\']/baseline_params[\'Mx_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'My_root_right\'] = loads_dict_arbit[\'My_MP_%i\']/baseline_params[\'My_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'Mz_root_right\'] = loads_dict_arbit[\'Mz_MP_%i\']/baseline_params[\'Mz_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))

                        ## add delta output for the right wing root loads
                        new_class_file.write('        outputs[\'delta_Fx_root_right\'] = (loads_dict_arbit[\'Fx_MP_%i\'] - baseline_params[\'Fx_MP_%i\'])/baseline_params[\'Fx_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'delta_Fy_root_right\'] = (loads_dict_arbit[\'Fy_MP_%i\'] - baseline_params[\'Fy_MP_%i\'])/baseline_params[\'Fy_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'delta_Fz_root_right\'] = (loads_dict_arbit[\'Fz_MP_%i\'] - baseline_params[\'Fz_MP_%i\'])/baseline_params[\'Fz_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'delta_Mx_root_right\'] = (loads_dict_arbit[\'Mx_MP_%i\'] - baseline_params[\'Mx_MP_%i\'])/baseline_params[\'Mx_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'delta_My_root_right\'] = (loads_dict_arbit[\'My_MP_%i\'] - baseline_params[\'My_MP_%i\'])/baseline_params[\'My_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'delta_Mz_root_right\'] = (loads_dict_arbit[\'Mz_MP_%i\'] - baseline_params[\'Mz_MP_%i\'])/baseline_params[\'Mz_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing, self.n_monpnt_per_wing))

                        new_class_file.write('        print(\'Mx right wing root: \', loads_dict_arbit[\'Mx_MP_%i\']/limit_loads[\'Mx_MP_%i_max\']) \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        print(\'delta Mx right wing root: \', outputs[\'delta_Mx_root_right\']) \n')

                        new_class_file.write('\n')
                        ## Create objective value (used for the optimisation): Summed hinge moment + sum of the right wing root bending moment (Mx_root_right)
                        new_class_file.write('        outputs[\'Coupled_objective\'] = (1-epsilon)*summed_hinge_moment + epsilon*loads_dict_arbit[\'Mx_MP_%i\']/baseline_params[\'Mx_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        print(\'Coupled_objective: \', outputs[\'Coupled_objective\']) \n')
                    elif use_nastran:

                        keys = movable_regions_roll.keys()
                        keys = [*keys][:-2]

                        # Necessary to assign the correct control point to the correct output: idx is used to extract the control point and jdx is used to assign the correct output
                        # idx is reset to 0 when a new region is encountered, as the control points are defined for each region
                        # jdx is increased by 1 every time a new output is added. This is independent of the region
                        idx = 0
                        jdx = 0
                        kdx = 0
                        mdx = 0
                        for key in keys:
                            control_points = movable_regions_roll[key]['control_points']
                            n_control_points = len(control_points)
                            n_chordwise_positions = movable_regions_roll[key]['n_chordwise_positions']
                            chordwise_morphing = movable_regions_roll[key]['chordwise_morphing']

                            # idx is reset to 0 when a new region is encountered
                            idx = 0

                            if 'left_roll' in movable_regions_roll[key]['symmetric'] or 'right_roll' in movable_regions_roll[key]['symmetric']:
                                # The region is part of a flaperon region. We need to add an output for the flaperon region
                                # The flap region of the flaperon is the 2nd entry after the aileron region of the flaperon

                                for i in range(n_control_points):
                                    # The region is part of a flaperon region. We need to add an output for the flaperon region
                                    if chordwise_morphing:
                                            ## When using different chordwise values for the same spanwise position
                                            new_flaperon_line = '        outputs[\'Flaperon_%s\'] = flaperon_constraint_lst[%i] \n' %(control_points[i], jdx)
                                            new_class_file.write(new_flaperon_line)

                                            ## Add output which provides the delta between the GLA and HQ downwash values
                                            new_flaperon_line = '        outputs[\'Flaperon_HQ_GLA_%s\'] = control_point_HQ_GLA[%i] \n' %(control_points[i], jdx)
                                            new_class_file.write(new_flaperon_line)

                                            jdx += 1
                                    else:
                                        ## In case of using the same chordwise values for the same spanwise position
                                        if (i)%n_chordwise_positions == 0:
                                            new_flaperon_line = '        outputs[\'Flaperon_%s\'] = flaperon_constraint_lst[%i] \n' %(control_points[idx], jdx)
                                            new_class_file.write(new_flaperon_line)

                                            ## Add output which provides the delta between the GLA and HQ downwash values
                                            new_flaperon_line = '        outputs[\'Flaperon_HQ_GLA_%s\'] = control_point_HQ_GLA[%i] \n' %(control_points[idx], jdx)
                                            new_class_file.write(new_flaperon_line)

                                            # The idx and jdx are updated when the number of chordwise positions is reached
                                            idx += 1
                                            jdx += 1

                                # In case we are in the left roll region, we add the delta output for the left roll region
                                if 'left_roll' in movable_regions_roll[key]['symmetric']:
                                    for i in range(n_control_points):
                                        if chordwise_morphing:
                                            ## When using different chordwise values for the same spanwise position
                                            ## Add output which provides the delta between the GLA and HQ downwash values
                                            new_flaperon_line = '        outputs[\'Flaperon_delta_%s\'] = control_points_delta[%i] \n' %(control_points[i], kdx)
                                            new_class_file.write(new_flaperon_line)

                                            kdx += 1

                                        else:
                                            ## In case of using the same chordwise values for the same spanwise position
                                            if (i)%n_chordwise_positions == 0:
                                                ## Add output which provides the delta between the GLA and HQ downwash values
                                                new_flaperon_line = '        outputs[\'Flaperon_delta_%s\'] = control_points_delta[%i] \n' %(control_points[mdx], kdx)
                                                new_class_file.write(new_flaperon_line)

                                                mdx += 1
                                            kdx += 1

                        ## Add outputs for the limit load constraints
                        for monpnt in monpnt_name_lst:
                            for load_type in self.load_types:
                                new_monpnt_line = '        outputs[\'%s_%s\'] = loads_dict_arbit[\'%s_%s\']/limit_loads[\'%s_%s_max\'] \n' %(load_type, monpnt, load_type, monpnt, load_type, monpnt)
                                new_class_file.write(new_monpnt_line)

                        new_class_file.write('\n')

                        for kdx, monpnt3_name in enumerate(monpnt3_name_lst):
                            for load_type in self.load_types:
                                # Add the MONPNT3 outputs
                                monpnt = monpnt_name_lst[kdx]
                                # Scale output with the max. applied load at that location
                                new_monpnt_line = '        outputs[\'%s_%s\'] = loads_dict_arbit[\'%s_%s\']/limit_loads[\'%s_%s_max\'] \n' %(load_type, monpnt3_name, load_type, monpnt3_name, load_type, monpnt)
                                new_class_file.write(new_monpnt_line)

                        new_class_file.write('\n')

                        ## Add output for left and right root wing loads
                        # Left wing
                        new_class_file.write('        outputs[\'Fx_root_left\'] = np.abs(loads_dict_arbit[\'Fx_MP_%s\']/limit_loads[\'Fx_MP_%s_max\']) \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                        new_class_file.write('        outputs[\'Fy_root_left\'] = np.abs(loads_dict_arbit[\'Fy_MP_%s\']/limit_loads[\'Fy_MP_%s_max\']) \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                        new_class_file.write('        outputs[\'Fz_root_left\'] = np.abs(loads_dict_arbit[\'Fz_MP_%s\']/limit_loads[\'Fz_MP_%s_max\']) \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                        new_class_file.write('        outputs[\'Mx_root_left\'] = np.abs(loads_dict_arbit[\'Mx_MP_%s\']/limit_loads[\'Mx_MP_%s_max\']) \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                        new_class_file.write('        outputs[\'My_root_left\'] = np.abs(loads_dict_arbit[\'My_MP_%s\']/limit_loads[\'My_MP_%s_max\']) \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                        new_class_file.write('        outputs[\'Mz_root_left\'] = np.abs(loads_dict_arbit[\'Mz_MP_%s\']/limit_loads[\'Mz_MP_%s_max\']) \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))

                        # Right wing
                        new_class_file.write('        outputs[\'Fx_root_right\'] = np.abs(loads_dict_arbit[\'Fx_MP_%s\']/limit_loads[\'Fx_MP_%s_max\']) \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'Fy_root_right\'] = np.abs(loads_dict_arbit[\'Fy_MP_%s\']/limit_loads[\'Fy_MP_%s_max\']) \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'Fz_root_right\'] = np.abs(loads_dict_arbit[\'Fz_MP_%s\']/limit_loads[\'Fz_MP_%s_max\']) \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'Mx_root_right\'] = np.abs(loads_dict_arbit[\'Mx_MP_%s\']/limit_loads[\'Mx_MP_%s_max\']) \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'My_root_right\'] = np.abs(loads_dict_arbit[\'My_MP_%s\']/limit_loads[\'My_MP_%s_max\']) \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'Mz_root_right\'] = np.abs(loads_dict_arbit[\'Mz_MP_%s\']/limit_loads[\'Mz_MP_%s_max\']) \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))

                        ## add delta output for the right wing root loads
                        new_class_file.write('        outputs[\'delta_Fx_root_right\'] = (loads_dict_arbit[\'Fx_MP_%i\'] - baseline_params[\'Fx_MP_%i\'])/baseline_params[\'Fx_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'delta_Fy_root_right\'] = (loads_dict_arbit[\'Fy_MP_%i\'] - baseline_params[\'Fy_MP_%i\'])/baseline_params[\'Fy_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'delta_Fz_root_right\'] = (loads_dict_arbit[\'Fz_MP_%i\'] - baseline_params[\'Fz_MP_%i\'])/baseline_params[\'Fz_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'delta_Mx_root_right\'] = (loads_dict_arbit[\'Mx_MP_%i\'] - baseline_params[\'Mx_MP_%i\'])/baseline_params[\'Mx_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'delta_My_root_right\'] = (loads_dict_arbit[\'My_MP_%i\'] - baseline_params[\'My_MP_%i\'])/baseline_params[\'My_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                        new_class_file.write('        outputs[\'delta_Mz_root_right\'] = (loads_dict_arbit[\'Mz_MP_%i\'] - baseline_params[\'Mz_MP_%i\'])/baseline_params[\'Mz_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing, self.n_monpnt_per_wing))

                        new_class_file.write('        print(\'Mx right wing root: \', outputs[\'Mx_root_right\']) \n')
                        new_class_file.write('        print(\'delta Mx right wing root: \', outputs[\'delta_Mx_root_right\']) \n')

                        new_class_file.write('\n')

                elif has_MLA and 'outputs[\'Hinge_moment_MLA\'] = hinge_moments_MLA[0]' in line:
                    # Update the hinge moment output for each spanwise DLM panel position
                    new_hinge_moment_line = '        try: \n'
                    new_class_file.write(new_hinge_moment_line)
                    for j in range(n_spanwise_DLM_movable_panels*2):
                        # We need to add the hinge moment for both the left and right wing (hence the *2)
                        # Order is from left tip to the right tip
                        new_hinge_moment_line = '                outputs[\'Hinge_moment_MLA_%s\'] = hinge_moments_MLA[%s] \n' %(j, j)
                        new_class_file.write(new_hinge_moment_line)
                    new_hinge_moment_line = '        except Exception as e: \n'
                    new_class_file.write(new_hinge_moment_line)
                    new_hinge_moment_line = '            print("Error in calculating Hinge_moment_MLA outputs: ", e) \n'
                    new_class_file.write(new_hinge_moment_line)
                    new_class_file.write('\n')

                    keys = movable_regions_roll.keys()
                    keys = [*keys][:-2]

                    # Necessary to assign the correct control point to the correct output: idx is used to extract the control point and jdx is used to assign the correct output
                    # idx is reset to 0 when a new region is encountered, as the control points are defined for each region
                    # jdx is increased by 1 every time a new output is added. This is independent of the region
                    idx = 0
                    jdx = 0
                    kdx = 0
                    mdx = 0

                    new_hinge_moment_line = '        try: \n'
                    new_class_file.write(new_hinge_moment_line)

                    for key in keys:
                        control_points = movable_regions_roll[key]['control_points']
                        n_control_points = len(control_points)
                        n_chordwise_positions = movable_regions_roll[key]['n_chordwise_positions']
                        chordwise_morphing = movable_regions_roll[key]['chordwise_morphing']

                        # idx is reset to 0 when a new region is encountered
                        idx = 0

                        if 'left_roll' in movable_regions_roll[key]['symmetric'] or 'right_roll' in movable_regions_roll[key]['symmetric']:
                            # The region is part of a flaperon region. We need to add an output for the flaperon region
                            # The flap region of the flaperon is the 2nd entry after the aileron region of the flaperon

                            for i in range(n_control_points):
                                # THe region is part of a flaperon region. We need to add an output for the flaperon region
                                if chordwise_morphing:
                                        ## When using different chordwise values for the same spanwise position
                                        new_flaperon_line = '                outputs[\'Flaperon_roll_%s\'] = flaperon_constraint_lst_roll[%i] \n' %(control_points[i], i)

                                        new_class_file.write(new_flaperon_line)

                                        new_flaperon_line = '                outputs[\'Flaperon_MLA_%s\'] = flaperon_constraint_lst_MLA[%i] \n' %(control_points[i], i)
                                        new_class_file.write(new_flaperon_line)

                                        new_flaperon_line = '                outputs[\'Flaperon_HQ_MLA_%s\'] = control_point_HQ_MLA[%i] \n' %(control_points[i], i)
                                        new_class_file.write(new_flaperon_line)

                                        new_flaperon_line = '                outputs[\'Flaperon_HQ_GLA_%s\'] = control_point_HQ_GLA[%i] \n' %(control_points[i], i)
                                        new_class_file.write(new_flaperon_line)

                                else:
                                    ## In case of using the same chordwise values for the same spanwise position
                                    if (i)%n_chordwise_positions == 0:
                                        new_flaperon_line = '                outputs[\'Flaperon_roll_%s\'] = flaperon_constraint_lst_roll[%i] \n' %(control_points[idx], jdx)

                                        new_class_file.write(new_flaperon_line)

                                        new_flaperon_line = '                outputs[\'Flaperon_MLA_%s\'] = flaperon_constraint_lst_MLA[%i] \n' %(control_points[idx], jdx)

                                        new_class_file.write(new_flaperon_line)

                                        new_flaperon_line = '                outputs[\'Flaperon_HQ_MLA_%s\'] = control_point_HQ_MLA[%i] \n' %(control_points[idx], jdx)
                                        new_class_file.write(new_flaperon_line)

                                        new_flaperon_line = '                outputs[\'Flaperon_HQ_GLA_%s\'] = control_point_HQ_GLA[%i] \n' %(control_points[idx], jdx)
                                        new_class_file.write(new_flaperon_line)

                                        # The idx and jdx are updated when the number of chordwise positions is reached
                                        idx += 1
                                        jdx += 1

                            # In case we are in the left roll region, we add the delta output for the left roll region
                            if 'left_roll' in movable_regions_roll[key]['symmetric']:
                                for i in range(n_control_points):
                                    if chordwise_morphing:
                                        ## When using different chordwise values for the same spanwise position
                                        ## Add output which provides the delta between the GLA and HQ downwash values
                                        new_flaperon_line = '                outputs[\'Flaperon_delta_%s\'] = control_points_delta[%i] \n' %(control_points[i], kdx)
                                        new_class_file.write(new_flaperon_line)

                                        kdx += 1

                                    else:
                                        ## In case of using the same chordwise values for the same spanwise position
                                        if (i)%n_chordwise_positions == 0:
                                            ## Add output which provides the delta between the GLA and HQ downwash values
                                            new_flaperon_line = '                outputs[\'Flaperon_delta_%s\'] = control_points_delta[%i] \n' %(control_points[mdx], kdx)
                                            new_class_file.write(new_flaperon_line)

                                            mdx += 1
                                        kdx += 1

                    new_hinge_moment_line = '        except Exception as e: \n'
                    new_class_file.write(new_hinge_moment_line)
                    new_hinge_moment_line = '            print("Error in calculating Flaperon outputs: ", e) \n'
                    new_class_file.write(new_hinge_moment_line)

                    new_class_file.write('\n')
                    new_class_file.write('        print(\'Hinge moments and flaperon outputs updated\') \n')

                    new_hinge_moment_line = '        try: \n'
                    new_class_file.write(new_hinge_moment_line)

                    ## Add outputs for the limit load constraints
                    for monpnt in monpnt_name_lst:
                        for load_type in self.load_types:
                            if pareto:
                                # Determine which loads are largest (in absolute value) --> From GLA or MLA analysis
                                new_monpnt_line = '                loads_all = np.array([loads_dict_arbit[\'%s_%s\']/limit_loads[\'%s_%s_max\'], loads_dict_arbit_MLA_vals[\'%s_%s\']/limit_loads[\'%s_%s_max\']]) \n' %(load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt)
                            else:
                                # Determine which loads are largest (in absolute value) --> From GLA or MLA analysis
                                new_monpnt_line = '                loads_all = np.array([loads_dict_arbit[\'%s_%s\'], loads_dict_arbit_MLA_vals[\'%s_%s\']]) \n' %(load_type, monpnt, load_type, monpnt)
                            new_class_file.write(new_monpnt_line)
                            if pareto:
                                new_monpnt_line = '                max_load_idx = np.argmax(np.abs(loads_all), axis=0) \n'
                            else:
                                # Smooth maximum of the GLA and MLA loads (argmax variant used in the pareto method)
                                new_monpnt_line = '                max_load = logsumexp(np.abs(loads_all)) \n'
                            new_class_file.write(new_monpnt_line)
                            if pareto:
                                new_monpnt_line = '                outputs[\'%s_%s\'] = loads_all[max_load_idx] \n' %(load_type, monpnt)
                            else:
                                new_monpnt_line = '                outputs[\'%s_%s\'] = max_load/limit_loads[\'%s_%s_max\'] \n' %(load_type, monpnt, load_type, monpnt)
                            new_class_file.write(new_monpnt_line)

                    new_class_file.write('\n')

                    ## Add MLA and GLA loads
                    for monpnt in monpnt_name_lst:
                        for load_type in self.load_types:
                            new_monpnt_line = '                outputs[\'%s_%s_GLA\'] = loads_dict_arbit[\'%s_%s\']/limit_loads[\'%s_%s_max\'] \n' %(load_type, monpnt, load_type, monpnt, load_type, monpnt)
                            new_class_file.write(new_monpnt_line)

                            new_monpnt_line = '                outputs[\'%s_%s_MLA\'] = loads_dict_arbit_MLA_vals[\'%s_%s\']/limit_loads[\'%s_%s_max\'] \n' %(load_type, monpnt, load_type, monpnt, load_type, monpnt)
                            new_class_file.write(new_monpnt_line)

                    new_class_file.write('\n')
                    new_class_file.write('                print(\'Loads saved\') \n')
                    if pareto:

                        ## Add output for left and right root wing loads
                        # Left wing

                        new_class_file.write('                outputs[\'Fz_root_left\'] = outputs[\'Fz_MP_%s\'] \n' %(self.n_monpnt_per_wing-1))
                        new_class_file.write('                outputs[\'Mx_root_left\'] = outputs[\'Mx_MP_%s\'] \n' %(self.n_monpnt_per_wing-1))
                        new_class_file.write('                outputs[\'My_root_left\'] = outputs[\'My_MP_%s\'] \n' %(self.n_monpnt_per_wing-1))

                        new_class_file.write('                outputs[\'Fz_root_left_GLA\'] = outputs[\'Fz_MP_%s_GLA\'] \n' %(self.n_monpnt_per_wing-1))
                        new_class_file.write('                outputs[\'Mx_root_left_GLA\'] = outputs[\'Mx_MP_%s_GLA\'] \n' %(self.n_monpnt_per_wing-1))
                        new_class_file.write('                outputs[\'My_root_left_GLA\'] = outputs[\'My_MP_%s_GLA\'] \n' %(self.n_monpnt_per_wing-1))
                    else:

                        ## Add output for left and right root wing loads
                        # Left wing

                        new_class_file.write('                outputs[\'Fz_root_left\'] = np.abs(outputs[\'Fz_MP_%s\']) \n' %(self.n_monpnt_per_wing-1))
                        new_class_file.write('                outputs[\'Mx_root_left\'] = np.abs(outputs[\'Mx_MP_%s\']) \n' %(self.n_monpnt_per_wing-1))
                        new_class_file.write('                outputs[\'My_root_left\'] = np.abs(outputs[\'My_MP_%s\']) \n' %(self.n_monpnt_per_wing-1))

                    new_class_file.write('\n')
                    if pareto:
                        new_class_file.write('                outputs[\'Fz_root_left_all\'] = outputs[\'Fz_MP_%s_GLA\'] + outputs[\'Fz_MP_%s_MLA\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                        new_class_file.write('                outputs[\'Mx_root_left_all\'] = outputs[\'Mx_MP_%s_GLA\'] + outputs[\'Mx_MP_%s_MLA\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                        new_class_file.write('                outputs[\'My_root_left_all\'] = outputs[\'My_MP_%s_GLA\'] + outputs[\'My_MP_%s_MLA\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                    else:
                        new_class_file.write('                outputs[\'Fz_root_left_all\'] = np.abs(outputs[\'Fz_MP_%s_GLA\']) + np.abs(outputs[\'Fz_MP_%s_MLA\']) \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                        new_class_file.write('                outputs[\'Mx_root_left_all\'] = np.abs(outputs[\'Mx_MP_%s_GLA\']) + np.abs(outputs[\'Mx_MP_%s_MLA\']) \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                        new_class_file.write('                outputs[\'My_root_left_all\'] = np.abs(outputs[\'My_MP_%s_GLA\']) + np.abs(outputs[\'My_MP_%s_MLA\']) \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                    new_class_file.write('\n')
                    if pareto:

                        # Right wing

                        new_class_file.write('                outputs[\'Fz_root_right\'] = outputs[\'Fz_MP_%s\'] \n' %(self.n_monpnt_per_wing))
                        new_class_file.write('                outputs[\'Mx_root_right\'] = outputs[\'Mx_MP_%s\'] \n' %(self.n_monpnt_per_wing))
                        new_class_file.write('                outputs[\'My_root_right\'] = outputs[\'My_MP_%s\'] \n' %(self.n_monpnt_per_wing))

                        new_class_file.write('                outputs[\'Fz_root_right_GLA\'] = outputs[\'Fz_MP_%s_GLA\'] \n' %(self.n_monpnt_per_wing))
                        new_class_file.write('                outputs[\'Mx_root_right_GLA\'] = outputs[\'Mx_MP_%s_GLA\'] \n' %(self.n_monpnt_per_wing))
                        new_class_file.write('                outputs[\'My_root_right_GLA\'] = outputs[\'My_MP_%s_GLA\'] \n' %(self.n_monpnt_per_wing))

                        new_class_file.write('                outputs[\'Mx_root_right_middle_of_wing\'] = outputs[\'Mx_MP_%s\'] \n' %(self.n_monpnt_per_wing + int(self.n_monpnt_per_wing/2)))
                    else:

                        # Right wing

                        new_class_file.write('                outputs[\'Fz_root_right\'] = np.abs(outputs[\'Fz_MP_%s\']) \n' %(self.n_monpnt_per_wing))
                        new_class_file.write('                outputs[\'Mx_root_right\'] = np.abs(outputs[\'Mx_MP_%s\']) \n' %(self.n_monpnt_per_wing))
                        new_class_file.write('                outputs[\'My_root_right\'] = np.abs(outputs[\'My_MP_%s\']) \n' %(self.n_monpnt_per_wing))

                        new_class_file.write('                outputs[\'Mx_root_right_middle_of_wing\'] = np.abs(outputs[\'Mx_MP_%s\']) \n' %(self.n_monpnt_per_wing + int(self.n_monpnt_per_wing/2)))

                    new_class_file.write('\n')
                    new_class_file.write('                outputs[\'Fz_root_right_all\'] = np.abs(outputs[\'Fz_MP_%s_GLA\']) + np.abs(outputs[\'Fz_MP_%s_MLA\']) \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('                outputs[\'Mx_root_right_all\'] = np.abs(outputs[\'Mx_MP_%s_GLA\']) + np.abs(outputs[\'Mx_MP_%s_MLA\']) \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('                outputs[\'My_root_right_all\'] = np.abs(outputs[\'My_MP_%s_GLA\']) + np.abs(outputs[\'My_MP_%s_MLA\']) \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))

                    new_class_file.write('\n')
                    ## add delta output for the right wing root loads

                    new_class_file.write('                outputs[\'delta_Fz_root_right\'] = (outputs[\'Fz_root_right\'] - 1) \n')
                    new_class_file.write('                outputs[\'delta_Mx_root_right\'] = (outputs[\'Mx_root_right\'] - 1) \n')
                    new_class_file.write('                outputs[\'delta_My_root_right\'] = (outputs[\'My_root_right\'] - 1) \n')

                    new_class_file.write('\n')
                    new_class_file.write('                print(\'Mx right wing root: \', outputs[\'Mx_root_right\']) \n' )
                    new_class_file.write('                print(\'delta Mx right wing root: \', outputs[\'delta_Mx_root_right\']) \n')

                    new_class_file.write('\n')
                    ## Create objective value (used for the optimisation): Summed hinge moment + sum of the right wing root bending moment (Mx_root_right)

                    new_hinge_moment_line = '        except Exception as e: \n'
                    new_class_file.write(new_hinge_moment_line)
                    new_hinge_moment_line = '            print("Error in calculating load outputs: ", e) \n'
                    new_class_file.write(new_hinge_moment_line)

                else:
                    new_class_file.write(line)
                if has_MLA:

                    new_class_file.write('\n')

            baseline_class_file.close()
            new_class_file.close()
        except Exception as err:
            print('Error: ', err)
            raise Exception('Error in updating the optimisation class')

        ## Step 5: Read limit loads file

        # Determine the limit loads and reference conditions for the optimisation
        job_name = LK_params['job_name']
        path_output_history = LK_params['path_output_history']

        files = os.listdir(path_output_history)
        if 'limits' + '_' + job_name + '.npy' in files:
            # The limit loads have already been determined
            print('Limit loads file already exists')
            file = np.load(path_output_history + 'limits' + '_' + job_name + '.npy', allow_pickle=True).item()
            limit_loads = file['limit_loads']
            lower_AoA = file['lower_AoA']
            upper_AoA = file['upper_AoA']
            lower_eta = file['lower_eta']
            upper_eta = file['upper_eta']
            reference_conditions = file['reference_conditions']

        else:
            # The limit loads have not been determined yet
            print('Limit loads file does not exist yet')

            # Determine the limit loads for the different load cases. Use the Cruise mach number for the limit loads
            print('Determine limit loads')
            if run_in_process:
                analysis_params['manoeuvre'] = 'pitch'
            else:
                analysis_params['manoeuvre'] = 'stabilizer'
            limit_loads, lower_AoA, upper_AoA, lower_eta, upper_eta, _ = self.determine_limit_loads(movable_regions_roll, analysis_params, LK_params, baseline_params)

            ## Determine the reference conditions for the optimisation. These are the Cd_ind_clean at 1g level flight and the right_wing_root loads at the manoeuvre load factor (-1g, 2g for HLDs deployed, 2.5g for HLDs retracted)
            # Update the Mach number and Flight level used to calculate the reference conditions. The reference conditions are calculated at the cruise Mach number and cruise flight level
            # Save the original Mach numbers
            load_factor = analysis_params['load_factor']
            Mach_number = analysis_params['Mach_number']
            Altitude_key = analysis_params['Altitude_key']

            # For limit load determination use the cruise conditions
            Mach_number_cruise = analysis_params['Mach_number_cruise']
            Altitude_key_cruise = analysis_params['Altitude_FL_cruise']

            # Update the Mach number and Flight level in the analysis conditions to the the trajectory point conditions for reference condition determination
            analysis_params['Mach_number_cruise'] = Mach_number
            analysis_params['Altitude_FL_cruise'] = Altitude_key

            # Determine reference conditions
            print('Determine reference conditions')
            _, _, _, _, _, reference_conditions = self.determine_limit_loads(movable_regions_roll, analysis_params, LK_params, baseline_params)

            # Save the limit loads, lower and upper AoA and Eta, and the reference conditions
            job_name = LK_params['job_name']
            path_output_history = LK_params['path_output_history']
            # Save the limit loads to a file
            file = {'limit_loads': limit_loads, 'lower_AoA': lower_AoA, 'upper_AoA': upper_AoA, 'lower_eta': lower_eta, 'upper_eta': upper_eta, 'reference_conditions': reference_conditions}
            np.save(path_output_history + 'limits' + '_' + job_name + '.npy', file)

            # Change the Mach number and Flight level back to the original values
            analysis_params['Mach_number_cruise'] = Mach_number_cruise
            analysis_params['Altitude_FL_cruise'] = Altitude_key_cruise
            analysis_params['manoeuvre'] = self.manoeuvre

        # Put the limit loads inside the baseline_params dictionary to be used in the optimisation
        baseline_params['limit_loads'] = limit_loads

        # reference_conditions: array containing the reference loads and induced drag coefficient for all the different load cases analysed to get the limit loads
        try:
            # Determine the load factor for which the optimisation is performed --> This determined the reference conditions for the optimisation (Mx_right_wing_root)
            load_factor = analysis_params['load_factor']

            ## Extract the clean Cd_ind at 1g level flight (baseline case idx = 1) and Mx right root wing at 2.5g (baseline case idx = 2)
            Cd_ind_clean = reference_conditions['Cd_ind'][1]
            if load_factor == 2.5:
                Mx_right_wing_root_clean = reference_conditions['Mx_right_wing_root_lst'][2]
                My_right_wing_root_clean = reference_conditions['My_right_wing_root_lst'][2]
                Mz_right_wing_root_clean = reference_conditions['Mz_right_wing_root_lst'][2]
                Fx_right_wing_root_clean = reference_conditions['Fx_right_wing_root_lst'][2]
                Fy_right_wing_root_clean = reference_conditions['Fy_right_wing_root_lst'][2]
                Fz_right_wing_root_clean = reference_conditions['Fz_right_wing_root_lst'][2]

                Mx_left_wing_root_clean = reference_conditions['Mx_left_wing_root_lst'][2]
                My_left_wing_root_clean = reference_conditions['My_left_wing_root_lst'][2]
                Mz_left_wing_root_clean = reference_conditions['Mz_left_wing_root_lst'][2]
                Fx_left_wing_root_clean = reference_conditions['Fx_left_wing_root_lst'][2]
                Fy_left_wing_root_clean = reference_conditions['Fy_left_wing_root_lst'][2]
                Fz_left_wing_root_clean = reference_conditions['Fz_left_wing_root_lst'][2]
            elif load_factor == -1:
                Mx_right_wing_root_clean = reference_conditions['Mx_right_wing_root_lst'][0]
                My_right_wing_root_clean = reference_conditions['My_right_wing_root_lst'][0]
                Mz_right_wing_root_clean = reference_conditions['Mz_right_wing_root_lst'][0]
                Fx_right_wing_root_clean = reference_conditions['Fx_right_wing_root_lst'][0]
                Fy_right_wing_root_clean = reference_conditions['Fy_right_wing_root_lst'][0]
                Fz_right_wing_root_clean = reference_conditions['Fz_right_wing_root_lst'][0]

                Mx_left_wing_root_clean = reference_conditions['Mx_left_wing_root_lst'][0]
                My_left_wing_root_clean = reference_conditions['My_left_wing_root_lst'][0]
                Mz_left_wing_root_clean = reference_conditions['Mz_left_wing_root_lst'][0]
                Fx_left_wing_root_clean = reference_conditions['Fx_left_wing_root_lst'][0]
                Fy_left_wing_root_clean = reference_conditions['Fy_left_wing_root_lst'][0]
                Fz_left_wing_root_clean = reference_conditions['Fz_left_wing_root_lst'][0]
            elif load_factor == 2:
                Mx_right_wing_root_clean = reference_conditions['Mx_right_wing_root_lst'][3]
                My_right_wing_root_clean = reference_conditions['My_right_wing_root_lst'][3]
                Mz_right_wing_root_clean = reference_conditions['Mz_right_wing_root_lst'][3]
                Fx_right_wing_root_clean = reference_conditions['Fx_right_wing_root_lst'][3]
                Fy_right_wing_root_clean = reference_conditions['Fy_right_wing_root_lst'][3]
                Fz_right_wing_root_clean = reference_conditions['Fz_right_wing_root_lst'][3]

                Mx_left_wing_root_clean = reference_conditions['Mx_left_wing_root_lst'][3]
                My_left_wing_root_clean = reference_conditions['My_left_wing_root_lst'][3]
                Mz_left_wing_root_clean = reference_conditions['Mz_left_wing_root_lst'][3]
                Fx_left_wing_root_clean = reference_conditions['Fx_left_wing_root_lst'][3]
                Fy_left_wing_root_clean = reference_conditions['Fy_left_wing_root_lst'][3]
                Fz_left_wing_root_clean = reference_conditions['Fz_left_wing_root_lst'][3]
            else:
                # Take the 1g case as the reference case
                Mx_right_wing_root_clean = reference_conditions['Mx_right_wing_root_lst'][1]
                My_right_wing_root_clean = reference_conditions['My_right_wing_root_lst'][1]
                Mz_right_wing_root_clean = reference_conditions['Mz_right_wing_root_lst'][1]
                Fx_right_wing_root_clean = reference_conditions['Fx_right_wing_root_lst'][1]
                Fy_right_wing_root_clean = reference_conditions['Fy_right_wing_root_lst'][1]
                Fz_right_wing_root_clean = reference_conditions['Fz_right_wing_root_lst'][1]

                Mx_left_wing_root_clean = reference_conditions['Mx_left_wing_root_lst'][1]
                My_left_wing_root_clean = reference_conditions['My_left_wing_root_lst'][1]
                Mz_left_wing_root_clean = reference_conditions['Mz_left_wing_root_lst'][1]
                Fx_left_wing_root_clean = reference_conditions['Fx_left_wing_root_lst'][1]
                Fy_left_wing_root_clean = reference_conditions['Fy_left_wing_root_lst'][1]
                Fz_left_wing_root_clean = reference_conditions['Fz_left_wing_root_lst'][1]

            baseline_params['Cd_ind_clean'] = Cd_ind_clean

            # Left wing
            baseline_params['Mx_MP_%i' %(self.n_monpnt_per_wing-1)] = Mx_left_wing_root_clean
            baseline_params['My_MP_%i' %(self.n_monpnt_per_wing-1)] = My_left_wing_root_clean
            baseline_params['Mz_MP_%i' %(self.n_monpnt_per_wing-1)] = Mz_left_wing_root_clean
            baseline_params['Fx_MP_%i' %(self.n_monpnt_per_wing-1)] = Fx_left_wing_root_clean
            baseline_params['Fy_MP_%i' %(self.n_monpnt_per_wing-1)] = Fy_left_wing_root_clean
            baseline_params['Fz_MP_%i' %(self.n_monpnt_per_wing-1)] = Fz_left_wing_root_clean
            # Right wing
            baseline_params['Mx_MP_%i' %self.n_monpnt_per_wing] = Mx_right_wing_root_clean
            baseline_params['My_MP_%i' %self.n_monpnt_per_wing] = My_right_wing_root_clean
            baseline_params['Mz_MP_%i' %self.n_monpnt_per_wing] = Mz_right_wing_root_clean
            baseline_params['Fx_MP_%i' %self.n_monpnt_per_wing] = Fx_right_wing_root_clean
            baseline_params['Fy_MP_%i' %self.n_monpnt_per_wing] = Fy_right_wing_root_clean
            baseline_params['Fz_MP_%i' %self.n_monpnt_per_wing] = Fz_right_wing_root_clean

        except Exception as err:
            print('Error: ', err)
            raise Exception('Error in extracting the clean Cd_ind and Mx_right_wing_root_clean')

        # Generate the initial guess for the control points
        # Creates a dictionary where the initial guess is zero for all the control points

        ## Update the downwash limits for the movable regions using the HQ results
        # Save the upper and lower limits in the self. variables (to be used in the MLA optimisation)
        self.wj_lower_dict = {}
        self.wj_upper_dict = {}

        # Step 6: Create a new script containing the optimisation problem
        try:
            lines_to_write = []
            if run_in_process:
                lines_to_write.append('# Import necesarry packages and functions \n')
                lines_to_write.append('import numpy as np \n')
                lines_to_write.append('import openmdao.api as om \n')
                lines_to_write.append('import os \n')

                lines_to_write.append('# To copy results \n')
                lines_to_write.append('from loadskernel.Movable_Parameterisation.openMDAO_scripts.Create_LK_model import copy_results \n')

                lines_to_write.append('# Import the new class file. The new class file is generated in the class folder which is located inside the optimisation script folder \n')
                lines_to_write.append('import sys \n')
                lines_to_write.append('sys.path.append(\'%s\') \n' %self.path_output_new_baseline_class)

                # Import the new class file. The new class file is generated in the class folder which is located inside the optimisation script folder
                lines_to_write.append('from %s import LoadsKernel_steady_sim_arbitrary_movable \n' %new_class_file_name)

                lines_to_write.append('# Optimisation function \n')
                lines_to_write.append('def run_Optimisation(optimiser_driver, optimiser_name, objective, job_name, problem_name, lower_downwash, upper_downwash, wj_lower_dict, wj_upper_dict, lower_AoA, upper_AoA, lower_eta, upper_eta, limit_loads, lower_hinge_moment, upper_hinge_moment, analysis_params, LK_params, baseline_params, movable_regions_roll, movable_regions_GLA, alpha_lower, alpha_upper, beta_upper, wj_lower, wj_upper_flap, wj_upper):  \n')
            elif has_MLA and not pareto:
                lines_to_write.append(script_indent + '# Import necesarry packages and functions \n')
                lines_to_write.append(script_indent + 'import numpy as np \n')
                lines_to_write.append(script_indent + 'import openmdao.api as om \n')
                lines_to_write.append(script_indent + 'import os \n')

                lines_to_write.append(script_indent + '# To copy results \n')
                lines_to_write.append(script_indent + 'from loadskernel.Movable_Parameterisation.openMDAO_scripts.Create_LK_model import copy_results \n')

                lines_to_write.append(script_indent + '# Import the new class file. The new class file is generated in the class folder which is located inside the optimisation script folder \n')
                lines_to_write.append(script_indent + 'import sys \n')
                lines_to_write.append(script_indent + 'sys.path.append(\'%s\') \n' %self.path_output_new_baseline_class)

                path_output_optimisation_prob = self.path_input
                optimisation_information_filename = 'Opt_info_%s' %self.job_name
                optimisation_information_file = path_output_optimisation_prob + optimisation_information_filename + '.npy'
                lines_to_write.append(script_indent + '# Load optimisation information \n')
                lines_to_write.append(script_indent + 'optimisation_information = np.load(\'%s\', allow_pickle = True).item() \n' %optimisation_information_file)

                lines_to_write.append(script_indent + 'optimiser_driver = optimisation_information[\'optimiser_driver\'] \n')
                lines_to_write.append(script_indent + 'optimiser_name = optimisation_information[\'optimiser_name\'] \n')
                lines_to_write.append(script_indent + 'objective = optimisation_information[\'objective\'] \n')
                lines_to_write.append(script_indent + 'job_name = optimisation_information[\'job_name\'] \n')
                lines_to_write.append(script_indent + 'problem_name = optimisation_information[\'problem_name\'] \n')
                lines_to_write.append(script_indent + 'lower_downwash = optimisation_information[\'lower_downwash\'] \n')
                lines_to_write.append(script_indent + 'upper_downwash = optimisation_information[\'upper_downwash\'] \n')
                lines_to_write.append(script_indent + 'wj_lower_dict = optimisation_information[\'wj_lower_dict\'] \n')
                lines_to_write.append(script_indent + 'wj_upper_dict = optimisation_information[\'wj_upper_dict\'] \n')
                lines_to_write.append(script_indent + 'lower_AoA = optimisation_information[\'lower_AoA\'] \n')
                lines_to_write.append(script_indent + 'upper_AoA = optimisation_information[\'upper_AoA\'] \n')
                lines_to_write.append(script_indent + 'lower_eta = optimisation_information[\'lower_eta\'] \n')
                lines_to_write.append(script_indent + 'upper_eta = optimisation_information[\'upper_eta\'] \n')
                lines_to_write.append(script_indent + 'limit_loads = optimisation_information[\'limit_loads\'] \n')
                lines_to_write.append(script_indent + 'lower_hinge_moment = optimisation_information[\'lower_hinge_moment\'] \n')
                lines_to_write.append(script_indent + 'upper_hinge_moment = optimisation_information[\'upper_hinge_moment\'] \n')
                lines_to_write.append(script_indent + 'analysis_params = optimisation_information[\'analysis_params\'] \n')
                lines_to_write.append(script_indent + 'LK_params = optimisation_information[\'LK_params\'] \n')
                lines_to_write.append(script_indent + 'baseline_params = optimisation_information[\'baseline_params\'] \n')
                lines_to_write.append(script_indent + 'movable_regions_roll = optimisation_information[\'movable_regions_roll\'] \n')
                lines_to_write.append(script_indent + 'movable_regions_GLA = optimisation_information[\'movable_regions_GLA\'] \n')
                lines_to_write.append(script_indent + 'movable_regions_MLA = optimisation_information[\'movable_regions_MLA\'] \n')
                lines_to_write.append(script_indent + 'alpha_lower = optimisation_information[\'alpha_lower\'] \n')
                lines_to_write.append(script_indent + 'alpha_upper = optimisation_information[\'alpha_upper\'] \n')
                lines_to_write.append(script_indent + 'beta_upper = optimisation_information[\'beta_upper\'] \n')
                lines_to_write.append(script_indent + 'wj_lower = optimisation_information[\'wj_lower\'] \n')
                lines_to_write.append(script_indent + 'wj_upper_flap = optimisation_information[\'wj_upper_flap\'] \n')
                lines_to_write.append(script_indent + 'wj_upper = optimisation_information[\'wj_upper\'] \n')
                lines_to_write.append(script_indent + 'lower_stabiliser = optimisation_information[\'lower_stabiliser\'] \n')
                lines_to_write.append(script_indent + 'upper_stabiliser = optimisation_information[\'upper_stabiliser\'] \n')

                # Import the new class file. The new class file is generated in the class folder which is located inside the optimisation script folder
                lines_to_write.append(script_indent + 'from %s import LoadsKernel_steady_sim_arbitrary_movable \n' %new_class_file_name)

                lines_to_write.append(script_indent + '# Optimisation function \n')
            elif pareto:
                lines_to_write.append(script_indent + '# Import necesarry packages and functions \n')
                lines_to_write.append(script_indent + 'import numpy as np \n')
                lines_to_write.append(script_indent + 'import openmdao.api as om \n')
                lines_to_write.append(script_indent + 'import os \n')

                lines_to_write.append(script_indent + '# To copy results \n')
                lines_to_write.append(script_indent + 'from loadskernel.Movable_Parameterisation.openMDAO_scripts.Create_LK_model import copy_results \n')

                lines_to_write.append(script_indent + '# Import the new class file. The new class file is generated in the class folder which is located inside the optimisation script folder \n')
                lines_to_write.append(script_indent + 'import sys \n')
                lines_to_write.append(script_indent + 'sys.path.append(\'%s\') \n' %self.path_output_new_baseline_class)

                path_output_optimisation_prob = self.path_input
                optimisation_information_filename = 'Opt_info_%s' %self.job_name
                optimisation_information_file = path_output_optimisation_prob + optimisation_information_filename + '.npy'
                lines_to_write.append(script_indent + '# Load optimisation information \n')
                lines_to_write.append(script_indent + 'optimisation_information = np.load(\'%s\', allow_pickle = True).item() \n' %optimisation_information_file)

                lines_to_write.append(script_indent + 'optimiser_driver = optimisation_information[\'optimiser_driver\'] \n')
                lines_to_write.append(script_indent + 'optimiser_name = optimisation_information[\'optimiser_name\'] \n')
                lines_to_write.append(script_indent + 'objective = optimisation_information[\'objective\'] \n')
                lines_to_write.append(script_indent + 'job_name = optimisation_information[\'job_name\'] \n')
                lines_to_write.append(script_indent + 'problem_name = optimisation_information[\'problem_name\'] \n')
                lines_to_write.append(script_indent + 'lower_downwash = optimisation_information[\'lower_downwash\'] \n')
                lines_to_write.append(script_indent + 'upper_downwash = optimisation_information[\'upper_downwash\'] \n')
                lines_to_write.append(script_indent + 'wj_lower_dict = optimisation_information[\'wj_lower_dict\'] \n')
                lines_to_write.append(script_indent + 'wj_upper_dict = optimisation_information[\'wj_upper_dict\'] \n')
                lines_to_write.append(script_indent + 'lower_AoA = optimisation_information[\'lower_AoA\'] \n')
                lines_to_write.append(script_indent + 'upper_AoA = optimisation_information[\'upper_AoA\'] \n')
                lines_to_write.append(script_indent + 'lower_eta = optimisation_information[\'lower_eta\'] \n')
                lines_to_write.append(script_indent + 'upper_eta = optimisation_information[\'upper_eta\'] \n')
                lines_to_write.append(script_indent + 'limit_loads = optimisation_information[\'limit_loads\'] \n')
                lines_to_write.append(script_indent + 'lower_hinge_moment = optimisation_information[\'lower_hinge_moment\'] \n')
                lines_to_write.append(script_indent + 'upper_hinge_moment = optimisation_information[\'upper_hinge_moment\'] \n')
                lines_to_write.append(script_indent + 'analysis_params = optimisation_information[\'analysis_params\'] \n')
                lines_to_write.append(script_indent + 'LK_params = optimisation_information[\'LK_params\'] \n')
                lines_to_write.append(script_indent + 'baseline_params = optimisation_information[\'baseline_params\'] \n')
                lines_to_write.append(script_indent + 'movable_regions_roll = optimisation_information[\'movable_regions_roll\'] \n')
                lines_to_write.append(script_indent + 'movable_regions_GLA = optimisation_information[\'movable_regions_GLA\'] \n')
                lines_to_write.append(script_indent + 'movable_regions_MLA = optimisation_information[\'movable_regions_MLA\'] \n')
                lines_to_write.append(script_indent + 'alpha_lower = optimisation_information[\'alpha_lower\'] \n')
                lines_to_write.append(script_indent + 'alpha_upper = optimisation_information[\'alpha_upper\'] \n')
                lines_to_write.append(script_indent + 'beta_upper = optimisation_information[\'beta_upper\'] \n')
                lines_to_write.append(script_indent + 'wj_lower = optimisation_information[\'wj_lower\'] \n')
                lines_to_write.append(script_indent + 'wj_upper_flap = optimisation_information[\'wj_upper_flap\'] \n')
                lines_to_write.append(script_indent + 'wj_upper = optimisation_information[\'wj_upper\'] \n')
                lines_to_write.append(script_indent + 'lower_stabiliser = optimisation_information[\'lower_stabiliser\'] \n')
                lines_to_write.append(script_indent + 'upper_stabiliser = optimisation_information[\'upper_stabiliser\'] \n')
                lines_to_write.append(script_indent + 'MLA_value = optimisation_information[\'MLA_value\'] \n')

                lines_to_write.append(script_indent + '\n')

                # Import the new class file. The new class file is generated in the class folder which is located inside the optimisation script folder
                lines_to_write.append(script_indent + 'from %s import LoadsKernel_steady_sim_arbitrary_movable \n' %new_class_file_name)

                lines_to_write.append(script_indent + '# Optimisation function \n')
            else:
                lines_to_write.append(script_indent + '# Import necesarry packages and functions \n')
                lines_to_write.append(script_indent + 'import numpy as np \n')
                lines_to_write.append(script_indent + 'import openmdao.api as om \n')
                lines_to_write.append(script_indent + 'import os \n')

                lines_to_write.append(script_indent + '# To copy results \n')
                lines_to_write.append(script_indent + 'from loadskernel.Movable_Parameterisation.openMDAO_scripts.Create_LK_model import copy_results \n')

                lines_to_write.append(script_indent + '# Import the new class file. The new class file is generated in the class folder which is located inside the optimisation script folder \n')
                lines_to_write.append(script_indent + 'import sys \n')
                lines_to_write.append(script_indent + 'sys.path.append(\'%s\') \n' %self.path_output_new_baseline_class)

                path_output_optimisation_prob = self.path_input
                optimisation_information_filename = 'Opt_info_%s' %self.job_name
                optimisation_information_file = path_output_optimisation_prob + optimisation_information_filename + '.npy'
                lines_to_write.append(script_indent + '# Load optimisation information \n')
                lines_to_write.append(script_indent + 'optimisation_information = np.load(\'%s\', allow_pickle = True).item() \n' %optimisation_information_file)

                lines_to_write.append(script_indent + 'optimiser_driver = optimisation_information[\'optimiser_driver\'] \n')
                lines_to_write.append(script_indent + 'optimiser_name = optimisation_information[\'optimiser_name\'] \n')
                lines_to_write.append(script_indent + 'objective = optimisation_information[\'objective\'] \n')
                lines_to_write.append(script_indent + 'job_name = optimisation_information[\'job_name\'] \n')
                lines_to_write.append(script_indent + 'problem_name = optimisation_information[\'problem_name\'] \n')
                lines_to_write.append(script_indent + 'lower_downwash = optimisation_information[\'lower_downwash\'] \n')
                lines_to_write.append(script_indent + 'upper_downwash = optimisation_information[\'upper_downwash\'] \n')
                lines_to_write.append(script_indent + 'wj_lower_dict = optimisation_information[\'wj_lower_dict\'] \n')
                lines_to_write.append(script_indent + 'wj_upper_dict = optimisation_information[\'wj_upper_dict\'] \n')
                lines_to_write.append(script_indent + 'lower_AoA = optimisation_information[\'lower_AoA\'] \n')
                lines_to_write.append(script_indent + 'upper_AoA = optimisation_information[\'upper_AoA\'] \n')
                lines_to_write.append(script_indent + 'lower_eta = optimisation_information[\'lower_eta\'] \n')
                lines_to_write.append(script_indent + 'upper_eta = optimisation_information[\'upper_eta\'] \n')
                lines_to_write.append(script_indent + 'limit_loads = optimisation_information[\'limit_loads\'] \n')
                lines_to_write.append(script_indent + 'lower_hinge_moment = optimisation_information[\'lower_hinge_moment\'] \n')
                lines_to_write.append(script_indent + 'upper_hinge_moment = optimisation_information[\'upper_hinge_moment\'] \n')
                lines_to_write.append(script_indent + 'analysis_params = optimisation_information[\'analysis_params\'] \n')
                lines_to_write.append(script_indent + 'LK_params = optimisation_information[\'LK_params\'] \n')
                lines_to_write.append(script_indent + 'baseline_params = optimisation_information[\'baseline_params\'] \n')
                lines_to_write.append(script_indent + 'movable_regions_roll = optimisation_information[\'movable_regions_roll\'] \n')
                lines_to_write.append(script_indent + 'movable_regions_GLA = optimisation_information[\'movable_regions_GLA\'] \n')
                lines_to_write.append(script_indent + 'alpha_lower = optimisation_information[\'alpha_lower\'] \n')
                lines_to_write.append(script_indent + 'alpha_upper = optimisation_information[\'alpha_upper\'] \n')
                lines_to_write.append(script_indent + 'beta_upper = optimisation_information[\'beta_upper\'] \n')
                lines_to_write.append(script_indent + 'wj_lower = optimisation_information[\'wj_lower\'] \n')
                lines_to_write.append(script_indent + 'wj_upper_flap = optimisation_information[\'wj_upper_flap\'] \n')
                lines_to_write.append(script_indent + 'wj_upper = optimisation_information[\'wj_upper\'] \n')
                lines_to_write.append(script_indent + 'lower_stabiliser = optimisation_information[\'lower_stabiliser\'] \n')
                lines_to_write.append(script_indent + 'upper_stabiliser = optimisation_information[\'upper_stabiliser\'] \n')

                # Import the new class file. The new class file is generated in the class folder which is located inside the optimisation script folder
                lines_to_write.append(script_indent + 'from %s import LoadsKernel_steady_sim_arbitrary_movable \n' %new_class_file_name)

                lines_to_write.append(script_indent + '# Optimisation function \n')

            lines_to_write.append(script_indent + '# Extract necessary properties  \n')
            lines_to_write.append(script_indent + 'path_output_history = LK_params[\'path_output_history\']  \n')
            lines_to_write.append(script_indent + '#Create the optimisation problem/loop \n')
            lines_to_write.append(script_indent + '# Create a new optimisation problem \n')
            lines_to_write.append(script_indent + 'prob = om.Problem(name = problem_name) \n')

            lines_to_write.append(script_indent + '# Add subsystem \n')

            lines_to_write.append(script_indent + '# Promote all inputs and outputs \n')
            lines_to_write.append(script_indent + 'promotes_input_lst = [\'*\'] \n')
            lines_to_write.append(script_indent + 'promotes_output_lst = [\'*\'] \n')

            lines_to_write.append(script_indent + '# Look into what promotes_input does inside add_subsystem \n')
            if parallel and not has_MLA:
                # Alternative (basic version): same component call without num_par_fd
                ## Parallel finite difference
                lines_to_write.append(script_indent + 'prob.model.add_subsystem(\'loads_kernel\', LoadsKernel_steady_sim_arbitrary_movable(analysis_params=analysis_params, LK_params=LK_params, baseline_params=baseline_params, movable_regions_roll=movable_regions_roll, movable_regions_GLA = movable_regions_GLA, num_par_fd=%i), promotes_inputs=promotes_input_lst, promotes_outputs=promotes_output_lst); \n' %self.num_par_fd)
            elif has_MLA:
                # Parallel finite-difference version of the component
                lines_to_write.append(script_indent + 'prob.model.add_subsystem(\'loads_kernel\', LoadsKernel_steady_sim_arbitrary_movable(analysis_params=analysis_params, LK_params=LK_params, baseline_params=baseline_params, movable_regions_roll=movable_regions_roll, movable_regions_GLA = movable_regions_GLA, movable_regions_MLA = movable_regions_MLA, num_par_fd=%i), promotes_inputs=promotes_input_lst, promotes_outputs=promotes_output_lst); \n' %self.num_par_fd)
            else:
                ## Basic version
                lines_to_write.append(script_indent + 'prob.model.add_subsystem(\'loads_kernel\', LoadsKernel_steady_sim_arbitrary_movable(analysis_params=analysis_params, LK_params=LK_params, baseline_params=baseline_params, movable_regions_roll=movable_regions_roll, movable_regions_GLA = movable_regions_GLA), promotes_inputs=promotes_input_lst, promotes_outputs=promotes_output_lst); \n')

            lines_to_write.append(script_indent + '#### Define the driver and optimization problem \n')

            lines_to_write.append(script_indent + '# Optimiser properties \n')
            lines_to_write.append(script_indent + 'if optimiser_driver == \'pyOptSparse\': #optimiser_name == \'IPOPT\':  \n')
            lines_to_write.append(script_indent + '    prob.driver = om.pyOptSparseDriver() \n')
            lines_to_write.append(script_indent + '    prob.driver.options[\'optimizer\'] = optimiser_name \n')
            lines_to_write.append(script_indent + '    prob.driver.options[\'gradient_method\'] = \'openmdao\' #\'pyopt_fd\'  \n')
            lines_to_write.append(script_indent + '    prob.driver.options[\'hotstart_file\'] = path_output_history+"opt_hist_%s.out" %problem_name  \n')
            lines_to_write.append(script_indent + '    prob.driver.options[\'hist_file\'] = path_output_history+"opt_hist_%s.out" %problem_name  \n')

            lines_to_write.append(script_indent + 'elif optimiser_driver ==  \'Scipy\': # optimiser_name == \'SLSQP\':  \n')
            lines_to_write.append(script_indent + '    prob.driver = om.ScipyOptimizeDriver() \n')
            lines_to_write.append(script_indent + '    prob.driver.options[\'optimizer\'] = optimiser_name \n')
            lines_to_write.append(script_indent + '    prob.driver.options[\'tol\'] = 1e-8 \n')

            lines_to_write.append(script_indent + 'elif optimiser_driver in [\'DoE\', \'DOE\', \'doe\']: \n')
            lines_to_write.append(script_indent + '    prob.driver = om.DOEDriver(om.UniformGenerator(num_samples=1000)) \n')

            lines_to_write.append(script_indent + '# Recording options \n')
            lines_to_write.append(script_indent + 'prob.driver.recording_options[\'includes\'] = [\'*\']  \n')
            lines_to_write.append(script_indent + 'prob.driver.recording_options[\'record_objectives\'] = True  \n')
            lines_to_write.append(script_indent + 'prob.driver.recording_options[\'record_constraints\'] = True  \n')
            lines_to_write.append(script_indent + 'prob.driver.recording_options[\'record_desvars\'] = True  \n')
            lines_to_write.append(script_indent + 'prob.driver.recording_options[\'record_inputs\'] = True  \n')
            lines_to_write.append(script_indent + 'prob.driver.recording_options[\'record_outputs\'] = True  \n')
            lines_to_write.append(script_indent + 'prob.driver.recording_options[\'record_residuals\'] = True  \n')

            lines_to_write.append(script_indent + 'prob.driver.add_recorder(om.SqliteRecorder(path_output_history+"cases_%s.sql" %(problem_name)))  \n')

            lines_to_write.append(script_indent + '## Define the design variables and their constraints  \n')

            lines_to_write.append(script_indent + '# Lower and upper bounds of the design variables  \n')
            lines_to_write.append(script_indent + '# lower_downwash: lower bound of design variable  \n')
            lines_to_write.append(script_indent + '# upper_downwash: upper bund of design variable  \n')

            lines_to_write.append(script_indent + '# Add downwash constraint  \n')
            lines_to_write.append(script_indent + '# wj_lower: lower constraint value on design variable \n')
            lines_to_write.append(script_indent + '# wj_upper: upper constraint value n design variable  \n')

            lines_to_write.append(script_indent + '# Add design variables and constraints  \n')
            lines_to_write.append(script_indent + '# The number of design variables and constraints is dependent on the user input (n_spanwise_positions * n_chordwise_positions * n_regions) and dependent on the symmetry of the problem  \n')
            lines_to_write.append(script_indent + '# Also it depends if the region is rigid or not  \n')
            if run_in_process:

                lines_to_write.append('\n')
                ## Add design variables and constraints

                ## Design variables for the HQ control points
                keys = movable_regions_roll.keys()
            elif has_MLA:

                lines_to_write.append(script_indent + '\n')
                ## Add design variables and constraints

                ## Design variables for the HQ control points (and also the MLA control points if present)
                keys = movable_regions_MLA.keys()
            else:

                lines_to_write.append(script_indent + '\n')
                ## Add design variables and constraints

                ## Design variables for the HQ control points
                keys = movable_regions_roll.keys()
            keys = [*keys][:-2]
            region_number = 0
            for key in keys:
                if has_MLA:
                    # Get control points
                    control_points = movable_regions_MLA[key]['control_points']
                else:
                    # Get control points
                    control_points = movable_regions_roll[key]['control_points']
                n_control_points = len(control_points)
                if use_nastran:
                    n_chordwise_positions = movable_regions_roll[key]['n_chordwise_positions']
                    chordwise_morphing = movable_regions_roll[key]['chordwise_morphing']

                    if region_number == 0 and 'flap' in movable_regions_roll[key]['symmetric']:
                        # Add design variables and constraints on design variables in first region
                        jdx = 0
                        for i in range(n_control_points):
                                # Add design variable

                                if chordwise_morphing:
                                    # Add constraint on design variable (only to CPs which cannot move)
                                    if i in self.constrained_cps and len(self.constrained_cps) > 0:
                                        # NOTE (cleanup): both branches of this constrained_cps test generate identical bounds.
                                        lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s_HQ\', lower=0, upper=beta_upper) \n' %(control_points[i]))
                                    else:
                                        lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s_HQ\', lower=0, upper=beta_upper) \n' %(control_points[i]))

                                else:
                                    if (i+1)%n_chordwise_positions == 0:
                                        ## In case of using the same chordwise values for the same spanwise position

                                        # Add constraint on design variable (only to CPs which cannot move) --> During MLA, the constrained CPs can only move downwards --> Have flap like behaviour
                                        if jdx in self.constrained_cps and len(self.constrained_cps) > 0:
                                            lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s_HQ\', lower=0, upper=beta_upper) \n' %(control_points[jdx]))
                                        else:
                                            lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s_HQ\', lower=0, upper=beta_upper) \n' %(control_points[jdx]))

                                        jdx += 1

                                # NOTE (cleanup): region_number is incremented inside the control-point loop (once per point, not per region); harmless since only '== 0' is tested.
                                region_number += 1  # Update region number such that in the next loop the symmetry is checked
                    else:
                        prev_key = keys[int(key[-1]) - 1]

                        if (movable_regions_roll[key]['symmetric'] == movable_regions_roll[prev_key]['symmetric']):
                            # The region is symmetric to a previously defined region, no need to update the control points
                            pass
                        elif 'flaperon_right' in movable_regions_roll[key]['symmetric'] and 'flaperon_left' in movable_regions_roll[prev_key]['symmetric']:
                            # The region is the flap component of the flaperon. The control points are symmetric and hence, we do not need to update the control points
                            pass

                        elif 'right_roll' in movable_regions_roll[key]['symmetric'] and 'left_roll' in movable_regions_roll[prev_key]['symmetric'] and self.anti_symmetric_roll:
                            # The aileron component of the flaperon region. The control points are anti-symmetric and hence, we do not need to update the control points
                            pass

                        else:
                            for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                if cp_index in self.constrained_cps and len(self.constrained_cps) > 0:
                                    lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s_HQ\', lower=0, upper=beta_upper) \n' %(cp_name))
                                else:
                                    lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s_HQ\', lower=0, upper=alpha_upper) \n' %(cp_name))
                elif has_MLA:
                    n_chordwise_positions = movable_regions_MLA[key]['n_chordwise_positions']
                    chordwise_morphing = movable_regions_MLA[key]['chordwise_morphing']

                    if region_number == 0 and 'flap' in movable_regions_MLA[key]['symmetric']:
                        # Add design variables and constraints on design variables in first region
                        jdx = 0
                        for i in range(n_control_points):
                                # Add design variable

                                if chordwise_morphing:
                                    # Add constraint on design variable (only to CPs which cannot move)
                                    if i in self.constrained_cps and len(self.constrained_cps) > 0:
                                        lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s_roll\', lower=0, upper=beta_upper) \n' %(control_points[i]))
                                        lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s_MLA\', lower=0, upper=beta_upper) \n' %(control_points[i]))
                                    else:
                                        lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s_roll\', lower=0, upper=beta_upper) \n' %(control_points[i]))
                                        lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s_MLA\', lower=0, upper=beta_upper) \n' %(control_points[i]))

                                else:

                                    if (i+1)%n_chordwise_positions == 0:
                                        ## In case of using the same chordwise values for the same spanwise position

                                        # Add constraint on design variable (only to CPs which cannot move) --> During MLA, the constrainted CPs can only move downwards --> Have flap like behaviour
                                        if jdx in self.constrained_cps and len(self.constrained_cps) > 0:
                                            lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s_roll\', lower=0, upper=beta_upper) \n' %(control_points[jdx]))
                                            lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s_MLA\', lower=0, upper=beta_upper) \n' %(control_points[jdx]))
                                        else:
                                            lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s_roll\', lower=0, upper=beta_upper) \n' %(control_points[jdx]))
                                            lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s_MLA\', lower=0, upper=beta_upper) \n' %(control_points[jdx]))
                                        jdx += 1

                                region_number += 1 # Update region number such that in the next loop the symmetry is checked
                    else:
                        prev_key = keys[int(key[-1]) - 1]

                        if (movable_regions_MLA[key]['symmetric'] == movable_regions_MLA[prev_key]['symmetric']):
                            # The region is symmetric to a previously defined region, no need to update the control points
                            pass
                        elif 'flaperon_right' in movable_regions_MLA[key]['symmetric'] and 'flaperon_left' in movable_regions_MLA[prev_key]['symmetric']:
                            # The region is the flap component of the flaperon. The control points are symmetric and hence, we do not need to update the control points
                            pass

                        elif 'right_roll' in movable_regions_MLA[key]['symmetric'] and 'left_roll' in movable_regions_MLA[prev_key]['symmetric'] and self.anti_symmetric_roll:
                            # The aileron component of the flaperon region. The control points are anti-symmetric and hence, we do not need to update the control points
                            pass

                        else:
                            jdx = 0
                            for i in range(n_control_points):
                                if chordwise_morphing:
                                    ## When using different chordwise values for the same spanwise position. Also use the lower and upper limits of the design variable as the bounds of the design variable

                                    # Add constraint on design variable (only to CPs which cannot move)
                                    if i in self.constrained_cps and len(self.constrained_cps) > 0:
                                        lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s_roll\', lower=0, upper=beta_upper) \n' %(control_points[i]))
                                    else:
                                        lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s_roll\', lower=alpha_lower, upper=alpha_upper) \n' %(control_points[i]))

                                else:

                                    if (i+1)%n_chordwise_positions == 0:
                                        ## In case of using the same chordwise values for the same spanwise position

                                        if jdx in self.constrained_cps and len(self.constrained_cps) > 0:
                                            lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s_roll\', lower=0, upper=beta_upper) \n' %(control_points[jdx]))
                                        else:
                                            lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s_roll\', lower=0, upper=alpha_upper) \n' %(control_points[jdx]))

                                        jdx += 1
                else:
                    n_chordwise_positions = movable_regions_roll[key]['n_chordwise_positions']
                    chordwise_morphing = movable_regions_roll[key]['chordwise_morphing']

                    if region_number == 0 and 'flap' in movable_regions_roll[key]['symmetric']:
                        # Add design variables and constraints on design variables in first region
                        jdx = 0
                        for i in range(n_control_points):
                                # Add design variable

                                if chordwise_morphing:
                                    # Add constraint on design variable (only to CPs which cannot move)
                                    if i in self.constrained_cps and len(self.constrained_cps) > 0:
                                        # NOTE (cleanup): both branches of this constrained_cps test generate identical bounds.
                                        lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s\', lower=0, upper=beta_upper) \n' %(control_points[i]))
                                    else:
                                        lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s\', lower=0, upper=beta_upper) \n' %(control_points[i]))

                                else:
                                    if (i+1)%n_chordwise_positions == 0:
                                        ## In case of using the same chordwise values for the same spanwise position

                                        # Add constraint on design variable (only to CPs which cannot move) --> During MLA, the constrained CPs can only move downwards --> Have flap like behaviour
                                        if jdx in self.constrained_cps and len(self.constrained_cps) > 0:
                                            lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s\', lower=0, upper=beta_upper) \n' %(control_points[jdx]))
                                        else:
                                            lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s\', lower=0, upper=beta_upper) \n' %(control_points[jdx]))

                                        jdx += 1

                                # NOTE (cleanup): region_number is incremented inside the control-point loop (once per point, not per region); harmless since only '== 0' is tested.
                                region_number += 1  # Update region number such that in the next loop the symmetry is checked
                    else:
                        prev_key = keys[int(key[-1]) - 1]

                        if (movable_regions_roll[key]['symmetric'] == movable_regions_roll[prev_key]['symmetric']):
                            # The region is symmetric to a previously defined region, no need to update the control points
                            pass
                        elif 'flaperon_right' in movable_regions_roll[key]['symmetric'] and 'flaperon_left' in movable_regions_roll[prev_key]['symmetric']:
                            # The region is the flap component of the flaperon. The control points are symmetric and hence, we do not need to update the control points
                            pass

                        elif 'right_roll' in movable_regions_roll[key]['symmetric'] and 'left_roll' in movable_regions_roll[prev_key]['symmetric'] and self.anti_symmetric_roll:
                            # The aileron component of the flaperon region. The control points are anti-symmetric and hence, we do not need to update the control points
                            pass

                        else:
                            for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                if cp_index in self.constrained_cps and len(self.constrained_cps) > 0:
                                    lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s\', lower=0, upper=beta_upper) \n' %(cp_name))
                                else:
                                    lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s\', lower=0, upper=alpha_upper) \n' %(cp_name))
            if run_in_process:

                # Add design variables for FIR filter of the elevator
                lines_to_write.append(script_indent + '# Add design variables for the FIR filter of the elevator  \n')
                for j in range(N_FIR_coefficients):
                    lines_to_write.append(script_indent + 'prob.model.add_design_var(\'elevator_h%i\', lower=%.2f, upper=%.2f) \n' %(j, self.lower_FIR_coef, self.upper_FIR_coef))

                lines_to_write.append('\n')
            else:

                if self.use_elevator:
                    # Add design variables for FIR filter of the elevator
                    lines_to_write.append(script_indent + '# Add design variables for the FIR filter of the elevator  \n')
                    for j in range(N_FIR_coefficients):
                        lines_to_write.append(script_indent + 'prob.model.add_design_var(\'elevator_h%i\', lower=%.2f, upper=%.2f) \n' %(j, self.lower_FIR_coef, self.upper_FIR_coef))

                    lines_to_write.append(script_indent + '\n')

            # NOTE (cleanup): this loop only skips regions whose 'symmetric' tag equals the previous one, whereas the input declarations also skip flaperon_right / anti-symmetric right_roll regions; design variables may then refer to undeclared inputs.
            # Add design variables for the FIR filter of the continuous movables on the wing
            keys = movable_regions_GLA.keys()
            keys = [*keys][:-2]
            region_number = 0
            for key in keys:
                # Get control points
                control_points = movable_regions_GLA[key]['control_points']
                n_control_points = len(control_points)
                n_chordwise_positions = movable_regions_GLA[key]['n_chordwise_positions']
                chordwise_morphing = movable_regions_GLA[key]['chordwise_morphing']

                if region_number == 0:
                    # Add design variables and constraints on design variables in first region
                    for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                        for j in range(N_FIR_coefficients):
                            if cp_index in self.constrained_cps and len(self.constrained_cps) > 0:
                                lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s_h%i\', lower=%.2f, upper=%.2f) \n' %(cp_name, j, self.lower_FIR_coef, self.upper_FIR_coef))
                            else:
                                lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s_h%i\', lower=%.2f, upper=%.2f) \n' %(cp_name, j, self.lower_FIR_coef, self.upper_FIR_coef))

                    region_number += 1  # Update region number such that in the next loop the symmetry is checked
                else:
                    prev_key = keys[int(key[-1]) - 1]
                    if movable_regions_GLA[key]['symmetric'] == movable_regions_GLA[prev_key]['symmetric']:
                        # The region is symmetric to a previously defined region, no need to update the control points
                        pass
                    else:
                        jdx = 0
                        for i in range(n_control_points):
                            # Loop through the number of FIR filter coefficients
                            for j in range(N_FIR_coefficients):
                                # Add design variable

                                if chordwise_morphing:
                                    # Add constraint on design variable (only to CPs which cannot move)
                                    if i in self.constrained_cps and len(self.constrained_cps) > 0:
                                        lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s_h%i\', lower=%.2f, upper=%.2f) \n' %(control_points[i], j, self.lower_FIR_coef, self.upper_FIR_coef))
                                    else:
                                        lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s_h%i\', lower=%.2f, upper=%.2f) \n' %(control_points[i], j, self.lower_FIR_coef, self.upper_FIR_coef))

                                else:
                                    if (i+1)%n_chordwise_positions == 0:
                                        ## In case of using the same chordwise values for the same spanwise position

                                        # Add constraint on design variable (only to CPs which cannot move) --> During MLA, the constrained CPs can only move downwards --> Have flap like behaviour
                                        if jdx in self.constrained_cps and len(self.constrained_cps) > 0:
                                            # NOTE (cleanup): 'lower=-%.2f' prepends a minus sign to self.lower_FIR_coef, unlike the other branches ('lower=%.2f'); a negative lower_FIR_coef gives '--x' (= +x).
                                            lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s_h%i\', lower=-%.2f, upper=%.2f) \n' %(control_points[jdx], j, self.lower_FIR_coef, self.upper_FIR_coef))
                                        else:
                                            lines_to_write.append(script_indent + 'prob.model.add_design_var(\'%s_h%i\', lower=-%.2f, upper=%.2f) \n' %(control_points[jdx], j, self.lower_FIR_coef, self.upper_FIR_coef))

                            if (i+1)%n_chordwise_positions == 0:
                                jdx += 1
            if run_in_process:
                                    # The idx is updated when the number of chordwise positions is reached

                lines_to_write.append('\n')
            else:
                                    # The idx is updated when the number of chordwise positions is reached

                lines_to_write.append(script_indent + '\n')

            lines_to_write.append(script_indent + '# Add constraints based on analysis outputs  \n')
            # Add constraints on the design variables (downwash values in flaperon region)
            keys = movable_regions_roll.keys()
            keys = [*keys][:-2]
            region_number = 0
            for key in keys:
                control_points = movable_regions_roll[key]['control_points']
                n_control_points = len(control_points)
                n_chordwise_positions = movable_regions_roll[key]['n_chordwise_positions']
                chordwise_morphing = movable_regions_roll[key]['chordwise_morphing']

                prev_key = keys[int(key[-1]) - 1]
                if 'left_roll' in movable_regions_roll[key]['symmetric'] or 'right_roll' in movable_regions_roll[key]['symmetric']:
                    # The region is part of a flaperon region. We need to add a constraint on the sum of the aileron and flap inside the flaperon region

                    # Add constraint on the sum of the aileron and flap inside the flaperon region
                    for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                        if has_MLA:
                            lines_to_write.append(script_indent + 'prob.model.add_constraint(\'Flaperon_roll_%s\', lower=wj_lower, upper=wj_upper) \n' %cp_name)
                            lines_to_write.append(script_indent + 'prob.model.add_constraint(\'Flaperon_MLA_%s\', lower=wj_lower, upper=wj_upper) \n' %cp_name)
                            lines_to_write.append(script_indent + 'prob.model.add_constraint(\'Flaperon_HQ_MLA_%s\', lower=wj_lower, upper=wj_upper) \n' %cp_name)
                            lines_to_write.append(script_indent + 'prob.model.add_constraint(\'Flaperon_HQ_GLA_%s\', lower=wj_lower, upper=wj_upper) \n' %cp_name)
                        else:
                            lines_to_write.append(script_indent + 'prob.model.add_constraint(\'Flaperon_%s\', lower=wj_lower, upper=wj_upper) \n' %cp_name)

                # In case we are in the left roll region, we add the delta output for the left roll region
                if 'left_roll' in movable_regions_roll[key]['symmetric']:
                    for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                        lines_to_write.append(script_indent + 'prob.model.add_constraint(\'Flaperon_delta_%s\', upper=0) \n' %cp_name)
            if not has_MLA and not run_in_process:

                monpnt_name_lst_constraint = monpnt_name_lst[1:-1]

            load_constraints_lst = []
            if run_in_process:
                for monpnt in monpnt_name_lst:
                    # Run through all the monitoring points
                    for load_type in self.load_types:
                        # Run through all the different load types (Fx, Fy, Fz, Mx, My, Mz)
                        lines_to_write.append(script_indent + 'prob.model.add_constraint(\'%s_%s\', lower=limit_loads[\'%s_%s_min\']/limit_loads[\'%s_%s_max\'], upper=limit_loads[\'%s_%s_max\']/limit_loads[\'%s_%s_max\'])  \n' %(load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt))
                        load_constraints_lst.append('%s_%s' %(load_type, monpnt))

                lines_to_write.append(script_indent + 'prob.model.add_constraint(\'aileron_downwash_roll\', lower=0.1, upper=upper_downwash)  \n' )

                lines_to_write.append(script_indent + 'prob.model.add_constraint(\'AoA_roll\', lower=lower_AoA, upper=upper_AoA)  \n')
                lines_to_write.append(script_indent + 'prob.model.add_constraint(\'command_eta_roll\', lower=lower_eta, upper=upper_eta) # Elevator deflection angle \n')
            elif use_nastran:
                for monpnt in monpnt_name_lst_constraint:
                    # Run through all the monitoring points
                    for load_type in self.load_types:
                        # Run through all the different load types (Fx, Fy, Fz, Mx, My, Mz)
                        lines_to_write.append(script_indent + 'prob.model.add_constraint(\'%s_%s\', lower=limit_loads[\'%s_%s_min\']/limit_loads[\'%s_%s_max\'], upper=limit_loads[\'%s_%s_max\']/limit_loads[\'%s_%s_max\'])  \n' %(load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt))
                        load_constraints_lst.append('%s_%s' %(load_type, monpnt))

                lines_to_write.append(script_indent + 'prob.model.add_constraint(\'aileron_downwash_roll_approach\', lower=0.1, upper=upper_downwash)  \n' )
                lines_to_write.append(script_indent + 'prob.model.add_constraint(\'aileron_downwash_roll_cruise\', lower=0.1, upper=upper_downwash)  \n' )
            elif has_MLA and not pareto:
                for monpnt in monpnt_name_lst:
                    # Run through all the monitoring points
                    for load_type in self.load_types:
                        # Run through all the different load types (Fx, Fy, Fz, Mx, My, Mz)
                        lines_to_write.append(script_indent + 'prob.model.add_constraint(\'%s_%s\', lower=limit_loads[\'%s_%s_min\']/limit_loads[\'%s_%s_max\'], upper=limit_loads[\'%s_%s_max\']/limit_loads[\'%s_%s_max\'])  \n' %(load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt))
                        lines_to_write.append(script_indent + 'prob.model.add_constraint(\'%s_%s_GLA\', lower=limit_loads[\'%s_%s_min\']/limit_loads[\'%s_%s_max\'], upper=limit_loads[\'%s_%s_max\']/limit_loads[\'%s_%s_max\'])  \n' %(load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt))
                        lines_to_write.append(script_indent + 'prob.model.add_constraint(\'%s_%s_MLA\', lower=limit_loads[\'%s_%s_min\']/limit_loads[\'%s_%s_max\'], upper=limit_loads[\'%s_%s_max\']/limit_loads[\'%s_%s_max\'])  \n' %(load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt))
                        load_constraints_lst.append('%s_%s' %(load_type, monpnt))

                # Constraint on the applied aileron_downwash: at least approx. 0.1 downwash (approx. 5 degrees deflection),
                # the upper value is the maximum downwash value allowed for the aileron
                lines_to_write.append(script_indent + 'prob.model.add_constraint(\'aileron_downwash_roll\', lower=0.1, upper=upper_downwash)  \n' )
            elif pareto:
                for monpnt in monpnt_name_lst:
                    # Run through all the monitoring points
                    for load_type in self.load_types:
                        # Run through all the different load types (Fx, Fy, Fz, Mx, My, Mz)
                        lines_to_write.append(script_indent + 'prob.model.add_constraint(\'%s_%s\', lower=limit_loads[\'%s_%s_min\']/limit_loads[\'%s_%s_max\'], upper=limit_loads[\'%s_%s_max\']/limit_loads[\'%s_%s_max\'])  \n' %(load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt))
                        lines_to_write.append(script_indent + 'prob.model.add_constraint(\'%s_%s_GLA\', lower=limit_loads[\'%s_%s_min\']/limit_loads[\'%s_%s_max\'], upper=limit_loads[\'%s_%s_max\']/limit_loads[\'%s_%s_max\'])  \n' %(load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt))

                        right_root_RBM = 'Mx_MP_%s' %(self.n_monpnt_per_wing)
                        load = '%s_%s' %(load_type, monpnt)
                        if load == right_root_RBM:
                            # Add constraint on MLA value. This allows for the creation of a pareto front.
                            lines_to_write.append(script_indent + 'prob.model.add_constraint(\'%s_%s_MLA\', equals = MLA_value)  \n' %(load_type, monpnt))
                        else:
                            lines_to_write.append(script_indent + 'prob.model.add_constraint(\'%s_%s_MLA\', lower=limit_loads[\'%s_%s_min\']/limit_loads[\'%s_%s_max\'], upper=limit_loads[\'%s_%s_max\']/limit_loads[\'%s_%s_max\'])  \n' %(load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt))

                        load_constraints_lst.append('%s_%s' %(load_type, monpnt))

                # Constraint on the applied aileron_downwash: at least approx. 0.1 downwash (approx. 5 degrees deflection),
                # the upper value is the maximum downwash value allowed for the aileron
                lines_to_write.append(script_indent + 'prob.model.add_constraint(\'aileron_downwash_roll\', lower=0.1, upper=upper_downwash)  \n' )
            else:
                for monpnt in monpnt_name_lst_constraint:
                    # Run through all the monitoring points
                    for load_type in self.load_types:
                        # Run through all the different load types (Fx, Fy, Fz, Mx, My, Mz)
                        lines_to_write.append(script_indent + 'prob.model.add_constraint(\'%s_%s\', lower=limit_loads[\'%s_%s_min\']/limit_loads[\'%s_%s_max\'], upper=limit_loads[\'%s_%s_max\']/limit_loads[\'%s_%s_max\'])  \n' %(load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt))
                        load_constraints_lst.append('%s_%s' %(load_type, monpnt))

                lines_to_write.append(script_indent + 'prob.model.add_constraint(\'aileron_downwash_roll\', lower=0.1, upper=upper_downwash)  \n' )

            lines_to_write.append(script_indent + 'prob.model.add_constraint(\'command_eta_GLA\', lower=lower_eta, upper=upper_eta) # Elevator deflection angle \n')
            if parallel and not has_MLA:
                lines_to_write.append(script_indent + 'prob.model.add_constraint(\'stabiliser_roll\', lower=lower_stabiliser, upper=upper_stabiliser)  \n')

                # NOTE (cleanup): the elevator (eta) constraints use the AoA bounds lower_AoA / upper_AoA.
                lines_to_write.append(script_indent + 'prob.model.add_constraint(\'eta_GLA\', lower=lower_AoA, upper=upper_AoA)  \n')
                lines_to_write.append(script_indent + 'prob.model.add_constraint(\'eta_roll\', lower=lower_AoA, upper=upper_AoA)  \n')
            elif run_in_process:
                lines_to_write.append(script_indent + 'prob.model.add_constraint(\'AoA_GLA\', lower=lower_AoA, upper=upper_AoA)  \n')
            elif use_nastran:
                lines_to_write.append(script_indent + 'prob.model.add_constraint(\'stabiliser_roll_approach\', lower=lower_stabiliser, upper=upper_stabiliser)  \n')
                lines_to_write.append(script_indent + 'prob.model.add_constraint(\'stabiliser_roll_cruise\', lower=lower_stabiliser, upper=upper_stabiliser)  \n')

                # NOTE (cleanup): the elevator (eta) constraints use the AoA bounds lower_AoA / upper_AoA.
                lines_to_write.append(script_indent + 'prob.model.add_constraint(\'eta_GLA\', lower=lower_AoA, upper=upper_AoA)  \n')
                lines_to_write.append(script_indent + 'prob.model.add_constraint(\'eta_roll_approach\', lower=lower_AoA, upper=upper_AoA)  \n')
                lines_to_write.append(script_indent + 'prob.model.add_constraint(\'eta_roll_cruise\', lower=lower_AoA, upper=upper_AoA)  \n')
            else:
                lines_to_write.append(script_indent + 'prob.model.add_constraint(\'stabiliser_roll\', lower=lower_stabiliser, upper=upper_stabiliser)  \n')
                lines_to_write.append(script_indent + 'prob.model.add_constraint(\'stabiliser_GLA\', lower=lower_stabiliser, upper=upper_stabiliser)  \n')
                lines_to_write.append(script_indent + 'prob.model.add_constraint(\'stabiliser_MLA\', lower=lower_stabiliser, upper=upper_stabiliser)  \n')

                lines_to_write.append(script_indent + 'prob.model.add_constraint(\'eta_GLA\', lower=lower_AoA, upper=upper_AoA)  \n')
                lines_to_write.append(script_indent + 'prob.model.add_constraint(\'eta_roll\', lower=lower_AoA, upper=upper_AoA)  \n')
                lines_to_write.append(script_indent + 'prob.model.add_constraint(\'eta_MLA\', lower=lower_AoA, upper=upper_AoA)  \n')

            lines_to_write.append(script_indent + '# Specify Objective  \n')
            lines_to_write.append(script_indent + 'print(objective)  \n')
            lines_to_write.append(script_indent + 'prob.model.add_objective(objective)  \n')

            lines_to_write.append(script_indent + '# Call setup  \n')
            lines_to_write.append(script_indent + 'prob.setup()  \n')
            if has_MLA:

                lines_to_write.append(script_indent + '# Set initial guess for HQ control points (and also for MLA control points). Using initial guesses in list in script used to generate this .py script \n')
                keys = movable_regions_MLA.keys()
            else:

                lines_to_write.append(script_indent + '# Set initial guess for HQ control points. Using initial guesses in list in script used to generate this .py script \n')
                keys = movable_regions_roll.keys()
            keys = [*keys][:-2]
            region_number = 0
            for key in keys:
                if has_MLA:
                    # Get control points
                    control_points = movable_regions_MLA[key]['control_points']
                else:
                    # Get control points
                    control_points = movable_regions_roll[key]['control_points']
                n_control_points = len(control_points)
                if parallel and not has_MLA:
                    chordwise_morphing = movable_regions_roll[key]['chordwise_morphing']
                    n_chordwise_positions = movable_regions_roll[key]['n_chordwise_positions']

                    if region_number == 0 and 'flap' in movable_regions_roll[key]['symmetric']:
                        # Add initial guess in first region
                        for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                            lines_to_write.append(script_indent + 'prob.set_val(\'%s\', %f) \n' %(cp_name, 0))

                        region_number += 1  # Update region number such that in the next loop the symmetry is checked
                    else:
                        prev_key = keys[int(key[-1]) - 1]
                        if (movable_regions_roll[key]['symmetric'] == movable_regions_roll[prev_key]['symmetric']):
                            # The region is symmetric to a previously defined region, no need to update the control points
                            pass
                        elif 'flaperon_right' in movable_regions_roll[key]['symmetric'] and 'flaperon_left' in movable_regions_roll[prev_key]['symmetric']:
                            # The region is the flap component of the flaperon. The control points are symmetric and hence, we do not need to update the control points
                            pass

                        elif 'right_roll' in movable_regions_roll[key]['symmetric'] and 'left_roll' in movable_regions_roll[prev_key]['symmetric'] and self.anti_symmetric_roll:
                            # The aileron component of the flaperon region. The control points are anti-symmetric and hence, we do not need to update the control points
                            pass

                        else:
                            # Add design variables and constraints on design variables in the next region (when no symmetry is present)
                            jdx = 0
                            for i in range(n_control_points):
                                if chordwise_morphing:
                                    ## When using different chordwise values for the same spanwise position
                                    lines_to_write.append(script_indent + 'prob.set_val(\'%s\', %f) \n' %(control_points[i], self.cp_initial))

                                else:
                                    if (i+1)%n_chordwise_positions == 0:
                                    ## In case of using the same chordwise values for the same spanwise position

                                        if jdx < 3:
                                            lines_to_write.append(script_indent + 'prob.set_val(\'%s\', %f) \n' %(control_points[jdx], self.cp_initial))
                                        else:
                                            lines_to_write.append(script_indent + 'prob.set_val(\'%s\', %f) \n' %(control_points[jdx], 0))
                                        jdx += 1
                elif run_in_process:
                    chordwise_morphing = movable_regions_roll[key]['chordwise_morphing']
                    n_chordwise_positions = movable_regions_roll[key]['n_chordwise_positions']

                    if region_number == 0 and 'flap' in movable_regions_roll[key]['symmetric']:
                        # Add initial guess in first region
                        for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                            lines_to_write.append(script_indent + 'prob.set_val(\'%s\', %f) \n' %(cp_name, 0))

                        region_number += 1  # Update region number such that in the next loop the symmetry is checked
                    else:
                        prev_key = keys[int(key[-1]) - 1]
                        if (movable_regions_roll[key]['symmetric'] == movable_regions_roll[prev_key]['symmetric']):
                            # The region is symmetric to a previously defined region, no need to update the control points
                            pass
                        elif 'flaperon_right' in movable_regions_roll[key]['symmetric'] and 'flaperon_left' in movable_regions_roll[prev_key]['symmetric']:
                            # The region is the flap component of the flaperon. The control points are symmetric and hence, we do not need to update the control points
                            pass

                        elif 'right_roll' in movable_regions_roll[key]['symmetric'] and 'left_roll' in movable_regions_roll[prev_key]['symmetric'] and self.anti_symmetric_roll:
                            # The aileron component of the flaperon region. The control points are anti-symmetric and hence, we do not need to update the control points
                            pass

                        else:
                            # Add design variables and constraints on design variables in the next region (when no symmetry is present)
                            for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                lines_to_write.append(script_indent + 'prob.set_val(\'%s\', %f) \n' %(cp_name, 1e-4))
                elif use_nastran:
                    chordwise_morphing = movable_regions_roll[key]['chordwise_morphing']
                    n_chordwise_positions = movable_regions_roll[key]['n_chordwise_positions']

                    if region_number == 0 and 'flap' in movable_regions_roll[key]['symmetric']:
                        # Add initial guess in first region
                        for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                            lines_to_write.append(script_indent + 'prob.set_val(\'%s_HQ\', %f) \n' %(cp_name, 0))

                        region_number += 1  # Update region number such that in the next loop the symmetry is checked
                    else:
                        prev_key = keys[int(key[-1]) - 1]
                        if (movable_regions_roll[key]['symmetric'] == movable_regions_roll[prev_key]['symmetric']):
                            # The region is symmetric to a previously defined region, no need to update the control points
                            pass
                        elif 'flaperon_right' in movable_regions_roll[key]['symmetric'] and 'flaperon_left' in movable_regions_roll[prev_key]['symmetric']:
                            # The region is the flap component of the flaperon. The control points are symmetric and hence, we do not need to update the control points
                            pass

                        elif 'right_roll' in movable_regions_roll[key]['symmetric'] and 'left_roll' in movable_regions_roll[prev_key]['symmetric'] and self.anti_symmetric_roll:
                            # The aileron component of the flaperon region. The control points are anti-symmetric and hence, we do not need to update the control points
                            pass

                        else:
                            # Add design variables and constraints on design variables in the next region (when no symmetry is present)
                            jdx = 0
                            for i in range(n_control_points):
                                if chordwise_morphing:
                                    ## When using different chordwise values for the same spanwise position
                                    lines_to_write.append(script_indent + 'prob.set_val(\'%s_HQ\', %f) \n' %(control_points[i], self.cp_initial))

                                else:
                                    if (i+1)%n_chordwise_positions == 0:
                                    ## In case of using the same chordwise values for the same spanwise position

                                        if jdx < 3:
                                            lines_to_write.append(script_indent + 'prob.set_val(\'%s_HQ\', %f) \n' %(control_points[jdx], self.cp_initial))
                                        else:
                                            lines_to_write.append(script_indent + 'prob.set_val(\'%s_HQ\', %f) \n' %(control_points[jdx], 0))
                                        jdx += 1
                else:
                    chordwise_morphing = movable_regions_MLA[key]['chordwise_morphing']
                    n_chordwise_positions = movable_regions_MLA[key]['n_chordwise_positions']

                    if region_number == 0 and 'flap' in movable_regions_MLA[key]['symmetric']:
                        # Add initial guess in first region
                        for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                            lines_to_write.append(script_indent + 'prob.set_val(\'%s_roll\', %f) \n' %(cp_name, 0))
                            lines_to_write.append(script_indent + 'prob.set_val(\'%s_MLA\', %f) \n' %(cp_name, 0))

                        region_number += 1 # Update region number such that in the next loop the symmetry is checked
                    else:
                        prev_key = keys[int(key[-1]) - 1]
                        if (movable_regions_MLA[key]['symmetric'] == movable_regions_MLA[prev_key]['symmetric']):
                            # The region is symmetric to a previously defined region, no need to update the control points
                            pass
                        elif 'flaperon_right' in movable_regions_MLA[key]['symmetric'] and 'flaperon_left' in movable_regions_MLA[prev_key]['symmetric']:
                            # The region is the flap component of the flaperon. The control points are symmetric and hence, we do not need to update the control points
                            pass

                        elif 'right_roll' in movable_regions_MLA[key]['symmetric'] and 'left_roll' in movable_regions_MLA[prev_key]['symmetric'] and self.anti_symmetric_roll:
                            # The aileron component of the flaperon region. The control points are anti-symmetric and hence, we do not need to update the control points
                            pass

                        else:
                            # Add design variables and constraints on design variables in the next region (when no symmetry is present)
                            jdx = 0
                            for i in range(n_control_points):
                                if chordwise_morphing:
                                    ## When using different chordwise values for the same spanwise position
                                    lines_to_write.append(script_indent + 'prob.set_val(\'%s_roll\', %f) \n' %(control_points[i], self.cp_initial))

                                else:

                                    if (i+1)%n_chordwise_positions == 0:
                                        ## In case of using the same chordwise values for the same spanwise position

                                        if jdx < 3:
                                            lines_to_write.append(script_indent + 'prob.set_val(\'%s_roll\', %f) \n' %(control_points[jdx], self.cp_initial))
                                        else:
                                            lines_to_write.append(script_indent + 'prob.set_val(\'%s_roll\', %f) \n' %(control_points[jdx], 0))
                                        jdx += 1
                                    # The jdx is updated when the number of chordwise positions is reached

            lines_to_write.append(script_indent + '# Set initial guess for FIR controller. Using initial guesses in list in script used to generate this .py script \n')

            lines_to_write.append(script_indent + '# Set initial guess for the elevator design variables  \n')
            for j in range(N_FIR_coefficients):
                lines_to_write.append(script_indent + 'prob.set_val(\'elevator_h%i\', %f) \n' %(j, self.fir_coef_initial_guess))
                    # Set initial guess to 1/N_FIR_coefficients, as the sum of the FIR coefficients should be close to 1 to preserve constant signals
                # https://dsp.stackexchange.com/questions/25320/filter-coefficients-to-know-high-pass-and-low-pass-filter

            keys = movable_regions_GLA.keys()
            keys = [*keys][:-2]
            region_number = 0
            for key in keys:
                # Get control points
                control_points = movable_regions_GLA[key]['control_points']
                n_control_points = len(control_points)
                chordwise_morphing = movable_regions_GLA[key]['chordwise_morphing']
                n_chordwise_positions = movable_regions_GLA[key]['n_chordwise_positions']

                if region_number == 0 or not self._mirrors_previous_region(movable_regions_GLA, keys, key, check_flaperon_roll=False):
                    for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                        for j in range(N_FIR_coefficients):
                            lines_to_write.append(script_indent + 'prob.set_val(\'%s_h%i\', %f) \n' %(cp_name, j, self.fir_coef_initial_guess))
                region_number += 1
            if run_in_process:

                lines_to_write.append('\n')
            else:

                lines_to_write.append(script_indent + '\n')

            lines_to_write.append(script_indent + 'print(\'Run Optimisation\') \n')
            lines_to_write.append(script_indent + '# Run the optimisation  \n')

            lines_to_write.append(script_indent + 'try:  \n')
            if not run_in_process:
                lines_to_write.append(script_indent + '    # Run optimisation with feasible solution as starting point\n')
            lines_to_write.append(script_indent + '    fail = prob.run_driver() \n')
            lines_to_write.append(script_indent + '    # Reset all optimisation properties and allow for new optimisation \n')
            lines_to_write.append(script_indent + '    prob.cleanup() \n')

            lines_to_write.append(script_indent + 'except Exception as e:  \n')
            lines_to_write.append(script_indent + '    print(job_name, \': Error in running optimisation: \', e)  \n')
            lines_to_write.append(script_indent + '    raise Exception(\'Error in running optimisation\')  \n')

            # Write new class used for the optimisation
            path_output_optimisation_prob = self.path_output_new_baseline_class
            new_file_name = 'Optimise_%s' %self.job_name
            run_optimisation_script = path_output_optimisation_prob + new_file_name + '.py'
            new_optimisation_file = open(run_optimisation_script, 'w')

            for line in lines_to_write:
                new_optimisation_file.writelines(line)

            new_optimisation_file.close()

            print('Optimisation problem created')
        except Exception as e:
            print('Error in creating optimisation problem: ', e)
            raise ValueError('Error in creating optimisation problem')
        if run_in_process:

            # Step 6: Dynamically import new class
            # Absolute path where the module (script) can be found

            module_path = run_optimisation_script

            # Name of the function which I want to import
            module_name = new_file_name

            # Dynamically import the module
            spec = util.spec_from_file_location(module_name, module_path)
            module = util.module_from_spec(spec)
            spec.loader.exec_module(module)

            # Get the function
            run_Optimisation = module.run_Optimisation

            try:
                # Step 7: Run the optimisation

                run_Optimisation(self.optimiser_driver, self.optimiser_name, self.objective, self.job_name, self.problem_name, self.lower_downwash, self.upper_downwash, self.wj_lower_dict, self.wj_upper_dict, lower_AoA, upper_AoA, lower_eta, upper_eta, limit_loads, self.lower_hinge_moment, self.upper_hinge_moment, analysis_params, LK_params, baseline_params, movable_regions_roll, movable_regions_GLA, self.alpha_lower, self.alpha_upper, self.beta_upper, self.wj_lower, self.wj_upper_flap, self.wj_upper)
            except Exception as e:
                print('Error in running the optimisation: ', e)
        elif has_MLA and not pareto:

            optimisation_information = {
                'optimiser_driver': self.optimiser_driver,
                'optimiser_name': self.optimiser_name,
                'objective': self.objective,
                'job_name': self.job_name,
                'problem_name': self.problem_name,
                'lower_downwash': self.lower_downwash,
                'upper_downwash': self.upper_downwash,
                'wj_lower_dict': self.wj_lower_dict,
                'wj_upper_dict': self.wj_upper_dict,
                'lower_AoA': -1*self.AoA_upper_limit,
                'upper_AoA': self.AoA_upper_limit,
                'lower_eta': -1*self.eta_upper_limit,
                'upper_eta': self.eta_upper_limit,
                'limit_loads': limit_loads,
                'lower_hinge_moment': self.lower_hinge_moment,
                'upper_hinge_moment': self.upper_hinge_moment,
                'analysis_params': analysis_params,
                'LK_params': LK_params,
                'baseline_params': baseline_params,
                'movable_regions_roll': movable_regions_roll,
                'movable_regions_GLA': movable_regions_GLA,
                'movable_regions_MLA': movable_regions_MLA,
                'alpha_lower': self.alpha_lower,
                'alpha_upper': self.alpha_upper,
                'beta_upper': self.beta_upper,
                'wj_lower': self.wj_lower,
                'wj_upper_flap': self.wj_upper_flap,
                'wj_upper': self.wj_upper,
                'lower_stabiliser': -1*self.stabiliser_upper_limit,
                'upper_stabiliser': self.stabiliser_upper_limit
            }

            # save optimisation_information
            path_output_optimisation_prob = self.path_input
            optimisation_information_filename = 'Opt_info_%s' %self.job_name
            optimisation_information_file = path_output_optimisation_prob + optimisation_information_filename + '.npy'
            np.save(optimisation_information_file, optimisation_information)
        elif pareto:

            optimisation_information = {
                'optimiser_driver': self.optimiser_driver,
                'optimiser_name': self.optimiser_name,
                'objective': self.objective,
                'job_name': self.job_name,
                'problem_name': self.problem_name,
                'lower_downwash': self.lower_downwash,
                'upper_downwash': self.upper_downwash,
                'wj_lower_dict': self.wj_lower_dict,
                'wj_upper_dict': self.wj_upper_dict,
                'lower_AoA': -1*self.AoA_upper_limit,
                'upper_AoA': self.AoA_upper_limit,
                'lower_eta': -1*self.eta_upper_limit,
                'upper_eta': self.eta_upper_limit,
                'limit_loads': limit_loads,
                'lower_hinge_moment': self.lower_hinge_moment,
                'upper_hinge_moment': self.upper_hinge_moment,
                'analysis_params': analysis_params,
                'LK_params': LK_params,
                'baseline_params': baseline_params,
                'movable_regions_roll': movable_regions_roll,
                'movable_regions_GLA': movable_regions_GLA,
                'movable_regions_MLA': movable_regions_MLA,
                'alpha_lower': self.alpha_lower,
                'alpha_upper': self.alpha_upper,
                'beta_upper': self.beta_upper,
                'wj_lower': self.wj_lower,
                'wj_upper_flap': self.wj_upper_flap,
                'wj_upper': self.wj_upper,
                'lower_stabiliser': -1*self.stabiliser_upper_limit,
                'upper_stabiliser': self.stabiliser_upper_limit,
                'MLA_value': MLA_value,
            }

            # save optimisation_information
            path_output_optimisation_prob = self.path_input
            optimisation_information_filename = 'Opt_info_%s' %self.job_name
            optimisation_information_file = path_output_optimisation_prob + optimisation_information_filename + '.npy'
            np.save(optimisation_information_file, optimisation_information)
        else:

            optimisation_information = {
                'optimiser_driver': self.optimiser_driver,
                'optimiser_name': self.optimiser_name,
                'objective': self.objective,
                'job_name': self.job_name,
                'problem_name': self.problem_name,
                'lower_downwash': self.lower_downwash,
                'upper_downwash': self.upper_downwash,
                'wj_lower_dict': self.wj_lower_dict,
                'wj_upper_dict': self.wj_upper_dict,
                'lower_AoA': -1*self.AoA_upper_limit,
                'upper_AoA': self.AoA_upper_limit,
                'lower_eta': -1*self.eta_upper_limit,
                'upper_eta': self.eta_upper_limit,
                'limit_loads': limit_loads,
                'lower_hinge_moment': self.lower_hinge_moment,
                'upper_hinge_moment': self.upper_hinge_moment,
                'analysis_params': analysis_params,
                'LK_params': LK_params,
                'baseline_params': baseline_params,
                'movable_regions_roll': movable_regions_roll,
                'movable_regions_GLA': movable_regions_GLA,
                'alpha_lower': self.alpha_lower,
                'alpha_upper': self.alpha_upper,
                'beta_upper': self.beta_upper,
                'wj_lower': self.wj_lower,
                'wj_upper_flap': self.wj_upper_flap,
                'wj_upper': self.wj_upper,
                'lower_stabiliser': -1*self.stabiliser_upper_limit,
                'upper_stabiliser': self.stabiliser_upper_limit

            }

            # save optimisation_information
            path_output_optimisation_prob = self.path_input
            optimisation_information_filename = 'Opt_info_%s' %self.job_name
            optimisation_information_file = path_output_optimisation_prob + optimisation_information_filename + '.npy'
            np.save(optimisation_information_file, optimisation_information)

    def Gust_downwash_optimisation(self, N_FIR_coefficients, epsilon):
        """Set up and run the gust load alleviation (GLA) optimisation with FIR-filtered downwash.

        The downwash at every control point of the morphing movable regions (and the elevator
        deflection) is the output of an FIR filter whose coefficients are the design variables.
        Main steps:

        1. Build ``analysis_params`` / ``LK_params`` and create the Loads Kernel model
           (``create_LK_model`` with ``self.baseline_file``).
        2. Build ``baseline_params`` (downwash limits, objective, epsilon, hinge-moment scaling).
           For the 'MLA' / 'Cruise_perf' objectives ``self.objective`` is set to 'Objective_output'.
        3. Extract the model properties and create the movable regions (``get_movable_regions``
           with the ``*_MLA`` settings if ``self.split_movables``, otherwise
           ``define_movable_regions``); the most forward HTP leading-edge x is stored as
           ``movable_regions['front_LE_HTP']`` (used for the FIR time delay).
        4. Generate a new OpenMDAO component file
           ``self.path_output_new_baseline_class + job_name + '.py'`` from the template
           ``loadskernel_gust_arbitrary_movable_baseline.py``: at the marker lines it adds the FIR
           coefficient inputs, the Flaperon outputs, per-panel hinge-moment outputs, monitoring
           point load outputs (names from ``self.path_input + 'monpnt_name_lst.npy'``), wing-root
           and delta wing-root load outputs and the 'Coupled_objective' output, plus the matching
           assignments in ``compute``.
        5. Read the limit loads / reference conditions from
           ``path_output_history + 'limits_<job_name>.npy'`` or compute and save them with
           ``determine_limit_loads``; store the reference (clean) wing-root loads for the chosen
           load factor and ``Cd_ind_clean`` in ``baseline_params``.
        6. Write the optimisation script ``Optimise_<job_name>.py`` (function
           ``run_Optimisation``: driver, recorder, FIR design variables, Flaperon / load / AoA /
           elevator constraints, objective, initial guesses, ``run_driver``).
        7. Import that script dynamically and run it (errors are printed, not raised).

        Side effects: writes the files above, may set ``self.objective``, sets
        ``self.wj_lower_dict`` and ``self.wj_upper_dict`` to empty dicts. The result of
        ``generate_CP_initial_guess`` is not used. Region symmetry is detected via
        ``keys[int(key[-1]) - 1]``, i.e. region keys are assumed to end in a single-digit index.

        Parameters
        ----------
        N_FIR_coefficients : int
            Number of FIR filter coefficients per control point (and for the elevator).
        epsilon : float
            Weighting / goal value of the multi-objective formulation. Stored in
            ``baseline_params['epsilon']`` and, for the 'MLA' / 'Cruise_perf' objectives,
            as ``Mx_right_wing_root_goal`` / ``Cd_ind_goal``.

        Returns
        -------
        None
        """

        # LoadsKernel run settings (i.e., which parts of the code to run)
        # During the optimisation only main is run
        pre=False
        main=True
        post=False
        test=False

        ## Dictionaries containing all analysis and LoadsKernel settings
        analysis_params = {
                        'n_spanwise_panels': self.n_spanwise_panels,
                        'n_chordwise_panels': self.n_chordwise_panels,
                        'manoeuvre': self.manoeuvre,
                        'load_factor': self.load_factor,
                        'Mach_number': self.Mach_number,
                        'Mach_number_cruise': self.Mach_number_cruise,
                        'Altitude_key': self.Altitude_key,
                        'Altitude_FL_cruise': self.altitude_FL_cruise,
                        'Mass_key': self.Mass_key,
                        'roll_rate_GLA': self.roll_rate_GLA,
                        'pitch_rate_GLA': self.pitch_rate_GLA,
                        'yaw_rate_GLA': self.yaw_rate_GLA,
                        'roll_acceleration_GLA': self.roll_acceleration_GLA,
                        'pitch_acceleration_GLA': self.pitch_acceleration_GLA,
                        'yaw_acceleration_GLA': self.yaw_acceleration_GLA,
                        'dynamic_downwash_key': self.dynamic_downwash_key,
                        'avail_control_points': self.avail_control_points,
                        'n_wing_panels': self.n_wing_panels,
                        'N_FIR_coefficients': N_FIR_coefficients,  # Number of FIR coefficients per control point
                        'dt': self.dt,
                        'dt_integration': self.dt_integration,
                        't_final': self.t_final,
                        'gust': self.gust,
                        'gust_gradient': self.gust_gradient,
                        'gust_orientation': self.gust_orientation,
                        'gust_para': self.gust_para,
                        'turbulence': self.turbulence,
                        'limit_turbulence': self.limit_turbulence,
                        'cs_signal': self.cs_signal,
                        'controller': self.controller,
                        'landinggear': self.landinggear,
                        'derivatives': self.derivatives,
                        'flutter': self.flutter,
                        'flutter_para': self.flutter_para,
                        }

        LK_params = {'job_name': self.job_name,
                    'path_input': self.path_input,
                    'path_output': self.path_output,
                    'path_input_JCL': self.path_input_JCL,
                    'pre': pre,
                    'main': main,
                    'post': post,
                    'test': test,
                    'path_output_history': self.path_output_history,
                    'path_destination': self.path_destination,
                    'reports_folder': self.reports_folder,
                    'destination_folder': self.destination_folder,
                    'job_name_report': self.job_name,
                    'path_output_baseline_class': self.path_output_baseline_class,
                    'path_output_new_baseline_class': self.path_output_new_baseline_class,
                    'Ma_analysis': self.Mach_number,}

        # ----------- Start of analysis procedure -----------

        print('Start model creation')
        ## Step 1: Create the model (by running pre=True in LoadsKernel)
        create_LK_model(LK_params, self.baseline_file)
        print('Model created')

        ## Step 2: Collect baseline parameters
        baseline_params = {}
        baseline_params['wj_upper'] = self.wj_upper
        baseline_params['wj_lower'] = self.wj_lower
        baseline_params['wj_upper_flap'] = self.wj_upper_flap
        baseline_params['HQ'] = False  # Specify that the load alleviation (MLA/GLA) analysis is being run
        baseline_params['optimisation_objective'] = self.objective
        baseline_params['hinge_moment_scaling_factor'] = self.hinge_moment_scaling_factor

        # Currently using different multiobjective output, where 'Coupled_objective_MLA' is the objective value = (1-epsilon)*summed_hinge_moment + epsilon*Mx_root_MLA/Mx_root_clean
        # We need to specify that epsilon is inside the baseline parameters

        # Save epsilon inside the baseline_params
        baseline_params['epsilon'] = epsilon

        # Save optimisation objective inside the baseline_params
        baseline_params['optimisation_objective'] = self.objective

        # Set the objective function output. Because we are analysing a multi-objective optimisation, the objective function is a dictionary containing the different objectives
        if baseline_params['optimisation_objective'] == 'MLA' or baseline_params['optimisation_objective'] == 'Cruise_perf':
           # Perform multi-objective optimisation
           self.objective = 'Objective_output'
           # epsilon is used as a constraint value to which the specific output needs to be equal. It is a fraction of the baseline value
           # For MLA we want epsilon to be 1 or smaller, and for cruise performance we want epsilon to be 1 or larger

           # Set the epsilon value for the specific output
           if baseline_params['optimisation_objective'] == 'MLA':
               baseline_params['Mx_right_wing_root_goal'] = epsilon
           elif baseline_params['optimisation_objective'] == 'Cruise_perf':
               baseline_params['Cd_ind_goal'] = epsilon

        else:
           # Perform single-objective optimisation
           self.objective = self.objective
           # epsilon is used as a constraint value to which the specific output needs to be equal. It is a fraction of the baseline value
           # For MLA we want epsilon to be 1 or smaller, and for cruise performance we want epsilon to be 1 or larger

        print('Baseline parameters found')

        ## Step 3: Create the movable regions
        # Extract the model properties
        model_props = get_model_props(self.job_name, self.path_output, self.n_spanwise_panels, self.n_chordwise_panels, self.n_spanwise_panels_VTP, self.n_chordwise_panels_VTP, self.n_spanwise_panels_HTP, self.n_chordwise_panels_HTP, self.n_spanwise_panels_outboard, self.n_chordwise_panels_outboard, self.n_spanwise_panels_inboard, self.n_chordwise_panels_inboard)
        model_props['arbit_wing'] = self.arbit_wing
        analysis_params['model_props'] = model_props
        print('Model properties extracted')

        if self.split_movables:
            # The movable regions have been split into separate movable regions at specified span fractions

            start_pos = self.start_pos_MLA
            stop_pos = self.stop_pos_MLA

            movable_type = self.movable_type_MLA
            rigid_list = self.rigid_list_MLA
            chordwise_morphing = self.chordwise_morphing_MLA

            n_regions = len(start_pos)*2

            chord_fraction = self.chord_fraction

            global_spanwise_spacing = self.spanwise_spacing  # [m] Spacing between the spanwise positions of the movable regions

            # Number of chordwise control points in the movable region
            # DO NOT CHANGE THIS. IT WILL BREAK THE inputGrid GENERATION --> Has been updated to allow for different chordwise positions (changed to linspace inside inputGrid generation)
            n_chordwise_positions = self.n_chordwise_positions

            # Order of B-spline in x and y directions
            global_polyOrderX = self.polyOrderX
            global_polyOrderY = self.polyOrderY

            # Sample size of the B-spline
            global_sample_size = self.n_spanwise_panels*2

            spanwise_spacing = np.array([global_spanwise_spacing]*n_regions)
            polyOrderX = np.array([global_polyOrderX]*n_regions)
            polyOrderY = np.array([global_polyOrderY]*n_regions)
            sample_size = np.array([global_sample_size]*n_regions)

            movable_regions, n_spanwise_DLM_movable_panels = self.get_movable_regions(n_regions, start_pos, stop_pos, chord_fraction, movable_type, rigid_list, chordwise_morphing, spanwise_spacing, n_chordwise_positions, polyOrderX, polyOrderY, sample_size, model_props)
        else:
            # The movable regions are defined as one movable region
            movable_regions, n_spanwise_DLM_movable_panels = self.define_movable_regions(model_props, baseline_params)

        LE_HTP = model_props['LE_HTP']
        x_LE_HTP= LE_HTP[:, 0]
        y_LE_HTP= LE_HTP[:, 1]
        z_LE_HTP= LE_HTP[:, 2]

        # Determine front of the HTP (in chordwise direction, necessary for time delay of FIR filter)
        front_LE_HTP = np.min(x_LE_HTP)
        # Add position of HTP LE to movable_regions
        movable_regions['front_LE_HTP'] = front_LE_HTP

        print('Movable regions created')

        # Step 4: Update the optimisation class to include all control points

        try:
            baseline_class_file = open(self.path_output_baseline_class + 'loadskernel_gust_arbitrary_movable_baseline.py', 'r')
            print('Baseline class file opened')

            new_class_file_name = self.job_name

            new_class_file = open(self.path_output_new_baseline_class + new_class_file_name + '.py', 'w')

            lines = baseline_class_file.readlines()

            # Find the line where the control points are defined
            for line in lines:
                if 'self.add_input(\'baseline_key\', val=\'baseline\', desc=\'Key to update the control points\')' in line:
                    # First add the FIR coefficients for the elevator
                    for j in range(N_FIR_coefficients):
                        new_CP_line = '        self.add_input(\'elevator_h%i\', val=0.0, desc=\'FIR coefficient elevator_h%i\') \n' %(j, j)
                        new_class_file.write(new_CP_line)

                    new_class_file.write('\n')

                    keys = movable_regions.keys()
                    keys = [*keys][:-2]
                    idx = 0
                    for key in keys:
                        control_points = movable_regions[key]['control_points']
                        n_control_points = len(control_points)
                        n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                        chordwise_morphing = movable_regions[key]['chordwise_morphing']

                        if idx == 0 or not self._mirrors_previous_region(movable_regions, keys, key):
                            for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                for j in range(N_FIR_coefficients):
                                    new_CP_line = '        self.add_input(\'%s_h%i\', val=0.0, desc= \'FIR coefficient %s_h%i\') \n' %(cp_name, j, cp_name, j)
                                    new_class_file.write(new_CP_line)
                        idx += 1

                    new_class_file.write('\n')

                    keys = movable_regions.keys()
                    keys = [*keys][:-2]
                    idx = 0
                    for key in keys:
                        control_points = movable_regions[key]['control_points']
                        n_control_points = len(control_points)
                        n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                        chordwise_morphing = movable_regions[key]['chordwise_morphing']

                        if idx == 0 or not self._mirrors_previous_region(movable_regions, keys, key):
                            for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                new_flaperon_line = '        self.add_output(\'Flaperon_%s\', val=0.0, desc=\'Flaperon region %s\') \n' %(cp_name, cp_name)
                                new_class_file.write(new_flaperon_line)
                        idx += 1

                        new_class_file.write('\n')

                elif 'self.add_output(\'Hinge_moment\', val=0.0, desc=\'Hinge moment at maximum deflection\')' in line:
                    # Add the hinge moment output for each spanwise DLM panel position
                    for j in range(n_spanwise_DLM_movable_panels*2):
                        # We need to add the hinge moment for both the left and right wing (hence the *2)
                        # Order is from left tip to right tip
                        new_hinge_moment_line = '        self.add_output(\'Hinge_moment_%s\', val=0.0, desc=\'Hinge moment at maximum deflection for spanwise DLM panel %s\') \n' %(j, j)
                        new_class_file.write(new_hinge_moment_line)

                    new_class_file.write('\n')

                    ## Add outputs for the limit load constraints

                    # Read the monitoring points names from the monpnt_name_lst.npy file inside the input folder
                    monpnt_name_lst = np.load(self.path_input + 'monpnt_name_lst.npy', allow_pickle=True)

                    # Add the monitoring points names to the baseline_params
                    baseline_params['monpnt_name_lst'] = monpnt_name_lst
                    baseline_params['n_monpnt_per_wing'] = self.n_monpnt_per_wing

                    # Add the outputs for the limit load constraints

                    for monpnt in monpnt_name_lst:
                        for load_type in self.load_types:
                            new_monpnt_line = '        self.add_output(\'%s_%s\', val=0.0, desc=\'Monitoring point %s_%s\') \n' %(load_type, monpnt, load_type, monpnt)
                            new_class_file.write(new_monpnt_line)

                    new_class_file.write('\n')

                    ## Add output for left and right root wing loads
                    # Left wing
                    new_class_file.write('        self.add_output(\'Fx_root_left\', val=0.0, desc=\'Fx (fore-aft) left wing root\') \n')
                    new_class_file.write('        self.add_output(\'Fy_root_left\', val=0.0, desc=\'Fy (towards tip) left wing root\') \n')
                    new_class_file.write('        self.add_output(\'Fz_root_left\', val=0.0, desc=\'Vertical force at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'Mx_root_left\', val=0.0, desc=\'Bending moment at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'My_root_left\', val=0.0, desc=\'Torsion moment at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'Mz_root_left\', val=0.0, desc=\'lead-lag moment at the root of the wing\') \n')

                    # Right wing
                    new_class_file.write('        self.add_output(\'Fx_root_right\', val=0.0, desc=\'Fx (fore-aft) right wing root\') \n')
                    new_class_file.write('        self.add_output(\'Fy_root_right\', val=0.0, desc=\'Fy (towards tip) right wing root\') \n')
                    new_class_file.write('        self.add_output(\'Fz_root_right\', val=0.0, desc=\'Vertical force at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'Mx_root_right\', val=0.0, desc=\'Bending moment at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'My_root_right\', val=0.0, desc=\'Torsion moment at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'Mz_root_right\', val=0.0, desc=\'lead-lag moment at the root of the wing\') \n')

                    new_class_file.write('\n')
                    # Add the delta loads for the right wing root
                    new_class_file.write('        self.add_output(\'delta_Fx_root_right\', val=0.0, desc=\'Delta Fx (fore-aft) right wing root\') \n')
                    new_class_file.write('        self.add_output(\'delta_Fy_root_right\', val=0.0, desc=\'Delta Fy (towards tip) right wing root\') \n')
                    new_class_file.write('        self.add_output(\'delta_Fz_root_right\', val=0.0, desc=\'Delta Vertical force at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'delta_Mx_root_right\', val=0.0, desc=\'Delta Bending moment at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'delta_My_root_right\', val=0.0, desc=\'Delta Torsion moment at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'delta_Mz_root_right\', val=0.0, desc=\'Delta lead-lag moment at the root of the wing\') \n')
                    new_class_file.write('\n')

                    ## Create objective value (used for the optimisation): Summed hinge moment + sum of the right wing root bending moment (Mx_root_right)
                    new_class_file.write('        self.add_output(\'Coupled_objective\', val=0.0, desc=\'Objective value for the optimisation problem\') \n')

                elif 'outputs[\'Hinge_moment\'] = hinge_moments[0]' in line:
                    # Update the hinge moment output for each spanwise DLM panel position
                    for j in range(n_spanwise_DLM_movable_panels*2):
                        # We need to add the hinge moment for both the left and right wing (hence the *2)
                        # Order is from left tip to the right tip
                        new_hinge_moment_line = '        outputs[\'Hinge_moment_%s\'] = hinge_moments[%s] \n' %(j, j)
                        new_class_file.write(new_hinge_moment_line)

                    new_class_file.write('\n')

                    keys = movable_regions.keys()
                    keys = [*keys][:-2]

                    # Necessary to assign the correct control point to the correct output: idx is used to extract the control point and jdx is used to assign the correct output
                    # idx is reset to 0 when a new region is encountered, as the control points are defined for each region
                    # jdx is increased by 1 every time a new output is added. This is independent of the region
                    idx = 0
                    jdx = 0
                    mdx = 0
                    for key in keys:
                        control_points = movable_regions[key]['control_points']
                        n_control_points = len(control_points)
                        n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                        chordwise_morphing = movable_regions[key]['chordwise_morphing']

                        # idx is reset to 0 when a new region is encountered
                        idx = 0

                        if mdx != 0:
                            # When we are not in the first movable region, we need to check if the region is symmetric to a previously defined region
                            prev_key = keys[int(key[-1]) - 1]
                            if (movable_regions[key]['symmetric'] == movable_regions[prev_key]['symmetric']):
                                # The region is symmetric to a previously defined region, no need to update the control points
                                pass
                            elif 'flaperon_right' in movable_regions[key]['symmetric'] and 'flaperon_left' in movable_regions[prev_key]['symmetric']:
                                # The region is the flap component of the flaperon. The control points are symmetric and hence, we do not need to update the control points
                                pass

                            elif 'right_roll' in movable_regions[key]['symmetric'] and 'left_roll' in movable_regions[prev_key]['symmetric'] and self.anti_symmetric_roll:
                                # The aileron component of the flaperon region. The control points are anti-symmetric and hence, we do not need to update the control points
                                pass

                            else:
                            # The region is part of a flaperon region. We need to add an output for the flaperon region
                            # The flap region of the flaperon is the 2nd entry after the aileron region of the flaperon

                                for i in range(n_control_points):
                                    # The region is part of a flaperon region. We need to add an output for the flaperon region
                                    if chordwise_morphing:
                                            ## When using different chordwise values for the same spanwise position
                                            new_flaperon_line = '        outputs[\'Flaperon_%s\'] = flaperon_constraint_lst[%i] \n' %(control_points[i], jdx)
                                            new_class_file.write(new_flaperon_line)
                                            jdx += 1
                                    else:
                                        ## In case of using the same chordwise values for the same spanwise position
                                        # NOTE (cleanup): in this branch idx is never incremented and jdx is incremented twice per written output (compare the first-region branch below, which increments idx).
                                        if (i)%n_chordwise_positions == 0:
                                            new_flaperon_line = '        outputs[\'Flaperon_%s\'] = flaperon_constraint_lst[%i] \n' %(control_points[idx], jdx)
                                            new_class_file.write(new_flaperon_line)
                                            jdx += 1
                                            # The idx is updated when the number of chordwise positions is reached
                                        # The jdx is always updated
                                        jdx += 1

                        else:
                            mdx += 1
                            for i in range(n_control_points):
                                # The region is part of a flaperon region. We need to add an output for the flaperon region
                                if chordwise_morphing:
                                        ## When using different chordwise values for the same spanwise position
                                        new_flaperon_line = '        outputs[\'Flaperon_%s\'] = flaperon_constraint_lst[%i] \n' %(control_points[i], jdx)
                                        new_class_file.write(new_flaperon_line)
                                        jdx += 1
                                else:
                                    ## In case of using the same chordwise values for the same spanwise position
                                    if (i)%n_chordwise_positions == 0:
                                        new_flaperon_line = '        outputs[\'Flaperon_%s\'] = flaperon_constraint_lst[%i] \n' %(control_points[idx], jdx)
                                        new_class_file.write(new_flaperon_line)

                                        idx += 1
                                        # The idx is updated when the number of chordwise positions is reached
                                    # The jdx is always updated
                                    jdx += 1

                    new_class_file.write('\n')

                    ## Add outputs for the limit load constraints
                    for monpnt in monpnt_name_lst:
                        for load_type in self.load_types:
                            new_monpnt_line = '        outputs[\'%s_%s\'] = loads_dict_arbit[\'%s_%s\']/limit_loads[\'%s_%s_max\'] \n' %(load_type, monpnt, load_type, monpnt, load_type, monpnt)
                            new_class_file.write(new_monpnt_line)

                    new_class_file.write('\n')

                    ## Add output for left and right root wing loads
                    # Left wing
                    new_class_file.write('        outputs[\'Fx_root_left\'] = loads_dict_arbit[\'Fx_MP_%i\']/baseline_params[\'Fx_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                    new_class_file.write('        outputs[\'Fy_root_left\'] = loads_dict_arbit[\'Fy_MP_%i\']/baseline_params[\'Fy_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                    new_class_file.write('        outputs[\'Fz_root_left\'] = loads_dict_arbit[\'Fz_MP_%i\']/baseline_params[\'Fz_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                    new_class_file.write('        outputs[\'Mx_root_left\'] = loads_dict_arbit[\'Mx_MP_%i\']/baseline_params[\'Mx_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                    new_class_file.write('        outputs[\'My_root_left\'] = loads_dict_arbit[\'My_MP_%i\']/baseline_params[\'My_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                    new_class_file.write('        outputs[\'Mz_root_left\'] = loads_dict_arbit[\'Mz_MP_%i\']/baseline_params[\'Mz_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))

                    # Right wing
                    new_class_file.write('        outputs[\'Fx_root_right\'] = loads_dict_arbit[\'Fx_MP_%i\']/baseline_params[\'Fx_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'Fy_root_right\'] = loads_dict_arbit[\'Fy_MP_%i\']/baseline_params[\'Fy_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'Fz_root_right\'] = loads_dict_arbit[\'Fz_MP_%i\']/baseline_params[\'Fz_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'Mx_root_right\'] = loads_dict_arbit[\'Mx_MP_%i\']/baseline_params[\'Mx_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'My_root_right\'] = loads_dict_arbit[\'My_MP_%i\']/baseline_params[\'My_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'Mz_root_right\'] = loads_dict_arbit[\'Mz_MP_%i\']/baseline_params[\'Mz_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))

                    ## add delta output for the right wing root loads
                    new_class_file.write('        outputs[\'delta_Fx_root_right\'] = (loads_dict_arbit[\'Fx_MP_%i\'] - baseline_params[\'Fx_MP_%i\'])/baseline_params[\'Fx_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'delta_Fy_root_right\'] = (loads_dict_arbit[\'Fy_MP_%i\'] - baseline_params[\'Fy_MP_%i\'])/baseline_params[\'Fy_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'delta_Fz_root_right\'] = (loads_dict_arbit[\'Fz_MP_%i\'] - baseline_params[\'Fz_MP_%i\'])/baseline_params[\'Fz_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'delta_Mx_root_right\'] = (loads_dict_arbit[\'Mx_MP_%i\'] - baseline_params[\'Mx_MP_%i\'])/baseline_params[\'Mx_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'delta_My_root_right\'] = (loads_dict_arbit[\'My_MP_%i\'] - baseline_params[\'My_MP_%i\'])/baseline_params[\'My_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'delta_Mz_root_right\'] = (loads_dict_arbit[\'Mz_MP_%i\'] - baseline_params[\'Mz_MP_%i\'])/baseline_params[\'Mz_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing, self.n_monpnt_per_wing))

                    new_class_file.write('        print(\'Mx right wing root: \', loads_dict_arbit[\'Mx_MP_%i\']/limit_loads[\'Mx_MP_%i_max\']) \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        print(\'delta Mx right wing root: \', outputs[\'delta_Mx_root_right\']) \n')

                    new_class_file.write('\n')
                    ## Create objective value (used for the optimisation): Summed hinge moment + sum of the right wing root bending moment (Mx_root_right)
                    new_class_file.write('        outputs[\'Coupled_objective\'] = (1-epsilon)*summed_hinge_moment + epsilon*loads_dict_arbit[\'Mx_MP_%i\']/baseline_params[\'Mx_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        print(\'Coupled_objective: \', outputs[\'Coupled_objective\']) \n')

                else:
                    new_class_file.write(line)

            baseline_class_file.close()
            new_class_file.close()
        except Exception as err:
            print('Error: ', err)
            raise Exception('Error in updating the optimisation class')

        ## Step 5: Read limit loads file

        # Determine the limit loads and reference conditions for the optimisation
        job_name = LK_params['job_name']
        path_output_history = LK_params['path_output_history']

        files = os.listdir(path_output_history)
        if 'limits' + '_' + job_name + '.npy' in files:
            # The limit loads have already been determined
            print('Limit loads file already exists')
            file = np.load(path_output_history + 'limits' + '_' + job_name + '.npy', allow_pickle=True).item()
            limit_loads = file['limit_loads']
            lower_AoA = file['lower_AoA']
            upper_AoA = file['upper_AoA']
            lower_eta = file['lower_eta']
            upper_eta = file['upper_eta']
            reference_conditions = file['reference_conditions']

        else:
            # The limit loads have not been determined yet
            print('Limit loads file does not exist yet')

            # Determine the limit loads for the different load cases. Use the Cruise mach number for the limit loads
            print('Determine limit loads')
            analysis_params['manoeuvre'] = 'pitch'
            limit_loads, lower_AoA, upper_AoA, lower_eta, upper_eta, _ = self.determine_limit_loads(movable_regions, analysis_params, LK_params, baseline_params)

            ## Determine the reference conditions for the optimisation. These are the Cd_ind_clean at 1g level flight and the right_wing_root loads at the manoeuvre load factor (-1g, 2g for HLDs deployed, 2.5g for HLDs retracted)
            # Update the Mach number and Flight level used to calculate the reference conditions. The reference conditions are calculated at the cruise Mach number and cruise flight level
            # Save the original Mach numbers
            load_factor = analysis_params['load_factor']
            Mach_number = analysis_params['Mach_number']
            Altitude_key = analysis_params['Altitude_key']

            # For limit load determination use the cruise conditions
            Mach_number_cruise = analysis_params['Mach_number_cruise']
            Altitude_key_cruise = analysis_params['Altitude_FL_cruise']

            # Update the Mach number and Flight level in the analysis conditions to the the trajectory point conditions for reference condition determination
            analysis_params['Mach_number_cruise'] = Mach_number
            analysis_params['Altitude_FL_cruise'] = Altitude_key

            # Determine reference conditions
            print('Determine reference conditions')
            _, _, _, _, _, reference_conditions = self.determine_limit_loads(movable_regions, analysis_params, LK_params, baseline_params)

            # Save the limit loads, lower and upper AoA and Eta, and the reference conditions
            job_name = LK_params['job_name']
            path_output_history = LK_params['path_output_history']
            # Save the limit loads to a file
            file = {'limit_loads': limit_loads, 'lower_AoA': lower_AoA, 'upper_AoA': upper_AoA, 'lower_eta': lower_eta, 'upper_eta': upper_eta, 'reference_conditions': reference_conditions}
            np.save(path_output_history + 'limits' + '_' + job_name + '.npy', file)

            # Change the Mach number and Flight level back to the original values
            analysis_params['Mach_number_cruise'] = Mach_number_cruise
            analysis_params['Altitude_FL_cruise'] = Altitude_key_cruise
            analysis_params['manoeuvre'] = self.manoeuvre

        # Put the limit loads inside the baseline_params dictionary to be used in the optimisation
        baseline_params['limit_loads'] = limit_loads

        # reference_conditions: array containing the reference loads and induced drag coefficient for all the different load cases analysed to get the limit loads
        try:
            # Determine the load factor for which the optimisation is performed --> This determined the reference conditions for the optimisation (Mx_right_wing_root)
            load_factor = analysis_params['load_factor']

            ## Extract the clean Cd_ind at 1g level flight (baseline case idx = 1) and Mx right root wing at 2.5g (baseline case idx = 2)
            Cd_ind_clean = reference_conditions['Cd_ind'][1]
            if load_factor == 2.5:
                Mx_right_wing_root_clean = reference_conditions['Mx_right_wing_root_lst'][2]
                My_right_wing_root_clean = reference_conditions['My_right_wing_root_lst'][2]
                Mz_right_wing_root_clean = reference_conditions['Mz_right_wing_root_lst'][2]
                Fx_right_wing_root_clean = reference_conditions['Fx_right_wing_root_lst'][2]
                Fy_right_wing_root_clean = reference_conditions['Fy_right_wing_root_lst'][2]
                Fz_right_wing_root_clean = reference_conditions['Fz_right_wing_root_lst'][2]

                Mx_left_wing_root_clean = reference_conditions['Mx_left_wing_root_lst'][2]
                My_left_wing_root_clean = reference_conditions['My_left_wing_root_lst'][2]
                Mz_left_wing_root_clean = reference_conditions['Mz_left_wing_root_lst'][2]
                Fx_left_wing_root_clean = reference_conditions['Fx_left_wing_root_lst'][2]
                Fy_left_wing_root_clean = reference_conditions['Fy_left_wing_root_lst'][2]
                Fz_left_wing_root_clean = reference_conditions['Fz_left_wing_root_lst'][2]
            elif load_factor == -1:
                Mx_right_wing_root_clean = reference_conditions['Mx_right_wing_root_lst'][0]
                My_right_wing_root_clean = reference_conditions['My_right_wing_root_lst'][0]
                Mz_right_wing_root_clean = reference_conditions['Mz_right_wing_root_lst'][0]
                Fx_right_wing_root_clean = reference_conditions['Fx_right_wing_root_lst'][0]
                Fy_right_wing_root_clean = reference_conditions['Fy_right_wing_root_lst'][0]
                Fz_right_wing_root_clean = reference_conditions['Fz_right_wing_root_lst'][0]

                Mx_left_wing_root_clean = reference_conditions['Mx_left_wing_root_lst'][0]
                My_left_wing_root_clean = reference_conditions['My_left_wing_root_lst'][0]
                Mz_left_wing_root_clean = reference_conditions['Mz_left_wing_root_lst'][0]
                Fx_left_wing_root_clean = reference_conditions['Fx_left_wing_root_lst'][0]
                Fy_left_wing_root_clean = reference_conditions['Fy_left_wing_root_lst'][0]
                Fz_left_wing_root_clean = reference_conditions['Fz_left_wing_root_lst'][0]
            elif load_factor == 2:
                Mx_right_wing_root_clean = reference_conditions['Mx_right_wing_root_lst'][3]
                My_right_wing_root_clean = reference_conditions['My_right_wing_root_lst'][3]
                Mz_right_wing_root_clean = reference_conditions['Mz_right_wing_root_lst'][3]
                Fx_right_wing_root_clean = reference_conditions['Fx_right_wing_root_lst'][3]
                Fy_right_wing_root_clean = reference_conditions['Fy_right_wing_root_lst'][3]
                Fz_right_wing_root_clean = reference_conditions['Fz_right_wing_root_lst'][3]

                Mx_left_wing_root_clean = reference_conditions['Mx_left_wing_root_lst'][3]
                My_left_wing_root_clean = reference_conditions['My_left_wing_root_lst'][3]
                Mz_left_wing_root_clean = reference_conditions['Mz_left_wing_root_lst'][3]
                Fx_left_wing_root_clean = reference_conditions['Fx_left_wing_root_lst'][3]
                Fy_left_wing_root_clean = reference_conditions['Fy_left_wing_root_lst'][3]
                Fz_left_wing_root_clean = reference_conditions['Fz_left_wing_root_lst'][3]
            else:
                # Take the 1g case as the reference case
                Mx_right_wing_root_clean = reference_conditions['Mx_right_wing_root_lst'][1]
                My_right_wing_root_clean = reference_conditions['My_right_wing_root_lst'][1]
                Mz_right_wing_root_clean = reference_conditions['Mz_right_wing_root_lst'][1]
                Fx_right_wing_root_clean = reference_conditions['Fx_right_wing_root_lst'][1]
                Fy_right_wing_root_clean = reference_conditions['Fy_right_wing_root_lst'][1]
                Fz_right_wing_root_clean = reference_conditions['Fz_right_wing_root_lst'][1]

                Mx_left_wing_root_clean = reference_conditions['Mx_left_wing_root_lst'][1]
                My_left_wing_root_clean = reference_conditions['My_left_wing_root_lst'][1]
                Mz_left_wing_root_clean = reference_conditions['Mz_left_wing_root_lst'][1]
                Fx_left_wing_root_clean = reference_conditions['Fx_left_wing_root_lst'][1]
                Fy_left_wing_root_clean = reference_conditions['Fy_left_wing_root_lst'][1]
                Fz_left_wing_root_clean = reference_conditions['Fz_left_wing_root_lst'][1]

            baseline_params['Cd_ind_clean'] = Cd_ind_clean

            # Left wing
            baseline_params['Mx_MP_%i' %(self.n_monpnt_per_wing-1)] = Mx_left_wing_root_clean
            baseline_params['My_MP_%i' %(self.n_monpnt_per_wing-1)] = My_left_wing_root_clean
            baseline_params['Mz_MP_%i' %(self.n_monpnt_per_wing-1)] = Mz_left_wing_root_clean
            baseline_params['Fx_MP_%i' %(self.n_monpnt_per_wing-1)] = Fx_left_wing_root_clean
            baseline_params['Fy_MP_%i' %(self.n_monpnt_per_wing-1)] = Fy_left_wing_root_clean
            baseline_params['Fz_MP_%i' %(self.n_monpnt_per_wing-1)] = Fz_left_wing_root_clean
            # Right wing
            baseline_params['Mx_MP_%i' %self.n_monpnt_per_wing] = Mx_right_wing_root_clean
            baseline_params['My_MP_%i' %self.n_monpnt_per_wing] = My_right_wing_root_clean
            baseline_params['Mz_MP_%i' %self.n_monpnt_per_wing] = Mz_right_wing_root_clean
            baseline_params['Fx_MP_%i' %self.n_monpnt_per_wing] = Fx_right_wing_root_clean
            baseline_params['Fy_MP_%i' %self.n_monpnt_per_wing] = Fy_right_wing_root_clean
            baseline_params['Fz_MP_%i' %self.n_monpnt_per_wing] = Fz_right_wing_root_clean

        except Exception as err:
            print('Error: ', err)
            raise Exception('Error in extracting the clean Cd_ind and Mx_right_wing_root_clean')

        # Generate the initial guess for the control points
        # Creates a dictionary where the initial guess is zero for all the control points
        CP_initial_guess_dict = self.generate_CP_initial_guess(movable_regions, LK_params)

        ## Update the downwash limits for the movable regions using the HQ results
        # Save the upper and lower limits in the self. variables (to be used in the MLA optimisation)
        self.wj_lower_dict = {}
        self.wj_upper_dict = {}

        # Step 6: Create a new script containing the optimisation problem
        try:
            lines_to_write = []
            lines_to_write.append('# Import necesarry packages and functions \n')
            lines_to_write.append('import numpy as np \n')
            lines_to_write.append('import openmdao.api as om \n')
            lines_to_write.append('import os \n')

            lines_to_write.append('# To copy results \n')
            lines_to_write.append('from loadskernel.Movable_Parameterisation.openMDAO_scripts.Create_LK_model import copy_results \n')

            lines_to_write.append('# Import the new class file. The new class file is generated in the class folder which is located inside the optimisation script folder \n')
            lines_to_write.append('import sys \n')
            lines_to_write.append('sys.path.append(\'%s\') \n' %self.path_output_new_baseline_class)

            # Import the new class file. The new class file is generated in the class folder which is located inside the optimisation script folder
            lines_to_write.append('from %s import LoadsKernel_sim_arbitrary_movable \n' %new_class_file_name)

            lines_to_write.append('# Optimisation function \n')
            lines_to_write.append('def run_Optimisation(optimiser_driver, optimiser_name, objective, job_name, problem_name, lower_downwash, upper_downwash, wj_lower_dict, wj_upper_dict, lower_AoA, upper_AoA, lower_eta, upper_eta, limit_loads, lower_hinge_moment, upper_hinge_moment, analysis_params, LK_params, baseline_params, movable_regions, alpha_lower, alpha_upper, beta_upper, wj_lower, wj_upper_flap):  \n')

            lines_to_write.append('    # Extract necessary properties  \n')
            lines_to_write.append('    path_output_history = LK_params[\'path_output_history\']  \n')
            lines_to_write.append('    #Create the optimisation problem/loop \n')
            lines_to_write.append('    # Create a new optimisation problem \n')
            lines_to_write.append('    prob = om.Problem(name = problem_name) \n')

            lines_to_write.append('    # Add subsystem \n')

            lines_to_write.append('    # Promote all inputs and outputs \n')
            lines_to_write.append('    promotes_input_lst = [\'*\'] \n')
            lines_to_write.append('    promotes_output_lst = [\'*\'] \n')

            lines_to_write.append('    # Look into what promotes_input does inside add_subsystem \n')
            lines_to_write.append('    prob.model.add_subsystem(\'loads_kernel\', LoadsKernel_sim_arbitrary_movable(analysis_params=analysis_params, LK_params=LK_params, baseline_params=baseline_params, movable_regions=movable_regions), promotes_inputs=promotes_input_lst, promotes_outputs=promotes_output_lst); \n')

            lines_to_write.append('    #### Define the driver and optimization problem \n')

            lines_to_write.append('    # Optimiser properties \n')
            lines_to_write.append('    if optimiser_driver == \'pyOptSparse\': #optimiser_name == \'IPOPT\':  \n')
            lines_to_write.append('        prob.driver = om.pyOptSparseDriver() \n')
            lines_to_write.append('        prob.driver.options[\'optimizer\'] = optimiser_name \n')
            lines_to_write.append('        prob.driver.options[\'gradient_method\'] = \'openmdao\' #\'pyopt_fd\'  \n')
            lines_to_write.append('        prob.driver.options[\'hotstart_file\'] = path_output_history+"opt_hist_%s.out" %problem_name  \n')
            lines_to_write.append('        prob.driver.options[\'hist_file\'] = path_output_history+"opt_hist_%s.out" %problem_name  \n')

            lines_to_write.append('    elif optimiser_driver ==  \'Scipy\': # optimiser_name == \'SLSQP\':  \n')
            lines_to_write.append('        prob.driver = om.ScipyOptimizeDriver() \n')
            lines_to_write.append('        prob.driver.options[\'optimizer\'] = optimiser_name \n')
            lines_to_write.append('        prob.driver.options[\'tol\'] = 1e-8 \n')

            lines_to_write.append('    elif optimiser_driver in [\'DoE\', \'DOE\', \'doe\']: \n')
            lines_to_write.append('        prob.driver = om.DOEDriver(om.UniformGenerator(num_samples=1000)) \n')

            lines_to_write.append('    # Recording options \n')
            lines_to_write.append('    prob.driver.recording_options[\'includes\'] = [\'*\']  \n')
            lines_to_write.append('    prob.driver.recording_options[\'record_objectives\'] = True  \n')
            lines_to_write.append('    prob.driver.recording_options[\'record_constraints\'] = True  \n')
            lines_to_write.append('    prob.driver.recording_options[\'record_desvars\'] = True  \n')
            lines_to_write.append('    prob.driver.recording_options[\'record_inputs\'] = True  \n')
            lines_to_write.append('    prob.driver.recording_options[\'record_outputs\'] = True  \n')
            lines_to_write.append('    prob.driver.recording_options[\'record_residuals\'] = True  \n')

            lines_to_write.append('    prob.driver.add_recorder(om.SqliteRecorder(path_output_history+"cases_%s.sql" %(problem_name)))  \n')

            lines_to_write.append('    ## Define the design variables and their constraints  \n')

            lines_to_write.append('    # Lower and upper bounds of the design variables  \n')
            lines_to_write.append('    # lower_downwash: lower bound of design variable  \n')
            lines_to_write.append('    # upper_downwash: upper bund of design variable  \n')

            lines_to_write.append('    # Add downwash constraint  \n')
            lines_to_write.append('    # wj_lower: lower constraint value on design variable \n')
            lines_to_write.append('    # wj_upper: upper constraint value n design variable  \n')

            lines_to_write.append('    # Add design variables and constraints  \n')
            lines_to_write.append('    # The number of design variables and constraints is dependent on the user input (n_spanwise_positions * n_chordwise_positions * n_regions) and dependent on the symmetry of the problem  \n')
            lines_to_write.append('    # Also it depends if the region is rigid or not  \n')

            lines_to_write.append('\n')
            ## Add design variables and constraints

            # Add design variables for FIR filter of the elevator
            lines_to_write.append('    # Add design variables for the FIR filter of the elevator  \n')
            for j in range(N_FIR_coefficients):
                lines_to_write.append('    prob.model.add_design_var(\'elevator_h%i\', lower=%.2f, upper=%.2f) \n' %(j, self.lower_FIR_coef, self.upper_FIR_coef))

            lines_to_write.append('\n')
            # NOTE (cleanup): this loop only skips regions whose 'symmetric' tag equals the previous one, whereas the input declarations also skip flaperon_right / anti-symmetric right_roll regions; design variables may then refer to undeclared inputs.
            # Add design variables for the FIR filter of the continuous movables on the wing
            keys = movable_regions.keys()
            keys = [*keys][:-2]
            region_number = 0
            for key in keys:
                # Get control points
                control_points = movable_regions[key]['control_points']
                n_control_points = len(control_points)
                n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                chordwise_morphing = movable_regions[key]['chordwise_morphing']

                if region_number == 0:
                    # Add design variables and constraints on design variables in first region
                    jdx = 0
                    for i in range(n_control_points):
                        # Loop through the number of FIR filter coefficients
                        for j in range(N_FIR_coefficients):
                            # Add design variable

                            if chordwise_morphing:
                                # Add constraint on design variable (only to CPs which cannot move)
                                if i in self.constrained_cps and len(self.constrained_cps) > 0:
                                    # NOTE (cleanup): 'lower=-%.2f' prepends a minus sign to self.lower_FIR_coef, unlike the other branches ('lower=%.2f'); a negative lower_FIR_coef gives '--x' (= +x).
                                    lines_to_write.append('    prob.model.add_design_var(\'%s_h%i\', lower=-%.2f, upper=%.2f) \n' %(control_points[i], j, self.lower_FIR_coef, self.upper_FIR_coef))
                                else:
                                    lines_to_write.append('    prob.model.add_design_var(\'%s_h%i\', lower=%.2f, upper=%.2f) \n' %(control_points[i], j, self.lower_FIR_coef, self.upper_FIR_coef))

                            else:
                                if (i+1)%n_chordwise_positions == 0:
                                    ## In case of using the same chordwise values for the same spanwise position

                                    # Add constraint on design variable (only to CPs which cannot move) --> During MLA, the constrained CPs can only move downwards --> Have flap like behaviour
                                    if jdx in self.constrained_cps and len(self.constrained_cps) > 0:
                                        lines_to_write.append('    prob.model.add_design_var(\'%s_h%i\', lower=%.2f, upper=%.2f) \n' %(control_points[jdx], j, self.lower_FIR_coef, self.upper_FIR_coef))
                                    else:
                                        lines_to_write.append('    prob.model.add_design_var(\'%s_h%i\', lower=%.2f, upper=%.2f) \n' %(control_points[jdx], j, self.lower_FIR_coef, self.upper_FIR_coef))

                        if (i+1)%n_chordwise_positions == 0:
                            jdx += 1
                            # The idx is updated when the number of chordwise positions is reached

                    region_number += 1  # Update region number such that in the next loop the symmetry is checked
                else:
                    prev_key = keys[int(key[-1]) - 1]
                    if movable_regions[key]['symmetric'] == movable_regions[prev_key]['symmetric']:
                        # The region is symmetric to a previously defined region, no need to update the control points
                        pass
                    else:
                        jdx = 0
                        for i in range(n_control_points):
                            # Loop through the number of FIR filter coefficients
                            for j in range(N_FIR_coefficients):
                                # Add design variable

                                if chordwise_morphing:
                                    # Add constraint on design variable (only to CPs which cannot move)
                                    if i in self.constrained_cps and len(self.constrained_cps) > 0:
                                        lines_to_write.append('    prob.model.add_design_var(\'%s_h%i\', lower=-%.2f, upper=%.2f) \n' %(control_points[i], j, self.lower_FIR_coef, self.upper_FIR_coef))
                                    else:
                                        lines_to_write.append('    prob.model.add_design_var(\'%s_h%i\', lower=%.2f, upper=%.2f) \n' %(control_points[i], j, self.lower_FIR_coef, self.upper_FIR_coef))

                                else:
                                    if (i+1)%n_chordwise_positions == 0:
                                        ## In case of using the same chordwise values for the same spanwise position

                                        # Add constraint on design variable (only to CPs which cannot move) --> During MLA, the constrained CPs can only move downwards --> Have flap like behaviour
                                        if jdx in self.constrained_cps and len(self.constrained_cps) > 0:
                                            lines_to_write.append('    prob.model.add_design_var(\'%s_h%i\', lower=-%.2f, upper=%.2f) \n' %(control_points[jdx], j, self.lower_FIR_coef, self.upper_FIR_coef))
                                        else:
                                            lines_to_write.append('    prob.model.add_design_var(\'%s_h%i\', lower=-%.2f, upper=%.2f) \n' %(control_points[jdx], j, self.lower_FIR_coef, self.upper_FIR_coef))

                            if (i+1)%n_chordwise_positions == 0:
                                jdx += 1
                                # The idx is updated when the number of chordwise positions is reached

            lines_to_write.append('\n')

            lines_to_write.append('    # Add constraints based on analysis outputs  \n')
            # Add constraints on the design variables (downwash values in flaperon region)
            keys = movable_regions.keys()
            keys = [*keys][:-2]
            region_number = 0
            for key in keys:
                control_points = movable_regions[key]['control_points']
                n_control_points = len(control_points)
                n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                chordwise_morphing = movable_regions[key]['chordwise_morphing']

                if region_number == 0 or not self._mirrors_previous_region(movable_regions, keys, key, check_flaperon_roll=False):
                    for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                        lines_to_write.append('    prob.model.add_constraint(\'Flaperon_%s\', lower=wj_lower, upper=wj_upper_flap) \n' %cp_name)
                region_number += 1

            load_constraints_lst = []
            for monpnt in monpnt_name_lst:
                # Run through all the monitoring points
                for load_type in self.load_types:
                    # Run through all the different load types (Fx, Fy, Fz, Mx, My, Mz)
                    lines_to_write.append('    prob.model.add_constraint(\'%s_%s\', lower=limit_loads[\'%s_%s_min\']/limit_loads[\'%s_%s_max\'], upper=limit_loads[\'%s_%s_max\']/limit_loads[\'%s_%s_max\'])  \n' %(load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt))
                    load_constraints_lst.append('%s_%s' %(load_type, monpnt))

            lines_to_write.append('    prob.model.add_constraint(\'AoA\', lower=lower_AoA, upper=upper_AoA)  \n')
            lines_to_write.append('    prob.model.add_constraint(\'command_eta\', lower=lower_eta, upper=upper_eta) # Elevator deflection angle \n')

            lines_to_write.append('    # Specify Objective  \n')
            lines_to_write.append('    print(objective)  \n')
            lines_to_write.append('    prob.model.add_objective(objective)  \n')

            lines_to_write.append('    # Call setup  \n')
            lines_to_write.append('    prob.setup()  \n')

            lines_to_write.append('    # Set initial guess. Using initial guesses in list in script used to generate this .py script \n')

            lines_to_write.append('    # Set initial guess for the elevator design variables  \n')
            for j in range(N_FIR_coefficients):
                lines_to_write.append('    prob.set_val(\'elevator_h%i\', %f) \n' %(j, self.fir_coef_initial_guess))
                 # Set initial guess to 1/N_FIR_coefficients, as the sum of the FIR coefficients should be close to 1 to preserve constant signals
                # https://dsp.stackexchange.com/questions/25320/filter-coefficients-to-know-high-pass-and-low-pass-filter

            keys = movable_regions.keys()
            keys = [*keys][:-2]
            region_number = 0

            for key in keys:
                # Get control points
                control_points = movable_regions[key]['control_points']
                n_control_points = len(control_points)
                chordwise_morphing = movable_regions[key]['chordwise_morphing']
                n_chordwise_positions = movable_regions[key]['n_chordwise_positions']

                if region_number == 0 or not self._mirrors_previous_region(movable_regions, keys, key, check_flaperon_roll=False):
                    for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                        for j in range(N_FIR_coefficients):
                            lines_to_write.append('    prob.set_val(\'%s_h%i\', %f) \n' %(cp_name, j, self.fir_coef_initial_guess))
                region_number += 1

            lines_to_write.append('\n')

            lines_to_write.append('    print(\'Run Optimisation\') \n')
            lines_to_write.append('    # Run the optimisation  \n')

            lines_to_write.append('    try:  \n')
            lines_to_write.append('        fail = prob.run_driver() \n')
            lines_to_write.append('        # Reset all optimisation properties and allow for new optimisation \n')
            lines_to_write.append('        prob.cleanup() \n')

            lines_to_write.append('    except Exception as e:  \n')
            lines_to_write.append('        print(job_name, \': Error in running optimisation: \', e)  \n')
            lines_to_write.append('        raise Exception(\'Error in running optimisation\')  \n')

            # Write new class used for the optimisation
            path_output_optimisation_prob = self.path_output_new_baseline_class
            new_file_name = 'Optimise_%s' %self.job_name
            run_optimisation_script = path_output_optimisation_prob + new_file_name + '.py'
            new_optimisation_file = open(run_optimisation_script, 'w')

            for line in lines_to_write:
                new_optimisation_file.writelines(line)

            new_optimisation_file.close()

            print('Optimisation problem created')
        except Exception as e:
            print('Error in creating optimisation problem: ', e)
            raise ValueError('Error in creating optimisation problem')

        # Step 6: Dynamically import new class
        # Absolute path where the module (script) can be found

        module_path = run_optimisation_script

        # Name of the function which I want to import
        module_name = new_file_name

        # Dynamically import the module
        spec = util.spec_from_file_location(module_name, module_path)
        module = util.module_from_spec(spec)
        spec.loader.exec_module(module)

        # Get the function
        run_Optimisation = module.run_Optimisation

        try:
            # Step 7: Run the optimisation

            run_Optimisation(self.optimiser_driver, self.optimiser_name, self.objective, self.job_name, self.problem_name, self.lower_downwash, self.upper_downwash, self.wj_lower_dict, self.wj_upper_dict, lower_AoA, upper_AoA, lower_eta, upper_eta, limit_loads, self.lower_hinge_moment, self.upper_hinge_moment, analysis_params, LK_params, baseline_params, movable_regions, self.alpha_lower, self.alpha_upper, self.beta_upper, self.wj_lower, self.wj_upper_flap)
        except Exception as e:
            print('Error in running the optimisation: ', e)

    def HQ_GLA_downwash_optimisation(self, N_FIR_coefficients, epsilon):
        """Set up and run a combined handling-qualities (steady roll) and GLA optimisation.

        Thin wrapper (merge B) for ``FIR_downwash_optimisation(N_FIR_coefficients, epsilon,
        region_sets=('roll', 'GLA'), parallel=False, use_nastran=False)``; see that method for the parameters, the
        generated files and the side effects.
        """
        return self.FIR_downwash_optimisation(N_FIR_coefficients, epsilon, region_sets=('roll', 'GLA'), parallel=False, use_nastran=False)

    def HQ_GLA_downwash_optimisation_parallel(self, N_FIR_coefficients, epsilon):
        """Prepare a parallel (finite-difference) HQ + GLA optimisation script; does not run it.

        Thin wrapper (merge B) for ``FIR_downwash_optimisation(N_FIR_coefficients, epsilon,
        region_sets=('roll', 'GLA'), parallel=True, use_nastran=False)``; see that method for the parameters, the
        generated files and the side effects.
        """
        return self.FIR_downwash_optimisation(N_FIR_coefficients, epsilon, region_sets=('roll', 'GLA'), parallel=True, use_nastran=False)

    def HQ_GLA_NASTRAN_downwash_optimisation(self, N_FIR_coefficients, epsilon):
        """Prepare the HQ + GLA optimisation script for the multiple-load-case (NASTRAN) model.

        Thin wrapper (merge B) for ``FIR_downwash_optimisation(N_FIR_coefficients, epsilon,
        region_sets=('roll', 'GLA'), parallel=False, use_nastran=True)``; see that method for the parameters, the
        generated files and the side effects.
        """
        return self.FIR_downwash_optimisation(N_FIR_coefficients, epsilon, region_sets=('roll', 'GLA'), parallel=False, use_nastran=True)

    def Steady_downwash_optimisation_Roll_MLA_parallel(self, epsilon, max_hinge_moment = None):
        """Set up the coupled roll (HQ) + MLA steady optimisation and generate its OpenMDAO script.

        Multi-objective (epsilon-constraint) optimisation in which one set of control-point
        design variables is used for the roll manoeuvre (suffix ``_HQ`` / ``_roll`` outputs) and a
        second set for the MLA manoeuvre (suffix ``_MLA``), solved together in one OpenMDAO
        component built from a single steady Loads Kernel model.

        Main steps:

        1. Build ``analysis_params`` / ``LK_params`` from the attributes set in ``__init__`` and
           create the steady Loads Kernel model(s) via ``self.create_model()``.
        2. Collect ``baseline_params`` (downwash limits, objective, epsilon goals).
        3. Create the movable regions (``get_movable_regions`` for split movables, otherwise
           ``define_movable_regions``) and add the HTP leading-edge position.
        4. Read the OpenMDAO template class 'loadskernel_steady_roll_MLA_arbitrary_movable_baseline_parallel.py'
           from ``self.path_output_baseline_class``, copy it line by line to
           ``self.path_output_new_baseline_class + self.job_name + '.py'`` and, at the marker lines
           (baseline-key input, hinge-moment outputs, hinge-moment assignments in compute),
           write generated inputs (one per control point), flaperon-constraint outputs,
           per-panel hinge moments, monitoring-point load outputs and wing-root load outputs.
        5. Load (or compute and save as ``limits_<job_name>.npy`` in ``path_output_history``) the
           limit loads, AoA / elevator limits and reference conditions, and store the clean
           wing-root reference loads in ``baseline_params``.
        6. Generate the OpenMDAO driver script ``Optimise_<job_name>.py`` (design variables,
           flaperon / limit-load / trim constraints, objective, initial guesses) and save the
           ``Opt_info_<job_name>.npy`` dictionary (in ``self.path_input``) that this script loads.

        Side effects: sets ``self.multiple_models_steady``, ``self.multiple_models_unsteady``,
        ``self.unsteady_model``, ``self.objective`` (becomes 'Objective_output' for 'MLA' /
        'Cruise_perf'), ``self.wj_lower_dict`` / ``self.wj_upper_dict`` (empty dicts); writes
        the files listed above.

        Parameters
        ----------
        epsilon : float
            Epsilon-constraint value of the multi-objective problem. For objective 'MLA' it is
            stored as ``Mx_right_wing_root_goal`` (fraction of the clean root bending moment, <= 1),
            for 'Cruise_perf' as ``Cd_ind_goal`` (fraction of clean induced drag, >= 1). It is also
            stored in ``baseline_params['epsilon']`` and scales the summed hinge-moment equality
            constraint when ``max_hinge_moment`` is given.
        max_hinge_moment : float or None, optional
            If given, the generated script constrains the summed hinge moment to
            ``epsilon * max_hinge_moment``. Default None (no such constraint).

        Returns
        -------
        None
            The optimisation is NOT run here; the generated ``Optimise_<job_name>.py`` script must
            be run separately (e.g. under MPI for the parallel finite differences).
        """

        # LoadsKernel run settings (i.e., which parts of the code to run)
        # During the optimisation only main is run
        pre=False
        main=True
        post=False
        test=False

        ## Dictionaries containing all analysis and LoadsKernel settings
        analysis_params = {
                        'n_spanwise_panels': self.n_spanwise_panels,
                        'n_chordwise_panels': self.n_chordwise_panels,
                        'manoeuvre': self.manoeuvre,
                        'load_factor': self.load_factor,
                        'load_factor_MLA': self.load_factor_MLA,
                        'Mach_number': self.Mach_number,
                        'Mach_number_cruise': self.Mach_number_cruise,
                        'Altitude_key': self.Altitude_key,
                        'Altitude_FL_cruise': self.altitude_FL_cruise,
                        'Mass_key': self.Mass_key,
                        'roll_rate': self.roll_rate,
                        'pitch_rate': self.pitch_rate,
                        'yaw_rate': self.yaw_rate,
                        'roll_acceleration': self.roll_acceleration,
                        'pitch_acceleration': self.pitch_acceleration,
                        'yaw_acceleration': self.yaw_acceleration,
                        'dynamic_downwash_key': self.dynamic_downwash_key,
                        'avail_control_points': self.avail_control_points,
                        'n_wing_panels': self.n_wing_panels,
                        }

        LK_params = {'job_name': self.job_name,
                     'job_name_global': self.job_name,
                    'path_input': self.path_input,
                    'path_output': self.path_output,
                    'path_input_JCL': self.path_input_JCL,
                    'num_par_fd': self.num_par_fd,
                    'pre': pre,
                    'main': main,
                    'post': post,
                    'test': test,
                    'path_output_history': self.path_output_history,
                    'path_destination': self.path_destination,
                    'reports_folder': self.reports_folder,
                    'destination_folder': self.destination_folder,
                    'job_name_report': self.job_name,
                    'path_output_baseline_class': self.path_output_baseline_class,
                    'path_output_new_baseline_class': self.path_output_new_baseline_class,
                    'Ma_analysis': self.Mach_number,
                    # For passing of the unsteady and steady job names after creation of models
                    'job_name_unsteady': self.job_name_unsteady,
                    'job_name_steady': self.job_name_steady}

        # ----------- Start of analysis procedure -----------

        print('Start model creation')
        ## Step 1: Create the model (by running pre=True in LoadsKernel)

        # For determining number of models for parallel finite difference
        self.multiple_models_steady = True
        self.multiple_models_unsteady = False

        # Only create steady model
        self.unsteady_model = False

        self.create_model()
        print('Model created')

        ## Step 2: Collect baseline parameters
        baseline_params = {}
        baseline_params['wj_upper'] = self.wj_upper
        baseline_params['wj_lower'] = self.wj_lower
        baseline_params['wj_upper_flap'] = self.wj_upper_flap
        baseline_params['HQ'] = self.HQ_MLA_question # Specify that the MLA analysis is being run
        baseline_params['optimisation_objective'] = self.objective
        baseline_params['hinge_moment_scaling_factor'] = self.hinge_moment_scaling_factor

        # Save epsilon inside the baseline_params
        baseline_params['epsilon'] = epsilon

        # Save optimisation objective inside the baseline_params
        baseline_params['optimisation_objective'] = self.objective

        # Set the objective function output. Because we are analysing a multi-objective optimisation, the objective function is a dictionary containing the different objectives
        if baseline_params['optimisation_objective'] == 'MLA' or baseline_params['optimisation_objective'] == 'Cruise_perf':
            # Perform multi-objective optimisation
            self.objective = 'Objective_output'
            # epsilon is used as a constraint value to which the specific output needs to be equal. It is a fraction of the baseline value
            # For MLA we want epsilon to be 1 or smaller, and for cruise performance we want epsilon to be 1 or larger#

            # Set the epsilon value for the specific output
            if baseline_params['optimisation_objective'] == 'MLA':
                baseline_params['Mx_right_wing_root_goal'] = epsilon
            elif baseline_params['optimisation_objective'] == 'Cruise_perf':
                baseline_params['Cd_ind_goal'] = epsilon

        else:
            # Perform single-objective optimisation
            # NOTE (cleanup): no-op assignment (kept).
            self.objective = self.objective
            # epsilon is used as a constraint value to which the specific output needs to be equal. It is a fraction of the baseline value
            # For MLA we want epsilon to be 1 or smaller, and for cruise performance we want epsilon to be 1 or larger

        print('Baseline parameters found')

        ## Step 3: Create the movable regions
        # Extract the model properties
        model_props = get_model_props(self.job_name, self.path_output, self.n_spanwise_panels, self.n_chordwise_panels, self.n_spanwise_panels_VTP, self.n_chordwise_panels_VTP, self.n_spanwise_panels_HTP, self.n_chordwise_panels_HTP, self.n_spanwise_panels_outboard, self.n_chordwise_panels_outboard, self.n_spanwise_panels_inboard, self.n_chordwise_panels_inboard)
        model_props['arbit_wing'] = self.arbit_wing
        analysis_params['model_props'] = model_props
        print('Model properties extracted')

        if self.split_movables:
            # The movable regions have been split into separate movable regions at specified span fractions

            start_pos = self.start_pos_MLA
            stop_pos = self.stop_pos_MLA

            movable_type = self.movable_type_MLA
            rigid_list = self.rigid_list_MLA
            chordwise_morphing = self.chordwise_morphing_MLA

            n_regions = len(start_pos)*2

            chord_fraction = self.chord_fraction

            global_spanwise_spacing = self.spanwise_spacing  # [m] Spacing between the spanwise positions of the movable regions

            # Number of chordwise control points in the movable region
            # DO NOT CHANGE THIS. IT WILL BREAK THE inputGrid GENERATION --> Has been updated to allow for different chordwise positions (changed to linspace inside inputGrid generation)
            n_chordwise_positions = self.n_chordwise_positions

            # Order of B-spline in x and y directions
            global_polyOrderX = self.polyOrderX
            global_polyOrderY = self.polyOrderY

            # Sample size of the B-spline
            global_sample_size = self.n_spanwise_panels*2

            spanwise_spacing = np.array([global_spanwise_spacing]*n_regions)
            polyOrderX = np.array([global_polyOrderX]*n_regions)
            polyOrderY = np.array([global_polyOrderY]*n_regions)
            sample_size = np.array([global_sample_size]*n_regions)

            movable_regions, n_spanwise_DLM_movable_panels = self.get_movable_regions(n_regions, start_pos, stop_pos, chord_fraction, movable_type, rigid_list, chordwise_morphing, spanwise_spacing, n_chordwise_positions, polyOrderX, polyOrderY, sample_size, model_props)
        else:
            # The movable regions are defined as one movable region
            movable_regions, n_spanwise_DLM_movable_panels = self.define_movable_regions(model_props, baseline_params)

        LE_HTP = model_props['LE_HTP']
        x_LE_HTP= LE_HTP[:, 0]
        y_LE_HTP= LE_HTP[:, 1]
        z_LE_HTP= LE_HTP[:, 2]

        # Determine front of the HTP (in chordwise direction, necessary for time delay of FIR filter)
        front_LE_HTP = np.min(x_LE_HTP)
        # Add position of HTP LE to movable_regions
        movable_regions['front_LE_HTP'] = front_LE_HTP

        print('Movable regions created')

        # Step 4: Update the optimisation class to include all control points

        try:

            baseline_class_file = open(self.path_output_baseline_class + 'loadskernel_steady_roll_MLA_arbitrary_movable_baseline_parallel.py', 'r')
            print('Baseline class file opened')

            new_class_file_name = self.job_name

            new_class_file = open(self.path_output_new_baseline_class + new_class_file_name + '.py', 'w')

            lines = baseline_class_file.readlines()

            # Find the line where the control points are defined
            for line in lines:
                if 'self.add_input(\'baseline_key\', val=\'baseline\', desc=\'Key to update the control points\')' in line:
                    keys = movable_regions.keys()
                    keys = [*keys][:-2]
                    idx = 0
                    for key in keys:
                        control_points = movable_regions[key]['control_points']
                        n_control_points = len(control_points)
                        n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                        chordwise_morphing = movable_regions[key]['chordwise_morphing']

                        print(movable_regions[key]['symmetric'], control_points)

                        if idx == 0 or not self._mirrors_previous_region(movable_regions, keys, key):
                            for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                new_CP_line = '        self.add_input(\'%s_HQ\', val=0.0, desc= \'Control point %s\') \n' %(cp_name, cp_name)
                                new_class_file.write(new_CP_line)
                                new_CP_line = '        self.add_input(\'%s_MLA\', val=0.0, desc= \'Control point %s\') \n' %(cp_name, cp_name)
                                new_class_file.write(new_CP_line)
                        idx += 1

                    new_class_file.write('\n')

                    ## Roll flaperon constraints
                    keys = movable_regions.keys()
                    keys = [*keys][:-2]
                    idx = 0
                    for key in keys:
                        control_points = movable_regions[key]['control_points']
                        n_control_points = len(control_points)
                        n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                        chordwise_morphing = movable_regions[key]['chordwise_morphing']

                        if 'left_roll' in movable_regions[key]['symmetric']:
                            # The region is part of a flaperon region. We need to add an output for the flaperon region
                            # These outputs need to be added as they are used in the constraints to make sure the sum of the aileron and flap inside the flaperon region is less than the wj_lower and wj_upper_flap
                            for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                new_flaperon_line = '        self.add_output(\'Flaperon_%s_HQ\', val=0.0, desc=\'Flaperon region %s downwash constraint\') \n' %(cp_name, cp_name)
                                new_class_file.write(new_flaperon_line)

                        new_class_file.write('\n')

                    ## MLA flaperon constraint
                    keys = movable_regions.keys()
                    keys = [*keys][:-2]
                    idx = 0
                    for key in keys:
                        control_points = movable_regions[key]['control_points']
                        n_control_points = len(control_points)
                        n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                        chordwise_morphing = movable_regions[key]['chordwise_morphing']

                        if 'flaperon_left' in movable_regions[key]['symmetric']:
                            # The region is part of a flaperon region. We need to add an output for the flaperon region
                            # These outputs need to be added as they are used in the constraints to make sure the sum of the aileron and flap inside the flaperon region is less than the wj_lower and wj_upper_flap
                            for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                new_flaperon_line = '        self.add_output(\'Flaperon_%s_MLA\', val=0.0, desc=\'Flaperon region %s downwash constraint\') \n' %(cp_name, cp_name)
                                new_class_file.write(new_flaperon_line)

                        new_class_file.write('\n')

                elif 'self.add_output(\'Hinge_moment_roll\', val=0.0, desc=\'Hinge moment at maximum deflection\')' in line:
                    # Add the hinge moment output for each spanwise DLM panel position
                    for j in range(n_spanwise_DLM_movable_panels*2):
                        # We need to add the hinge moment for both the left and right wing (hence the *2)
                        # Order is from left tip to right tip
                        new_hinge_moment_line = '        self.add_output(\'Hinge_moment_%s_roll\', val=0.0, desc=\'Hinge moment at maximum deflection for spanwise DLM panel %s\') \n' %(j, j)
                        new_class_file.write(new_hinge_moment_line)

                    new_class_file.write('\n')

                    ## Add outputs for the limit load constraints

                    # Read the monitoring points names from the monpnt_name_lst.npy file inside the input folder
                    monpnt_name_lst = np.load(self.path_input + 'monpnt_name_lst.npy', allow_pickle=True)

                    new_monpnt_name_lst = []

                    steps_in_monpnt_lst = 6

                    # Left wing
                    new_mon_name_lst = monpnt_name_lst[:self.n_monpnt_per_wing-1][::steps_in_monpnt_lst]
                    for idx, mon_name in enumerate(new_mon_name_lst):

                        pos_idx = np.argwhere(monpnt_name_lst == mon_name)[0][0]
                        new_monpnt_name_lst.append(mon_name)

                    # Root
                    new_monpnt_name_lst.append(monpnt_name_lst[self.n_monpnt_per_wing-1])

                    # Right wing
                    new_mon_name_lst = monpnt_name_lst[self.n_monpnt_per_wing:][::steps_in_monpnt_lst]
                    for idx, mon_name in enumerate(new_mon_name_lst):

                        pos_idx = np.argwhere(monpnt_name_lst == mon_name)[0][0]
                        new_monpnt_name_lst.append(mon_name)

                    # Convert to numpy array
                    new_monpnt_name_lst = np.array(new_monpnt_name_lst)

                    # Remove first and last entry (left and right tip)
                    new_monpnt_name_lst = new_monpnt_name_lst[1:-1]

                    ## Add the monpnts one entry inboard of the tips
                    # Left wing
                    new_monpnt_name_lst = np.insert(new_monpnt_name_lst, 0, monpnt_name_lst[1])

                    new_monpnt_name_lst = np.insert(new_monpnt_name_lst, len(new_monpnt_name_lst), monpnt_name_lst[-2])

                    monpnt_name_lst = new_monpnt_name_lst

                    # Add the monitoring points names to the baseline_params
                    baseline_params['monpnt_name_lst'] = monpnt_name_lst
                    baseline_params['n_monpnt_per_wing'] = self.n_monpnt_per_wing

                    # Add the outputs for the limit load constraints

                    for monpnt in monpnt_name_lst:
                        for load_type in self.load_types:
                            new_monpnt_line = '        self.add_output(\'%s_%s_roll\', val=0.0, desc=\'Monitoring point %s_%s\') \n' %(load_type, monpnt, load_type, monpnt)
                            new_class_file.write(new_monpnt_line)

                    new_class_file.write('\n')

                    ## Add output for left and right root wing loads
                    # Left wing
                    new_class_file.write('        self.add_output(\'Fx_root_left_roll\', val=0.0, desc=\'Fx (fore-aft) left wing root\') \n')
                    new_class_file.write('        self.add_output(\'Fy_root_left_roll\', val=0.0, desc=\'Fy (towards tip) left wing root\') \n')
                    new_class_file.write('        self.add_output(\'Fz_root_left_roll\', val=0.0, desc=\'Vertical force at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'Mx_root_left_roll\', val=0.0, desc=\'Bending moment at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'My_root_left_roll\', val=0.0, desc=\'Torsion moment at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'Mz_root_left_roll\', val=0.0, desc=\'lead-lag moment at the root of the wing\') \n')

                    # Right wing
                    new_class_file.write('        self.add_output(\'Fx_root_right_roll\', val=0.0, desc=\'Fx (fore-aft) right wing root\') \n')
                    new_class_file.write('        self.add_output(\'Fy_root_right_roll\', val=0.0, desc=\'Fy (towards tip) right wing root\') \n')
                    new_class_file.write('        self.add_output(\'Fz_root_right_roll\', val=0.0, desc=\'Vertical force at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'Mx_root_right_roll\', val=0.0, desc=\'Bending moment at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'My_root_right_roll\', val=0.0, desc=\'Torsion moment at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'Mz_root_right_roll\', val=0.0, desc=\'lead-lag moment at the root of the wing\') \n')

                    new_class_file.write('\n')

                elif 'self.add_output(\'Hinge_moment\', val=0.0, desc=\'Hinge moment at maximum deflection\')' in line:
                    # Add the hinge moment output for each spanwise DLM panel position
                    for j in range(n_spanwise_DLM_movable_panels*2):
                        # We need to add the hinge moment for both the left and right wing (hence the *2)
                        # Order is from left tip to right tip
                        new_hinge_moment_line = '        self.add_output(\'Hinge_moment_%s\', val=0.0, desc=\'Hinge moment at maximum deflection for spanwise DLM panel %s\') \n' %(j, j)
                        new_class_file.write(new_hinge_moment_line)

                    new_class_file.write('\n')

                    ## Add outputs for the limit load constraints

                    # Add the monitoring points names to the baseline_params
                    baseline_params['monpnt_name_lst'] = monpnt_name_lst
                    baseline_params['n_monpnt_per_wing'] = self.n_monpnt_per_wing

                    # Add the outputs for the limit load constraints

                    for monpnt in monpnt_name_lst:
                        for load_type in self.load_types:
                            new_monpnt_line = '        self.add_output(\'%s_%s\', val=0.0, desc=\'Monitoring point %s_%s\') \n' %(load_type, monpnt, load_type, monpnt)
                            new_class_file.write(new_monpnt_line)

                    new_class_file.write('\n')

                    ## Add output for left and right root wing loads
                    # Left wing
                    new_class_file.write('        self.add_output(\'Fx_root_left\', val=0.0, desc=\'Fx (fore-aft) left wing root\') \n')
                    new_class_file.write('        self.add_output(\'Fy_root_left\', val=0.0, desc=\'Fy (towards tip) left wing root\') \n')
                    new_class_file.write('        self.add_output(\'Fz_root_left\', val=0.0, desc=\'Vertical force at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'Mx_root_left\', val=0.0, desc=\'Bending moment at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'My_root_left\', val=0.0, desc=\'Torsion moment at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'Mz_root_left\', val=0.0, desc=\'lead-lag moment at the root of the wing\') \n')

                    # Right wing
                    new_class_file.write('        self.add_output(\'Fx_root_right\', val=0.0, desc=\'Fx (fore-aft) right wing root\') \n')
                    new_class_file.write('        self.add_output(\'Fy_root_right\', val=0.0, desc=\'Fy (towards tip) right wing root\') \n')
                    new_class_file.write('        self.add_output(\'Fz_root_right\', val=0.0, desc=\'Vertical force at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'Mx_root_right\', val=0.0, desc=\'Bending moment at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'My_root_right\', val=0.0, desc=\'Torsion moment at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'Mz_root_right\', val=0.0, desc=\'lead-lag moment at the root of the wing\') \n')

                    # Add the delta loads for the right wing root
                    new_class_file.write('        self.add_output(\'delta_Fx_root_right\', val=0.0, desc=\'Delta Fx (fore-aft) right wing root\') \n')
                    new_class_file.write('        self.add_output(\'delta_Fy_root_right\', val=0.0, desc=\'Delta Fy (towards tip) right wing root\') \n')
                    new_class_file.write('        self.add_output(\'delta_Fz_root_right\', val=0.0, desc=\'Delta Vertical force at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'delta_Mx_root_right\', val=0.0, desc=\'Delta Bending moment at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'delta_My_root_right\', val=0.0, desc=\'Delta Torsion moment at the root of the wing\') \n')
                    # NOTE (cleanup): typo 'leFad-lag' in the generated description string is kept as is.
                    new_class_file.write('        self.add_output(\'delta_Mz_root_right\', val=0.0, desc=\'Delta leFad-lag moment at the root of the wing\') \n')
                    new_class_file.write('\n')

                    new_class_file.write('\n')
                    ## Create objective value (used for the optimisation): Summed hinge moment + sum of the right wing root bending moment (Mx_root_right)
                    new_class_file.write('        self.add_output(\'Coupled_objective\', val=0.0, desc=\'Objective value for the optimisation problem\') \n')
                    new_class_file.write('\n')
                    new_class_file.write('        self.add_output(\'Mx_root_right_middle_of_wing\', val=0.0, desc=\'Bending moment at the middle of the right wing\') \n')
                    new_class_file.write('\n')

                elif 'outputs[\'Hinge_moment_roll\'] = hinge_moments[0]' in line:
                    # Update the hinge moment output for each spanwise DLM panel position
                    for j in range(n_spanwise_DLM_movable_panels*2):
                        # We need to add the hinge moment for both the left and right wing (hence the *2)
                        # Order is from left tip to the right tip
                        new_hinge_moment_line = '        outputs[\'Hinge_moment_%s_roll\'] = hinge_moments[%s] \n' %(j, j)
                        new_class_file.write(new_hinge_moment_line)

                    new_class_file.write('\n')

                    new_class_file.write('\n')

                    keys = movable_regions.keys()
                    keys = [*keys][:-2]

                    # Necessary to assign the correct control point to the correct output: idx is used to extract the control point and jdx is used to assign the correct output
                    # idx is reset to 0 when a new region is encountered, as the control points are defined for each region
                    # jdx is increased by 1 every time a new output is added. This is independent of the region
                    idx = 0
                    jdx = 0
                    for key in keys:
                        control_points = movable_regions[key]['control_points']
                        n_control_points = len(control_points)
                        n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                        chordwise_morphing = movable_regions[key]['chordwise_morphing']

                        # idx is reset to 0 when a new region is encountered
                        idx = 0

                        if 'left_roll' in movable_regions[key]['symmetric']:
                            # The region is part of a flaperon region. We need to add an output for the flaperon region
                            # The flap region of the flaperon is the 2nd entry after the aileron region of the flaperon

                            for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                new_flaperon_line = '        outputs[\'Flaperon_%s_HQ\'] = flaperon_constraint_lst_HQ[%i] \n' %(cp_name, jdx)
                                new_class_file.write(new_flaperon_line)
                                jdx += 1

                    ## Add outputs for the limit load constraints
                    for monpnt in monpnt_name_lst:
                        for load_type in self.load_types:
                            new_monpnt_line = '        outputs[\'%s_%s_roll\'] = loads_dict_arbit[\'%s_%s\']/limit_loads[\'%s_%s_max\'] \n' %(load_type, monpnt, load_type, monpnt, load_type, monpnt)
                            new_class_file.write(new_monpnt_line)

                    new_class_file.write('\n')

                    ## Add output for left and right root wing loads
                    # Left wing
                    new_class_file.write('        outputs[\'Fx_root_left_roll\'] = loads_dict_arbit[\'Fx_MP_%i\']/baseline_params[\'Fx_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                    new_class_file.write('        outputs[\'Fy_root_left_roll\'] = loads_dict_arbit[\'Fy_MP_%i\']/baseline_params[\'Fy_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                    new_class_file.write('        outputs[\'Fz_root_left_roll\'] = loads_dict_arbit[\'Fz_MP_%i\']/baseline_params[\'Fz_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                    new_class_file.write('        outputs[\'Mx_root_left_roll\'] = loads_dict_arbit[\'Mx_MP_%i\']/baseline_params[\'Mx_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                    new_class_file.write('        outputs[\'My_root_left_roll\'] = loads_dict_arbit[\'My_MP_%i\']/baseline_params[\'My_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                    new_class_file.write('        outputs[\'Mz_root_left_roll\'] = loads_dict_arbit[\'Mz_MP_%i\']/baseline_params[\'Mz_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))

                    # Right wing
                    new_class_file.write('        outputs[\'Fx_root_right_roll\'] = loads_dict_arbit[\'Fx_MP_%i\']/baseline_params[\'Fx_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'Fy_root_right_roll\'] = loads_dict_arbit[\'Fy_MP_%i\']/baseline_params[\'Fy_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'Fz_root_right_roll\'] = loads_dict_arbit[\'Fz_MP_%i\']/baseline_params[\'Fz_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'Mx_root_right_roll\'] = loads_dict_arbit[\'Mx_MP_%i\']/baseline_params[\'Mx_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'My_root_right_roll\'] = loads_dict_arbit[\'My_MP_%i\']/baseline_params[\'My_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'Mz_root_right_roll\'] = loads_dict_arbit[\'Mz_MP_%i\']/baseline_params[\'Mz_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))

                    new_class_file.write('\n')
                elif 'outputs[\'Hinge_moment\'] = hinge_moments[0]' in line:
                    # Update the hinge moment output for each spanwise DLM panel position
                    for j in range(n_spanwise_DLM_movable_panels*2):
                        # We need to add the hinge moment for both the left and right wing (hence the *2)
                        # Order is from left tip to the right tip
                        new_hinge_moment_line = '        outputs[\'Hinge_moment_%s\'] = hinge_moments[%s] \n' %(j, j)
                        new_class_file.write(new_hinge_moment_line)

                    new_class_file.write('\n')

                    new_class_file.write('\n')

                    # Add the output which is related to the flapperon behaviour (for the constraints the flapperon region is treated as one region) [Only for 6 regions, the sum of the aileron and flap inside the flaperon region needs to be less than the wj_lower and wj_upper]

                    keys = movable_regions.keys()
                    keys = [*keys][:-2]

                    # Necessary to assign the correct control point to the correct output: idx is used to extract the control point and jdx is used to assign the correct output
                    # idx is reset to 0 when a new region is encountered, as the control points are defined for each region
                    # jdx is increased by 1 every time a new output is added. This is independent of the region
                    idx = 0
                    jdx = 0
                    ## MLA constraints
                    for key in keys:
                        control_points = movable_regions[key]['control_points']
                        n_control_points = len(control_points)
                        n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                        chordwise_morphing = movable_regions[key]['chordwise_morphing']

                        # idx is reset to 0 when a new region is encountered
                        idx = 0

                        if 'flaperon_left' in movable_regions[key]['symmetric']:
                            # The region is part of a flaperon region. We need to add an output for the flaperon region
                            # The flap region of the flaperon is the 2nd entry after the aileron region of the flaperon

                            for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                new_flaperon_line = '        outputs[\'Flaperon_%s_MLA\'] = flaperon_constraint_lst_MLA[%i] \n' %(cp_name, jdx)
                                new_class_file.write(new_flaperon_line)
                                jdx += 1

                    ## Add outputs for the limit load constraints
                    for monpnt in monpnt_name_lst:
                        for load_type in self.load_types:
                            new_monpnt_line = '        outputs[\'%s_%s\'] = loads_dict_arbit[\'%s_%s\']/limit_loads[\'%s_%s_max\'] \n' %(load_type, monpnt, load_type, monpnt, load_type, monpnt)
                            new_class_file.write(new_monpnt_line)

                    new_class_file.write('\n')

                    ## Add output for left and right root wing loads. Normalise with the 2.5g pull-up manoeuvre loads
                    # Left wing
                    new_class_file.write('        outputs[\'Fx_root_left\'] = loads_dict_arbit[\'Fx_MP_%i\']/baseline_params[\'Fx_MP_%i_pos_MLA\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                    new_class_file.write('        outputs[\'Fy_root_left\'] = loads_dict_arbit[\'Fy_MP_%i\']/baseline_params[\'Fy_MP_%i_pos_MLA\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                    new_class_file.write('        outputs[\'Fz_root_left\'] = loads_dict_arbit[\'Fz_MP_%i\']/baseline_params[\'Fz_MP_%i_pos_MLA\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                    new_class_file.write('        outputs[\'Mx_root_left\'] = loads_dict_arbit[\'Mx_MP_%i\']/baseline_params[\'Mx_MP_%i_pos_MLA\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                    new_class_file.write('        outputs[\'My_root_left\'] = loads_dict_arbit[\'My_MP_%i\']/baseline_params[\'My_MP_%i_pos_MLA\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                    new_class_file.write('        outputs[\'Mz_root_left\'] = loads_dict_arbit[\'Mz_MP_%i\']/baseline_params[\'Mz_MP_%i_pos_MLA\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))

                    # Right wing
                    new_class_file.write('        outputs[\'Fx_root_right\'] = loads_dict_arbit[\'Fx_MP_%i\']/baseline_params[\'Fx_MP_%i_pos_MLA\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'Fy_root_right\'] = loads_dict_arbit[\'Fy_MP_%i\']/baseline_params[\'Fy_MP_%i_pos_MLA\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'Fz_root_right\'] = loads_dict_arbit[\'Fz_MP_%i\']/baseline_params[\'Fz_MP_%i_pos_MLA\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'Mx_root_right\'] = loads_dict_arbit[\'Mx_MP_%i\']/baseline_params[\'Mx_MP_%i_pos_MLA\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'My_root_right\'] = loads_dict_arbit[\'My_MP_%i\']/baseline_params[\'My_MP_%i_pos_MLA\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'Mz_root_right\'] = loads_dict_arbit[\'Mz_MP_%i\']/baseline_params[\'Mz_MP_%i_pos_MLA\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))

                    ## add delta output for the right wing root loads
                    new_class_file.write('        outputs[\'delta_Fx_root_right\'] = (loads_dict_arbit[\'Fx_MP_%i\'] - baseline_params[\'Fx_MP_%i\'])/baseline_params[\'Fx_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'delta_Fy_root_right\'] = (loads_dict_arbit[\'Fy_MP_%i\'] - baseline_params[\'Fy_MP_%i\'])/baseline_params[\'Fy_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'delta_Fz_root_right\'] = (loads_dict_arbit[\'Fz_MP_%i\'] - baseline_params[\'Fz_MP_%i\'])/baseline_params[\'Fz_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'delta_Mx_root_right\'] = (loads_dict_arbit[\'Mx_MP_%i\'] - baseline_params[\'Mx_MP_%i\'])/baseline_params[\'Mx_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'delta_My_root_right\'] = (loads_dict_arbit[\'My_MP_%i\'] - baseline_params[\'My_MP_%i\'])/baseline_params[\'My_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'delta_Mz_root_right\'] = (loads_dict_arbit[\'Mz_MP_%i\'] - baseline_params[\'Mz_MP_%i\'])/baseline_params[\'Mz_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing, self.n_monpnt_per_wing))

                    new_class_file.write('\n')
                    ## Create objective value (used for the optimisation): Summed hinge moment + sum of the right wing root bending moment (Mx_root_right)
                    new_class_file.write('        outputs[\'Coupled_objective\'] = (1-epsilon)*summed_hinge_moment + epsilon*loads_dict_arbit[\'Mx_MP_%i\']/baseline_params[\'Mx_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))

                else:
                    new_class_file.write(line)

            baseline_class_file.close()
            new_class_file.close()
        except Exception as err:
            print('Error: ', err)
            raise Exception('Error in updating the optimisation class')

        ## Step 5: Read limit loads file

        # Determine the limit loads and reference conditions for the optimisation
        job_name = LK_params['job_name']
        path_output_history = LK_params['path_output_history']

        files = os.listdir(path_output_history)
        if 'limits' + '_' + job_name + '.npy' in files:
            # The limit loads have already been determined
            print('Limit loads file already exists')
            file = np.load(path_output_history + 'limits' + '_' + job_name + '.npy', allow_pickle=True).item()
            limit_loads = file['limit_loads']
            lower_AoA = file['lower_AoA']
            upper_AoA = file['upper_AoA']
            lower_eta = file['lower_eta']
            upper_eta = file['upper_eta']
            reference_conditions = file['reference_conditions']

        else:
            # The limit loads have not been determined yet
            print('Limit loads file does not exist yet')

            # Determine the limit loads for the different load cases. Use the Cruise mach number for the limit loads
            print('Determine limit loads')
            analysis_params['manoeuvre'] = 'stabilizer'  # Alternative: 'pitch'
            limit_loads, lower_AoA, upper_AoA, lower_eta, upper_eta, _ = self.determine_limit_loads(movable_regions, analysis_params, LK_params, baseline_params)

            ## Determine the reference conditions for the optimisation. These are the Cd_ind_clean at 1g level flight and the right_wing_root loads at the manoeuvre load factor (-1g, 2g for HLDs deployed, 2.5g for HLDs retracted)
            # Update the Mach number and Flight level used to calculate the reference conditions. The reference conditions are calculated at the cruise Mach number and cruise flight level
            # Save the original Mach numbers
            load_factor = analysis_params['load_factor']
            Mach_number = analysis_params['Mach_number']
            Altitude_key = analysis_params['Altitude_key']

            # For limit load determination use the cruise conditions
            Mach_number_cruise = analysis_params['Mach_number_cruise']
            Altitude_key_cruise = analysis_params['Altitude_FL_cruise']

            # Update the Mach number and Flight level in the analysis conditions to the the trajectory point conditions for reference condition determination
            analysis_params['Mach_number_cruise'] = Mach_number
            analysis_params['Altitude_FL_cruise'] = Altitude_key

            # Determine reference conditions
            print('Determine reference conditions')
            _, _, _, _, _, reference_conditions = self.determine_limit_loads(movable_regions, analysis_params, LK_params, baseline_params)

            # Save the limit loads, lower and upper AoA and Eta, and the reference conditions
            job_name = LK_params['job_name']
            path_output_history = LK_params['path_output_history']
            # Save the limit loads to a file
            file = {'limit_loads': limit_loads, 'lower_AoA': lower_AoA, 'upper_AoA': upper_AoA, 'lower_eta': lower_eta, 'upper_eta': upper_eta, 'reference_conditions': reference_conditions}
            np.save(path_output_history + 'limits' + '_' + job_name + '.npy', file)

            # Change the Mach number and Flight level back to the original values
            analysis_params['Mach_number_cruise'] = Mach_number_cruise
            analysis_params['Altitude_FL_cruise'] = Altitude_key_cruise
            analysis_params['manoeuvre'] = self.manoeuvre

        # Put the limit loads inside the baseline_params dictionary to be used in the optimisation
        baseline_params['limit_loads'] = limit_loads

        # reference_conditions: array containing the reference loads and induced drag coefficient for all the different load cases analysed to get the limit loads
        try:
            # Determine the load factor for with the optimisation is performed --> This determined the reference conditions for the optimisation (Mx_right_wing_root)
            load_factor = analysis_params['load_factor']

            ## Extract the clean Cd_ind at 1g level flight (baseline case idx = 1) and Mx right root wing at 2.5g (baseline case idx = 2)
            Cd_ind_clean = reference_conditions['Cd_ind'][1]
            if load_factor == 2.5:
                Mx_right_wing_root_clean = reference_conditions['Mx_right_wing_root_lst'][2]
                My_right_wing_root_clean = reference_conditions['My_right_wing_root_lst'][2]
                Mz_right_wing_root_clean = reference_conditions['Mz_right_wing_root_lst'][2]
                Fx_right_wing_root_clean = reference_conditions['Fx_right_wing_root_lst'][2]
                Fy_right_wing_root_clean = reference_conditions['Fy_right_wing_root_lst'][2]
                Fz_right_wing_root_clean = reference_conditions['Fz_right_wing_root_lst'][2]

                Mx_left_wing_root_clean = reference_conditions['Mx_left_wing_root_lst'][2]
                My_left_wing_root_clean = reference_conditions['My_left_wing_root_lst'][2]
                Mz_left_wing_root_clean = reference_conditions['Mz_left_wing_root_lst'][2]
                Fx_left_wing_root_clean = reference_conditions['Fx_left_wing_root_lst'][2]
                Fy_left_wing_root_clean = reference_conditions['Fy_left_wing_root_lst'][2]
                Fz_left_wing_root_clean = reference_conditions['Fz_left_wing_root_lst'][2]
            elif load_factor == -1:
                Mx_right_wing_root_clean = reference_conditions['Mx_right_wing_root_lst'][0]
                My_right_wing_root_clean = reference_conditions['My_right_wing_root_lst'][0]
                Mz_right_wing_root_clean = reference_conditions['Mz_right_wing_root_lst'][0]
                Fx_right_wing_root_clean = reference_conditions['Fx_right_wing_root_lst'][0]
                Fy_right_wing_root_clean = reference_conditions['Fy_right_wing_root_lst'][0]
                Fz_right_wing_root_clean = reference_conditions['Fz_right_wing_root_lst'][0]

                Mx_left_wing_root_clean = reference_conditions['Mx_left_wing_root_lst'][0]
                My_left_wing_root_clean = reference_conditions['My_left_wing_root_lst'][0]
                Mz_left_wing_root_clean = reference_conditions['Mz_left_wing_root_lst'][0]
                Fx_left_wing_root_clean = reference_conditions['Fx_left_wing_root_lst'][0]
                Fy_left_wing_root_clean = reference_conditions['Fy_left_wing_root_lst'][0]
                Fz_left_wing_root_clean = reference_conditions['Fz_left_wing_root_lst'][0]
            elif load_factor == 2:
                Mx_right_wing_root_clean = reference_conditions['Mx_right_wing_root_lst'][3]
                My_right_wing_root_clean = reference_conditions['My_right_wing_root_lst'][3]
                Mz_right_wing_root_clean = reference_conditions['Mz_right_wing_root_lst'][3]
                Fx_right_wing_root_clean = reference_conditions['Fx_right_wing_root_lst'][3]
                Fy_right_wing_root_clean = reference_conditions['Fy_right_wing_root_lst'][3]
                Fz_right_wing_root_clean = reference_conditions['Fz_right_wing_root_lst'][3]

                Mx_left_wing_root_clean = reference_conditions['Mx_left_wing_root_lst'][3]
                My_left_wing_root_clean = reference_conditions['My_left_wing_root_lst'][3]
                Mz_left_wing_root_clean = reference_conditions['Mz_left_wing_root_lst'][3]
                Fx_left_wing_root_clean = reference_conditions['Fx_left_wing_root_lst'][3]
                Fy_left_wing_root_clean = reference_conditions['Fy_left_wing_root_lst'][3]
                Fz_left_wing_root_clean = reference_conditions['Fz_left_wing_root_lst'][3]
            else:
                # Take the 1g case as the reference case
                Mx_right_wing_root_clean = reference_conditions['Mx_right_wing_root_lst'][1]
                My_right_wing_root_clean = reference_conditions['My_right_wing_root_lst'][1]
                Mz_right_wing_root_clean = reference_conditions['Mz_right_wing_root_lst'][1]
                Fx_right_wing_root_clean = reference_conditions['Fx_right_wing_root_lst'][1]
                Fy_right_wing_root_clean = reference_conditions['Fy_right_wing_root_lst'][1]
                Fz_right_wing_root_clean = reference_conditions['Fz_right_wing_root_lst'][1]

                Mx_left_wing_root_clean = reference_conditions['Mx_left_wing_root_lst'][1]
                My_left_wing_root_clean = reference_conditions['My_left_wing_root_lst'][1]
                Mz_left_wing_root_clean = reference_conditions['Mz_left_wing_root_lst'][1]
                Fx_left_wing_root_clean = reference_conditions['Fx_left_wing_root_lst'][1]
                Fy_left_wing_root_clean = reference_conditions['Fy_left_wing_root_lst'][1]
                Fz_left_wing_root_clean = reference_conditions['Fz_left_wing_root_lst'][1]

            baseline_params['Cd_ind_clean'] = Cd_ind_clean

            ## Dependent on set load factor
            # Left wing
            baseline_params['Mx_MP_%i' %(self.n_monpnt_per_wing-1)] = Mx_left_wing_root_clean
            baseline_params['My_MP_%i' %(self.n_monpnt_per_wing-1)] = My_left_wing_root_clean
            baseline_params['Mz_MP_%i' %(self.n_monpnt_per_wing-1)] = Mz_left_wing_root_clean
            baseline_params['Fx_MP_%i' %(self.n_monpnt_per_wing-1)] = Fx_left_wing_root_clean
            baseline_params['Fy_MP_%i' %(self.n_monpnt_per_wing-1)] = Fy_left_wing_root_clean
            baseline_params['Fz_MP_%i' %(self.n_monpnt_per_wing-1)] = Fz_left_wing_root_clean
            # Right wing
            baseline_params['Mx_MP_%i' %self.n_monpnt_per_wing] = Mx_right_wing_root_clean
            baseline_params['My_MP_%i' %self.n_monpnt_per_wing] = My_right_wing_root_clean
            baseline_params['Mz_MP_%i' %self.n_monpnt_per_wing] = Mz_right_wing_root_clean
            baseline_params['Fx_MP_%i' %self.n_monpnt_per_wing] = Fx_right_wing_root_clean
            baseline_params['Fy_MP_%i' %self.n_monpnt_per_wing] = Fy_right_wing_root_clean
            baseline_params['Fz_MP_%i' %self.n_monpnt_per_wing] = Fz_right_wing_root_clean

            ## For Roll (Nz = 1g)
            # Left wing
            # NOTE (cleanup): left-wing reference entries (roll/pos_MLA/neg_MLA) use the RIGHT-wing root loads (symmetry assumed?).
            baseline_params['Mx_MP_%i_roll' %(self.n_monpnt_per_wing-1)] = reference_conditions['Mx_right_wing_root_lst'][1]
            baseline_params['My_MP_%i_roll' %(self.n_monpnt_per_wing-1)] = reference_conditions['My_right_wing_root_lst'][1]
            baseline_params['Mz_MP_%i_roll' %(self.n_monpnt_per_wing-1)] = reference_conditions['Mz_right_wing_root_lst'][1]
            baseline_params['Fx_MP_%i_roll' %(self.n_monpnt_per_wing-1)] = reference_conditions['Fx_right_wing_root_lst'][1]
            baseline_params['Fy_MP_%i_roll' %(self.n_monpnt_per_wing-1)] = reference_conditions['Fy_right_wing_root_lst'][1]
            baseline_params['Fz_MP_%i_roll' %(self.n_monpnt_per_wing-1)] = reference_conditions['Fz_right_wing_root_lst'][1]
            # Right wing
            baseline_params['Mx_MP_%i_roll' %self.n_monpnt_per_wing] = reference_conditions['Mx_right_wing_root_lst'][1]
            baseline_params['My_MP_%i_roll' %self.n_monpnt_per_wing] = reference_conditions['My_right_wing_root_lst'][1]
            baseline_params['Mz_MP_%i_roll' %self.n_monpnt_per_wing] = reference_conditions['Mz_right_wing_root_lst'][1]
            baseline_params['Fx_MP_%i_roll' %self.n_monpnt_per_wing] = reference_conditions['Fx_right_wing_root_lst'][1]
            baseline_params['Fy_MP_%i_roll' %self.n_monpnt_per_wing] = reference_conditions['Fy_right_wing_root_lst'][1]
            baseline_params['Fz_MP_%i_roll' %self.n_monpnt_per_wing] = reference_conditions['Fz_right_wing_root_lst'][1]

            ## For MLA (2.5g pull up manoeuvre)
            # Left wing
            baseline_params['Mx_MP_%i_pos_MLA' %(self.n_monpnt_per_wing-1)] = reference_conditions['Mx_right_wing_root_lst'][2]
            baseline_params['My_MP_%i_pos_MLA' %(self.n_monpnt_per_wing-1)] = reference_conditions['My_right_wing_root_lst'][2]
            baseline_params['Mz_MP_%i_pos_MLA' %(self.n_monpnt_per_wing-1)] = reference_conditions['Mz_right_wing_root_lst'][2]
            baseline_params['Fx_MP_%i_pos_MLA' %(self.n_monpnt_per_wing-1)] = reference_conditions['Fx_right_wing_root_lst'][2]
            baseline_params['Fy_MP_%i_pos_MLA' %(self.n_monpnt_per_wing-1)] = reference_conditions['Fy_right_wing_root_lst'][2]
            baseline_params['Fz_MP_%i_pos_MLA' %(self.n_monpnt_per_wing-1)] = reference_conditions['Fz_right_wing_root_lst'][2]
            # Right wing
            baseline_params['Mx_MP_%i_pos_MLA' %self.n_monpnt_per_wing] = reference_conditions['Mx_right_wing_root_lst'][2]
            baseline_params['My_MP_%i_pos_MLA' %self.n_monpnt_per_wing] = reference_conditions['My_right_wing_root_lst'][2]
            baseline_params['Mz_MP_%i_pos_MLA' %self.n_monpnt_per_wing] = reference_conditions['Mz_right_wing_root_lst'][2]
            baseline_params['Fx_MP_%i_pos_MLA' %self.n_monpnt_per_wing] = reference_conditions['Fx_right_wing_root_lst'][2]
            baseline_params['Fy_MP_%i_pos_MLA' %self.n_monpnt_per_wing] = reference_conditions['Fy_right_wing_root_lst'][2]
            baseline_params['Fz_MP_%i_pos_MLA' %self.n_monpnt_per_wing] = reference_conditions['Fz_right_wing_root_lst'][2]

            ## For MLA (-1g push over manoeuvre)
            # Left wing
            baseline_params['Mx_MP_%i_neg_MLA' %(self.n_monpnt_per_wing-1)] = reference_conditions['Mx_right_wing_root_lst'][0]
            baseline_params['My_MP_%i_neg_MLA' %(self.n_monpnt_per_wing-1)] = reference_conditions['My_right_wing_root_lst'][0]
            baseline_params['Mz_MP_%i_neg_MLA' %(self.n_monpnt_per_wing-1)] = reference_conditions['Mz_right_wing_root_lst'][0]
            baseline_params['Fx_MP_%i_neg_MLA' %(self.n_monpnt_per_wing-1)] = reference_conditions['Fx_right_wing_root_lst'][0]
            baseline_params['Fy_MP_%i_neg_MLA' %(self.n_monpnt_per_wing-1)] = reference_conditions['Fy_right_wing_root_lst'][0]
            baseline_params['Fz_MP_%i_neg_MLA' %(self.n_monpnt_per_wing-1)] = reference_conditions['Fz_right_wing_root_lst'][0]
            # Right wing
            baseline_params['Mx_MP_%i_neg_MLA' %self.n_monpnt_per_wing] = reference_conditions['Mx_right_wing_root_lst'][0]
            baseline_params['My_MP_%i_neg_MLA' %self.n_monpnt_per_wing] = reference_conditions['My_right_wing_root_lst'][0]
            baseline_params['Mz_MP_%i_neg_MLA' %self.n_monpnt_per_wing] = reference_conditions['Mz_right_wing_root_lst'][0]
            baseline_params['Fx_MP_%i_neg_MLA' %self.n_monpnt_per_wing] = reference_conditions['Fx_right_wing_root_lst'][0]
            baseline_params['Fy_MP_%i_neg_MLA' %self.n_monpnt_per_wing] = reference_conditions['Fy_right_wing_root_lst'][0]
            baseline_params['Fz_MP_%i_neg_MLA' %self.n_monpnt_per_wing] = reference_conditions['Fz_right_wing_root_lst'][0]

        except Exception as err:
            print('Error: ', err)
            raise Exception('Error in extracting the clean Cd_ind and Mx_right_wing_root_clean')

        # Generate the initial guess for the control points
        # Creates a dictionary where the initial guess is zero for all the control points
        CP_initial_guess_dict = self.generate_CP_initial_guess(movable_regions, LK_params)

        ## Update the downwash limits for the movable regions using the HQ results
        # Save the upper and lower limits in the self. variables (to be used in the MLA optimisation)
        self.wj_lower_dict = {}
        self.wj_upper_dict = {}

        # Step 6: Create a new script containing the optimisation problem
        try:
            lines_to_write = []
            lines_to_write.append('# Import necesarry packages and functions \n')
            lines_to_write.append('import numpy as np \n')
            lines_to_write.append('import openmdao.api as om \n')

            lines_to_write.append('# To copy results \n')
            lines_to_write.append('from loadskernel.Movable_Parameterisation.openMDAO_scripts.Create_LK_model import copy_results \n')

            lines_to_write.append('# Import the new class file. The new class file is generated in the class folder which is located inside the optimisation script folder \n')
            lines_to_write.append('import sys \n')
            lines_to_write.append('sys.path.append(\'%s\') \n' %self.path_output_new_baseline_class)

            # Import the new class file. The new class file is generated in the class folder which is located inside the optimisation script folder
            lines_to_write.append('from %s import LoadsKernel_steady_arbitrary_movable \n' %new_class_file_name)

            path_output_optimisation_prob = self.path_input
            optimisation_information_filename = 'Opt_info_%s' %self.job_name
            optimisation_information_file = path_output_optimisation_prob + optimisation_information_filename + '.npy'
            lines_to_write.append('# Load optimisation information \n')
            lines_to_write.append('optimisation_information = np.load(\'%s\', allow_pickle = True).item() \n' %optimisation_information_file)

            lines_to_write.append('optimiser_driver = optimisation_information[\'optimiser_driver\'] \n')
            lines_to_write.append('optimiser_name = optimisation_information[\'optimiser_name\'] \n')
            lines_to_write.append('objective = optimisation_information[\'objective\'] \n')
            lines_to_write.append('job_name = optimisation_information[\'job_name\'] \n')
            lines_to_write.append('problem_name = optimisation_information[\'problem_name\'] \n')
            lines_to_write.append('lower_downwash = optimisation_information[\'lower_downwash\'] \n')
            lines_to_write.append('upper_downwash = optimisation_information[\'upper_downwash\'] \n')
            lines_to_write.append('wj_lower_dict = optimisation_information[\'wj_lower_dict\'] \n')
            lines_to_write.append('wj_upper_dict = optimisation_information[\'wj_upper_dict\'] \n')
            lines_to_write.append('lower_AoA = optimisation_information[\'lower_AoA\'] \n')
            lines_to_write.append('upper_AoA = optimisation_information[\'upper_AoA\'] \n')
            lines_to_write.append('lower_eta = optimisation_information[\'lower_eta\'] \n')
            lines_to_write.append('upper_eta = optimisation_information[\'upper_eta\'] \n')
            lines_to_write.append('limit_loads = optimisation_information[\'limit_loads\'] \n')
            lines_to_write.append('lower_hinge_moment = optimisation_information[\'lower_hinge_moment\'] \n')
            lines_to_write.append('upper_hinge_moment = optimisation_information[\'upper_hinge_moment\'] \n')
            lines_to_write.append('analysis_params = optimisation_information[\'analysis_params\'] \n')
            lines_to_write.append('LK_params = optimisation_information[\'LK_params\'] \n')
            lines_to_write.append('baseline_params = optimisation_information[\'baseline_params\'] \n')
            lines_to_write.append('movable_regions = optimisation_information[\'movable_regions_roll\'] \n')
            lines_to_write.append('alpha_lower = optimisation_information[\'alpha_lower\'] \n')
            lines_to_write.append('alpha_upper = optimisation_information[\'alpha_upper\'] \n')
            lines_to_write.append('beta_upper = optimisation_information[\'beta_upper\'] \n')
            lines_to_write.append('wj_lower = optimisation_information[\'wj_lower\'] \n')
            lines_to_write.append('wj_upper_flap = optimisation_information[\'wj_upper_flap\'] \n')
            lines_to_write.append('wj_upper = optimisation_information[\'wj_upper\'] \n')
            lines_to_write.append('lower_stabiliser = optimisation_information[\'lower_stabiliser\'] \n')
            lines_to_write.append('upper_stabiliser = optimisation_information[\'upper_stabiliser\'] \n')

            lines_to_write.append('# Optimisation function \n')

            lines_to_write.append('# Extract necessary properties  \n')
            lines_to_write.append('path_output_history = LK_params[\'path_output_history\']  \n')
            lines_to_write.append('#Create the optimisation problem/loop \n')
            lines_to_write.append('# Create a new optimisation problem \n')
            lines_to_write.append('prob = om.Problem(name = problem_name) \n')

            lines_to_write.append('# Add subsystem \n')

            lines_to_write.append('# Promote all inputs and outputs \n')
            lines_to_write.append('promotes_input_lst = [\'*\'] \n')
            lines_to_write.append('promotes_output_lst = [\'*\'] \n')

            lines_to_write.append('# Look into what promotes_input does inside add_subsystem \n')
            lines_to_write.append('prob.model.add_subsystem(\'loads_kernel\', LoadsKernel_steady_arbitrary_movable(analysis_params=analysis_params, LK_params=LK_params, baseline_params=baseline_params, movable_regions=movable_regions, num_par_fd=%i), promotes_inputs=promotes_input_lst, promotes_outputs=promotes_output_lst); \n' %self.num_par_fd)

            lines_to_write.append('#### Define the driver and optimization problem \n')

            lines_to_write.append('# Optimiser properties \n')
            lines_to_write.append('if optimiser_driver == \'pyOptSparse\': #optimiser_name == \'IPOPT\':  \n')
            lines_to_write.append('    prob.driver = om.pyOptSparseDriver() \n')
            lines_to_write.append('    prob.driver.options[\'optimizer\'] = optimiser_name \n')
            lines_to_write.append('    prob.driver.options[\'gradient_method\'] = \'openmdao\' #\'pyopt_fd\'  \n')
            lines_to_write.append('    prob.driver.options[\'hotstart_file\'] = path_output_history+"opt_hist_%s.out" %problem_name  \n')
            lines_to_write.append('    prob.driver.options[\'hist_file\'] = path_output_history+"opt_hist_%s.out" %problem_name  \n')

            lines_to_write.append('elif optimiser_driver ==  \'Scipy\': # optimiser_name == \'SLSQP\':  \n')
            lines_to_write.append('    prob.driver = om.ScipyOptimizeDriver() \n')
            lines_to_write.append('    prob.driver.options[\'optimizer\'] = optimiser_name \n')
            lines_to_write.append('    prob.driver.options[\'tol\'] = 1e-8 \n')

            lines_to_write.append('elif optimiser_driver in [\'DoE\', \'DOE\', \'doe\']: \n') #== \'DoE\':  \n')
            lines_to_write.append('    prob.driver = om.DOEDriver(om.UniformGenerator(num_samples=1000)) \n')

            lines_to_write.append('# Recording options \n')
            lines_to_write.append('prob.driver.recording_options[\'includes\'] = [\'*\']  \n')
            lines_to_write.append('prob.driver.recording_options[\'record_objectives\'] = True  \n')
            lines_to_write.append('prob.driver.recording_options[\'record_constraints\'] = True  \n')
            lines_to_write.append('prob.driver.recording_options[\'record_desvars\'] = True  \n')
            lines_to_write.append('prob.driver.recording_options[\'record_inputs\'] = True  \n')
            lines_to_write.append('prob.driver.recording_options[\'record_outputs\'] = True  \n')
            lines_to_write.append('prob.driver.recording_options[\'record_residuals\'] = True  \n')

            lines_to_write.append('prob.driver.add_recorder(om.SqliteRecorder(path_output_history+"cases_%s.sql" %(problem_name)))  \n')

            lines_to_write.append('## Define the design variables and their constraints  \n')

            lines_to_write.append('# Lower and upper bounds of the design variables  \n')
            lines_to_write.append('# lower_downwash: lower bound of design variable  \n')
            lines_to_write.append('# upper_downwash: upper bund of design variable  \n')

            lines_to_write.append('# Add downwash constraint  \n')
            lines_to_write.append('# wj_lower: lower constraint value on design variable \n')
            lines_to_write.append('# wj_upper: upper constraint value n design variable  \n')

            lines_to_write.append('# Add design variables and constraints  \n')
            lines_to_write.append('# The number of design variables and constraints is dependent on the user input (n_spanwise_positions * n_chordwise_positions * n_regions) and dependent on the symmetry of the problem  \n')
            lines_to_write.append('# Also it depends if the region is rigid or not  \n')

            keys = movable_regions.keys()
            keys = [*keys][:-2]
            region_number = 0
            for key in keys:
                # Get control points
                control_points = movable_regions[key]['control_points']
                n_control_points = len(control_points)
                n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                chordwise_morphing = movable_regions[key]['chordwise_morphing']

                if region_number == 0 and 'flap' in movable_regions[key]['symmetric']:
                    # Add design variables and constraints on design variables in first region
                    jdx = 0
                    for i in range(n_control_points):
                        # Add design variable

                        if chordwise_morphing:
                            # Add constraint on design variable (only to CPs which cannot move)
                            # NOTE (cleanup): both branches of this constrained_cps test write identical bounds in some places.
                            if i in self.constrained_cps and len(self.constrained_cps) > 0:
                                lines_to_write.append('prob.model.add_design_var(\'%s_HQ\', lower=0, upper=beta_upper) \n' %(control_points[i]))
                                lines_to_write.append('prob.model.add_design_var(\'%s_MLA\', lower=0, upper=beta_upper) \n' %(control_points[i]))
                            else:
                                lines_to_write.append('prob.model.add_design_var(\'%s_HQ\', lower=0, upper=beta_upper) \n' %(control_points[i]))
                                lines_to_write.append('prob.model.add_design_var(\'%s_MLA\', lower=0, upper=beta_upper) \n' %(control_points[i]))

                        else:

                            if (i+1)%n_chordwise_positions == 0:
                                ## In case of using the same chordwise values for the same spanwise position

                                # Add constraint on design variable (only to CPs which cannot move) --> During MLA, the constrainted CPs can only move downwards --> Have flap like behaviour
                                if jdx in self.constrained_cps and len(self.constrained_cps) > 0:
                                    lines_to_write.append('prob.model.add_design_var(\'%s_HQ\', lower=0, upper=beta_upper) \n' %(control_points[jdx]))
                                    lines_to_write.append('prob.model.add_design_var(\'%s_MLA\', lower=0, upper=beta_upper) \n' %(control_points[jdx]))
                                else:
                                    lines_to_write.append('prob.model.add_design_var(\'%s_HQ\', lower=0, upper=beta_upper) \n' %(control_points[jdx]))
                                    lines_to_write.append('prob.model.add_design_var(\'%s_MLA\', lower=0, upper=beta_upper) \n' %(control_points[jdx]))

                                jdx += 1

                        region_number += 1 # Update region number such that in the next loop the symmetry is checked
                else:
                    # NOTE (cleanup): previous region found from the last character of the key; breaks for >= 10 regions.
                    prev_key = keys[int(key[-1]) - 1]

                    if (movable_regions[key]['symmetric'] == movable_regions[prev_key]['symmetric']):
                        # The region is symmetric to a previously defined region, no need to update the control points
                        pass
                    elif 'flaperon_right' in movable_regions[key]['symmetric'] and 'flaperon_left' in movable_regions[prev_key]['symmetric']:
                        # The region is the flap component of the flaperon. The control points are symmetric and hence, we do not need to update the control points
                        pass

                    elif 'right_roll' in movable_regions[key]['symmetric'] and 'left_roll' in movable_regions[prev_key]['symmetric'] and self.anti_symmetric_roll:
                        # The aileron component of the flaperon region. The control points are anti-symmetric and hence, we do not need to update the control points
                        pass

                    else:
                        for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                            if cp_index in self.constrained_cps and len(self.constrained_cps) > 0:
                                lines_to_write.append('prob.model.add_design_var(\'%s_HQ\', lower=0, upper=beta_upper) \n' %(cp_name))
                                lines_to_write.append('prob.model.add_design_var(\'%s_MLA\', lower=0, upper=beta_upper) \n' %(cp_name))
                            else:
                                lines_to_write.append('prob.model.add_design_var(\'%s_HQ\', lower=alpha_lower, upper=alpha_upper) \n' %(cp_name))
                                lines_to_write.append('prob.model.add_design_var(\'%s_MLA\', lower=alpha_lower, upper=alpha_upper) \n' %(cp_name))

            lines_to_write.append('# Add constraints based on analysis outputs  \n')
            # Add constraints on the design variables (downwash values in flaperon region)
            keys = movable_regions.keys()
            keys = [*keys][:-2]
            region_number = 0
            for key in keys:
                control_points = movable_regions[key]['control_points']
                n_control_points = len(control_points)
                n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                chordwise_morphing = movable_regions[key]['chordwise_morphing']

                # NOTE (cleanup): previous region found from the last character of the key; breaks for >= 10 regions.
                prev_key = keys[int(key[-1]) - 1]
                if 'flaperon_left' in movable_regions[key]['symmetric']:

                    # The region is part of a flaperon region. We need to add a constraint on the sum of the aileron and flap inside the flaperon region

                    # Add constraint on the sum of the aileron and flap inside the flaperon region
                    for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                        lines_to_write.append('prob.model.add_constraint(\'Flaperon_%s_MLA\', lower=wj_lower, upper=wj_upper) \n' %cp_name)

            load_constraints_lst = []
            for monpnt in monpnt_name_lst:
                # Run through all the monitoring points
                for load_type in self.load_types:
                    # Run through all the different load types (Fx, Fy, Fz, Mx, My, Mz)
                    lines_to_write.append('prob.model.add_constraint(\'%s_%s\', lower=limit_loads[\'%s_%s_min\']/limit_loads[\'%s_%s_max\'], upper=limit_loads[\'%s_%s_max\']/limit_loads[\'%s_%s_max\'])  \n' %(load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt))
                    load_constraints_lst.append('%s_%s' %(load_type, monpnt))

            for monpnt in monpnt_name_lst:
                # Run through all the monitoring points
                for load_type in self.load_types:
                    # Run through all the different load types (Fx, Fy, Fz, Mx, My, Mz)
                    lines_to_write.append('prob.model.add_constraint(\'%s_%s_roll\', lower=limit_loads[\'%s_%s_min\']/limit_loads[\'%s_%s_max\'], upper=limit_loads[\'%s_%s_max\']/limit_loads[\'%s_%s_max\'])  \n' %(load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt))
                    load_constraints_lst.append('%s_%s_roll' %(load_type, monpnt))

            lines_to_write.append('prob.model.add_constraint(\'aileron_downwash_roll\', lower=0.1, upper=upper_downwash)  \n' )

            lines_to_write.append('prob.model.add_constraint(\'AoA_roll\', lower=lower_AoA, upper=upper_AoA)  \n')
            lines_to_write.append('prob.model.add_constraint(\'command_eta_roll\', lower=lower_eta, upper=upper_eta) # Elevator deflection angle \n')
            lines_to_write.append('prob.model.add_constraint(\'stabiliser_roll\', lower=lower_stabiliser, upper=upper_stabiliser)  \n')

            lines_to_write.append('prob.model.add_constraint(\'AoA_MLA\', lower=lower_AoA, upper=upper_AoA)  \n')
            lines_to_write.append('prob.model.add_constraint(\'command_eta_MLA\', lower=lower_eta, upper=upper_eta) # Elevator deflection angle \n')
            lines_to_write.append('prob.model.add_constraint(\'stabiliser_MLA\', lower=lower_stabiliser, upper=upper_stabiliser)  \n')

            if max_hinge_moment is not None:
                ## Add constraints on the total hinge moment
                lines_to_write.append('# Add constraints on the total hinge moment of MLA component only (\'summed_hinge_moment\')  \n')
                lines_to_write.append('prob.model.add_constraint(\'summed_hinge_moment\', equals=%.2f*%.2f)  \n' %(epsilon, max_hinge_moment))

            lines_to_write.append('# Specify Objective  \n')
            lines_to_write.append('print(objective)  \n')
            lines_to_write.append('prob.model.add_objective(objective)  \n')

            lines_to_write.append('# Call setup  \n')
            lines_to_write.append('prob.setup()  \n')

            lines_to_write.append('# Set initial guess. Using initial guesses in list in script used to generate this .py script \n')
            keys = movable_regions.keys()
            keys = [*keys][:-2]
            region_number = 0
            for key in keys:
                # Get control points
                control_points = movable_regions[key]['control_points']
                n_control_points = len(control_points)
                chordwise_morphing = movable_regions[key]['chordwise_morphing']
                n_chordwise_positions = movable_regions[key]['n_chordwise_positions']

                if region_number == 0 and 'flap' in movable_regions[key]['symmetric']:
                    # Add initial guess in first region
                    for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                        lines_to_write.append('prob.set_val(\'%s_HQ\', %f) \n' %(cp_name, 0))
                        lines_to_write.append('prob.set_val(\'%s_MLA\', %f) \n' %(cp_name, 0))

                    region_number += 1 # Update region number such that in the next loop the symmetry is checked
                else:
                    # NOTE (cleanup): previous region found from the last character of the key; breaks for >= 10 regions.
                    prev_key = keys[int(key[-1]) - 1]
                    if (movable_regions[key]['symmetric'] == movable_regions[prev_key]['symmetric']):
                        # The region is symmetric to a previously defined region, no need to update the control points
                        pass
                    elif 'flaperon_right' in movable_regions[key]['symmetric'] and 'flaperon_left' in movable_regions[prev_key]['symmetric']:
                        # The region is the flap component of the flaperon. The control points are symmetric and hence, we do not need to update the control points
                        pass

                    elif 'right_roll' in movable_regions[key]['symmetric'] and 'left_roll' in movable_regions[prev_key]['symmetric'] and self.anti_symmetric_roll:
                        # The aileron component of the flaperon region. The control points are anti-symmetric and hence, we do not need to update the control points
                        pass

                    else:
                        # Add design variables and constraints on design variables in the next region (when no symmetry is present)
                        jdx = 0
                        for i in range(n_control_points):
                            if chordwise_morphing:
                                ## When using different chordwise values for the same spanwise position

                                if i < n_chordwise_positions*3: # Only for the first 3 spanwise positions, apply the initial guess
                                    lines_to_write.append('prob.set_val(\'%s_HQ\', %f) \n' %(control_points[i], self.cp_initial))
                                    lines_to_write.append('prob.set_val(\'%s_MLA\', %f) \n' %(control_points[i], 0.0))
                                else:
                                    lines_to_write.append('prob.set_val(\'%s_HQ\', %f) \n' %(control_points[i], 0.0))
                                    lines_to_write.append('prob.set_val(\'%s_MLA\', %f) \n' %(control_points[i], 0.0))

                            else:

                                if (i+1)%n_chordwise_positions == 0:
                                    ## In case of using the same chordwise values for the same spanwise position
                                    if jdx < 3:
                                        lines_to_write.append('prob.set_val(\'%s_HQ\', %f) \n' %(control_points[jdx], self.cp_initial))
                                        lines_to_write.append('prob.set_val(\'%s_MLA\', %f) \n' %(control_points[jdx], 0.0))
                                    else:
                                        lines_to_write.append('prob.set_val(\'%s_HQ\', %f) \n' %(control_points[jdx], 0.0))
                                        lines_to_write.append('prob.set_val(\'%s_MLA\', %f) \n' %(control_points[jdx], 0.0))
                                    jdx += 1
                                    # The jdx is updated when the number of chordwise positions is reached

            lines_to_write.append('print(\'Run Optimisation\') \n')
            lines_to_write.append('# Run the optimisation  \n')

            lines_to_write.append('try:  \n')
            lines_to_write.append('    fail = prob.run_driver() \n')
            lines_to_write.append('    # Reset all optimisation properties and allow for new optimisation \n')
            lines_to_write.append('    prob.cleanup() \n')

            lines_to_write.append('except Exception as e:  \n')
            lines_to_write.append('    print(job_name, \': Error in running optimisation: \', e)  \n')
            lines_to_write.append('    raise Exception(\'Error in running optimisation\')  \n')

            # Write new class used for the optimisation
            path_output_optimisation_prob = self.path_output_new_baseline_class
            new_file_name = 'Optimise_%s' %self.job_name
            run_optimisation_script = path_output_optimisation_prob + new_file_name + '.py'
            new_optimisation_file = open(run_optimisation_script, 'w')

            for line in lines_to_write:
                new_optimisation_file.writelines(line)

            new_optimisation_file.close()

            print('Optimisation problem created')
        except Exception as e:
            print('Error in creating optimisation problem: ', e)
            raise ValueError('Error in creating optimisation problem')

        optimisation_information = {
            'optimiser_driver': self.optimiser_driver,
            'optimiser_name': self.optimiser_name,
            'objective': self.objective,
            'job_name': self.job_name,
            'problem_name': self.problem_name,
            'lower_downwash': self.lower_downwash,
            'upper_downwash': self.upper_downwash,
            'wj_lower_dict': self.wj_lower_dict,
            'wj_upper_dict': self.wj_upper_dict,
            'lower_AoA': lower_AoA,
            'upper_AoA': upper_AoA,
            'lower_eta': lower_eta,
            'upper_eta': upper_eta,
            'limit_loads': limit_loads,
            'lower_hinge_moment': self.lower_hinge_moment,
            'upper_hinge_moment': self.upper_hinge_moment,
            'analysis_params': analysis_params,
            'LK_params': LK_params,
            'baseline_params': baseline_params,
            'movable_regions_roll': movable_regions,
            'alpha_lower': self.alpha_lower,
            'alpha_upper': self.alpha_upper,
            'beta_upper': self.beta_upper,
            'wj_lower': self.wj_lower,
            'wj_upper_flap': self.wj_upper_flap,
            'wj_upper': self.wj_upper,
            'lower_stabiliser': -1*self.stabiliser_upper_limit,
            'upper_stabiliser': self.stabiliser_upper_limit
        }

        # save optimisation_information
        path_output_optimisation_prob = self.path_input
        optimisation_information_filename = 'Opt_info_%s' %self.job_name
        optimisation_information_file = path_output_optimisation_prob + optimisation_information_filename + '.npy'
        np.save(optimisation_information_file, optimisation_information)


    @staticmethod
    def _HQ_MLA_template(load_cases, use_nastran):
        """Return the default OpenMDAO template class file for ``HQ_MLA_optimisation``.

        Parameters
        ----------
        load_cases : tuple of str
            Load cases of the optimisation (see ``HQ_MLA_optimisation``).
        use_nastran : bool
            True for the NASTRAN (MONPNT3) templates.

        Returns
        -------
        str
            File name of the template in ``self.path_output_baseline_class`` (the file that the
            former variant with the same settings used).
        """
        if not use_nastran:
            return 'loadskernel_HQ_MLA_multiple_HQ_conditions_arbitrary_movable_baseline_parallel.py'
        if 'GLA' in load_cases:
            return 'loadskernel_HQ_MLA_GLA_multiple_HQ_conditions_NASTRAN_arbitrary_movable_baseline.py'
        if 'HQ_approach' not in load_cases:
            return 'loadskernel_HQ_MLA_cruise_HQ_conditions_NASTRAN_arbitrary_movable_baseline.py'
        if 'MLA_pushover' in load_cases:
            return 'loadskernel_HQ_MLA_multiple_HQ_conditions_NASTRAN_arbitrary_movable_baseline.py'
        return 'loadskernel_HQ_MLA_multiple_HQ_conditions_NASTRAN_arbitrary_movable_baseline_parallel.py'

    def HQ_MLA_optimisation(self, epsilon, max_hinge_moment=None, load_cases=('HQ_approach', 'HQ_cruise', 'MLA'),
                            use_nastran=False, template=None):
        """Set up a combined HQ + MLA (+ push-over / GLA) optimisation and generate its scripts.

        Merge of the five former methods ``HQ_MLA_opt_multiple_HQ_conditions_parallel``,
        ``HQ_MLA_opt_NASTRAN_multiple_HQ_conditions_parallel``,
        ``HQ_MLA_opt_NASTRAN_multiple_HQ_conditions``, ``HQ_MLA_opt_NASTRAN_cruise_HQ_conditions`` and
        ``HQ_MLA_GLA_opt_NASTRAN_multiple_HQ_conditions`` (these names still exist as thin wrappers).
        The HQ control points (``<cp>_HQ``) are shared by all HQ flight points.

        Main steps (the same for all settings; what is generated in each step depends on the flags):

        1. Build ``analysis_params`` / ``LK_params`` and create one steady Loads Kernel model per
           load case (``<job>_HQ_approach``, ``<job>_HQ_cruise``, ``<job>_MLA``, plus
           ``<job>_MLA_pushover`` or the unsteady ``<job>_GLA`` model).
        2. Collect ``baseline_params`` (downwash limits, objective, epsilon goals).
        3. Create the movable regions and add the HTP leading-edge position.
        4. Copy the OpenMDAO template class ``template`` to
           ``self.path_output_new_baseline_class + self.job_name + '.py'`` and insert the generated
           inputs (one per control point), flaperon-constraint outputs, hinge-moment outputs and
           monitoring-point load outputs (with ``use_nastran`` also the MONPNT3 outputs) at the
           marker lines.
        5. Load (or compute and save as ``limits_<job_name>.npy``) the limit loads, AoA / elevator
           limits and reference conditions.
        6. Generate the OpenMDAO driver script ``Optimise_<job_name>.py`` and save
           ``Opt_info_<job_name>.npy`` (in ``self.path_input``).

        The code inside the method is selected with the local flags ``has_approach``,
        ``has_pushover``, ``has_GLA`` (derived from ``load_cases``), ``use_nastran`` and
        ``parallel`` (True for a ``*_parallel.py`` template: the generated script then uses
        ``num_par_fd`` parallel finite differences with one model per process). Mirrored regions,
        including ``flap_LE`` / ``flaperon_LE`` pairs, share their design variables.

        Known remaining difference: without ``'HQ_approach'`` (former cruise variant) the
        initial guess uses ``self.cp_initial`` with an inverted position test for flaperon regions
        (kept on purpose, see the NOTE in the code); with ``'HQ_approach'`` all initial guesses
        are 0.

        Side effects: sets ``self.multiple_models_steady``, ``self.multiple_models_unsteady``,
        ``self.unsteady_model``, ``self.objective`` (becomes 'Objective_output' for 'MLA' /
        'Cruise_perf'), ``self.wj_lower_dict`` / ``self.wj_upper_dict`` and temporarily changes
        ``self.job_name`` (reset to the global job name); writes the files listed above.

        Parameters
        ----------
        epsilon : float
            Epsilon-constraint value of the multi-objective problem (``Mx_right_wing_root_goal``
            for objective 'MLA', ``Cd_ind_goal`` for 'Cruise_perf'); also stored in
            ``baseline_params['epsilon']``.
        max_hinge_moment : float or None, optional
            If given, the summed hinge moment is constrained to ``epsilon * max_hinge_moment``.
        load_cases : tuple of str, optional
            Load cases of the optimisation. Supported combinations (= the former variants):

            * ``('HQ_approach', 'HQ_cruise', 'MLA')`` (default),
            * ``('HQ_approach', 'HQ_cruise', 'MLA', 'MLA_pushover')`` (requires ``use_nastran``),
            * ``('HQ_approach', 'HQ_cruise', 'MLA', 'GLA')`` (requires ``use_nastran``),
            * ``('HQ_cruise', 'MLA')`` (requires ``use_nastran``).

            Only the presence of ``'HQ_approach'``, ``'MLA_pushover'`` and ``'GLA'`` is used.
        use_nastran : bool, optional
            True: NASTRAN version (MONPNT3 monitoring-point outputs, NASTRAN templates). Default False.
        template : str or None, optional
            File name of the OpenMDAO template class in ``self.path_output_baseline_class``.
            None (default): chosen by ``_HQ_MLA_template(load_cases, use_nastran)``.

        Returns
        -------
        None
            The optimisation is NOT run here; the generated ``Optimise_<job_name>.py`` script must
            be run separately.
        """
        load_cases = tuple(load_cases)
        if template is None:
            template = self._HQ_MLA_template(load_cases, use_nastran)
        # Flags selecting the generated code (see docstring)
        has_approach = 'HQ_approach' in load_cases
        has_pushover = 'MLA_pushover' in load_cases
        has_GLA = 'GLA' in load_cases
        parallel = template.endswith('_parallel.py')


        # LoadsKernel run settings (i.e., which parts of the code to run)
        # During the optimisation only main is run
        pre=False
        main=True
        post=False
        test=False

        ## Dictionaries containing all analysis and LoadsKernel settings
        analysis_params = {
                        'n_spanwise_panels': self.n_spanwise_panels,
                        'n_chordwise_panels': self.n_chordwise_panels,
                        'manoeuvre': self.manoeuvre,
                        'load_factor': self.load_factor,
                        'load_factor_MLA': self.load_factor_MLA,
                        'Mach_number': self.Mach_number,
                        'Mach_number_analysis': self.Mach_number,
                        'Mach_number_cruise': self.Mach_number_cruise,
                        'Mach_number_approach': self.Mach_number_approach,
                        'Altitude_key': self.Altitude_key,
                        'Altitude_key_analysis': self.Altitude_key,
                        'Altitude_FL_cruise': self.altitude_FL_cruise,
                        'Altitude_key_approach': self.Altitude_key_approach,
                        'Mass_key': self.Mass_key,
                        'roll_rate': self.roll_rate,
                        'pitch_rate': self.pitch_rate,
                        'yaw_rate': self.yaw_rate,
                        'roll_acceleration': self.roll_acceleration,
                        'pitch_acceleration': self.pitch_acceleration,
                        'yaw_acceleration': self.yaw_acceleration,
                        'dynamic_downwash_key': self.dynamic_downwash_key,
                        'avail_control_points': self.avail_control_points,
                        'n_wing_panels': self.n_wing_panels,
                        }

        LK_params = {'job_name': self.job_name,
                     'job_name_global': self.job_name,
                    'path_input': self.path_input,
                    'path_output': self.path_output,
                    'path_input_JCL': self.path_input_JCL,
                    'num_par_fd': self.num_par_fd,
                    'pre': pre,
                    'main': main,
                    'post': post,
                    'test': test,
                    'path_output_history': self.path_output_history,
                    'path_destination': self.path_destination,
                    'reports_folder': self.reports_folder,
                    'destination_folder': self.destination_folder,
                    'job_name_report': self.job_name,
                    'path_output_baseline_class': self.path_output_baseline_class,
                    'path_output_new_baseline_class': self.path_output_new_baseline_class,
                    'Ma_analysis': self.Mach_number,
                    # For passing of the unsteady and steady job names after creation of models
                    'job_name_unsteady': self.job_name_unsteady,
                    'job_name_steady': self.job_name_steady}

        # ----------- Start of analysis procedure -----------

        print('Start model creation')
        if parallel:
            ## Step 1: Create the model (by running pre=True in LoadsKernel)

            # For determining number of models for parallel finite difference
            self.multiple_models_steady = True
        else:
            ## Step 1: Create the model (by running pre=True in LoadsKernel)

            # For determining number of models for parallel finite difference
            self.multiple_models_steady = False
        self.multiple_models_unsteady = False

        # Only create steady model
        self.unsteady_model = False
        if has_approach:

            ## Create HQ approach model
            self.job_name = LK_params['job_name_global'] + '_HQ_approach'
            self.create_model()

        ## Create HQ cruise model
        self.job_name = LK_params['job_name_global'] + '_HQ_cruise'
        self.create_model()

        ## Create MLA model
        self.job_name = LK_params['job_name_global'] + '_MLA'
        self.create_model()
        if has_pushover:

            ## Create MLA model pushover
            self.job_name = LK_params['job_name_global'] + '_MLA_pushover'
            self.create_model()

        LK_params['job_name'] = self.job_name
        if has_GLA:

            # Create GLA model
            self.unsteady_model = True
            self.job_name = LK_params['job_name_global'] + '_GLA'
            self.create_model()

        print('Model created')

        ## Step 2: Collect baseline parameters
        baseline_params = {}
        baseline_params['wj_upper'] = self.wj_upper
        baseline_params['wj_lower'] = self.wj_lower
        baseline_params['wj_upper_flap'] = self.wj_upper_flap
        if has_pushover:
            baseline_params['wj_lower_flap'] = self.wj_lower_flap
        baseline_params['HQ'] = self.HQ_MLA_question # Specify that the MLA analysis is being run
        baseline_params['optimisation_objective'] = self.objective
        baseline_params['hinge_moment_scaling_factor'] = self.hinge_moment_scaling_factor

        # Save epsilon inside the baseline_params
        baseline_params['epsilon'] = epsilon

        # Save optimisation objective inside the baseline_params
        baseline_params['optimisation_objective'] = self.objective

        # Multi-objective optimisation ('MLA' / 'Cruise_perf'): the objective output is 'Objective_output' and
        # epsilon is the constraint value (fraction of the baseline value) for the other objective.
        # For MLA we want epsilon to be 1 or smaller, and for cruise performance 1 or larger.
        # Otherwise (single-objective optimisation) self.objective is used as it is.
        if baseline_params['optimisation_objective'] == 'MLA' or baseline_params['optimisation_objective'] == 'Cruise_perf':
            self.objective = 'Objective_output'
            if baseline_params['optimisation_objective'] == 'MLA':
                baseline_params['Mx_right_wing_root_goal'] = epsilon
            elif baseline_params['optimisation_objective'] == 'Cruise_perf':
                baseline_params['Cd_ind_goal'] = epsilon

        print('Baseline parameters found')

        ## Step 3: Create the movable regions
        # Extract the model properties
        model_props = get_model_props(self.job_name, self.path_output, self.n_spanwise_panels, self.n_chordwise_panels, self.n_spanwise_panels_VTP, self.n_chordwise_panels_VTP, self.n_spanwise_panels_HTP, self.n_chordwise_panels_HTP, self.n_spanwise_panels_outboard, self.n_chordwise_panels_outboard, self.n_spanwise_panels_inboard, self.n_chordwise_panels_inboard)
        model_props['arbit_wing'] = self.arbit_wing
        analysis_params['model_props'] = model_props
        print('Model properties extracted')

        if self.split_movables:
            # The movable regions have been split into separate movable regions at specified span fractions

            start_pos = self.start_pos_MLA
            stop_pos = self.stop_pos_MLA

            movable_type = self.movable_type_MLA
            rigid_list = self.rigid_list_MLA
            chordwise_morphing = self.chordwise_morphing_MLA

            n_regions = len(start_pos)*2

            chord_fraction = self.chord_fraction

            global_spanwise_spacing = self.spanwise_spacing  # [m] Spacing between the spanwise positions of the movable regions

            # Number of chordwise control points in the movable region
            # DO NOT CHANGE THIS. IT WILL BREAK THE inputGrid GENERATION --> Has been updated to allow for different chordwise positions (changed to linspace inside inputGrid generation)
            n_chordwise_positions = self.n_chordwise_positions

            # Order of B-spline in x and y directions
            global_polyOrderX = self.polyOrderX
            global_polyOrderY = self.polyOrderY

            # Sample size of the B-spline
            global_sample_size = self.n_spanwise_panels*2

            spanwise_spacing = np.array([global_spanwise_spacing]*n_regions)
            polyOrderX = np.array([global_polyOrderX]*n_regions)
            polyOrderY = np.array([global_polyOrderY]*n_regions)
            sample_size = np.array([global_sample_size]*n_regions)

            movable_regions, n_spanwise_DLM_movable_panels = self.get_movable_regions(n_regions, start_pos, stop_pos, chord_fraction, movable_type, rigid_list, chordwise_morphing, spanwise_spacing, n_chordwise_positions, polyOrderX, polyOrderY, sample_size, model_props)
        else:
            # The movable regions are defined as one movable region
            movable_regions, n_spanwise_DLM_movable_panels = self.define_movable_regions(model_props, baseline_params)
            if has_GLA:
                n_regions_prev = self.n_regions
                # Create GLA movable regions
                self.n_regions = 2
                baseline_params['HQ'] = False # Specify that the GLA/MLA analysis is being run
                # NOTE (cleanup): movable_regions_GLA is never used, and n_spanwise_DLM_movable_panels is overwritten by this call.
                movable_regions_GLA, n_spanwise_DLM_movable_panels = self.define_movable_regions(model_props, baseline_params)

                self.n_regions = n_regions_prev

        LE_HTP = model_props['LE_HTP']
        x_LE_HTP= LE_HTP[:, 0]
        y_LE_HTP= LE_HTP[:, 1]
        z_LE_HTP= LE_HTP[:, 2]

        # Determine front of the HTP (in chordwise direction, necessary for time delay of FIR filter)
        front_LE_HTP = np.min(x_LE_HTP)
        # Add position of HTP LE to movable_regions
        movable_regions['front_LE_HTP'] = front_LE_HTP

        print('Movable regions created')

        # Step 4: Update the optimisation class to include all control points

        try:
            self.job_name = LK_params['job_name_global']
            baseline_class_file = open(self.path_output_baseline_class + template, 'r')
            print('Baseline class file opened')

            new_class_file_name = self.job_name

            new_class_file = open(self.path_output_new_baseline_class + new_class_file_name + '.py', 'w')

            lines = baseline_class_file.readlines()

            # Find the line where the control points are defined
            for line in lines:
                if 'self.add_input(\'baseline_key\', val=\'baseline\', desc=\'Key to update the control points\')' in line:
                    keys = movable_regions.keys()
                    keys = [*keys][:-2]
                    idx = 0
                    for key in keys:
                        control_points = movable_regions[key]['control_points']
                        n_control_points = len(control_points)
                        n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                        chordwise_morphing = movable_regions[key]['chordwise_morphing']

                        print(movable_regions[key]['symmetric'], control_points)

                        # Mirrored regions (incl. the flap_LE / flaperon_LE pairs) share their control points
                        if idx == 0 or not self._mirrors_previous_region(movable_regions, keys, key, check_LE_pairs=True):
                            for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                new_CP_line = '        self.add_input(\'%s_HQ\', val=0.0, desc= \'Control point %s\') \n' %(cp_name, cp_name)
                                new_class_file.write(new_CP_line)
                        idx += 1

                    new_class_file.write('\n')

                    ## Roll flaperon constraints
                    keys = movable_regions.keys()
                    keys = [*keys][:-2]
                    idx = 0
                    for key in keys:
                        control_points = movable_regions[key]['control_points']
                        n_control_points = len(control_points)
                        n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                        chordwise_morphing = movable_regions[key]['chordwise_morphing']
                        if 'flaperon_left' in movable_regions[key]['symmetric']:
                            # The region is part of a flaperon region. We need to add an output for the flaperon region
                            # These outputs need to be added as they are used in the constraints to make sure the sum of the aileron and flap inside the flaperon region is less than the wj_lower and wj_upper_flap
                            for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                if has_approach:
                                    new_flaperon_line = '        self.add_output(\'Flaperon_%s_HQ_approach\', val=0.0, desc=\'Flaperon region %s downwash constraint during approach\') \n' %(cp_name, cp_name)
                                    new_class_file.write(new_flaperon_line)
                                new_flaperon_line = '        self.add_output(\'Flaperon_%s_HQ_cruise\', val=0.0, desc=\'Flaperon region %s downwash constraint during cruise\') \n' %(cp_name, cp_name)
                                new_class_file.write(new_flaperon_line)

                        new_class_file.write('\n')
                        if has_pushover:

                            if 'flaperon_LE_left' in movable_regions[key]['symmetric']:
                                # The region is part of a flaperon region. We need to add an output for the flaperon region
                                # These outputs need to be added as they are used in the constraints to make sure the sum of the aileron and flap inside the flaperon region is less than the wj_lower and wj_upper_flap
                                for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                    new_flaperon_line = '        self.add_output(\'Flaperon_%s_HQ_approach\', val=0.0, desc=\'Flaperon region %s downwash constraint during approach\') \n' %(cp_name, cp_name)
                                    new_class_file.write(new_flaperon_line)
                                    new_flaperon_line = '        self.add_output(\'Flaperon_%s_HQ_cruise\', val=0.0, desc=\'Flaperon region %s downwash constraint during cruise\') \n' %(cp_name, cp_name)
                                    new_class_file.write(new_flaperon_line)

                            new_class_file.write('\n')

                    ## MLA flaperon constraint
                    keys = movable_regions.keys()
                    keys = [*keys][:-2]
                    idx = 0
                    for key in keys:
                        control_points = movable_regions[key]['control_points']
                        n_control_points = len(control_points)
                        n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                        chordwise_morphing = movable_regions[key]['chordwise_morphing']

                        if 'flaperon_left' in movable_regions[key]['symmetric']:
                            # The region is part of a flaperon region. We need to add an output for the flaperon region
                            # These outputs need to be added as they are used in the constraints to make sure the sum of the aileron and flap inside the flaperon region is less than the wj_lower and wj_upper_flap
                            for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                new_flaperon_line = '        self.add_output(\'Flaperon_%s_MLA\', val=0.0, desc=\'Flaperon region %s downwash constraint\') \n' %(cp_name, cp_name)
                                new_class_file.write(new_flaperon_line)

                        new_class_file.write('\n')
                        if has_pushover:

                            if 'flaperon_LE_left' in movable_regions[key]['symmetric']:
                                # The region is part of a flaperon region. We need to add an output for the flaperon region
                                # These outputs need to be added as they are used in the constraints to make sure the sum of the aileron and flap inside the flaperon region is less than the wj_lower and wj_upper_flap
                                for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                    new_flaperon_line = '        self.add_output(\'Flaperon_%s_MLA\', val=0.0, desc=\'Flaperon region %s downwash constraint\') \n' %(cp_name, cp_name)
                                    new_class_file.write(new_flaperon_line)

                            new_class_file.write('\n')
                    if has_pushover:

                        ## MLA pushoverflaperon constraint
                        keys = movable_regions.keys()
                        keys = [*keys][:-2]
                        idx = 0
                        for key in keys:
                            control_points = movable_regions[key]['control_points']
                            n_control_points = len(control_points)
                            n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                            chordwise_morphing = movable_regions[key]['chordwise_morphing']

                            if 'flaperon_left' in movable_regions[key]['symmetric']:
                                # The region is part of a flaperon region. We need to add an output for the flaperon region
                                # These outputs need to be added as they are used in the constraints to make sure the sum of the aileron and flap inside the flaperon region is less than the wj_lower and wj_upper_flap
                                for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                    new_flaperon_line = '        self.add_output(\'Flaperon_%s_MLA_pushover\', val=0.0, desc=\'Flaperon region %s downwash constraint\') \n' %(cp_name, cp_name)
                                    new_class_file.write(new_flaperon_line)

                            new_class_file.write('\n')

                            if 'flaperon_LE_left' in movable_regions[key]['symmetric']:
                                # The region is part of a flaperon region. We need to add an output for the flaperon region
                                # These outputs need to be added as they are used in the constraints to make sure the sum of the aileron and flap inside the flaperon region is less than the wj_lower and wj_upper_flap
                                for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                    new_flaperon_line = '        self.add_output(\'Flaperon_%s_MLA_pushover\', val=0.0, desc=\'Flaperon region %s downwash constraint\') \n' %(cp_name, cp_name)
                                    new_class_file.write(new_flaperon_line)

                            new_class_file.write('\n')

                elif 'self.add_output(\'Hinge_moment_roll\', val=0.0, desc=\'Hinge moment at maximum deflection\')' in line:
                    # Add the hinge moment output for each spanwise DLM panel position
                    for j in range(n_spanwise_DLM_movable_panels*2):
                        if has_approach:
                            # We need to add the hinge moment for both the left and right wing (hence the *2)
                            # Order is from left tip to right tip
                            new_hinge_moment_line = '        self.add_output(\'Hinge_moment_%s_HQ_approach\', val=0.0, desc=\'Hinge moment at maximum deflection for spanwise DLM panel %s at approach conditions\') \n' %(j, j)
                            new_class_file.write(new_hinge_moment_line)
                        new_hinge_moment_line = '        self.add_output(\'Hinge_moment_%s_HQ_cruise\', val=0.0, desc=\'Hinge moment at maximum deflection for spanwise DLM panel %s at cruise conditions\') \n' %(j, j)
                        new_class_file.write(new_hinge_moment_line)

                    new_class_file.write('\n')

                    ## Add outputs for the limit load constraints

                    # Read the monitoring points names from the monpnt_name_lst.npy file inside the input folder
                    monpnt_name_lst = np.load(self.path_input + 'monpnt_name_lst.npy', allow_pickle=True)
                    if use_nastran:
                        monpnt3_name_lst = np.load(self.path_input + 'monpnt3_name_lst.npy', allow_pickle=True)

                    new_monpnt_name_lst = []
                    if use_nastran:
                        new_monpnt3_name_lst = []

                    steps_in_monpnt_lst = 6

                    # Left wing
                    new_mon_name_lst = monpnt_name_lst[:self.n_monpnt_per_wing-1][::steps_in_monpnt_lst]
                    for idx, mon_name in enumerate(new_mon_name_lst):

                        pos_idx = np.argwhere(monpnt_name_lst == mon_name)[0][0]
                        new_monpnt_name_lst.append(mon_name)
                    if use_nastran:

                        new_monp3_name_lst = monpnt3_name_lst[:self.n_monpnt_per_wing-1][::steps_in_monpnt_lst]
                        for idx, monpnt3_name in enumerate(new_monp3_name_lst):
                            pos_idx = np.argwhere(monpnt3_name_lst == monpnt3_name)[0][0]
                            new_monpnt3_name_lst.append(monpnt3_name)

                    # Root
                    new_monpnt_name_lst.append(monpnt_name_lst[self.n_monpnt_per_wing-1])
                    if use_nastran:
                        new_monpnt3_name_lst.append(monpnt3_name_lst[self.n_monpnt_per_wing-1])

                    # Right wing
                    new_mon_name_lst = monpnt_name_lst[self.n_monpnt_per_wing:][::steps_in_monpnt_lst]
                    for idx, mon_name in enumerate(new_mon_name_lst):

                        pos_idx = np.argwhere(monpnt_name_lst == mon_name)[0][0]
                        new_monpnt_name_lst.append(mon_name)
                    if use_nastran:

                        new_monp3_name_lst = monpnt3_name_lst[self.n_monpnt_per_wing:][::steps_in_monpnt_lst]
                        for idx, monpnt3_name in enumerate(new_monp3_name_lst):
                            pos_idx = np.argwhere(monpnt3_name_lst == monpnt3_name)[0][0]
                            new_monpnt3_name_lst.append(monpnt3_name)

                    # Convert to numpy array
                    new_monpnt_name_lst = np.array(new_monpnt_name_lst)
                    if use_nastran:
                        new_monpnt3_name_lst = np.array(new_monpnt3_name_lst)

                    # Remove first and last entry (left and right tip)
                    new_monpnt_name_lst = new_monpnt_name_lst[1:-1]
                    if use_nastran:
                        new_monpnt3_name_lst = new_monpnt3_name_lst[1:-1]

                    ## Add the monpnts one entry inboard of the tips
                    # Left wing
                    new_monpnt_name_lst = np.insert(new_monpnt_name_lst, 0, monpnt_name_lst[1])
                    if use_nastran:
                        new_monpnt3_name_lst = np.insert(new_monpnt3_name_lst, 0, monpnt3_name_lst[1])

                    new_monpnt_name_lst = np.insert(new_monpnt_name_lst, len(new_monpnt_name_lst), monpnt_name_lst[-2])
                    if use_nastran:
                        new_monpnt3_name_lst = np.insert(new_monpnt3_name_lst, len(new_monpnt3_name_lst), monpnt3_name_lst[-2])

                    monpnt_name_lst = new_monpnt_name_lst
                    if use_nastran:
                        monpnt3_name_lst = new_monpnt3_name_lst

                    # Add the monitoring points names to the baseline_params
                    baseline_params['monpnt_name_lst'] = monpnt_name_lst
                    baseline_params['n_monpnt_per_wing'] = self.n_monpnt_per_wing

                    # Add the outputs for the limit load constraints

                    for monpnt in monpnt_name_lst:
                        for load_type in self.load_types:
                            if has_approach:
                                new_monpnt_line = '        self.add_output(\'%s_%s_HQ_approach\', val=0.0, desc=\'Monitoring point %s_%s at HQ approach conditions\') \n' %(load_type, monpnt, load_type, monpnt)
                                new_class_file.write(new_monpnt_line)

                            new_monpnt_line = '        self.add_output(\'%s_%s_HQ_cruise\', val=0.0, desc=\'Monitoring point %s_%s at HQ cruise conditions\') \n' %(load_type, monpnt, load_type, monpnt)
                            new_class_file.write(new_monpnt_line)
                    if use_nastran:
                        new_class_file.write('\n')
                        # Add the MONPNT3 outputs
                        for monpnt3_name in monpnt3_name_lst:
                            for load_type in self.load_types:
                                if has_approach:
                                    new_monpnt_line = '        self.add_output(\'%s_%s_HQ_approach\', val=0.0, desc=\'Monitoring point %s_%s at HQ approach conditions\') \n' %(load_type, monpnt3_name, load_type, monpnt3_name)
                                    new_class_file.write(new_monpnt_line)
                                new_monpnt_line = '        self.add_output(\'%s_%s_HQ_cruise\', val=0.0, desc=\'Monitoring point %s_%s at HQ cruise conditions\') \n' %(load_type, monpnt3_name, load_type, monpnt3_name)
                                new_class_file.write(new_monpnt_line)

                    new_class_file.write('\n')
                    if has_approach:

                        ## Add output for left and right root wing loads

                        ## Approach conditions
                        # Left wing
                        new_class_file.write('        self.add_output(\'Fx_root_left_HQ_approach\', val=0.0, desc=\'Fx (fore-aft) left wing root\') \n')
                        new_class_file.write('        self.add_output(\'Fy_root_left_HQ_approach\', val=0.0, desc=\'Fy (towards tip) left wing root\') \n')
                        new_class_file.write('        self.add_output(\'Fz_root_left_HQ_approach\', val=0.0, desc=\'Vertical force at the root of the wing\') \n')
                        new_class_file.write('        self.add_output(\'Mx_root_left_HQ_approach\', val=0.0, desc=\'Bending moment at the root of the wing\') \n')
                        new_class_file.write('        self.add_output(\'My_root_left_HQ_approach\', val=0.0, desc=\'Torsion moment at the root of the wing\') \n')
                        new_class_file.write('        self.add_output(\'Mz_root_left_HQ_approach\', val=0.0, desc=\'lead-lag moment at the root of the wing\') \n')

                        # Right wing
                        new_class_file.write('        self.add_output(\'Fx_root_right_HQ_approach\', val=0.0, desc=\'Fx (fore-aft) right wing root\') \n')
                        new_class_file.write('        self.add_output(\'Fy_root_right_HQ_approach\', val=0.0, desc=\'Fy (towards tip) right wing root\') \n')
                        new_class_file.write('        self.add_output(\'Fz_root_right_HQ_approach\', val=0.0, desc=\'Vertical force at the root of the wing\') \n')
                        new_class_file.write('        self.add_output(\'Mx_root_right_HQ_approach\', val=0.0, desc=\'Bending moment at the root of the wing\') \n')
                        new_class_file.write('        self.add_output(\'My_root_right_HQ_approach\', val=0.0, desc=\'Torsion moment at the root of the wing\') \n')
                        new_class_file.write('        self.add_output(\'Mz_root_right_HQ_approach\', val=0.0, desc=\'lead-lag moment at the root of the wing\') \n')

                    new_class_file.write('\n')

                    ## Cruise conditions
                    # Left wing
                    new_class_file.write('        self.add_output(\'Fx_root_left_HQ_cruise\', val=0.0, desc=\'Fx (fore-aft) left wing root\') \n')
                    new_class_file.write('        self.add_output(\'Fy_root_left_HQ_cruise\', val=0.0, desc=\'Fy (towards tip) left wing root\') \n')
                    new_class_file.write('        self.add_output(\'Fz_root_left_HQ_cruise\', val=0.0, desc=\'Vertical force at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'Mx_root_left_HQ_cruise\', val=0.0, desc=\'Bending moment at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'My_root_left_HQ_cruise\', val=0.0, desc=\'Torsion moment at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'Mz_root_left_HQ_cruise\', val=0.0, desc=\'lead-lag moment at the root of the wing\') \n')

                    # Right wing
                    new_class_file.write('        self.add_output(\'Fx_root_right_HQ_cruise\', val=0.0, desc=\'Fx (fore-aft) right wing root\') \n')
                    new_class_file.write('        self.add_output(\'Fy_root_right_HQ_cruise\', val=0.0, desc=\'Fy (towards tip) right wing root\') \n')
                    new_class_file.write('        self.add_output(\'Fz_root_right_HQ_cruise\', val=0.0, desc=\'Vertical force at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'Mx_root_right_HQ_cruise\', val=0.0, desc=\'Bending moment at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'My_root_right_HQ_cruise\', val=0.0, desc=\'Torsion moment at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'Mz_root_right_HQ_cruise\', val=0.0, desc=\'lead-lag moment at the root of the wing\') \n')

                    new_class_file.write('\n')

                elif 'self.add_output(\'Hinge_moment\', val=0.0, desc=\'Hinge moment at maximum deflection\')' in line:
                    # Add the hinge moment output for each spanwise DLM panel position
                    for j in range(n_spanwise_DLM_movable_panels*2):
                        # We need to add the hinge moment for both the left and right wing (hence the *2)
                        # Order is from left tip to right tip
                        new_hinge_moment_line = '        self.add_output(\'Hinge_moment_%s_MLA\', val=0.0, desc=\'Hinge moment at maximum deflection for spanwise DLM panel %s at MLA conditions\') \n' %(j, j)
                        new_class_file.write(new_hinge_moment_line)

                    new_class_file.write('\n')
                    # Add the outputs for the limit load constraints
                    for monpnt in monpnt_name_lst:
                        for load_type in self.load_types:
                            new_monpnt_line = '        self.add_output(\'%s_%s_MLA\', val=0.0, desc=\'Monitoring point %s_%s at MLA conditions\') \n' %(load_type, monpnt, load_type, monpnt)
                            new_class_file.write(new_monpnt_line)
                    if use_nastran:
                        new_class_file.write('\n')
                        # Add the MONPNT3 outputs
                        for monpnt3_name in monpnt3_name_lst:
                            for load_type in self.load_types:
                                new_monpnt_line = '        self.add_output(\'%s_%s_MLA\', val=0.0, desc=\'Monitoring point %s_%s at MLA conditions\') \n' %(load_type, monpnt3_name, load_type, monpnt3_name)
                                new_class_file.write(new_monpnt_line)
                    if has_pushover:
                        new_class_file.write('\n')

                        ## MLA pushover outputs
                        # Hinge moment output for each spanwise DLM panel position (left tip to right tip)
                        for j in range(n_spanwise_DLM_movable_panels*2):
                            new_hinge_moment_line = '        self.add_output(\'Hinge_moment_%s_MLA_pushover\', val=0.0, desc=\'Hinge moment at maximum deflection for spanwise DLM panel %s at MLA conditions\') \n' %(j, j)
                            new_class_file.write(new_hinge_moment_line)
                        new_class_file.write('\n')

                        # Limit load outputs of the push-over case
                        for monpnt in monpnt_name_lst:
                            for load_type in self.load_types:
                                new_monpnt_line = '        self.add_output(\'%s_%s_MLA_pushover\', val=0.0, desc=\'Monitoring point %s_%s at MLA conditions\') \n' %(load_type, monpnt, load_type, monpnt)
                                new_class_file.write(new_monpnt_line)
                        new_class_file.write('\n')
                        for monpnt3_name in monpnt3_name_lst:
                            for load_type in self.load_types:
                                new_monpnt_line = '        self.add_output(\'%s_%s_MLA_pushover\', val=0.0, desc=\'Monitoring point %s_%s at MLA conditions\') \n' %(load_type, monpnt3_name, load_type, monpnt3_name)
                                new_class_file.write(new_monpnt_line)

                    new_class_file.write('\n')

                    ## Add output for left and right root wing loads
                    # Left wing
                    new_class_file.write('        self.add_output(\'Fx_root_left\', val=0.0, desc=\'Fx (fore-aft) left wing root\') \n')
                    new_class_file.write('        self.add_output(\'Fy_root_left\', val=0.0, desc=\'Fy (towards tip) left wing root\') \n')
                    new_class_file.write('        self.add_output(\'Fz_root_left\', val=0.0, desc=\'Vertical force at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'Mx_root_left\', val=0.0, desc=\'Bending moment at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'My_root_left\', val=0.0, desc=\'Torsion moment at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'Mz_root_left\', val=0.0, desc=\'lead-lag moment at the root of the wing\') \n')

                    # Right wing
                    new_class_file.write('        self.add_output(\'Fx_root_right\', val=0.0, desc=\'Fx (fore-aft) right wing root\') \n')
                    new_class_file.write('        self.add_output(\'Fy_root_right\', val=0.0, desc=\'Fy (towards tip) right wing root\') \n')
                    new_class_file.write('        self.add_output(\'Fz_root_right\', val=0.0, desc=\'Vertical force at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'Mx_root_right\', val=0.0, desc=\'Bending moment at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'My_root_right\', val=0.0, desc=\'Torsion moment at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'Mz_root_right\', val=0.0, desc=\'lead-lag moment at the root of the wing\') \n')

                    # Add the delta loads for the right wing root
                    new_class_file.write('        self.add_output(\'delta_Fx_root_right\', val=0.0, desc=\'Delta Fx (fore-aft) right wing root\') \n')
                    new_class_file.write('        self.add_output(\'delta_Fy_root_right\', val=0.0, desc=\'Delta Fy (towards tip) right wing root\') \n')
                    new_class_file.write('        self.add_output(\'delta_Fz_root_right\', val=0.0, desc=\'Delta Vertical force at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'delta_Mx_root_right\', val=0.0, desc=\'Delta Bending moment at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'delta_My_root_right\', val=0.0, desc=\'Delta Torsion moment at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'delta_Mz_root_right\', val=0.0, desc=\'Delta lead-lag moment at the root of the wing\') \n')
                    new_class_file.write('\n')

                    new_class_file.write('\n')
                    ## Create objective value (used for the optimisation): Summed hinge moment + sum of the right wing root bending moment (Mx_root_right)
                    new_class_file.write('        self.add_output(\'Coupled_objective\', val=0.0, desc=\'Objective value for the optimisation problem\') \n')
                    new_class_file.write('\n')
                    new_class_file.write('        self.add_output(\'Mx_root_right_middle_of_wing\', val=0.0, desc=\'Bending moment at the middle of the right wing\') \n')
                    new_class_file.write('\n')

                elif has_approach and 'outputs[\'Hinge_moment_HQ_approach\'] = hinge_moments[0]' in line:
                    # Update the hinge moment output for each spanwise DLM panel position
                    for j in range(n_spanwise_DLM_movable_panels*2):
                        # We need to add the hinge moment for both the left and right wing (hence the *2)
                        # Order is from left tip to the right tip
                        new_hinge_moment_line = '        outputs[\'Hinge_moment_%s_HQ_approach\'] = hinge_moments[%s] \n' %(j, j)
                        new_class_file.write(new_hinge_moment_line)

                    new_class_file.write('\n')

                    new_class_file.write('\n')

                    keys = movable_regions.keys()
                    keys = [*keys][:-2]

                    # Necessary to assign the correct control point to the correct output: idx is used to extract the control point and jdx is used to assign the correct output
                    # idx is reset to 0 when a new region is encountered, as the control points are defined for each region
                    # jdx is increased by 1 every time a new output is added. This is independent of the region
                    idx = 0
                    jdx = 0
                    for key in keys:
                        control_points = movable_regions[key]['control_points']
                        n_control_points = len(control_points)
                        n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                        chordwise_morphing = movable_regions[key]['chordwise_morphing']

                        # idx is reset to 0 when a new region is encountered
                        idx = 0
                        if 'flaperon_left' in movable_regions[key]['symmetric']:
                            # The region is part of a flaperon region. We need to add an output for the flaperon region
                            for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                new_flaperon_line = '        outputs[\'Flaperon_%s_HQ_approach\'] = flaperon_constraint_lst_HQ[%i] \n' %(cp_name, jdx)
                                new_class_file.write(new_flaperon_line)
                                jdx += 1

                    ## Add outputs for the limit load constraints
                    for monpnt in monpnt_name_lst:
                        for load_type in self.load_types:
                            new_monpnt_line = '        outputs[\'%s_%s_HQ_approach\'] = loads_dict_arbit[\'%s_%s\']/limit_loads[\'%s_%s_max\'] \n' %(load_type, monpnt, load_type, monpnt, load_type, monpnt)
                            new_class_file.write(new_monpnt_line)
                    if use_nastran:
                        new_class_file.write('\n')
                        # Add the MONPNT3 outputs, scaled with the max. applied load at the corresponding monitoring point
                        for kdx, monpnt3_name in enumerate(monpnt3_name_lst):
                            for load_type in self.load_types:
                                monpnt = monpnt_name_lst[kdx]
                                new_monpnt_line = '        outputs[\'%s_%s_HQ_approach\'] = loads_dict_arbit[\'%s_%s\']/limit_loads[\'%s_%s_max\'] \n' %(load_type, monpnt3_name, load_type, monpnt3_name, load_type, monpnt)
                                new_class_file.write(new_monpnt_line)

                    new_class_file.write('\n')

                    ## Add output for left and right root wing loads
                    # Left wing
                    new_class_file.write('        outputs[\'Fx_root_left_HQ_approach\'] = loads_dict_arbit[\'Fx_MP_%i\']/baseline_params[\'Fx_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                    new_class_file.write('        outputs[\'Fy_root_left_HQ_approach\'] = loads_dict_arbit[\'Fy_MP_%i\']/baseline_params[\'Fy_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                    new_class_file.write('        outputs[\'Fz_root_left_HQ_approach\'] = loads_dict_arbit[\'Fz_MP_%i\']/baseline_params[\'Fz_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                    new_class_file.write('        outputs[\'Mx_root_left_HQ_approach\'] = loads_dict_arbit[\'Mx_MP_%i\']/baseline_params[\'Mx_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                    new_class_file.write('        outputs[\'My_root_left_HQ_approach\'] = loads_dict_arbit[\'My_MP_%i\']/baseline_params[\'My_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                    new_class_file.write('        outputs[\'Mz_root_left_HQ_approach\'] = loads_dict_arbit[\'Mz_MP_%i\']/baseline_params[\'Mz_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))

                    # Right wing
                    new_class_file.write('        outputs[\'Fx_root_right_HQ_approach\'] = loads_dict_arbit[\'Fx_MP_%i\']/baseline_params[\'Fx_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'Fy_root_right_HQ_approach\'] = loads_dict_arbit[\'Fy_MP_%i\']/baseline_params[\'Fy_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'Fz_root_right_HQ_approach\'] = loads_dict_arbit[\'Fz_MP_%i\']/baseline_params[\'Fz_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'Mx_root_right_HQ_approach\'] = loads_dict_arbit[\'Mx_MP_%i\']/baseline_params[\'Mx_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'My_root_right_HQ_approach\'] = loads_dict_arbit[\'My_MP_%i\']/baseline_params[\'My_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'Mz_root_right_HQ_approach\'] = loads_dict_arbit[\'Mz_MP_%i\']/baseline_params[\'Mz_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))

                    new_class_file.write('\n')

                elif 'outputs[\'Hinge_moment_HQ_cruise\'] = hinge_moments[0]' in line:
                    # Update the hinge moment output for each spanwise DLM panel position
                    for j in range(n_spanwise_DLM_movable_panels*2):
                        # We need to add the hinge moment for both the left and right wing (hence the *2)
                        # Order is from left tip to the right tip
                        new_hinge_moment_line = '        outputs[\'Hinge_moment_%s_HQ_cruise\'] = hinge_moments[%s] \n' %(j, j)
                        new_class_file.write(new_hinge_moment_line)

                    new_class_file.write('\n')

                    keys = movable_regions.keys()
                    keys = [*keys][:-2]

                    # Necessary to assign the correct control point to the correct output: idx is used to extract the control point and jdx is used to assign the correct output
                    # idx is reset to 0 when a new region is encountered, as the control points are defined for each region
                    # jdx is increased by 1 every time a new output is added. This is independent of the region
                    idx = 0
                    jdx = 0
                    for key in keys:
                        control_points = movable_regions[key]['control_points']
                        n_control_points = len(control_points)
                        n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                        chordwise_morphing = movable_regions[key]['chordwise_morphing']

                        # idx is reset to 0 when a new region is encountered
                        idx = 0
                        if 'flaperon_left' in movable_regions[key]['symmetric']:
                            # The region is part of a flaperon region. We need to add an output for the flaperon region
                            for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                new_flaperon_line = '        outputs[\'Flaperon_%s_HQ_cruise\'] = flaperon_constraint_lst_HQ[%i] \n' %(cp_name, jdx)
                                new_class_file.write(new_flaperon_line)
                                jdx += 1

                    ## Add outputs for the limit load constraints
                    for monpnt in monpnt_name_lst:
                        for load_type in self.load_types:
                            new_monpnt_line = '        outputs[\'%s_%s_HQ_cruise\'] = loads_dict_arbit[\'%s_%s\']/limit_loads[\'%s_%s_max\'] \n' %(load_type, monpnt, load_type, monpnt, load_type, monpnt)
                            new_class_file.write(new_monpnt_line)
                    if use_nastran:
                        new_class_file.write('\n')
                        # Add the MONPNT3 outputs, scaled with the max. applied load at the corresponding monitoring point
                        for kdx, monpnt3_name in enumerate(monpnt3_name_lst):
                            for load_type in self.load_types:
                                monpnt = monpnt_name_lst[kdx]
                                new_monpnt_line = '        outputs[\'%s_%s_HQ_cruise\'] = loads_dict_arbit[\'%s_%s\']/limit_loads[\'%s_%s_max\'] \n' %(load_type, monpnt3_name, load_type, monpnt3_name, load_type, monpnt)
                                new_class_file.write(new_monpnt_line)

                    new_class_file.write('\n')

                    ## Add output for left and right root wing loads
                    # Left wing
                    new_class_file.write('        outputs[\'Fx_root_left_HQ_cruise\'] = loads_dict_arbit[\'Fx_MP_%i\']/baseline_params[\'Fx_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                    new_class_file.write('        outputs[\'Fy_root_left_HQ_cruise\'] = loads_dict_arbit[\'Fy_MP_%i\']/baseline_params[\'Fy_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                    new_class_file.write('        outputs[\'Fz_root_left_HQ_cruise\'] = loads_dict_arbit[\'Fz_MP_%i\']/baseline_params[\'Fz_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                    new_class_file.write('        outputs[\'Mx_root_left_HQ_cruise\'] = loads_dict_arbit[\'Mx_MP_%i\']/baseline_params[\'Mx_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                    new_class_file.write('        outputs[\'My_root_left_HQ_cruise\'] = loads_dict_arbit[\'My_MP_%i\']/baseline_params[\'My_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                    new_class_file.write('        outputs[\'Mz_root_left_HQ_cruise\'] = loads_dict_arbit[\'Mz_MP_%i\']/baseline_params[\'Mz_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))

                    # Right wing
                    new_class_file.write('        outputs[\'Fx_root_right_HQ_cruise\'] = loads_dict_arbit[\'Fx_MP_%i\']/baseline_params[\'Fx_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'Fy_root_right_HQ_cruise\'] = loads_dict_arbit[\'Fy_MP_%i\']/baseline_params[\'Fy_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'Fz_root_right_HQ_cruise\'] = loads_dict_arbit[\'Fz_MP_%i\']/baseline_params[\'Fz_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'Mx_root_right_HQ_cruise\'] = loads_dict_arbit[\'Mx_MP_%i\']/baseline_params[\'Mx_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'My_root_right_HQ_cruise\'] = loads_dict_arbit[\'My_MP_%i\']/baseline_params[\'My_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'Mz_root_right_HQ_cruise\'] = loads_dict_arbit[\'Mz_MP_%i\']/baseline_params[\'Mz_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))

                    new_class_file.write('\n')
                elif 'outputs[\'Hinge_moment\'] = hinge_moments[0]' in line:
                    # Update the hinge moment output for each spanwise DLM panel position
                    for j in range(n_spanwise_DLM_movable_panels*2):
                        # We need to add the hinge moment for both the left and right wing (hence the *2)
                        # Order is from left tip to the right tip
                        new_hinge_moment_line = '        outputs[\'Hinge_moment_%s_MLA\'] = hinge_moments[%s] \n' %(j, j)
                        new_class_file.write(new_hinge_moment_line)

                    new_class_file.write('\n')

                    new_class_file.write('\n')

                    # Add the output which is related to the flapperon behaviour (for the constraints the flapperon region is treated as one region) [Only for 6 regions, the sum of the aileron and flap inside the flaperon region needs to be less than the wj_lower and wj_upper]

                    keys = movable_regions.keys()
                    keys = [*keys][:-2]

                    # Necessary to assign the correct control point to the correct output: idx is used to extract the control point and jdx is used to assign the correct output
                    # idx is reset to 0 when a new region is encountered, as the control points are defined for each region
                    # jdx is increased by 1 every time a new output is added. This is independent of the region
                    idx = 0
                    jdx = 0
                    ## MLA constraints
                    for key in keys:
                        control_points = movable_regions[key]['control_points']
                        n_control_points = len(control_points)
                        n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                        chordwise_morphing = movable_regions[key]['chordwise_morphing']

                        # idx is reset to 0 when a new region is encountered
                        idx = 0

                        if 'flaperon_left' in movable_regions[key]['symmetric']:
                            # The region is part of a flaperon region. We need to add an output for the flaperon region
                            # The flap region of the flaperon is the 2nd entry after the aileron region of the flaperon

                            for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                new_flaperon_line = '        outputs[\'Flaperon_%s_MLA\'] = flaperon_constraint_lst_MLA[%i] \n' %(cp_name, jdx)
                                new_class_file.write(new_flaperon_line)
                                jdx += 1

                    ## Add outputs for the limit load constraints
                    for monpnt in monpnt_name_lst:
                        for load_type in self.load_types:
                            new_monpnt_line = '        outputs[\'%s_%s_MLA\'] = loads_dict_arbit[\'%s_%s\']/limit_loads[\'%s_%s_max\'] \n' %(load_type, monpnt, load_type, monpnt, load_type, monpnt)
                            new_class_file.write(new_monpnt_line)
                    if use_nastran:
                        new_class_file.write('\n')
                        # Add the MONPNT3 outputs, scaled with the max. applied load at the corresponding monitoring point
                        for kdx, monpnt3_name in enumerate(monpnt3_name_lst):
                            for load_type in self.load_types:
                                monpnt = monpnt_name_lst[kdx]
                                new_monpnt_line = '        outputs[\'%s_%s_MLA\'] = loads_dict_arbit[\'%s_%s\']/limit_loads[\'%s_%s_max\'] \n' %(load_type, monpnt3_name, load_type, monpnt3_name, load_type, monpnt)
                                new_class_file.write(new_monpnt_line)

                    new_class_file.write('\n')

                    ## Add output for left and right root wing loads. Normalise with the 2.5g pull-up manoeuvre loads
                    # Left wing
                    new_class_file.write('        outputs[\'Fx_root_left\'] = loads_dict_arbit[\'Fx_MP_%i\']/baseline_params[\'Fx_MP_%i_pos_MLA\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                    new_class_file.write('        outputs[\'Fy_root_left\'] = loads_dict_arbit[\'Fy_MP_%i\']/baseline_params[\'Fy_MP_%i_pos_MLA\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                    new_class_file.write('        outputs[\'Fz_root_left\'] = loads_dict_arbit[\'Fz_MP_%i\']/baseline_params[\'Fz_MP_%i_pos_MLA\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                    new_class_file.write('        outputs[\'Mx_root_left\'] = loads_dict_arbit[\'Mx_MP_%i\']/baseline_params[\'Mx_MP_%i_pos_MLA\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                    new_class_file.write('        outputs[\'My_root_left\'] = loads_dict_arbit[\'My_MP_%i\']/baseline_params[\'My_MP_%i_pos_MLA\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                    new_class_file.write('        outputs[\'Mz_root_left\'] = loads_dict_arbit[\'Mz_MP_%i\']/baseline_params[\'Mz_MP_%i_pos_MLA\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))

                    # Right wing
                    new_class_file.write('        outputs[\'Fx_root_right\'] = loads_dict_arbit[\'Fx_MP_%i\']/baseline_params[\'Fx_MP_%i_pos_MLA\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'Fy_root_right\'] = loads_dict_arbit[\'Fy_MP_%i\']/baseline_params[\'Fy_MP_%i_pos_MLA\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'Fz_root_right\'] = loads_dict_arbit[\'Fz_MP_%i\']/baseline_params[\'Fz_MP_%i_pos_MLA\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'Mx_root_right\'] = loads_dict_arbit[\'Mx_MP_%i\']/baseline_params[\'Mx_MP_%i_pos_MLA\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'My_root_right\'] = loads_dict_arbit[\'My_MP_%i\']/baseline_params[\'My_MP_%i_pos_MLA\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'Mz_root_right\'] = loads_dict_arbit[\'Mz_MP_%i\']/baseline_params[\'Mz_MP_%i_pos_MLA\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))

                    ## add delta output for the right wing root loads
                    new_class_file.write('        outputs[\'delta_Fx_root_right\'] = (loads_dict_arbit[\'Fx_MP_%i\'] - baseline_params[\'Fx_MP_%i\'])/baseline_params[\'Fx_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'delta_Fy_root_right\'] = (loads_dict_arbit[\'Fy_MP_%i\'] - baseline_params[\'Fy_MP_%i\'])/baseline_params[\'Fy_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'delta_Fz_root_right\'] = (loads_dict_arbit[\'Fz_MP_%i\'] - baseline_params[\'Fz_MP_%i\'])/baseline_params[\'Fz_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'delta_Mx_root_right\'] = (loads_dict_arbit[\'Mx_MP_%i\'] - baseline_params[\'Mx_MP_%i\'])/baseline_params[\'Mx_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'delta_My_root_right\'] = (loads_dict_arbit[\'My_MP_%i\'] - baseline_params[\'My_MP_%i\'])/baseline_params[\'My_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'delta_Mz_root_right\'] = (loads_dict_arbit[\'Mz_MP_%i\'] - baseline_params[\'Mz_MP_%i\'])/baseline_params[\'Mz_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing, self.n_monpnt_per_wing))

                    new_class_file.write('\n')
                    ## Create objective value (used for the optimisation): Summed hinge moment + sum of the right wing root bending moment (Mx_root_right)
                    new_class_file.write('        outputs[\'Coupled_objective\'] = (1-epsilon)*summed_hinge_moment + epsilon*loads_dict_arbit[\'Mx_MP_%i\']/baseline_params[\'Mx_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))

                elif has_pushover and 'outputs[\'Hinge_moment_pushover\'] = hinge_moments[0]' in line:
                    ## MLA pushover outputs
                    # Update the hinge moment output for each spanwise DLM panel position
                    for j in range(n_spanwise_DLM_movable_panels*2):
                        # We need to add the hinge moment for both the left and right wing (hence the *2)
                        # Order is from left tip to the right tip
                        new_hinge_moment_line = '        outputs[\'Hinge_moment_%s_MLA_pushover\'] = hinge_moments[%s] \n' %(j, j)
                        new_class_file.write(new_hinge_moment_line)

                    new_class_file.write('\n')

                    new_class_file.write('\n')

                    # Add the output which is related to the flapperon behaviour (for the constraints the flapperon region is treated as one region) [Only for 6 regions, the sum of the aileron and flap inside the flaperon region needs to be less than the wj_lower and wj_upper]

                    keys = movable_regions.keys()
                    keys = [*keys][:-2]

                    # Necessary to assign the correct control point to the correct output: idx is used to extract the control point and jdx is used to assign the correct output
                    # idx is reset to 0 when a new region is encountered, as the control points are defined for each region
                    # jdx is increased by 1 every time a new output is added. This is independent of the region
                    idx = 0
                    jdx = 0
                    ## MLA constraints
                    for key in keys:
                        control_points = movable_regions[key]['control_points']
                        n_control_points = len(control_points)
                        n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                        chordwise_morphing = movable_regions[key]['chordwise_morphing']

                        # idx is reset to 0 when a new region is encountered
                        idx = 0

                        if 'flaperon_left' in movable_regions[key]['symmetric']:
                            # The region is part of a flaperon region. We need to add an output for the flaperon region
                            # The flap region of the flaperon is the 2nd entry after the aileron region of the flaperon

                            for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                                new_flaperon_line = '        outputs[\'Flaperon_%s_MLA_pushover\'] = flaperon_constraint_lst_MLA[%i] \n' %(cp_name, jdx)
                                new_class_file.write(new_flaperon_line)
                                jdx += 1

                    ## Add outputs for the limit load constraints
                    for monpnt in monpnt_name_lst:
                        for load_type in self.load_types:
                            new_monpnt_line = '        outputs[\'%s_%s_MLA_pushover\'] = loads_dict_arbit[\'%s_%s\']/limit_loads[\'%s_%s_max\'] \n' %(load_type, monpnt, load_type, monpnt, load_type, monpnt)
                            new_class_file.write(new_monpnt_line)

                    new_class_file.write('\n')

                    for kdx, monpnt3_name in enumerate(monpnt3_name_lst):
                        for load_type in self.load_types:
                            # Add the MONPNT3 outputs
                            monpnt = monpnt_name_lst[kdx]
                            # Scale output with the max. applied load at that location
                            new_monpnt_line = '        outputs[\'%s_%s_MLA_pushover\'] = loads_dict_arbit[\'%s_%s\']/limit_loads[\'%s_%s_max\'] \n' %(load_type, monpnt3_name, load_type, monpnt3_name, load_type, monpnt)
                            new_class_file.write(new_monpnt_line)

                    new_class_file.write('\n')

                else:
                    new_class_file.write(line)

            baseline_class_file.close()
            new_class_file.close()
        except Exception as err:
            print('Error: ', err)
            raise Exception('Error in updating the optimisation class')

        ## Step 5: Read limit loads file

        # Determine the limit loads and reference conditions for the optimisation
        job_name = LK_params['job_name']
        path_output_history = LK_params['path_output_history']

        files = os.listdir(path_output_history)
        if 'limits' + '_' + job_name + '.npy' in files:
            # The limit loads have already been determined
            print('Limit loads file already exists')
            file = np.load(path_output_history + 'limits' + '_' + job_name + '.npy', allow_pickle=True).item()
            limit_loads = file['limit_loads']
            lower_AoA = file['lower_AoA']
            upper_AoA = file['upper_AoA']
            lower_eta = file['lower_eta']
            upper_eta = file['upper_eta']
            reference_conditions = file['reference_conditions']

        else:
            # The limit loads have not been determined yet
            print('Limit loads file does not exist yet')

            # Determine the limit loads for the different load cases. Use the Cruise mach number for the limit loads
            print('Determine limit loads')
            analysis_params['manoeuvre'] = 'stabilizer'  # Alternative: 'pitch'
            limit_loads, lower_AoA, upper_AoA, lower_eta, upper_eta, _ = self.determine_limit_loads(movable_regions, analysis_params, LK_params, baseline_params)

            ## Determine the reference conditions for the optimisation. These are the Cd_ind_clean at 1g level flight and the right_wing_root loads at the manoeuvre load factor (-1g, 2g for HLDs deployed, 2.5g for HLDs retracted)
            # Update the Mach number and Flight level used to calculate the reference conditions. The reference conditions are calculated at the cruise Mach number and cruise flight level
            # Save the original Mach numbers
            load_factor = analysis_params['load_factor']
            Mach_number = analysis_params['Mach_number']
            Altitude_key = analysis_params['Altitude_key']

            # For limit load determination use the cruise conditions
            Mach_number_cruise = analysis_params['Mach_number_cruise']
            Altitude_key_cruise = analysis_params['Altitude_FL_cruise']

            # Update the Mach number and Flight level in the analysis conditions to the the trajectory point conditions for reference condition determination
            analysis_params['Mach_number_cruise'] = Mach_number
            analysis_params['Altitude_FL_cruise'] = Altitude_key

            # Determine reference conditions
            print('Determine reference conditions')
            _, _, _, _, _, reference_conditions = self.determine_limit_loads(movable_regions, analysis_params, LK_params, baseline_params)

            # Save the limit loads, lower and upper AoA and Eta, and the reference conditions
            job_name = LK_params['job_name']
            path_output_history = LK_params['path_output_history']
            # Save the limit loads to a file
            file = {'limit_loads': limit_loads, 'lower_AoA': lower_AoA, 'upper_AoA': upper_AoA, 'lower_eta': lower_eta, 'upper_eta': upper_eta, 'reference_conditions': reference_conditions}
            np.save(path_output_history + 'limits' + '_' + job_name + '.npy', file)

            # Change the Mach number and Flight level back to the original values
            analysis_params['Mach_number_cruise'] = Mach_number_cruise
            analysis_params['Altitude_FL_cruise'] = Altitude_key_cruise
            analysis_params['manoeuvre'] = self.manoeuvre

        # Put the limit loads inside the baseline_params dictionary to be used in the optimisation
        baseline_params['limit_loads'] = limit_loads

        # reference_conditions: array containing the reference loads and induced drag coefficient for all the different load cases analysed to get the limit loads
        try:
            # Determine the load factor for with the optimisation is performed --> This determined the reference conditions for the optimisation (Mx_right_wing_root)
            load_factor = analysis_params['load_factor']

            ## Extract the clean Cd_ind at 1g level flight (baseline case idx = 1) and Mx right root wing at 2.5g (baseline case idx = 2)
            Cd_ind_clean = reference_conditions['Cd_ind'][1]
            if load_factor == 2.5:
                Mx_right_wing_root_clean = reference_conditions['Mx_right_wing_root_lst'][2]
                My_right_wing_root_clean = reference_conditions['My_right_wing_root_lst'][2]
                Mz_right_wing_root_clean = reference_conditions['Mz_right_wing_root_lst'][2]
                Fx_right_wing_root_clean = reference_conditions['Fx_right_wing_root_lst'][2]
                Fy_right_wing_root_clean = reference_conditions['Fy_right_wing_root_lst'][2]
                Fz_right_wing_root_clean = reference_conditions['Fz_right_wing_root_lst'][2]

                Mx_left_wing_root_clean = reference_conditions['Mx_left_wing_root_lst'][2]
                My_left_wing_root_clean = reference_conditions['My_left_wing_root_lst'][2]
                Mz_left_wing_root_clean = reference_conditions['Mz_left_wing_root_lst'][2]
                Fx_left_wing_root_clean = reference_conditions['Fx_left_wing_root_lst'][2]
                Fy_left_wing_root_clean = reference_conditions['Fy_left_wing_root_lst'][2]
                Fz_left_wing_root_clean = reference_conditions['Fz_left_wing_root_lst'][2]
            elif load_factor == -1:
                Mx_right_wing_root_clean = reference_conditions['Mx_right_wing_root_lst'][0]
                My_right_wing_root_clean = reference_conditions['My_right_wing_root_lst'][0]
                Mz_right_wing_root_clean = reference_conditions['Mz_right_wing_root_lst'][0]
                Fx_right_wing_root_clean = reference_conditions['Fx_right_wing_root_lst'][0]
                Fy_right_wing_root_clean = reference_conditions['Fy_right_wing_root_lst'][0]
                Fz_right_wing_root_clean = reference_conditions['Fz_right_wing_root_lst'][0]

                Mx_left_wing_root_clean = reference_conditions['Mx_left_wing_root_lst'][0]
                My_left_wing_root_clean = reference_conditions['My_left_wing_root_lst'][0]
                Mz_left_wing_root_clean = reference_conditions['Mz_left_wing_root_lst'][0]
                Fx_left_wing_root_clean = reference_conditions['Fx_left_wing_root_lst'][0]
                Fy_left_wing_root_clean = reference_conditions['Fy_left_wing_root_lst'][0]
                Fz_left_wing_root_clean = reference_conditions['Fz_left_wing_root_lst'][0]
            elif load_factor == 2:
                Mx_right_wing_root_clean = reference_conditions['Mx_right_wing_root_lst'][3]
                My_right_wing_root_clean = reference_conditions['My_right_wing_root_lst'][3]
                Mz_right_wing_root_clean = reference_conditions['Mz_right_wing_root_lst'][3]
                Fx_right_wing_root_clean = reference_conditions['Fx_right_wing_root_lst'][3]
                Fy_right_wing_root_clean = reference_conditions['Fy_right_wing_root_lst'][3]
                Fz_right_wing_root_clean = reference_conditions['Fz_right_wing_root_lst'][3]

                Mx_left_wing_root_clean = reference_conditions['Mx_left_wing_root_lst'][3]
                My_left_wing_root_clean = reference_conditions['My_left_wing_root_lst'][3]
                Mz_left_wing_root_clean = reference_conditions['Mz_left_wing_root_lst'][3]
                Fx_left_wing_root_clean = reference_conditions['Fx_left_wing_root_lst'][3]
                Fy_left_wing_root_clean = reference_conditions['Fy_left_wing_root_lst'][3]
                Fz_left_wing_root_clean = reference_conditions['Fz_left_wing_root_lst'][3]
            else:
                # Take the 1g case as the reference case
                Mx_right_wing_root_clean = reference_conditions['Mx_right_wing_root_lst'][1]
                My_right_wing_root_clean = reference_conditions['My_right_wing_root_lst'][1]
                Mz_right_wing_root_clean = reference_conditions['Mz_right_wing_root_lst'][1]
                Fx_right_wing_root_clean = reference_conditions['Fx_right_wing_root_lst'][1]
                Fy_right_wing_root_clean = reference_conditions['Fy_right_wing_root_lst'][1]
                Fz_right_wing_root_clean = reference_conditions['Fz_right_wing_root_lst'][1]

                Mx_left_wing_root_clean = reference_conditions['Mx_left_wing_root_lst'][1]
                My_left_wing_root_clean = reference_conditions['My_left_wing_root_lst'][1]
                Mz_left_wing_root_clean = reference_conditions['Mz_left_wing_root_lst'][1]
                Fx_left_wing_root_clean = reference_conditions['Fx_left_wing_root_lst'][1]
                Fy_left_wing_root_clean = reference_conditions['Fy_left_wing_root_lst'][1]
                Fz_left_wing_root_clean = reference_conditions['Fz_left_wing_root_lst'][1]

            baseline_params['Cd_ind_clean'] = Cd_ind_clean

            ## Dependent on set load factor
            # Left wing
            baseline_params['Mx_MP_%i' %(self.n_monpnt_per_wing-1)] = Mx_left_wing_root_clean
            baseline_params['My_MP_%i' %(self.n_monpnt_per_wing-1)] = My_left_wing_root_clean
            baseline_params['Mz_MP_%i' %(self.n_monpnt_per_wing-1)] = Mz_left_wing_root_clean
            baseline_params['Fx_MP_%i' %(self.n_monpnt_per_wing-1)] = Fx_left_wing_root_clean
            baseline_params['Fy_MP_%i' %(self.n_monpnt_per_wing-1)] = Fy_left_wing_root_clean
            baseline_params['Fz_MP_%i' %(self.n_monpnt_per_wing-1)] = Fz_left_wing_root_clean
            # Right wing
            baseline_params['Mx_MP_%i' %self.n_monpnt_per_wing] = Mx_right_wing_root_clean
            baseline_params['My_MP_%i' %self.n_monpnt_per_wing] = My_right_wing_root_clean
            baseline_params['Mz_MP_%i' %self.n_monpnt_per_wing] = Mz_right_wing_root_clean
            baseline_params['Fx_MP_%i' %self.n_monpnt_per_wing] = Fx_right_wing_root_clean
            baseline_params['Fy_MP_%i' %self.n_monpnt_per_wing] = Fy_right_wing_root_clean
            baseline_params['Fz_MP_%i' %self.n_monpnt_per_wing] = Fz_right_wing_root_clean

            ## For Roll (Nz = 1g)
            # Left wing
            # NOTE (cleanup): left-wing reference entries (roll/pos_MLA/neg_MLA) use the RIGHT-wing root loads (symmetry assumed?).
            baseline_params['Mx_MP_%i_roll' %(self.n_monpnt_per_wing-1)] = reference_conditions['Mx_right_wing_root_lst'][1]
            baseline_params['My_MP_%i_roll' %(self.n_monpnt_per_wing-1)] = reference_conditions['My_right_wing_root_lst'][1]
            baseline_params['Mz_MP_%i_roll' %(self.n_monpnt_per_wing-1)] = reference_conditions['Mz_right_wing_root_lst'][1]
            baseline_params['Fx_MP_%i_roll' %(self.n_monpnt_per_wing-1)] = reference_conditions['Fx_right_wing_root_lst'][1]
            baseline_params['Fy_MP_%i_roll' %(self.n_monpnt_per_wing-1)] = reference_conditions['Fy_right_wing_root_lst'][1]
            baseline_params['Fz_MP_%i_roll' %(self.n_monpnt_per_wing-1)] = reference_conditions['Fz_right_wing_root_lst'][1]
            # Right wing
            baseline_params['Mx_MP_%i_roll' %self.n_monpnt_per_wing] = reference_conditions['Mx_right_wing_root_lst'][1]
            baseline_params['My_MP_%i_roll' %self.n_monpnt_per_wing] = reference_conditions['My_right_wing_root_lst'][1]
            baseline_params['Mz_MP_%i_roll' %self.n_monpnt_per_wing] = reference_conditions['Mz_right_wing_root_lst'][1]
            baseline_params['Fx_MP_%i_roll' %self.n_monpnt_per_wing] = reference_conditions['Fx_right_wing_root_lst'][1]
            baseline_params['Fy_MP_%i_roll' %self.n_monpnt_per_wing] = reference_conditions['Fy_right_wing_root_lst'][1]
            baseline_params['Fz_MP_%i_roll' %self.n_monpnt_per_wing] = reference_conditions['Fz_right_wing_root_lst'][1]

            ## For MLA (2.5g pull up manoeuvre)
            # Left wing
            baseline_params['Mx_MP_%i_pos_MLA' %(self.n_monpnt_per_wing-1)] = reference_conditions['Mx_right_wing_root_lst'][2]
            baseline_params['My_MP_%i_pos_MLA' %(self.n_monpnt_per_wing-1)] = reference_conditions['My_right_wing_root_lst'][2]
            baseline_params['Mz_MP_%i_pos_MLA' %(self.n_monpnt_per_wing-1)] = reference_conditions['Mz_right_wing_root_lst'][2]
            baseline_params['Fx_MP_%i_pos_MLA' %(self.n_monpnt_per_wing-1)] = reference_conditions['Fx_right_wing_root_lst'][2]
            baseline_params['Fy_MP_%i_pos_MLA' %(self.n_monpnt_per_wing-1)] = reference_conditions['Fy_right_wing_root_lst'][2]
            baseline_params['Fz_MP_%i_pos_MLA' %(self.n_monpnt_per_wing-1)] = reference_conditions['Fz_right_wing_root_lst'][2]
            # Right wing
            baseline_params['Mx_MP_%i_pos_MLA' %self.n_monpnt_per_wing] = reference_conditions['Mx_right_wing_root_lst'][2]
            baseline_params['My_MP_%i_pos_MLA' %self.n_monpnt_per_wing] = reference_conditions['My_right_wing_root_lst'][2]
            baseline_params['Mz_MP_%i_pos_MLA' %self.n_monpnt_per_wing] = reference_conditions['Mz_right_wing_root_lst'][2]
            baseline_params['Fx_MP_%i_pos_MLA' %self.n_monpnt_per_wing] = reference_conditions['Fx_right_wing_root_lst'][2]
            baseline_params['Fy_MP_%i_pos_MLA' %self.n_monpnt_per_wing] = reference_conditions['Fy_right_wing_root_lst'][2]
            baseline_params['Fz_MP_%i_pos_MLA' %self.n_monpnt_per_wing] = reference_conditions['Fz_right_wing_root_lst'][2]

            ## For MLA (-1g push over manoeuvre)
            # Left wing
            baseline_params['Mx_MP_%i_neg_MLA' %(self.n_monpnt_per_wing-1)] = reference_conditions['Mx_right_wing_root_lst'][0]
            baseline_params['My_MP_%i_neg_MLA' %(self.n_monpnt_per_wing-1)] = reference_conditions['My_right_wing_root_lst'][0]
            baseline_params['Mz_MP_%i_neg_MLA' %(self.n_monpnt_per_wing-1)] = reference_conditions['Mz_right_wing_root_lst'][0]
            baseline_params['Fx_MP_%i_neg_MLA' %(self.n_monpnt_per_wing-1)] = reference_conditions['Fx_right_wing_root_lst'][0]
            baseline_params['Fy_MP_%i_neg_MLA' %(self.n_monpnt_per_wing-1)] = reference_conditions['Fy_right_wing_root_lst'][0]
            baseline_params['Fz_MP_%i_neg_MLA' %(self.n_monpnt_per_wing-1)] = reference_conditions['Fz_right_wing_root_lst'][0]
            # Right wing
            baseline_params['Mx_MP_%i_neg_MLA' %self.n_monpnt_per_wing] = reference_conditions['Mx_right_wing_root_lst'][0]
            baseline_params['My_MP_%i_neg_MLA' %self.n_monpnt_per_wing] = reference_conditions['My_right_wing_root_lst'][0]
            baseline_params['Mz_MP_%i_neg_MLA' %self.n_monpnt_per_wing] = reference_conditions['Mz_right_wing_root_lst'][0]
            baseline_params['Fx_MP_%i_neg_MLA' %self.n_monpnt_per_wing] = reference_conditions['Fx_right_wing_root_lst'][0]
            baseline_params['Fy_MP_%i_neg_MLA' %self.n_monpnt_per_wing] = reference_conditions['Fy_right_wing_root_lst'][0]
            baseline_params['Fz_MP_%i_neg_MLA' %self.n_monpnt_per_wing] = reference_conditions['Fz_right_wing_root_lst'][0]

        except Exception as err:
            print('Error: ', err)
            raise Exception('Error in extracting the clean Cd_ind and Mx_right_wing_root_clean')

        # Generate the initial guess for the control points
        # Creates a dictionary where the initial guess is zero for all the control points
        CP_initial_guess_dict = self.generate_CP_initial_guess(movable_regions, LK_params)

        ## Update the downwash limits for the movable regions using the HQ results
        # Save the upper and lower limits in the self. variables (to be used in the MLA optimisation)
        self.wj_lower_dict = {}
        self.wj_upper_dict = {}

        # Step 6: Create a new script containing the optimisation problem
        try:
            lines_to_write = []
            lines_to_write.append('# Import necesarry packages and functions \n')
            lines_to_write.append('import numpy as np \n')
            lines_to_write.append('import openmdao.api as om \n')

            lines_to_write.append('# To copy results \n')
            lines_to_write.append('from loadskernel.Movable_Parameterisation.openMDAO_scripts.Create_LK_model import copy_results \n')

            lines_to_write.append('# Import the new class file. The new class file is generated in the class folder which is located inside the optimisation script folder \n')
            lines_to_write.append('import sys \n')
            lines_to_write.append('sys.path.append(\'%s\') \n' %self.path_output_new_baseline_class)

            # Import the new class file. The new class file is generated in the class folder which is located inside the optimisation script folder
            lines_to_write.append('from %s import LoadsKernel_steady_arbitrary_movable \n' %new_class_file_name)

            path_output_optimisation_prob = self.path_input
            optimisation_information_filename = 'Opt_info_%s' %self.job_name
            optimisation_information_file = path_output_optimisation_prob + optimisation_information_filename + '.npy'
            lines_to_write.append('# Load optimisation information \n')
            lines_to_write.append('optimisation_information = np.load(\'%s\', allow_pickle = True).item() \n' %optimisation_information_file)

            lines_to_write.append('optimiser_driver = optimisation_information[\'optimiser_driver\'] \n')
            lines_to_write.append('optimiser_name = optimisation_information[\'optimiser_name\'] \n')
            lines_to_write.append('objective = optimisation_information[\'objective\'] \n')
            lines_to_write.append('job_name = optimisation_information[\'job_name\'] \n')
            lines_to_write.append('problem_name = optimisation_information[\'problem_name\'] \n')
            lines_to_write.append('lower_downwash = optimisation_information[\'lower_downwash\'] \n')
            lines_to_write.append('upper_downwash = optimisation_information[\'upper_downwash\'] \n')
            lines_to_write.append('wj_lower_dict = optimisation_information[\'wj_lower_dict\'] \n')
            lines_to_write.append('wj_upper_dict = optimisation_information[\'wj_upper_dict\'] \n')
            lines_to_write.append('lower_AoA = optimisation_information[\'lower_AoA\'] \n')
            lines_to_write.append('upper_AoA = optimisation_information[\'upper_AoA\'] \n')
            lines_to_write.append('lower_eta = optimisation_information[\'lower_eta\'] \n')
            lines_to_write.append('upper_eta = optimisation_information[\'upper_eta\'] \n')
            lines_to_write.append('limit_loads = optimisation_information[\'limit_loads\'] \n')
            lines_to_write.append('lower_hinge_moment = optimisation_information[\'lower_hinge_moment\'] \n')
            lines_to_write.append('upper_hinge_moment = optimisation_information[\'upper_hinge_moment\'] \n')
            lines_to_write.append('analysis_params = optimisation_information[\'analysis_params\'] \n')
            lines_to_write.append('LK_params = optimisation_information[\'LK_params\'] \n')
            lines_to_write.append('baseline_params = optimisation_information[\'baseline_params\'] \n')
            lines_to_write.append('movable_regions = optimisation_information[\'movable_regions_roll\'] \n')
            lines_to_write.append('alpha_lower = optimisation_information[\'alpha_lower\'] \n')
            lines_to_write.append('alpha_upper = optimisation_information[\'alpha_upper\'] \n')
            lines_to_write.append('beta_upper = optimisation_information[\'beta_upper\'] \n')
            lines_to_write.append('wj_lower = optimisation_information[\'wj_lower\'] \n')
            lines_to_write.append('wj_upper_flap = optimisation_information[\'wj_upper_flap\'] \n')
            if has_pushover:
                lines_to_write.append('wj_lower_flap = optimisation_information[\'wj_lower_flap\'] \n')
            lines_to_write.append('wj_upper = optimisation_information[\'wj_upper\'] \n')
            lines_to_write.append('lower_stabiliser = optimisation_information[\'lower_stabiliser\'] \n')
            lines_to_write.append('upper_stabiliser = optimisation_information[\'upper_stabiliser\'] \n')

            lines_to_write.append('# Optimisation function \n')

            lines_to_write.append('# Extract necessary properties  \n')
            lines_to_write.append('path_output_history = LK_params[\'path_output_history\']  \n')
            lines_to_write.append('#Create the optimisation problem/loop \n')
            lines_to_write.append('# Create a new optimisation problem \n')
            lines_to_write.append('prob = om.Problem(name = problem_name) \n')

            lines_to_write.append('# Add subsystem \n')

            lines_to_write.append('# Promote all inputs and outputs \n')
            lines_to_write.append('promotes_input_lst = [\'*\'] \n')
            lines_to_write.append('promotes_output_lst = [\'*\'] \n')

            lines_to_write.append('# Look into what promotes_input does inside add_subsystem \n')
            if parallel:
                lines_to_write.append('prob.model.add_subsystem(\'loads_kernel\', LoadsKernel_steady_arbitrary_movable(analysis_params=analysis_params, LK_params=LK_params, baseline_params=baseline_params, movable_regions=movable_regions, num_par_fd=%i), promotes_inputs=promotes_input_lst, promotes_outputs=promotes_output_lst); \n' %self.num_par_fd)
            else:
                lines_to_write.append('prob.model.add_subsystem(\'loads_kernel\', LoadsKernel_steady_arbitrary_movable(analysis_params=analysis_params, LK_params=LK_params, baseline_params=baseline_params, movable_regions=movable_regions), promotes_inputs=promotes_input_lst, promotes_outputs=promotes_output_lst); \n')

            lines_to_write.append('#### Define the driver and optimization problem \n')

            lines_to_write.append('# Optimiser properties \n')
            lines_to_write.append('if optimiser_driver == \'pyOptSparse\': #optimiser_name == \'IPOPT\':  \n')
            lines_to_write.append('    prob.driver = om.pyOptSparseDriver() \n')
            lines_to_write.append('    prob.driver.options[\'optimizer\'] = optimiser_name \n')
            lines_to_write.append('    prob.driver.options[\'gradient_method\'] = \'openmdao\' #\'pyopt_fd\'  \n')
            lines_to_write.append('    prob.driver.options[\'hotstart_file\'] = path_output_history+"opt_hist_%s.out" %problem_name  \n')
            lines_to_write.append('    prob.driver.options[\'hist_file\'] = path_output_history+"opt_hist_%s.out" %problem_name  \n')

            lines_to_write.append('elif optimiser_driver ==  \'Scipy\': # optimiser_name == \'SLSQP\':  \n')
            lines_to_write.append('    prob.driver = om.ScipyOptimizeDriver() \n')
            lines_to_write.append('    prob.driver.options[\'optimizer\'] = optimiser_name \n')
            lines_to_write.append('    prob.driver.options[\'tol\'] = 1e-8 \n')

            lines_to_write.append('elif optimiser_driver in [\'DoE\', \'DOE\', \'doe\']: \n') #== \'DoE\':  \n')
            lines_to_write.append('    prob.driver = om.DOEDriver(om.UniformGenerator(num_samples=1000)) \n')

            lines_to_write.append('# Recording options \n')
            lines_to_write.append('prob.driver.recording_options[\'includes\'] = [\'*\']  \n')
            lines_to_write.append('prob.driver.recording_options[\'record_objectives\'] = True  \n')
            lines_to_write.append('prob.driver.recording_options[\'record_constraints\'] = True  \n')
            lines_to_write.append('prob.driver.recording_options[\'record_desvars\'] = True  \n')
            lines_to_write.append('prob.driver.recording_options[\'record_inputs\'] = True  \n')
            lines_to_write.append('prob.driver.recording_options[\'record_outputs\'] = True  \n')
            lines_to_write.append('prob.driver.recording_options[\'record_residuals\'] = True  \n')

            lines_to_write.append('prob.driver.add_recorder(om.SqliteRecorder(path_output_history+"cases_%s.sql" %(problem_name)))  \n')

            lines_to_write.append('## Define the design variables and their constraints  \n')

            lines_to_write.append('# Lower and upper bounds of the design variables  \n')
            lines_to_write.append('# lower_downwash: lower bound of design variable  \n')
            lines_to_write.append('# upper_downwash: upper bund of design variable  \n')

            lines_to_write.append('# Add downwash constraint  \n')
            lines_to_write.append('# wj_lower: lower constraint value on design variable \n')
            lines_to_write.append('# wj_upper: upper constraint value n design variable  \n')

            lines_to_write.append('# Add design variables and constraints  \n')
            lines_to_write.append('# The number of design variables and constraints is dependent on the user input (n_spanwise_positions * n_chordwise_positions * n_regions) and dependent on the symmetry of the problem  \n')
            lines_to_write.append('# Also it depends if the region is rigid or not  \n')

            keys = movable_regions.keys()
            keys = [*keys][:-2]
            region_number = 0
            for key in keys:
                # Get control points
                control_points = movable_regions[key]['control_points']
                n_control_points = len(control_points)
                n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                chordwise_morphing = movable_regions[key]['chordwise_morphing']

                if region_number == 0 and 'flap' in movable_regions[key]['symmetric']:
                    # Add design variables and constraints on design variables in first region
                    jdx = 0
                    for i in range(n_control_points):
                        # Add design variable

                        if chordwise_morphing:
                            # Add constraint on design variable (only to CPs which cannot move)
                            # NOTE (cleanup): both branches of this constrained_cps test write identical bounds in some places.
                            if i in self.constrained_cps and len(self.constrained_cps) > 0:
                                lines_to_write.append('prob.model.add_design_var(\'%s_HQ\', lower=0, upper=beta_upper) \n' %(control_points[i]))
                            else:
                                lines_to_write.append('prob.model.add_design_var(\'%s_HQ\', lower=0, upper=beta_upper) \n' %(control_points[i]))

                        else:

                            if (i+1)%n_chordwise_positions == 0:
                                ## In case of using the same chordwise values for the same spanwise position

                                # Add constraint on design variable (only to CPs which cannot move) --> During MLA, the constrainted CPs can only move downwards --> Have flap like behaviour
                                if jdx in self.constrained_cps and len(self.constrained_cps) > 0:
                                    lines_to_write.append('prob.model.add_design_var(\'%s_HQ\', lower=0, upper=beta_upper) \n' %(control_points[jdx]))
                                else:
                                    lines_to_write.append('prob.model.add_design_var(\'%s_HQ\', lower=0, upper=beta_upper) \n' %(control_points[jdx]))

                                jdx += 1

                        region_number += 1 # Update region number such that in the next loop the symmetry is checked
                else:
                    # NOTE (cleanup): previous region found from the last character of the key; breaks for >= 10 regions.
                    prev_key = keys[int(key[-1]) - 1]

                    if (movable_regions[key]['symmetric'] == movable_regions[prev_key]['symmetric']):
                        # The region is symmetric to a previously defined region, no need to update the control points
                        pass
                    elif 'flaperon_right' in movable_regions[key]['symmetric'] and 'flaperon_left' in movable_regions[prev_key]['symmetric']:
                        # The region is the flap component of the flaperon. The control points are symmetric and hence, we do not need to update the control points
                        pass
                    elif 'flap_LE_right' in movable_regions[key]['symmetric'] and 'flap_LE_left' in movable_regions[prev_key]['symmetric']:
                        # Mirrored leading-edge flap region: shares the control points of the left region
                        pass
                    elif 'flaperon_LE_right' in movable_regions[key]['symmetric'] and 'flaperon_LE_left' in movable_regions[prev_key]['symmetric']:
                        # Mirrored leading-edge flaperon region: shares the control points of the left region
                        pass

                    elif 'right_roll' in movable_regions[key]['symmetric'] and 'left_roll' in movable_regions[prev_key]['symmetric'] and self.anti_symmetric_roll:
                        # The aileron component of the flaperon region. The control points are anti-symmetric and hence, we do not need to update the control points
                        pass

                    else:
                        for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                            if cp_index in self.constrained_cps and len(self.constrained_cps) > 0:
                                lines_to_write.append('prob.model.add_design_var(\'%s_HQ\', lower=0, upper=alpha_upper) \n' %(cp_name))
                            else:
                                lines_to_write.append('prob.model.add_design_var(\'%s_HQ\', lower=0, upper=alpha_upper) \n' %(cp_name))

            lines_to_write.append('# Add constraints based on analysis outputs  \n')
            # Add constraints on the design variables (downwash values in flaperon region)
            keys = movable_regions.keys()
            keys = [*keys][:-2]
            region_number = 0
            for key in keys:
                control_points = movable_regions[key]['control_points']
                n_control_points = len(control_points)
                n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                chordwise_morphing = movable_regions[key]['chordwise_morphing']

                # NOTE (cleanup): previous region found from the last character of the key; breaks for >= 10 regions.
                prev_key = keys[int(key[-1]) - 1]
                if 'flaperon_left' in movable_regions[key]['symmetric']:

                    # The region is part of a flaperon region. We need to add a constraint on the sum of the aileron and flap inside the flaperon region

                    # Add constraint on the sum of the aileron and flap inside the flaperon region
                    for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                        lines_to_write.append('prob.model.add_constraint(\'Flaperon_%s_MLA\', lower=wj_lower, upper=wj_upper_flap) \n' %cp_name)
                        if has_pushover:
                            lines_to_write.append('prob.model.add_constraint(\'Flaperon_%s_MLA_pushover\', lower=wj_lower, upper=wj_upper_flap) \n' %cp_name)
                            lines_to_write.append('prob.model.add_constraint(\'Flaperon_%s_HQ_approach\', lower=wj_lower, upper=wj_upper_flap) \n' %cp_name)
                            lines_to_write.append('prob.model.add_constraint(\'Flaperon_%s_HQ_cruise\', lower=wj_lower, upper=wj_upper_flap) \n' %cp_name)
                        elif not has_approach:
                            lines_to_write.append('prob.model.add_constraint(\'Flaperon_%s_HQ_cruise\', lower=wj_lower, upper=wj_upper_flap) \n' %cp_name)
                        elif has_GLA:
                            lines_to_write.append('prob.model.add_constraint(\'Flaperon_%s_HQ_approach\', lower=wj_lower, upper=wj_upper_flap) \n' %cp_name)
                            lines_to_write.append('prob.model.add_constraint(\'Flaperon_%s_HQ_cruise\', lower=wj_lower, upper=wj_upper_flap) \n' %cp_name)

            load_constraints_lst = []
            for monpnt in monpnt_name_lst:
                # Run through all the monitoring points
                for load_type in self.load_types:
                    # Run through all the different load types (Fx, Fy, Fz, Mx, My, Mz)
                    lines_to_write.append('prob.model.add_constraint(\'%s_%s_MLA\', lower=limit_loads[\'%s_%s_min\']/limit_loads[\'%s_%s_max\'], upper=limit_loads[\'%s_%s_max\']/limit_loads[\'%s_%s_max\'])  \n' %(load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt))
                    if has_pushover:
                        lines_to_write.append('prob.model.add_constraint(\'%s_%s_MLA_pushover\', lower=limit_loads[\'%s_%s_min\']/limit_loads[\'%s_%s_max\'], upper=limit_loads[\'%s_%s_max\']/limit_loads[\'%s_%s_max\'])  \n' %(load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt))
                    load_constraints_lst.append('%s_%s' %(load_type, monpnt))

            for monpnt in monpnt_name_lst:
                # Run through all the monitoring points
                for load_type in self.load_types:
                    if has_approach:
                        # Run through all the different load types (Fx, Fy, Fz, Mx, My, Mz)
                        lines_to_write.append('prob.model.add_constraint(\'%s_%s_HQ_approach\', lower=limit_loads[\'%s_%s_min\']/limit_loads[\'%s_%s_max\'], upper=limit_loads[\'%s_%s_max\']/limit_loads[\'%s_%s_max\'])  \n' %(load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt))
                    load_constraints_lst.append('%s_%s_HQ_approach' %(load_type, monpnt))
                    lines_to_write.append('prob.model.add_constraint(\'%s_%s_HQ_cruise\', lower=limit_loads[\'%s_%s_min\']/limit_loads[\'%s_%s_max\'], upper=limit_loads[\'%s_%s_max\']/limit_loads[\'%s_%s_max\'])  \n' %(load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt))
                    load_constraints_lst.append('%s_%s_HQ_cruise' %(load_type, monpnt))
            if has_approach:

                lines_to_write.append('prob.model.add_constraint(\'aileron_downwash_HQ_approach\', lower=0.1, upper=upper_downwash)  \n' )
            lines_to_write.append('prob.model.add_constraint(\'aileron_downwash_HQ_cruise\', lower=0.1, upper=upper_downwash)  \n' )
            if has_approach:

                ## HQ approach constraints
                lines_to_write.append('prob.model.add_constraint(\'AoA_HQ_approach\', lower=lower_AoA, upper=upper_AoA)  \n')
                lines_to_write.append('prob.model.add_constraint(\'stabiliser_HQ_approach\', lower=lower_stabiliser, upper=upper_stabiliser)  \n')

            ## HQ cruise constraints
            lines_to_write.append('prob.model.add_constraint(\'AoA_HQ_cruise\', lower=lower_AoA, upper=upper_AoA)  \n')
            lines_to_write.append('prob.model.add_constraint(\'stabiliser_HQ_cruise\', lower=lower_stabiliser, upper=upper_stabiliser)  \n')

            lines_to_write.append('prob.model.add_constraint(\'AoA_MLA\', lower=lower_AoA, upper=upper_AoA)  \n')
            lines_to_write.append('prob.model.add_constraint(\'stabiliser_MLA\', lower=lower_stabiliser, upper=upper_stabiliser)  \n')
            if has_pushover:

                ## MLA pushover constraints
                lines_to_write.append('prob.model.add_constraint(\'AoA_MLA_pushover\', lower=lower_AoA, upper=upper_AoA)  \n')
                lines_to_write.append('prob.model.add_constraint(\'stabiliser_MLA_pushover\', lower=lower_stabiliser, upper=upper_stabiliser)  \n')

            if max_hinge_moment is not None:
                if not has_approach:
                    ## Add constraints on the total hinge moment
                    lines_to_write.append('# Add constraints on the total hinge moment of MLA component only (\'total_hinge_moment\')  \n')
                    lines_to_write.append('prob.model.add_constraint(\'total_hinge_moment\', equals=%.2f*%.2f)  \n' %(epsilon, max_hinge_moment))
                else:
                    ## Add constraints on the total hinge moment
                    lines_to_write.append('# Add constraints on the total hinge moment of MLA component only (\'summed_hinge_moment_MLA\')  \n')
                    lines_to_write.append('prob.model.add_constraint(\'summed_hinge_moment_MLA\', equals=%.2f*%.2f)  \n' %(epsilon, max_hinge_moment))

            lines_to_write.append('# Specify Objective  \n')
            lines_to_write.append('print(objective)  \n')
            lines_to_write.append('prob.model.add_objective(objective)  \n')

            lines_to_write.append('# Call setup  \n')
            lines_to_write.append('prob.setup()  \n')

            lines_to_write.append('# Set initial guess. Using initial guesses in list in script used to generate this .py script \n')
            keys = movable_regions.keys()
            keys = [*keys][:-2]
            region_number = 0
            for key in keys:
                # Get control points
                control_points = movable_regions[key]['control_points']
                n_control_points = len(control_points)
                chordwise_morphing = movable_regions[key]['chordwise_morphing']
                n_chordwise_positions = movable_regions[key]['n_chordwise_positions']

                if region_number == 0 and 'flap' in movable_regions[key]['symmetric']:
                    if not has_approach:
                        # Add initial guess in first region
                        jdx = 0
                        for i in range(n_control_points):
                            if chordwise_morphing:
                                # NOTE (cleanup): condition is '>' while the comment says 'first 3'; the multiple-HQ variant uses '<'.
                                if i > n_chordwise_positions*3: # Only for the first 3 spanwise positions, apply the initial guess
                                    lines_to_write.append('prob.set_val(\'%s_HQ\', %f) \n' %(control_points[i], self.cp_initial))
                                else:
                                    lines_to_write.append('prob.set_val(\'%s_HQ\', %f) \n' %(control_points[i], 0.0))

                            else:
                                if (i+1)%n_chordwise_positions == 0:
                                    # NOTE (cleanup): '>' here vs '< 3' in the multiple-HQ variant (inverted?).
                                    if jdx > 3:
                                        lines_to_write.append('prob.set_val(\'%s_HQ\', %f) \n' %(control_points[jdx], self.cp_initial))
                                    else:
                                        lines_to_write.append('prob.set_val(\'%s_HQ\', %f) \n' %(control_points[jdx], 0.0))

                                    ## In case of using the same chordwise values for the same spanwise position
                                    jdx += 1
                    else:
                        # Add initial guess in first region
                        for cp_index, cp_name in self._region_control_points(control_points, n_chordwise_positions, chordwise_morphing):
                            lines_to_write.append('prob.set_val(\'%s_HQ\', %f) \n' %(cp_name, 0))

                    region_number += 1 # Update region number such that in the next loop the symmetry is checked
                else:
                    # NOTE (cleanup): previous region found from the last character of the key; breaks for >= 10 regions.
                    prev_key = keys[int(key[-1]) - 1]
                    if (movable_regions[key]['symmetric'] == movable_regions[prev_key]['symmetric']):
                        # The region is symmetric to a previously defined region, no need to update the control points
                        pass
                    elif 'flaperon_right' in movable_regions[key]['symmetric'] and 'flaperon_left' in movable_regions[prev_key]['symmetric']:
                        # The region is the flap component of the flaperon. The control points are symmetric and hence, we do not need to update the control points
                        pass
                    elif 'flap_LE_right' in movable_regions[key]['symmetric'] and 'flap_LE_left' in movable_regions[prev_key]['symmetric']:
                        # Mirrored leading-edge flap region: shares the control points of the left region
                        pass
                    elif 'flaperon_LE_right' in movable_regions[key]['symmetric'] and 'flaperon_LE_left' in movable_regions[prev_key]['symmetric']:
                        # Mirrored leading-edge flaperon region: shares the control points of the left region
                        pass

                    elif 'right_roll' in movable_regions[key]['symmetric'] and 'left_roll' in movable_regions[prev_key]['symmetric'] and self.anti_symmetric_roll:
                        # The aileron component of the flaperon region. The control points are anti-symmetric and hence, we do not need to update the control points
                        pass

                    else:
                        # Add design variables and constraints on design variables in the next region (when no symmetry is present)
                        jdx = 0
                        for i in range(n_control_points):
                            if chordwise_morphing:
                                if not has_approach:
                                    ## When using different chordwise values for the same spanwise position
                                    if 'flaperon_left' in movable_regions[key]['symmetric']:
                                        # NOTE (cleanup): condition is '>' while the comment says 'first 3'; the multiple-HQ variant uses '<'.
                                        if i > n_chordwise_positions*3: # Only for the first 3 spanwise positions, apply the initial guess
                                            lines_to_write.append('prob.set_val(\'%s_HQ\', %f) \n' %(control_points[i], self.cp_initial))
                                        else:
                                            lines_to_write.append('prob.set_val(\'%s_HQ\', %f) \n' %(control_points[i], 0.0))

                                    else:
                                        if i < n_chordwise_positions*3: # Only for the first 3 spanwise positions, apply the initial guess
                                            lines_to_write.append('prob.set_val(\'%s_HQ\', %f) \n' %(control_points[i], self.cp_initial))
                                        else:
                                            lines_to_write.append('prob.set_val(\'%s_HQ\', %f) \n' %(control_points[i], 0.0))
                                else:
                                    ## When using different chordwise values for the same spanwise position

                                    if i < n_chordwise_positions*3: # Only for the first 3 spanwise positions, apply the initial guess
                                        lines_to_write.append('prob.set_val(\'%s_HQ\', %f) \n' %(control_points[i], self.cp_initial))
                                    else:
                                        lines_to_write.append('prob.set_val(\'%s_HQ\', %f) \n' %(control_points[i], 0.0))

                            else:

                                if (i+1)%n_chordwise_positions == 0:
                                    if not has_approach:
                                        ## In case of using the same chordwise values for the same spanwise position

                                        if 'flaperon_left' in movable_regions[key]['symmetric']:
                                            # NOTE (cleanup): '>' here vs '< 3' in the multiple-HQ variant (inverted?).
                                            if jdx > 3:
                                                lines_to_write.append('prob.set_val(\'%s_HQ\', %f) \n' %(control_points[jdx], self.cp_initial))
                                            else:
                                                lines_to_write.append('prob.set_val(\'%s_HQ\', %f) \n' %(control_points[jdx], 0.0))

                                        else:
                                            if jdx < 3:
                                                lines_to_write.append('prob.set_val(\'%s_HQ\', %f) \n' %(control_points[jdx], self.cp_initial))
                                            else:
                                                lines_to_write.append('prob.set_val(\'%s_HQ\', %f) \n' %(control_points[jdx], 0.0))
                                    else:
                                        ## In case of using the same chordwise values for the same spanwise position
                                        if jdx < 3:
                                            lines_to_write.append('prob.set_val(\'%s_HQ\', %f) \n' %(control_points[jdx], self.cp_initial))
                                        else:
                                            lines_to_write.append('prob.set_val(\'%s_HQ\', %f) \n' %(control_points[jdx], 0.0))
                                    jdx += 1
                                    # The jdx is updated when the number of chordwise positions is reached


            lines_to_write.append('print(\'Run Optimisation\') \n')
            lines_to_write.append('# Run the optimisation  \n')

            lines_to_write.append('try:  \n')
            lines_to_write.append('    fail = prob.run_driver() \n')
            lines_to_write.append('    # Reset all optimisation properties and allow for new optimisation \n')
            lines_to_write.append('    prob.cleanup() \n')

            lines_to_write.append('except Exception as e:  \n')
            lines_to_write.append('    print(job_name, \': Error in running optimisation: \', e)  \n')
            lines_to_write.append('    raise Exception(\'Error in running optimisation\')  \n')

            # Write new class used for the optimisation
            self.job_name = LK_params['job_name_global']
            path_output_optimisation_prob = self.path_output_new_baseline_class
            new_file_name = 'Optimise_%s' %self.job_name
            run_optimisation_script = path_output_optimisation_prob + new_file_name + '.py'
            new_optimisation_file = open(run_optimisation_script, 'w')

            for line in lines_to_write:
                new_optimisation_file.writelines(line)

            new_optimisation_file.close()

            print('Optimisation problem created')
        except Exception as e:
            print('Error in creating optimisation problem: ', e)
            raise ValueError('Error in creating optimisation problem')

        optimisation_information = {
            'optimiser_driver': self.optimiser_driver,
            'optimiser_name': self.optimiser_name,
            'objective': self.objective,
            'job_name': self.job_name,
            'problem_name': self.problem_name,
            'lower_downwash': self.lower_downwash,
            'upper_downwash': self.upper_downwash,
            'wj_lower_dict': self.wj_lower_dict,
            'wj_upper_dict': self.wj_upper_dict,
            'lower_AoA': lower_AoA,
            'upper_AoA': upper_AoA,
            'lower_eta': lower_eta,
            'upper_eta': upper_eta,
            'limit_loads': limit_loads,
            'lower_hinge_moment': self.lower_hinge_moment,
            'upper_hinge_moment': self.upper_hinge_moment,
            'analysis_params': analysis_params,
            'LK_params': LK_params,
            'baseline_params': baseline_params,
            'movable_regions_roll': movable_regions,
            'alpha_lower': self.alpha_lower,
            'alpha_upper': self.alpha_upper,
            'beta_upper': self.beta_upper,
            'wj_lower': self.wj_lower,
            'wj_upper_flap': self.wj_upper_flap,
            'wj_upper': self.wj_upper,
            'lower_stabiliser': -1*self.stabiliser_upper_limit,
            'upper_stabiliser': self.stabiliser_upper_limit
        }
        if has_pushover:
            optimisation_information['wj_lower_flap'] = self.wj_lower_flap

        # save optimisation_information
        path_output_optimisation_prob = self.path_input
        optimisation_information_filename = 'Opt_info_%s' %self.job_name
        optimisation_information_file = path_output_optimisation_prob + optimisation_information_filename + '.npy'
        np.save(optimisation_information_file, optimisation_information)

    def HQ_MLA_opt_multiple_HQ_conditions_parallel(self, epsilon, max_hinge_moment = None):
        """Set up the HQ + MLA optimisation with multiple HQ flight conditions and generate its script.

        Thin wrapper (merge A) for ``HQ_MLA_optimisation(epsilon, max_hinge_moment,
        load_cases=('HQ_approach', 'HQ_cruise', 'MLA'), use_nastran=False)``; see that
        method for the parameters, the generated files and the side effects.
        """
        return self.HQ_MLA_optimisation(epsilon, max_hinge_moment, load_cases=('HQ_approach', 'HQ_cruise', 'MLA'),
                                        use_nastran=False)


    def HQ_MLA_opt_NASTRAN_multiple_HQ_conditions_parallel(self, epsilon, max_hinge_moment = None):
        """NASTRAN (MONPNT3) variant of ``HQ_MLA_opt_multiple_HQ_conditions_parallel``.

        Thin wrapper (merge A) for ``HQ_MLA_optimisation(epsilon, max_hinge_moment,
        load_cases=('HQ_approach', 'HQ_cruise', 'MLA'), use_nastran=True)``; see that
        method for the parameters, the generated files and the side effects.
        """
        return self.HQ_MLA_optimisation(epsilon, max_hinge_moment, load_cases=('HQ_approach', 'HQ_cruise', 'MLA'),
                                        use_nastran=True)

    def HQ_MLA_opt_NASTRAN_multiple_HQ_conditions(self, epsilon, max_hinge_moment = None):
        """Set up the combined HQ + MLA optimisation for several HQ flight conditions (NASTRAN model).

        Thin wrapper (merge A) for ``HQ_MLA_optimisation(epsilon, max_hinge_moment,
        load_cases=('HQ_approach', 'HQ_cruise', 'MLA', 'MLA_pushover'), use_nastran=True)``; see that
        method for the parameters, the generated files and the side effects.
        """
        return self.HQ_MLA_optimisation(epsilon, max_hinge_moment, load_cases=('HQ_approach', 'HQ_cruise', 'MLA', 'MLA_pushover'),
                                        use_nastran=True)

    def HQ_MLA_opt_NASTRAN_cruise_HQ_conditions(self, epsilon, max_hinge_moment = None):
        """Set up the combined HQ + MLA optimisation with the HQ requirement at cruise only.

        Thin wrapper (merge A) for ``HQ_MLA_optimisation(epsilon, max_hinge_moment,
        load_cases=('HQ_cruise', 'MLA'), use_nastran=True)``; see that
        method for the parameters, the generated files and the side effects.
        """
        return self.HQ_MLA_optimisation(epsilon, max_hinge_moment, load_cases=('HQ_cruise', 'MLA'),
                                        use_nastran=True)

    def HQ_MLA_GLA_opt_NASTRAN_multiple_HQ_conditions(self, epsilon, max_hinge_moment = None):
        """Set up the combined HQ + MLA + GLA optimisation for several HQ conditions (NASTRAN model).

        Thin wrapper (merge A) for ``HQ_MLA_optimisation(epsilon, max_hinge_moment,
        load_cases=('HQ_approach', 'HQ_cruise', 'MLA', 'GLA'), use_nastran=True)``; see that
        method for the parameters, the generated files and the side effects.
        """
        return self.HQ_MLA_optimisation(epsilon, max_hinge_moment, load_cases=('HQ_approach', 'HQ_cruise', 'MLA', 'GLA'),
                                        use_nastran=True)

    def Steady_roll_downwash_optimisation_parallel(self, epsilon):
        """Set up the steady roll (HQ) downwash optimisation with parallel finite differences.

        Thin wrapper (merge C) for ``steady_downwash_optimisation(epsilon, case='roll', parallel=True)``;
        see that method for the parameters, the generated files and the side effects.
        """
        return self.steady_downwash_optimisation(epsilon, case='roll', parallel=True)

    def HQ_GLA_MLA_downwash_optimisation_parallel(self, N_FIR_coefficients, epsilon):
        """Set up the combined HQ (roll) + GLA + MLA downwash optimisation (parallel FD).

        Thin wrapper (merge B) for ``FIR_downwash_optimisation(N_FIR_coefficients, epsilon,
        region_sets=('roll', 'GLA', 'MLA'), parallel=True, use_nastran=False)``; see that method for the parameters, the
        generated files and the side effects.
        """
        return self.FIR_downwash_optimisation(N_FIR_coefficients, epsilon, region_sets=('roll', 'GLA', 'MLA'), parallel=True, use_nastran=False)

    def HQ_GLA_MLA_downwash_optimisation_pareto_parallel(self, N_FIR_coefficients, epsilon, MLA_value):
        """Pareto-front variant of the combined HQ + GLA + MLA optimisation set-up.

        Thin wrapper (merge B) for ``FIR_downwash_optimisation(N_FIR_coefficients, epsilon,
        region_sets=('roll', 'GLA', 'MLA'), parallel=True, use_nastran=False, MLA_value=MLA_value)``; see that method for the parameters, the
        generated files and the side effects.
        """
        return self.FIR_downwash_optimisation(N_FIR_coefficients, epsilon, region_sets=('roll', 'GLA', 'MLA'), parallel=True, use_nastran=False, MLA_value=MLA_value)

    def GLA_downwash_optimisation_parallel(self, N_FIR_coefficients, epsilon, movable_regions_GLA):
        """Set up a GLA-only FIR-controller optimisation (parallel FD).

        Simplified relative of :meth:`HQ_GLA_MLA_downwash_optimisation_parallel`: only the
        unsteady model is used (``multiple_models_steady=False``), the GLA movable regions are
        passed in, and every second region (``idx % 2 == 0``) contributes one control point
        (``control_points[0]``) with ``N_FIR_coefficients`` FIR design variables. Constraints:
        ``Flaperon_delta_<cp>`` in [0, max_downwash_val], monitoring-point loads (tips
        excluded), ``command_eta_GLA`` and ``AoA_GLA``. The compute lines are inserted after the
        simulation-outputs marker line of the template.

        Steps: (1) build the ``analysis_params`` and ``LK_params`` dictionaries from the
        attributes set in ``__init__`` and create the Loads Kernel model(s) via
        ``self.create_model()``; (2) collect ``baseline_params`` (downwash limits, epsilon,
        objective); (3) extract the model properties and define the movable regions;
        (4) generate a new OpenMDAO component file ``<path_output_new_baseline_class><job_name>.py``
        from the template 'loadskernel_GLA_arbitrary_movable_baseline_parallel.py', inserting generated inputs, outputs and compute lines at the
        marker lines; (5) read (or compute and save) the limit loads, AoA/elevator limits and
        reference (clean) root loads, file ``limits_<job_name>.npy`` in ``path_output_history``;
        (6) write the optimisation script ``Optimise_<job_name>.py`` (driver, design
        variables, constraints, objective, initial guesses) and save the settings it loads
        to ``<path_input>Opt_info_<job_name>.npy``.

        The optimisation itself is NOT run here; the generated ``Optimise_<job_name>.py``
        is executed separately (e.g. as an MPI job).
        Parameters
        ----------
        N_FIR_coefficients : int
            Number of FIR filter coefficients per control point (and for the elevator).
        epsilon : float
            Stored in ``baseline_params['epsilon']``.
        movable_regions_GLA : dict
            GLA movable-region definitions (per region: control_points, symmetric,
            n_chordwise_positions, chordwise_morphing, max_downwash_val, ...); the key
            ``'front_LE_HTP'`` is added in place.

        Returns
        -------
        None
        """

        # LoadsKernel run settings (i.e., which parts of the code to run)
        # During the optimisation only main is run
        pre=False
        main=True
        post=False
        test=False

        ## Dictionaries containing all analysis and LoadsKernel settings
        analysis_params = {
                        'n_spanwise_panels': self.n_spanwise_panels,
                        'n_chordwise_panels': self.n_chordwise_panels,
                        'manoeuvre': self.manoeuvre,
                        'load_factor': self.load_factor,
                        'Mach_number': self.Mach_number,
                        'Mach_number_cruise': self.Mach_number_cruise,
                        'Altitude_key': self.Altitude_key,
                        'Altitude_FL_cruise': self.altitude_FL_cruise,
                        'Mass_key': self.Mass_key,
                        'roll_rate': self.roll_rate,
                        'pitch_rate': self.pitch_rate,
                        'yaw_rate': self.yaw_rate,
                        'roll_rate_GLA': self.roll_rate_GLA,
                        'pitch_rate_GLA': self.pitch_rate_GLA,
                        'yaw_rate_GLA': self.yaw_rate_GLA,
                        'roll_acceleration': self.roll_acceleration,
                        'pitch_acceleration': self.pitch_acceleration,
                        'yaw_acceleration': self.yaw_acceleration,
                        'roll_acceleration_GLA': self.roll_acceleration_GLA,
                        'pitch_acceleration_GLA': self.pitch_acceleration_GLA,
                        'yaw_acceleration_GLA': self.yaw_acceleration_GLA,
                        'dynamic_downwash_key_roll': None, # Updated in the baseline file
                        'dynamic_downwash_key_GLA': None, # Updated in the baseline file
                        'dynamic_downwash_key': self.dynamic_downwash_key,
                        'avail_control_points': self.avail_control_points,
                        'n_wing_panels': self.n_wing_panels,
                        'N_FIR_coefficients': N_FIR_coefficients, # Number of FIR coefficients per control point
                        'dt': self.dt,
                        'dt_integration': self.dt_integration,
                        't_final': self.t_final,
                        'gust': self.gust,
                        'gust_gradient': self.gust_gradient,
                        'gust_orientation': self.gust_orientation,
                        'gust_para': self.gust_para,
                        'turbulence': self.turbulence,
                        'limit_turbulence': self.limit_turbulence,
                        'cs_signal': self.cs_signal,
                        'controller': self.controller,
                        'landinggear': self.landinggear,
                        'derivatives': self.derivatives,
                        'flutter': self.flutter,
                        'flutter_para': self.flutter_para,
                        'max_command_rate_xi_delta': self.max_command_rate_xi_delta,
                        'max_command_rate_eta_delta': self.max_command_rate_eta_delta,
                        'max_control_point_rate': self.max_control_point_rate,
                        'elev_time_delay': self.elev_time_delay,
                        'downwash_time_delay': self.downwash_time_delay
                        }

        LK_params = {'job_name': self.job_name,
                     'job_name_global': self.job_name,
                     'num_par_fd': self.num_par_fd,
                    'path_input': self.path_input,
                    'path_output': self.path_output,
                    'path_input_JCL': self.path_input_JCL,
                    'pre': pre,
                    'main': main,
                    'post': post,
                    'test': test,
                    'path_output_history': self.path_output_history,
                    'path_destination': self.path_destination,
                    'reports_folder': self.reports_folder,
                    'destination_folder': self.destination_folder,
                    'job_name_report': self.job_name,
                    'path_output_baseline_class': self.path_output_baseline_class,
                    'path_output_new_baseline_class': self.path_output_new_baseline_class,
                    'Ma_analysis': self.Mach_number,}

        # ----------- Start of analysis procedure -----------

        print('Start model creation')
        ## Step 1: Create the model (by running pre=True in LoadsKernel)

        # For determining number of models for parallel finite difference
        self.multiple_models_steady = False
        self.multiple_models_unsteady = True

        # Create unsteady model and steady model
        self.unsteady_model = True

        self.create_model()
        print('Model created')

        ## Step 2: Collect baseline parameters
        baseline_params = {}
        baseline_params['wj_upper'] = self.wj_upper
        baseline_params['wj_lower'] = self.wj_lower
        baseline_params['wj_upper_flap'] = self.wj_upper_flap
        baseline_params['HQ'] = False  # Specify that the load alleviation (MLA/GLA) analysis is being run
        baseline_params['optimisation_objective'] = self.objective
        baseline_params['hinge_moment_scaling_factor'] = self.hinge_moment_scaling_factor

        # Currently using different multiobjective output, where 'Coupled_objective_MLA' is the objective value = (1-epsilon)*summed_hinge_moment + epsilon*Mx_root_MLA/Mx_root_clean
        # We need to specify that epsilon is inside the baseline parameters

        # Save epsilon inside the baseline_params
        baseline_params['epsilon'] = epsilon

        # Save optimisation objective inside the baseline_params
        baseline_params['optimisation_objective'] = self.objective

        # Set the objective function output. Because we are analysing a multi-objective optimisation, the objective function is a dictionary containing the different objectives
        if baseline_params['optimisation_objective'] == 'MLA' or baseline_params['optimisation_objective'] == 'Cruise_perf':
            # Perform multi-objective optimisation
            self.objective = 'Objective_output'
            # epsilon is used as a constraint value to which the specific output needs to be equal. It is a fraction of the baseline value
            # For MLA we want epsilon to be 1 or smaller, and for cruise performance we want epsilon to be 1 or larger#

            # Set the epsilon value for the specific output
            if baseline_params['optimisation_objective'] == 'MLA':
                baseline_params['Mx_right_wing_root_goal'] = epsilon
            elif baseline_params['optimisation_objective'] == 'Cruise_perf':
                baseline_params['Cd_ind_goal'] = epsilon

        else:
            # Perform single-objective optimisation
            self.objective = self.objective
            # epsilon is used as a constraint value to which the specific output needs to be equal. It is a fraction of the baseline value
            # For MLA we want epsilon to be 1 or smaller, and for cruise performance we want epsilon to be 1 or larger

        print('Baseline parameters found')

        ## Step 3: Create the movable regions
        # Extract the model properties
        model_props = get_model_props(self.job_name, self.path_output, self.n_spanwise_panels, self.n_chordwise_panels, self.n_spanwise_panels_VTP, self.n_chordwise_panels_VTP, self.n_spanwise_panels_HTP, self.n_chordwise_panels_HTP, self.n_spanwise_panels_outboard, self.n_chordwise_panels_outboard, self.n_spanwise_panels_inboard, self.n_chordwise_panels_inboard)
        model_props['arbit_wing'] = self.arbit_wing
        analysis_params['model_props'] = model_props
        print('Model properties extracted')

        LE_HTP = model_props['LE_HTP']
        x_LE_HTP= LE_HTP[:, 0]
        y_LE_HTP= LE_HTP[:, 1]
        z_LE_HTP= LE_HTP[:, 2]

        # Determine front of the HTP (in chordwise direction, necessary for time delay of FIR filter)
        front_LE_HTP = np.min(x_LE_HTP)

        movable_regions_GLA['front_LE_HTP'] = front_LE_HTP

        # Step 4: Update the optimisation class to include all control points

        try:

            baseline_class_file = open(self.path_output_baseline_class + 'loadskernel_GLA_arbitrary_movable_baseline_parallel.py', 'r')
            print('Baseline class file opened')

            new_class_file_name = self.job_name

            new_class_file = open(self.path_output_new_baseline_class + new_class_file_name + '.py', 'w')

            lines = baseline_class_file.readlines()

            # Find the line where the control points are defined
            for line in lines:
                if 'self.add_input(\'baseline_key\', val=\'baseline\', desc=\'Key to update the control points\')' in line:
                    ## Add GLA controller parameters
                    # First add the FIR coefficients for the elevator
                    for j in range(N_FIR_coefficients):
                        new_CP_line = '        self.add_input(\'elevator_h%i\', val=0.0, desc=\'FIR coefficient elevator_h%i\') \n' %(j, j)
                        new_class_file.write(new_CP_line)

                    new_class_file.write('\n')

                    keys = movable_regions_GLA.keys()
                    keys = [*keys][:-2]
                    for idx, key in enumerate(keys):
                        control_points = movable_regions_GLA[key]['control_points'][0]
                        n_control_points = len(control_points)
                        n_chordwise_positions = movable_regions_GLA[key]['n_chordwise_positions']
                        chordwise_morphing = movable_regions_GLA[key]['chordwise_morphing']

                        if idx%2 == 0:
                            for j in range(N_FIR_coefficients):
                                new_CP_line = '        self.add_input(\'%s_h%i\', val=0.0, desc= \'FIR coefficient %s_h%i\') \n' %(control_points, j, control_points, j)
                                new_class_file.write(new_CP_line)

                    new_class_file.write('\n')

                    for idx, key in enumerate(keys):
                        control_points = movable_regions_GLA[key]['control_points'][0]
                        n_control_points = len(control_points)
                        n_chordwise_positions = movable_regions_GLA[key]['n_chordwise_positions']
                        chordwise_morphing = movable_regions_GLA[key]['chordwise_morphing']

                        if idx%2 == 0:
                            new_flaperon_line = '        self.add_output(\'Flaperon_delta_%s\', val=0.0, desc=\'Delta between GLA and HQ downwash values for flaperon region %s\') \n' %(control_points, control_points)
                            new_class_file.write(new_flaperon_line)

                    new_class_file.write('\n')

                    # Add outputs for the limit load constraints

                    # Read the monitoring points names from the monpnt_name_lst.npy file inside the input folder
                    monpnt_name_lst = np.load(self.path_input + 'monpnt_name_lst.npy', allow_pickle=True)

                    new_monpnt_name_lst = []

                    steps_in_monpnt_lst = 6

                    # Left wing
                    new_mon_name_lst = monpnt_name_lst[:self.n_monpnt_per_wing-1][::steps_in_monpnt_lst]
                    for idx, mon_name in enumerate(new_mon_name_lst):

                        pos_idx = np.argwhere(monpnt_name_lst == mon_name)[0][0]
                        new_monpnt_name_lst.append(mon_name)

                    # Root
                    new_monpnt_name_lst.append(monpnt_name_lst[self.n_monpnt_per_wing-1])

                    # Right wing
                    new_mon_name_lst = monpnt_name_lst[self.n_monpnt_per_wing:][::steps_in_monpnt_lst]
                    for idx, mon_name in enumerate(new_mon_name_lst):

                        pos_idx = np.argwhere(monpnt_name_lst == mon_name)[0][0]
                        new_monpnt_name_lst.append(mon_name)

                    # Convert to numpy array
                    new_monpnt_name_lst = np.array(new_monpnt_name_lst)

                    # Remove first and last entry (left and right tip)
                    new_monpnt_name_lst = new_monpnt_name_lst[1:-1]

                    ## Add the monpnts one entry inboard of the tips
                    # Left wing
                    new_monpnt_name_lst = np.insert(new_monpnt_name_lst, 0, monpnt_name_lst[1])

                    new_monpnt_name_lst = np.insert(new_monpnt_name_lst, len(new_monpnt_name_lst), monpnt_name_lst[-2])

                    monpnt_name_lst = new_monpnt_name_lst

                    # Add the monitoring points names to the baseline_params
                    baseline_params['monpnt_name_lst'] = monpnt_name_lst
                    baseline_params['n_monpnt_per_wing'] = self.n_monpnt_per_wing

                    # Add the outputs for the limit load constraints

                    for monpnt in new_monpnt_name_lst:
                        for load_type in self.load_types:
                            new_monpnt_line = '        self.add_output(\'%s_%s\', val=0.0, desc=\'Monitoring point %s_%s\') \n' %(load_type, monpnt, load_type, monpnt)
                            new_class_file.write(new_monpnt_line)

                    new_class_file.write('\n')

                    ## Add output for left and right root wing loads
                    # Left wing
                    new_class_file.write('        self.add_output(\'Fx_root_left\', val=0.0, desc=\'Fx (fore-aft) left wing root\') \n')
                    new_class_file.write('        self.add_output(\'Fy_root_left\', val=0.0, desc=\'Fy (towards tip) left wing root\') \n')
                    new_class_file.write('        self.add_output(\'Fz_root_left\', val=0.0, desc=\'Vertical force at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'Mx_root_left\', val=0.0, desc=\'Bending moment at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'My_root_left\', val=0.0, desc=\'Torsion moment at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'Mz_root_left\', val=0.0, desc=\'lead-lag moment at the root of the wing\') \n')

                    # Right wing
                    new_class_file.write('        self.add_output(\'Fx_root_right\', val=0.0, desc=\'Fx (fore-aft) right wing root\') \n')
                    new_class_file.write('        self.add_output(\'Fy_root_right\', val=0.0, desc=\'Fy (towards tip) right wing root\') \n')
                    new_class_file.write('        self.add_output(\'Fz_root_right\', val=0.0, desc=\'Vertical force at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'Mx_root_right\', val=0.0, desc=\'Bending moment at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'My_root_right\', val=0.0, desc=\'Torsion moment at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'Mz_root_right\', val=0.0, desc=\'lead-lag moment at the root of the wing\') \n')

                    new_class_file.write('\n')
                    # Add the delta loads for the right wing root
                    new_class_file.write('        self.add_output(\'delta_Fx_root_right\', val=0.0, desc=\'Delta Fx (fore-aft) right wing root\') \n')
                    new_class_file.write('        self.add_output(\'delta_Fy_root_right\', val=0.0, desc=\'Delta Fy (towards tip) right wing root\') \n')
                    new_class_file.write('        self.add_output(\'delta_Fz_root_right\', val=0.0, desc=\'Delta Vertical force at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'delta_Mx_root_right\', val=0.0, desc=\'Delta Bending moment at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'delta_My_root_right\', val=0.0, desc=\'Delta Torsion moment at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'delta_Mz_root_right\', val=0.0, desc=\'Delta lead-lag moment at the root of the wing\') \n')
                    new_class_file.write('\n')

                    ## Create objective value (used for the optimisation): Summed hinge moment + sum of the right wing root bending moment (Mx_root_right)
                    new_class_file.write('        self.add_output(\'Coupled_objective\', val=0.0, desc=\'Objective value for the optimisation problem\') \n')

                elif '## Outputs for simulations' in line:
                    new_class_file.write(line)
                    new_class_file.write('\n')

                    keys = movable_regions_GLA.keys()
                    keys = [*keys][:-2]

                    # Necessary to assign the correct control point to the correct output: idx is used to extract the control point and jdx is used to assign the correct output
                    # idx is reset to 0 when a new region is encountered, as the control points are defined for each region
                    # jdx is increased by 1 every time a new output is added. This is independent of the region

                    for idx, key in enumerate(keys):
                        control_points = movable_regions_GLA[key]['control_points'][0]
                        n_control_points = len(control_points)
                        n_chordwise_positions = movable_regions_GLA[key]['n_chordwise_positions']
                        chordwise_morphing = movable_regions_GLA[key]['chordwise_morphing']

                        if (idx)%2 == 0:
                            ## Add output which provides the delta between the GLA and HQ downwash values
                            new_flaperon_line = '        outputs[\'Flaperon_delta_%s\'] = control_points_GLA_max[%i] \n' %(control_points, idx)
                            new_class_file.write(new_flaperon_line)

                    ## Add outputs for the limit load constraints
                    for monpnt in monpnt_name_lst:
                        for load_type in self.load_types:
                            new_monpnt_line = '        outputs[\'%s_%s\'] = loads_dict_arbit[\'%s_%s\']/limit_loads[\'%s_%s_max\'] \n' %(load_type, monpnt, load_type, monpnt, load_type, monpnt)
                            new_class_file.write(new_monpnt_line)

                    new_class_file.write('\n')

                    ## Add output for left and right root wing loads
                    # Left wing
                    new_class_file.write('        outputs[\'Fx_root_left\'] = np.abs(loads_dict_arbit[\'Fx_MP_%s\']/limit_loads[\'Fx_MP_%s_max\']) \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                    new_class_file.write('        outputs[\'Fy_root_left\'] = np.abs(loads_dict_arbit[\'Fy_MP_%s\']/limit_loads[\'Fy_MP_%s_max\']) \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                    new_class_file.write('        outputs[\'Fz_root_left\'] = np.abs(loads_dict_arbit[\'Fz_MP_%s\']/limit_loads[\'Fz_MP_%s_max\']) \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                    new_class_file.write('        outputs[\'Mx_root_left\'] = np.abs(loads_dict_arbit[\'Mx_MP_%s\']/limit_loads[\'Mx_MP_%s_max\']) \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                    new_class_file.write('        outputs[\'My_root_left\'] = np.abs(loads_dict_arbit[\'My_MP_%s\']/limit_loads[\'My_MP_%s_max\']) \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                    new_class_file.write('        outputs[\'Mz_root_left\'] = np.abs(loads_dict_arbit[\'Mz_MP_%s\']/limit_loads[\'Mz_MP_%s_max\']) \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))

                    # Right wing
                    new_class_file.write('        outputs[\'Fx_root_right\'] = np.abs(loads_dict_arbit[\'Fx_MP_%s\']/limit_loads[\'Fx_MP_%s_max\']) \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'Fy_root_right\'] = np.abs(loads_dict_arbit[\'Fy_MP_%s\']/limit_loads[\'Fy_MP_%s_max\']) \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'Fz_root_right\'] = np.abs(loads_dict_arbit[\'Fz_MP_%s\']/limit_loads[\'Fz_MP_%s_max\']) \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'Mx_root_right\'] = np.abs(loads_dict_arbit[\'Mx_MP_%s\']/limit_loads[\'Mx_MP_%s_max\']) \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'My_root_right\'] = np.abs(loads_dict_arbit[\'My_MP_%s\']/limit_loads[\'My_MP_%s_max\']) \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'Mz_root_right\'] = np.abs(loads_dict_arbit[\'Mz_MP_%s\']/limit_loads[\'Mz_MP_%s_max\']) \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))

                    ## add delta output for the right wing root loads
                    new_class_file.write('        outputs[\'delta_Fx_root_right\'] = (loads_dict_arbit[\'Fx_MP_%i\'] - baseline_params[\'Fx_MP_%i\'])/baseline_params[\'Fx_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'delta_Fy_root_right\'] = (loads_dict_arbit[\'Fy_MP_%i\'] - baseline_params[\'Fy_MP_%i\'])/baseline_params[\'Fy_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'delta_Fz_root_right\'] = (loads_dict_arbit[\'Fz_MP_%i\'] - baseline_params[\'Fz_MP_%i\'])/baseline_params[\'Fz_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'delta_Mx_root_right\'] = (loads_dict_arbit[\'Mx_MP_%i\'] - baseline_params[\'Mx_MP_%i\'])/baseline_params[\'Mx_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'delta_My_root_right\'] = (loads_dict_arbit[\'My_MP_%i\'] - baseline_params[\'My_MP_%i\'])/baseline_params[\'My_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'delta_Mz_root_right\'] = (loads_dict_arbit[\'Mz_MP_%i\'] - baseline_params[\'Mz_MP_%i\'])/baseline_params[\'Mz_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing, self.n_monpnt_per_wing))

                    new_class_file.write('        print(\'Mx right wing root: \', outputs[\'Mx_root_right\']) \n')
                    new_class_file.write('        print(\'delta Mx right wing root: \', outputs[\'delta_Mx_root_right\']) \n')

                    new_class_file.write('\n')

                else:
                    new_class_file.write(line)

            baseline_class_file.close()
            new_class_file.close()
        except Exception as err:
            print('Error: ', err)
            raise Exception('Error in updating the optimisation class')

        ## Step 5: Read limit loads file

        # Determine the limit loads and reference conditions for the optimisation
        job_name = LK_params['job_name']
        path_output_history = LK_params['path_output_history']

        files = os.listdir(path_output_history)
        if 'limits' + '_' + job_name + '.npy' in files:
            # The limit loads have already been determined
            print('Limit loads file already exists')
            file = np.load(path_output_history + 'limits' + '_' + job_name + '.npy', allow_pickle=True).item()
            limit_loads = file['limit_loads']
            lower_AoA = file['lower_AoA']
            upper_AoA = file['upper_AoA']
            lower_eta = file['lower_eta']
            upper_eta = file['upper_eta']
            reference_conditions = file['reference_conditions']

        else:
            # The limit loads have not been determined yet
            print('Limit loads file does not exist yet')

            # Determine the limit loads for the different load cases. Use the Cruise mach number for the limit loads
            print('Determine limit loads')
            analysis_params['manoeuvre'] = 'pitch'  # alternative: 'stabilizer'
            limit_loads, lower_AoA, upper_AoA, lower_eta, upper_eta, _ = self.determine_limit_loads(movable_regions_GLA, analysis_params, LK_params, baseline_params)

            ## Determine the reference conditions for the optimisation. These are the Cd_ind_clean at 1g level flight and the right_wing_root loads at the manoeuvre load factor (-1g, 2g for HLDs deployed, 2.5g for HLDs retracted)
            # Update the Mach number and Flight level used to calculate the reference conditions. The reference conditions are calculated at the cruise Mach number and cruise flight level
            # Save the original Mach numbers
            load_factor = analysis_params['load_factor']
            Mach_number = analysis_params['Mach_number']
            Altitude_key = analysis_params['Altitude_key']

            # For limit load determination use the cruise conditions
            Mach_number_cruise = analysis_params['Mach_number_cruise']
            Altitude_key_cruise = analysis_params['Altitude_FL_cruise']

            # Update the Mach number and Flight level in the analysis conditions to the the trajectory point conditions for reference condition determination
            analysis_params['Mach_number_cruise'] = Mach_number
            analysis_params['Altitude_FL_cruise'] = Altitude_key

            # Determine reference conditions
            print('Determine reference conditions')
            _, _, _, _, _, reference_conditions = self.determine_limit_loads(movable_regions_GLA, analysis_params, LK_params, baseline_params)

            # Save the limit loads, lower and upper AoA and Eta, and the reference conditions
            job_name = LK_params['job_name']
            path_output_history = LK_params['path_output_history']
            # Save the limit loads to a file
            file = {'limit_loads': limit_loads, 'lower_AoA': lower_AoA, 'upper_AoA': upper_AoA, 'lower_eta': lower_eta, 'upper_eta': upper_eta, 'reference_conditions': reference_conditions}
            np.save(path_output_history + 'limits' + '_' + job_name + '.npy', file)

            # Change the Mach number and Flight level back to the original values
            analysis_params['Mach_number_cruise'] = Mach_number_cruise
            analysis_params['Altitude_FL_cruise'] = Altitude_key_cruise
            analysis_params['manoeuvre'] = self.manoeuvre

        # Put the limit loads inside the baseline_params dictionary to be used in the optimisation
        baseline_params['limit_loads'] = limit_loads

        # reference_conditions: array containing the reference loads and induced drag coefficient for all the different load cases analysed to get the limit loads
        try:
            # Determine the load factor for with the optimsiation is performed --> This determined the reference conditions for the optimisation (Mx_right_wing_root)
            load_factor = analysis_params['load_factor']

            ## Extract the clean Cd_ind at 1g level flight (baseline case idx = 1) and Mx right root wing at 2.5g (baseline case idx = 2)
            Cd_ind_clean = reference_conditions['Cd_ind'][1]
            if load_factor == 2.5:
                Mx_right_wing_root_clean = reference_conditions['Mx_right_wing_root_lst'][2]
                My_right_wing_root_clean = reference_conditions['My_right_wing_root_lst'][2]
                Mz_right_wing_root_clean = reference_conditions['Mz_right_wing_root_lst'][2]
                Fx_right_wing_root_clean = reference_conditions['Fx_right_wing_root_lst'][2]
                Fy_right_wing_root_clean = reference_conditions['Fy_right_wing_root_lst'][2]
                Fz_right_wing_root_clean = reference_conditions['Fz_right_wing_root_lst'][2]

                Mx_left_wing_root_clean = reference_conditions['Mx_left_wing_root_lst'][2]
                My_left_wing_root_clean = reference_conditions['My_left_wing_root_lst'][2]
                Mz_left_wing_root_clean = reference_conditions['Mz_left_wing_root_lst'][2]
                Fx_left_wing_root_clean = reference_conditions['Fx_left_wing_root_lst'][2]
                Fy_left_wing_root_clean = reference_conditions['Fy_left_wing_root_lst'][2]
                Fz_left_wing_root_clean = reference_conditions['Fz_left_wing_root_lst'][2]
            elif load_factor == -1:
                Mx_right_wing_root_clean = reference_conditions['Mx_right_wing_root_lst'][0]
                My_right_wing_root_clean = reference_conditions['My_right_wing_root_lst'][0]
                Mz_right_wing_root_clean = reference_conditions['Mz_right_wing_root_lst'][0]
                Fx_right_wing_root_clean = reference_conditions['Fx_right_wing_root_lst'][0]
                Fy_right_wing_root_clean = reference_conditions['Fy_right_wing_root_lst'][0]
                Fz_right_wing_root_clean = reference_conditions['Fz_right_wing_root_lst'][0]

                Mx_left_wing_root_clean = reference_conditions['Mx_left_wing_root_lst'][0]
                My_left_wing_root_clean = reference_conditions['My_left_wing_root_lst'][0]
                Mz_left_wing_root_clean = reference_conditions['Mz_left_wing_root_lst'][0]
                Fx_left_wing_root_clean = reference_conditions['Fx_left_wing_root_lst'][0]
                Fy_left_wing_root_clean = reference_conditions['Fy_left_wing_root_lst'][0]
                Fz_left_wing_root_clean = reference_conditions['Fz_left_wing_root_lst'][0]
            elif load_factor == 2:
                Mx_right_wing_root_clean = reference_conditions['Mx_right_wing_root_lst'][3]
                My_right_wing_root_clean = reference_conditions['My_right_wing_root_lst'][3]
                Mz_right_wing_root_clean = reference_conditions['Mz_right_wing_root_lst'][3]
                Fx_right_wing_root_clean = reference_conditions['Fx_right_wing_root_lst'][3]
                Fy_right_wing_root_clean = reference_conditions['Fy_right_wing_root_lst'][3]
                Fz_right_wing_root_clean = reference_conditions['Fz_right_wing_root_lst'][3]

                Mx_left_wing_root_clean = reference_conditions['Mx_left_wing_root_lst'][3]
                My_left_wing_root_clean = reference_conditions['My_left_wing_root_lst'][3]
                Mz_left_wing_root_clean = reference_conditions['Mz_left_wing_root_lst'][3]
                Fx_left_wing_root_clean = reference_conditions['Fx_left_wing_root_lst'][3]
                Fy_left_wing_root_clean = reference_conditions['Fy_left_wing_root_lst'][3]
                Fz_left_wing_root_clean = reference_conditions['Fz_left_wing_root_lst'][3]
            else:
                # Take the 1g case as the reference case
                Mx_right_wing_root_clean = reference_conditions['Mx_right_wing_root_lst'][1]
                My_right_wing_root_clean = reference_conditions['My_right_wing_root_lst'][1]
                Mz_right_wing_root_clean = reference_conditions['Mz_right_wing_root_lst'][1]
                Fx_right_wing_root_clean = reference_conditions['Fx_right_wing_root_lst'][1]
                Fy_right_wing_root_clean = reference_conditions['Fy_right_wing_root_lst'][1]
                Fz_right_wing_root_clean = reference_conditions['Fz_right_wing_root_lst'][1]

                Mx_left_wing_root_clean = reference_conditions['Mx_left_wing_root_lst'][1]
                My_left_wing_root_clean = reference_conditions['My_left_wing_root_lst'][1]
                Mz_left_wing_root_clean = reference_conditions['Mz_left_wing_root_lst'][1]
                Fx_left_wing_root_clean = reference_conditions['Fx_left_wing_root_lst'][1]
                Fy_left_wing_root_clean = reference_conditions['Fy_left_wing_root_lst'][1]
                Fz_left_wing_root_clean = reference_conditions['Fz_left_wing_root_lst'][1]

            baseline_params['Cd_ind_clean'] = Cd_ind_clean

            # Left wing
            baseline_params['Mx_MP_%i' %(self.n_monpnt_per_wing-1)] = Mx_left_wing_root_clean
            baseline_params['My_MP_%i' %(self.n_monpnt_per_wing-1)] = My_left_wing_root_clean
            baseline_params['Mz_MP_%i' %(self.n_monpnt_per_wing-1)] = Mz_left_wing_root_clean
            baseline_params['Fx_MP_%i' %(self.n_monpnt_per_wing-1)] = Fx_left_wing_root_clean
            baseline_params['Fy_MP_%i' %(self.n_monpnt_per_wing-1)] = Fy_left_wing_root_clean
            baseline_params['Fz_MP_%i' %(self.n_monpnt_per_wing-1)] = Fz_left_wing_root_clean
            # Right wing
            baseline_params['Mx_MP_%i' %self.n_monpnt_per_wing] = Mx_right_wing_root_clean
            baseline_params['My_MP_%i' %self.n_monpnt_per_wing] = My_right_wing_root_clean
            baseline_params['Mz_MP_%i' %self.n_monpnt_per_wing] = Mz_right_wing_root_clean
            baseline_params['Fx_MP_%i' %self.n_monpnt_per_wing] = Fx_right_wing_root_clean
            baseline_params['Fy_MP_%i' %self.n_monpnt_per_wing] = Fy_right_wing_root_clean
            baseline_params['Fz_MP_%i' %self.n_monpnt_per_wing] = Fz_right_wing_root_clean

        except Exception as err:
            print('Error: ', err)
            raise Exception('Error in extracting the clean Cd_ind and Mx_right_wing_root_clean')

        # Generate the initial guess for the control points
        # Creates a dictionary where the initial guess is zero for all the control points

        ## Update the downwash limits for the movable regions using the HQ results
        # Save the upper and lower limits in the self. variables (to be used in the MLA optimisation)
        self.wj_lower_dict = {}
        self.wj_upper_dict = {}

        # Step 6: Create a new script containing the optimisation problem
        try:
            lines_to_write = []
            lines_to_write.append('# Import necesarry packages and functions \n')
            lines_to_write.append('import numpy as np \n')
            lines_to_write.append('import openmdao.api as om \n')
            lines_to_write.append('import os \n')

            lines_to_write.append('# To copy results \n')
            lines_to_write.append('from loadskernel.Movable_Parameterisation.openMDAO_scripts.Create_LK_model import copy_results \n')

            lines_to_write.append('# Import the new class file. The new class file is generated in the class folder which is located inside the optimisation script folder \n')
            lines_to_write.append('import sys \n')
            lines_to_write.append('sys.path.append(\'%s\') \n' %self.path_output_new_baseline_class)

            path_output_optimisation_prob = self.path_input
            optimisation_information_filename = 'Opt_info_%s' %self.job_name
            optimisation_information_file = path_output_optimisation_prob + optimisation_information_filename + '.npy'
            lines_to_write.append('# Load optimisation information \n')
            lines_to_write.append('optimisation_information = np.load(\'%s\', allow_pickle = True).item() \n' %optimisation_information_file)

            lines_to_write.append('optimiser_driver = optimisation_information[\'optimiser_driver\'] \n')
            lines_to_write.append('optimiser_name = optimisation_information[\'optimiser_name\'] \n')
            lines_to_write.append('objective = optimisation_information[\'objective\'] \n')
            lines_to_write.append('job_name = optimisation_information[\'job_name\'] \n')
            lines_to_write.append('problem_name = optimisation_information[\'problem_name\'] \n')
            lines_to_write.append('lower_downwash = optimisation_information[\'lower_downwash\'] \n')
            lines_to_write.append('upper_downwash = optimisation_information[\'upper_downwash\'] \n')
            lines_to_write.append('wj_lower_dict = optimisation_information[\'wj_lower_dict\'] \n')
            lines_to_write.append('wj_upper_dict = optimisation_information[\'wj_upper_dict\'] \n')
            lines_to_write.append('lower_AoA = optimisation_information[\'lower_AoA\'] \n')
            lines_to_write.append('upper_AoA = optimisation_information[\'upper_AoA\'] \n')
            lines_to_write.append('lower_eta = optimisation_information[\'lower_eta\'] \n')
            lines_to_write.append('upper_eta = optimisation_information[\'upper_eta\'] \n')
            lines_to_write.append('limit_loads = optimisation_information[\'limit_loads\'] \n')
            lines_to_write.append('lower_hinge_moment = optimisation_information[\'lower_hinge_moment\'] \n')
            lines_to_write.append('upper_hinge_moment = optimisation_information[\'upper_hinge_moment\'] \n')
            lines_to_write.append('analysis_params = optimisation_information[\'analysis_params\'] \n')
            lines_to_write.append('LK_params = optimisation_information[\'LK_params\'] \n')
            lines_to_write.append('baseline_params = optimisation_information[\'baseline_params\'] \n')
            lines_to_write.append('movable_regions_GLA = optimisation_information[\'movable_regions_GLA\'] \n')
            lines_to_write.append('alpha_lower = optimisation_information[\'alpha_lower\'] \n')
            lines_to_write.append('alpha_upper = optimisation_information[\'alpha_upper\'] \n')
            lines_to_write.append('beta_upper = optimisation_information[\'beta_upper\'] \n')
            lines_to_write.append('wj_lower = optimisation_information[\'wj_lower\'] \n')
            lines_to_write.append('wj_upper_flap = optimisation_information[\'wj_upper_flap\'] \n')
            lines_to_write.append('wj_upper = optimisation_information[\'wj_upper\'] \n')
            lines_to_write.append('lower_stabiliser = optimisation_information[\'lower_stabiliser\'] \n')
            lines_to_write.append('upper_stabiliser = optimisation_information[\'upper_stabiliser\'] \n')

            # Import the new class file. The new class file is generated in the class folder which is located inside the optimisation script folder
            lines_to_write.append('from %s import LoadsKernel_steady_sim_arbitrary_movable \n' %new_class_file_name)

            lines_to_write.append('# Optimisation function \n')

            lines_to_write.append('# Extract necessary properties  \n')
            lines_to_write.append('path_output_history = LK_params[\'path_output_history\']  \n')
            lines_to_write.append('#Create the optimisation problem/loop \n')
            lines_to_write.append('# Create a new optimisation problem \n')
            lines_to_write.append('prob = om.Problem(name = problem_name) \n')

            lines_to_write.append('# Add subsystem \n')

            lines_to_write.append('# Promote all inputs and outputs \n')
            lines_to_write.append('promotes_input_lst = [\'*\'] \n')
            lines_to_write.append('promotes_output_lst = [\'*\'] \n')

            lines_to_write.append('# Look into what promotes_input does inside add_subsystem \n')
            # Parallel finite-difference version of the component
            lines_to_write.append('prob.model.add_subsystem(\'loads_kernel\', LoadsKernel_steady_sim_arbitrary_movable(analysis_params=analysis_params, LK_params=LK_params, baseline_params=baseline_params, movable_regions_GLA = movable_regions_GLA, num_par_fd=%i), promotes_inputs=promotes_input_lst, promotes_outputs=promotes_output_lst); \n' %self.num_par_fd)

            lines_to_write.append('#### Define the driver and optimization problem \n')

            lines_to_write.append('# Optimiser properties \n')
            lines_to_write.append('if optimiser_driver == \'pyOptSparse\': #optimiser_name == \'IPOPT\':  \n')
            lines_to_write.append('    prob.driver = om.pyOptSparseDriver() \n')
            lines_to_write.append('    prob.driver.options[\'optimizer\'] = optimiser_name \n')
            lines_to_write.append('    prob.driver.options[\'gradient_method\'] = \'openmdao\' #\'pyopt_fd\'  \n')
            lines_to_write.append('    prob.driver.options[\'hotstart_file\'] = path_output_history+"opt_hist_%s.out" %problem_name  \n')
            lines_to_write.append('    prob.driver.options[\'hist_file\'] = path_output_history+"opt_hist_%s.out" %problem_name  \n')

            lines_to_write.append('elif optimiser_driver ==  \'Scipy\': # optimiser_name == \'SLSQP\':  \n')
            lines_to_write.append('    prob.driver = om.ScipyOptimizeDriver() \n')
            lines_to_write.append('    prob.driver.options[\'optimizer\'] = optimiser_name \n')
            lines_to_write.append('    prob.driver.options[\'tol\'] = 1e-8 \n')

            lines_to_write.append('elif optimiser_driver in [\'DoE\', \'DOE\', \'doe\']: \n')
            lines_to_write.append('    prob.driver = om.DOEDriver(om.UniformGenerator(num_samples=1000)) \n')

            lines_to_write.append('# Recording options \n')
            lines_to_write.append('prob.driver.recording_options[\'includes\'] = [\'*\']  \n')
            lines_to_write.append('prob.driver.recording_options[\'record_objectives\'] = True  \n')
            lines_to_write.append('prob.driver.recording_options[\'record_constraints\'] = True  \n')
            lines_to_write.append('prob.driver.recording_options[\'record_desvars\'] = True  \n')
            lines_to_write.append('prob.driver.recording_options[\'record_inputs\'] = True  \n')
            lines_to_write.append('prob.driver.recording_options[\'record_outputs\'] = True  \n')
            lines_to_write.append('prob.driver.recording_options[\'record_residuals\'] = True  \n')

            lines_to_write.append('prob.driver.add_recorder(om.SqliteRecorder(path_output_history+"cases_%s.sql" %(problem_name)))  \n')

            lines_to_write.append('## Define the design variables and their constraints  \n')

            lines_to_write.append('# Lower and upper bounds of the design variables  \n')
            lines_to_write.append('# lower_downwash: lower bound of design variable  \n')
            lines_to_write.append('# upper_downwash: upper bund of design variable  \n')

            lines_to_write.append('# Add downwash constraint  \n')
            lines_to_write.append('# wj_lower: lower constraint value on design variable \n')
            lines_to_write.append('# wj_upper: upper constraint value n design variable  \n')

            lines_to_write.append('# Add design variables and constraints  \n')
            lines_to_write.append('# The number of design variables and constraints is dependent on the user input (n_spanwise_positions * n_chordwise_positions * n_regions) and dependent on the symmetry of the problem  \n')
            lines_to_write.append('# Also it depends if the region is rigid or not  \n')

            lines_to_write.append('\n')
            ## Add design variables and constraints

            if self.use_elevator:
                # Add design variables for FIR filter of the elevator
                lines_to_write.append('# Add design variables for the FIR filter of the elevator  \n')
                for j in range(N_FIR_coefficients):
                    lines_to_write.append('prob.model.add_design_var(\'elevator_h%i\', lower=%.2f, upper=%.2f) \n' %(j, self.lower_FIR_coef, self.upper_FIR_coef))

                lines_to_write.append('\n')

            # Add design variables for the FIR filter of the continuous movables on the wing
            keys = movable_regions_GLA.keys()
            keys = [*keys][:-2]
            region_number = 0
            for idx, key in enumerate(keys):
                # Get control points
                control_points = movable_regions_GLA[key]['control_points'][0]
                n_control_points = len(control_points)
                n_chordwise_positions = movable_regions_GLA[key]['n_chordwise_positions']
                chordwise_morphing = movable_regions_GLA[key]['chordwise_morphing']

                if idx%2 == 0:
                    for j in range(N_FIR_coefficients):
                        lines_to_write.append('prob.model.add_design_var(\'%s_h%i\', lower=%.2f, upper=%.2f) \n' %(control_points, j, self.lower_FIR_coef, self.upper_FIR_coef))

            lines_to_write.append('\n')

            lines_to_write.append('# Add constraints based on analysis outputs  \n')
            # Add constraints on the design variables (downwash values in flaperon region)

            for idx, key in enumerate(keys):
                # Get control points
                control_points = movable_regions_GLA[key]['control_points'][0]
                n_control_points = len(control_points)
                n_chordwise_positions = movable_regions_GLA[key]['n_chordwise_positions']
                chordwise_morphing = movable_regions_GLA[key]['chordwise_morphing']
                max_downwash_val = movable_regions_GLA[key]['max_downwash_val']

                if idx%2 == 0:
                    lines_to_write.append('prob.model.add_constraint(\'Flaperon_delta_%s\', lower=0, upper=%.2f) \n' %(control_points, max_downwash_val))

            monpnt_name_lst_constraint = monpnt_name_lst[1:-1]

            load_constraints_lst = []
            for monpnt in monpnt_name_lst_constraint:
                # Run through all the monitoring points
                for load_type in self.load_types:
                    # Run through all the different load types (Fx, Fy, Fz, Mx, My, Mz)
                    lines_to_write.append('prob.model.add_constraint(\'%s_%s\', lower=limit_loads[\'%s_%s_min\']/limit_loads[\'%s_%s_max\'], upper=limit_loads[\'%s_%s_max\']/limit_loads[\'%s_%s_max\'])  \n' %(load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt))
                    load_constraints_lst.append('%s_%s' %(load_type, monpnt))

            lines_to_write.append('prob.model.add_constraint(\'command_eta_GLA\', lower=lower_eta, upper=upper_eta) # Elevator deflection angle \n')
            lines_to_write.append('prob.model.add_constraint(\'AoA_GLA\', lower=lower_AoA, upper=upper_AoA)  \n')

            lines_to_write.append('# Specify Objective  \n')
            lines_to_write.append('print(objective)  \n')
            lines_to_write.append('prob.model.add_objective(objective)  \n')

            lines_to_write.append('# Call setup  \n')
            lines_to_write.append('prob.setup()  \n')

            lines_to_write.append('# Set initial guess for FIR controller. Using initial guesses in list in script used to generate this .py script \n')

            lines_to_write.append('# Set initial guess for the elevator design variables  \n')
            for j in range(N_FIR_coefficients):
                lines_to_write.append('prob.set_val(\'elevator_h%i\', %f) \n' %(j, self.fir_coef_initial_guess))
                # Set initial guess to 1/N_FIR_coefficients, as the sum of the FIR coefficients should be close to 1 to preserve constant signals
                # https://dsp.stackexchange.com/questions/25320/filter-coefficients-to-know-high-pass-and-low-pass-filter

            keys = movable_regions_GLA.keys()
            keys = [*keys][:-2]
            region_number = 0
            for idx, key in enumerate(keys):
                # Get control points
                control_points = movable_regions_GLA[key]['control_points'][0]
                n_control_points = len(control_points)
                chordwise_morphing = movable_regions_GLA[key]['chordwise_morphing']
                n_chordwise_positions = movable_regions_GLA[key]['n_chordwise_positions']

                if idx%2 == 0:
                    # NOTE (cleanup): no loop over j here; j is left over from the elevator loop above, so only
                    # the last FIR coefficient (h<N-1>) of each control point gets an initial value.
                    lines_to_write.append('prob.set_val(\'%s_h%i\', %f) \n' %(control_points, j, self.fir_coef_initial_guess))

            lines_to_write.append('\n')

            lines_to_write.append('print(\'Run Optimisation\') \n')
            lines_to_write.append('# Run the optimisation  \n')

            lines_to_write.append('try:  \n')
            lines_to_write.append('    # Run optimisation with feasible solution as starting point\n')
            lines_to_write.append('    fail = prob.run_driver() \n')
            lines_to_write.append('    # Reset all optimisation properties and allow for new optimisation \n')
            lines_to_write.append('    prob.cleanup() \n')

            lines_to_write.append('except Exception as e:  \n')
            lines_to_write.append('    print(job_name, \': Error in running optimisation: \', e)  \n')
            lines_to_write.append('    raise Exception(\'Error in running optimisation\')  \n')

            # Write new class used for the optimisation
            path_output_optimisation_prob = self.path_output_new_baseline_class
            new_file_name = 'Optimise_%s' %self.job_name
            run_optimisation_script = path_output_optimisation_prob + new_file_name + '.py'
            new_optimisation_file = open(run_optimisation_script, 'w')

            for line in lines_to_write:
                new_optimisation_file.writelines(line)

            new_optimisation_file.close()

            print('Optimisation problem created')
        except Exception as e:
            print('Error in creating optimisation problem: ', e)
            raise ValueError('Error in creating optimisation problem')

        optimisation_information = {
            'optimiser_driver': self.optimiser_driver,
            'optimiser_name': self.optimiser_name,
            'objective': self.objective,
            'job_name': self.job_name,
            'problem_name': self.problem_name,
            'lower_downwash': self.lower_downwash,
            'upper_downwash': self.upper_downwash,
            'wj_lower_dict': self.wj_lower_dict,
            'wj_upper_dict': self.wj_upper_dict,
            'lower_AoA': -1*self.AoA_upper_limit,
            'upper_AoA': self.AoA_upper_limit,
            'lower_eta': -1*self.eta_upper_limit,
            'upper_eta': self.eta_upper_limit,
            'limit_loads': limit_loads,
            'lower_hinge_moment': self.lower_hinge_moment,
            'upper_hinge_moment': self.upper_hinge_moment,
            'analysis_params': analysis_params,
            'LK_params': LK_params,
            'baseline_params': baseline_params,
            'movable_regions_GLA': movable_regions_GLA,
            'alpha_lower': self.alpha_lower,
            'alpha_upper': self.alpha_upper,
            'beta_upper': self.beta_upper,
            'wj_lower': self.wj_lower,
            'wj_upper_flap': self.wj_upper_flap,
            'wj_upper': self.wj_upper,
            'lower_stabiliser': -1*self.stabiliser_upper_limit,
            'upper_stabiliser': self.stabiliser_upper_limit

        }

        # save optimisation_information
        path_output_optimisation_prob = self.path_input
        optimisation_information_filename = 'Opt_info_%s' %self.job_name
        optimisation_information_file = path_output_optimisation_prob + optimisation_information_filename + '.npy'
        np.save(optimisation_information_file, optimisation_information)

