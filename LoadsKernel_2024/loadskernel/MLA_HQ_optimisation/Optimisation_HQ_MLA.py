#
# Created on Thu Jan 16 2025
#
# Copyright (c) 2025 Aerospace Structures and Materials, TU Delft Aerospace Engineering
# Created by Stefan de Boer
# Group De Breuker
#


"""Optimisation driver for Handling Qualities (HQ, roll performance) and Manoeuvre Load Alleviation (MLA).

Provides the class :class:`Optimisation`, which is used by the run scripts in
``MLA_HQ_optimisation/`` (e.g. Run_HQ_opt.py, Run_MLA_opt.py, Opt_example_script/Run_HQ_*.py).
The run scripts create an ``Optimisation`` object, set some attributes externally (notably
``n_regions``, ``objective``, ``summed_hinge_moment_max_RBM_reduction``) and call:

1. ``create_model``          - create the unsteady (HQ) and steady trim Loads Kernel models,
2. ``generate_baseline``     - model properties, movable regions and monitoring points,
3. ``calculate_limit_loads_and_reference`` - limit loads, AoA / elevator limits and clean
   reference loads (cached in ``limits_<job>_trim.npy``),
4. ``HQ_optimisation`` and/or ``MLA_optimisation`` - generate and run an OpenMDAO optimisation,
5. ``extract_results``       - read the last driver case from the recorder database.

Code generation: ``HQ_optimisation`` and ``MLA_optimisation`` read an OpenMDAO component template
from ``path_output_baseline_class`` (``loadskernel_sim_arbitrary_movable_baseline.py`` resp.
``loadskernel_trim_arbitrary_movable_baseline.py``), copy it line by line and, at marker lines
(plain substring tests), write generated lines declaring the control-point inputs, the hinge-moment
outputs per spanwise DLM panel, flaperon / control-point constraint outputs, monitoring-point load
outputs and wing-root load outputs. The result is written to
``<path_output_new_baseline_class>/<job_name>.py``. A second script
``Optimise_<job_name>.py`` with a ``run_Optimisation`` function (driver, recorder, design
variables, constraints, objective, initial guess) is then generated, imported with importlib and run.
The generated-code string literals must be kept character-for-character identical.
"""

## Import necessary packages
import numpy as np

# For generation of the movable regions and running the baseline analysis to get the limit loads
from loadskernel.Movable_Parameterisation.openMDAO_scripts.Create_LK_model import create_LK_model
from loadskernel.Movable_Parameterisation.openMDAO_scripts.Create_baseline_parameters import baseline_analysis
from loadskernel.Movable_Parameterisation.Create_Movable_regions import get_model_props, create_movable_regions_dict

import openmdao.api as om

# For importing of packages using arbitrary locations and names (use util to specify the path to the package)
from importlib import util

import os

class Optimisation():
    """Driver for the HQ (roll) and MLA optimisations with arbitrary movable regions.

    Stores all movable, DLM-mesh, analysis and Loads Kernel settings as attributes and provides
    helper methods to create models, movable regions, limit loads and reference conditions, and
    to generate/run the OpenMDAO optimisation problems.

    Important attributes
    --------------------
    load_types : ndarray of str
        Load components constrained at the monitoring points (currently Fz, Mx, My).
    wj_lower, wj_upper, wj_upper_flap : float
        Downwash limits of the movables (and of the flap / flaperon).
    n_regions_roll, n_regions_MLA : int
        Number of movable regions for the roll and MLA cases. Note that ``define_movable_regions``
        uses ``self.n_regions``, which must be set externally before it is called.
    job_name, path_* : str
        Loads Kernel job name and input/output folders.
    objective : str
        Name of the OpenMDAO objective output; set externally by the run scripts.
    """

    def __init__(self, n_monpnt_per_wing, movable_props, DLM_panels, analysis_props, LK_params, flap_ail):
        """Store the optimisation, movable, mesh, analysis and Loads Kernel settings.

        Parameters
        ----------
        n_monpnt_per_wing : int
            Number of monitoring points per wing; MP_<n-1> / MP_<n> are the left / right wing root.
        movable_props : dict
            Movable properties (span/chord fractions, spanwise spacing, number of chordwise
            positions, B-spline orders, chordwise morphing flag, downwash limits wj_lower/wj_upper/
            wj_upper_flap, n_regions_roll/n_regions_MLA, hinge-moment limits, ...).
        DLM_panels : sequence of int (6,)
            Spanwise/chordwise panel counts of wing (per half wing), HTP and VTP.
        analysis_props : dict
            Analysis settings (manoeuvre, load factors, Mach numbers, altitudes, mass key, rates and
            accelerations, dynamic downwash keys, optimiser, scaling, time-simulation, gust and
            flutter settings, anti_symmetric_roll, HQ_MLA_question, baseline_file, ...).
        LK_params : dict
            Loads Kernel job name and paths, problem name and global file location.
        flap_ail : bool
            Order of the 4-region case: True = (flap, flap, roll, roll), False = (roll, roll, flap, flap).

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
        # Only limited during handling qualities optimisation
        self.AoA_upper_limit = 10.0
        self.eta_upper_limit = 15.0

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

        # For telling loadskernel which equations to use
        self.dynamic_downwash_key_roll = analysis_props['dynamic_downwash_key_roll'] # dynamic_downwash_key = 'Optimise_downwash_roll_approach'
        self.dynamic_downwash_key_MLA = analysis_props['dynamic_downwash_key_MLA'] # dynamic_downwash_key = 'Optimise_downwash_steady'
        self.avail_control_points = '' #analysis_props['avail_control_points']

        ## Movable downwash limits
        self.wj_lower = movable_props['wj_lower']
        self.wj_upper = movable_props['wj_upper']
        self.wj_upper_flap = movable_props['wj_upper_flap']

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

        # Typical downwash limits: wj_lower = -0.4, wj_upper = 0.4 (approx. 30 deg up/down), wj_upper_flap = 0.5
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

        self.load_factor = self.load_factor_roll

        self.Mach_number = analysis_props['Mach_number'] #--> Trajectory point
        self.Altitude_key = analysis_props['Altitude_key'] #--> Trajectory point

        # Cruise properties, used for the limit loads analysis
        self.Mach_number_cruise = analysis_props['Mach_number_cruise'] # Mach number at cruise --> Limit loads analysis
        self.altitude_FL_cruise = analysis_props['Altitude_FL_cruise'] # Altitude at cruise --> Limit loads analysis

        self.Mass_key = analysis_props['Mass_key']
        # Trim analysis properties --> We assume them all to be zero as we always start at steady level flight
        self.roll_rate = analysis_props['roll_rate']
        self.pitch_rate = analysis_props['pitch_rate']
        self.yaw_rate = analysis_props['yaw_rate']
        self.roll_acceleration = analysis_props['roll_acceleration']
        self.pitch_acceleration = analysis_props['pitch_acceleration']
        self.yaw_acceleration = analysis_props['yaw_acceleration']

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

        self.anti_symmetric_roll = analysis_props['anti_symmetric_roll']

        # NOTE (cleanup): create_model compares HQ_MLA_question with the string 'True', whereas
        # generate_baseline / calculate_limit_loads_and_reference use its truth value; a string 'False'
        # would then be treated as True.
        self.HQ_MLA_question = analysis_props['HQ_MLA_question']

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

        self.problem_name = LK_params['problem_name']

        # Only run the main inside LoadsKernel. The pre and post are not necessary for the optimisation
        self.pre = False
        self.main = True
        self.post = False

    ## Helper functions used in the optimisation functions

    # Model creation
    def create_model(self):
        """Create the Loads Kernel models used by the optimisations.

        If ``HQ_MLA_question == 'True'`` the unsteady model (JCL ``'unsteady_' + baseline_file``) is
        created for the time simulation; always creates a steady trim model with job name
        ``<job_name>_trim``. Runs Loads Kernel with pre=True via ``create_LK_model``.

        Returns
        -------
        LK_params : dict
            Loads Kernel settings, including 'job_name_unsteady' and 'job_name_steady'.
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

        if self.HQ_MLA_question == 'True':
            # Only create unsteady model when we want to run an unsteady analysis (HQ or gust)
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

        create_LK_model(LK_params, baseline_file_steady)

        # Reset everything to simulate the unsteady model
        LK_params['job_name'] = job_name_sim
        LK_params['Ma_analysis'] = self.Mach_number

        LK_params['job_name_unsteady'] = job_name_sim
        LK_params['job_name_steady'] = job_name_trim

        print('Model created')

        return LK_params

    # Create movable regions
    def define_movable_regions(self, model_props, baseline_params):
        """Define the movable regions (corner points, control-point grid, symmetry) on the wing.

        Derives the movable boundaries from the wing LE/TE and the span/chord fractions and builds
        the region lists for ``self.n_regions`` = 2 (one region per wing; anti-symmetric
        'left_roll'/'right_roll' for HQ, symmetric otherwise), 4 (overlapping flaperon and roll
        regions, order set by ``flap_ail``) or 6 (inner flaps, outer flaperon and roll regions),
        then calls ``create_movable_regions_dict``. Sets ``self.CP_names`` (control points of
        Region_0).

        Parameters
        ----------
        model_props : dict
            Model properties (LE/TE coordinates of left and right wing, ...).
        baseline_params : dict
            Baseline parameters; 'HQ' selects the symmetry of the 2-region case.

        Returns
        -------
        movable_regions : dict
            Movable-region definitions (keys 'Region_0', ...; last entry is not a region).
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

        print('Spanwise positions: ', y_LE_left)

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

        # Determine the number of spanwise control points. The number of chordwise control points is fixed (to 4)
        if self.fixed_spanwise_positions:
            n_spanwise_positions = self.n_spanwise_positions_user
            raise ValueError('Fixed spanwise positions not supported yet. Please update the code to include the correct number of spanwise positions')
        else:
            # NOTE (cleanup): self.n_regions is not set in __init__ (commented out there); the run scripts
            # must set it before calling this method, otherwise an AttributeError is raised.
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
                    symmetric_lst = np.array(['flaperon', 'flaperon', 'left_roll', 'right_roll'])

                else:
                    # Order of regions: left_roll, right_roll, flap, flap
                    rigid_lst = np.array([roll_rigid, roll_rigid, flap_rigid, flap_rigid])

                    # Are the regions symmetric (if the regions have the same key (string), the region is mirrored over the y=0 plane)
                    # Symmetric regions are always placed next to each other in the top level dictionary (movable_regions)
                    symmetric_lst = np.array(['left_roll', 'right_roll', 'flaperon', 'flaperon'])

                sample_size_lst = np.array([self.sample_size, self.sample_size, self.sample_size, self.sample_size])
                polyOrderX_lst = np.array([self.polyOrderX, self.polyOrderX, self.polyOrderX, self.polyOrderX])
                polyOrderY_lst = np.array([self.polyOrderY, self.polyOrderY, self.polyOrderY, self.polyOrderY])

                n_spanwise_positions_tot = n_spanwise_positions

                # Alternative (removed): separate, non-overlapping inner flap and outer aileron regions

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

            else:
                print('Number of regions not supported. Please update the code to include the correct number of regions')
                raise ValueError('Number of regions not supported. Please update the code to include the correct number of regions')

        ## Create the movable regions dictionary
        movable_regions, n_spanwise_DLM_movable_panels = create_movable_regions_dict(self.n_regions, P1_lst, P2_lst, P3_lst, P4_lst, n_spanwise_pos_lst, n_chordwise_pos_lst, rigid_lst, symmetric_lst, sample_size_lst, polyOrderX_lst, polyOrderY_lst, self.chordwise_morphing, model_props)

        # Get the names of the control points associated with the left wing
        CP_names = movable_regions['Region_0']['control_points']
        self.CP_names = CP_names

        return movable_regions, n_spanwise_DLM_movable_panels

    # Generate baseline properties
    def generate_baseline(self, LK_params):
        """Collect the analysis settings, model properties, movable regions and monitoring points.

        Selects the unsteady or trim job depending on ``HQ_MLA_question``, reads the model
        properties, creates the movable regions with ``define_movable_regions`` and loads the
        monitoring-point names (``monpnt_name_lst.npy``, wingtip points removed).

        Parameters
        ----------
        LK_params : dict
            Loads Kernel settings from ``create_model`` (modified: 'job_name' is set).

        Returns
        -------
        model_props : dict
            Model properties (LE/TE coordinates etc.).
        movable_regions : dict
            Movable-region definitions.
        n_spanwise_DLM_movable_panels : int
            Number of spanwise DLM panels in the movable regions (per wing).
        baseline_params : dict
            Baseline parameters (downwash limits, HQ flag, scaling, monitoring points, ...).
        analysis_params : dict
            Analysis settings passed to the Loads Kernel OpenMDAO components.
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
                        'dynamic_downwash_key': self.dynamic_downwash_key_roll,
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
                        # flutter parameters for k and ke method
                        # flutter parameters for pk method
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
        print('Job name: ', job_name)
        ## Step 3: Create the movable regions

        # Extract the model properties
        model_props = get_model_props(job_name, self.path_output, self.n_spanwise_panels, self.n_chordwise_panels, self.n_spanwise_panels_VTP, self.n_chordwise_panels_VTP, self.n_spanwise_panels_HTP, self.n_chordwise_panels_HTP)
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

    # Determine limit loads
    def determine_limit_loads(self, movable_regions, analysis_params, LK_params, baseline_params):
        """Run the baseline analysis and derive limit loads and AoA / elevator limits.

        Calls ``baseline_analysis`` (load cases Nz = -1, 1, 2.5 g, ...), rounds the maximum absolute
        AoA and elevator angle to the nearest 5 deg and caps them at ``AoA_upper_limit`` /
        ``eta_upper_limit``. Sets ``analysis_params['baseline_params']``.

        Parameters
        ----------
        movable_regions : dict
            Movable-region definitions.
        analysis_params : dict
            Analysis settings (modified).
        LK_params : dict
            Loads Kernel settings.
        baseline_params : dict
            Baseline parameters.

        Returns
        -------
        limit_loads : dict
            Limit loads per monitoring point ('<load>_<MP>_min' / '_max').
        lower_AoA, upper_AoA : float
            AoA bounds [deg].
        lower_eta, upper_eta : float
            Elevator deflection bounds [deg].
        reference_conditions : dict
            Clean-wing reference loads and induced drag per load case.
        """
        analysis_params['baseline_params'] = baseline_params
        limit_loads, AoA_lst, command_eta_lst, reference_conditions = baseline_analysis(movable_regions, analysis_params, LK_params)

        # Idea: Use the AoA determined from the limit loads analysis as the limits of the allowable AoA in the optimisation

        # Determine limits of AoA and Eta (elevator deflection angle). They are based on the values largest values of AoA and Eta in the list which was generated for Nz = -1, 1, 2.5g
        base = 5 # Used to round the limits to the nearest 5 degrees

        # Convert the lists to numpy arrays and take the absolute values of the AoA and Eta
        # The limits are determined based on the max. values of AoA and Eta in the list
        AoA_lst = np.array(np.abs(AoA_lst))
        command_eta_lst = np.array(np.abs(command_eta_lst))

        # Alternative (removed): use the 1g values (element [1]) instead of the maximum

        # Take the max. value of the list
        AoA_lim = np.abs(base*np.round(np.max(AoA_lst)/base))
        eta_lim = np.abs(base*np.round(np.max(command_eta_lst)/base))

        # Switch to determine type of analysis which is being run
        HQ = True#  baseline_params['HQ'] # Always limit the AoA and Eta

        # Only limit the AoA and Eta if the HQ analysis is being run
        if HQ:
            # Allow eta_lim to be max. 15 degrees
            if eta_lim > self.eta_upper_limit:
                eta_lim = self.eta_upper_limit
            else:
                eta_lim = eta_lim

            # Allow AoA_lim to be max. 10 degrees
            if AoA_lim > self.AoA_upper_limit:
                AoA_lim = self.AoA_upper_limit
            else:
                AoA_lim = AoA_lim

        # Set the limits of the AoA and Eta
        lower_eta = -1*eta_lim
        upper_eta = eta_lim

        lower_AoA = -1*AoA_lim
        upper_AoA = AoA_lim

        # Take the limit loads which are generated for an arbitrary number of monitoring points
        limit_loads = limit_loads['Limit_loads_arbit']

        return limit_loads, lower_AoA, upper_AoA, lower_eta, upper_eta, reference_conditions

    # Calculate the limit loads and reference conditions
    def calculate_limit_loads_and_reference(self, movable_regions, analysis_params, LK_params, baseline_params):
        """Determine (or load from cache) the limit loads and the clean reference conditions.

        Uses the trim job; results are cached in ``<path_output_history>/limits_<job_trim>.npy``.
        Selects the reference wing-root loads for the load factor of the analysis (index 0: -1 g,
        1: 1 g, 2: 2.5 g, 3: 2 g) and stores them in ``baseline_params`` as 'F?_MP_i' / 'M?_MP_i'
        (left root i = n_monpnt_per_wing-1, right root i = n_monpnt_per_wing), together with
        'Cd_ind_clean', the limit loads and the AoA / elevator bounds.

        Parameters
        ----------
        movable_regions : dict
            Movable-region definitions.
        analysis_params : dict
            Analysis settings (temporarily modified).
        LK_params : dict
            Loads Kernel settings (modified: 'job_name').
        baseline_params : dict
            Baseline parameters (modified in place).

        Returns
        -------
        limit_loads, lower_AoA, upper_AoA, lower_eta, upper_eta, reference_conditions
            See ``determine_limit_loads``.
        baseline_params : dict
            Updated baseline parameters.
        """
        job_name_trim = LK_params['job_name_steady']
        job_name_sim = LK_params['job_name_unsteady']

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

            # Now, to determine the limit loads use the analysis conditions for the trim analysis

            # Determine the limit loads for the different load cases. Use the Cruise mach number for the limit loads
            print('Determine limit loads')
            limit_loads, lower_AoA, upper_AoA, lower_eta, upper_eta, _ = self.determine_limit_loads(movable_regions, analysis_params, LK_params, baseline_params)

            ## Determine the reference conditions for the optimisation. These are the Cd_ind_clean at 1g level flight and the right_wing_root loads at the manoeuvre load factor (-1g, 2g for HLDs deployed, 2.5g for HLDs retracted)

            # Determine reference conditions
            print('Determine reference conditions')
            _, _, _, _, _, reference_conditions = self.determine_limit_loads(movable_regions, analysis_params, LK_params, baseline_params)

            # Save the limit loads, lower and upper AoA and Eta, and the reference conditions
            # Save the limit loads to a file
            file = {'limit_loads': limit_loads, 'lower_AoA': lower_AoA, 'upper_AoA': upper_AoA, 'lower_eta': lower_eta, 'upper_eta': upper_eta, 'reference_conditions': reference_conditions}
            np.save(self.path_output_history + 'limits' + '_' + job_name_trim + '.npy', file)

            # Change the Mach number and Flight level back to the original values
            analysis_params['Mach_number_cruise'] = Mach_number_cruise
            analysis_params['Altitude_FL_cruise'] = Altitude_key_cruise

            # Switch to determine type of analysis which is being run
            HQ = baseline_params['HQ']

            if HQ:
                LK_params['job_name'] = job_name_sim
            else:
                LK_params['job_name'] = job_name_trim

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

        # reference_conditions: array containing the reference loads and induced drag coefficient for all the different load cases analysed to get the limit loads

        # Put the limit loads, lower and upper AoA and Eta, and the reference conditions inside the baseline_params dictionary to be used in the optimisation
        baseline_params['limit_loads'] = limit_loads
        baseline_params['lower_AoA'] = lower_AoA
        baseline_params['upper_AoA'] = upper_AoA
        baseline_params['lower_eta'] = lower_eta
        baseline_params['upper_eta'] = upper_eta
        baseline_params['reference_conditions'] = reference_conditions

        return limit_loads, lower_AoA, upper_AoA, lower_eta, upper_eta, reference_conditions, baseline_params

    # Extract results
    def extract_results(self, job_name):
        """Extract the results of the last driver iteration from the recorder database.

        Reads ``<path_output_history>/cases_<job_name>.sql``.

        Parameters
        ----------
        job_name : str
            Problem name used for the recorder file.

        Returns
        -------
        CP_results_dict : dict
            Design-variable values of the last iteration.
        flaperon_single_iter : dict
            Flaperon constraint outputs per control-point name (empty if absent).
        new_flaperon_key_lst : list of str
            Control-point names for which flaperon outputs were found.
        objective_value : float
        summed_hinge_moment : float
        steady_state_roll_rate : float or None
        Mx_right_wing, Mx_right_wing_norm : float or None
        Mx_root_right, Mx_root_right_norm : float or None
        """

        # Extract the results from the history file
        # Read cases

        cr = om.CaseReader(self.path_output_history + "cases_%s.sql" %job_name);
        driver_cases = cr.list_cases('driver');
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

        # Get the summed Mx in the right wing
        try:
            Mx_right_wing = case.outputs['Mx_right_wing'][0]
            Mx_right_wing_norm = case.outputs['Mx_right_wing_norm'][0]
        except Exception:
            Mx_right_wing = None
            Mx_right_wing_norm = None

        # Extract the right wing root bending moment
        try:
            Mx_root_right_norm = case.outputs['Mx_root_right_norm'][0]
            Mx_root_right = case.outputs['Mx_root_right'][0]
        except Exception:
            Mx_root_right_norm = None
            Mx_root_right = None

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
            # NOTE (cleanup): 'tttt' is missing from this list of control-point names (between 'ssss' and 'uuuu'),
            # so a flaperon constraint for control point 'tttt' would never be extracted.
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

        return CP_results_dict, flaperon_single_iter, new_flaperon_key_lst, objective_value, summed_hinge_moment, steady_state_roll_rate, Mx_right_wing, Mx_right_wing_norm, Mx_root_right, Mx_root_right_norm

    # HQ optimisation
    def HQ_optimisation(self, unconstrained_cps, movable_regions, analysis_params, LK_params, baseline_params, n_spanwise_DLM_movable_panels):
        """Generate and run the handling-qualities (steady-state roll rate) optimisation.

        Writes a problem-specific copy of ``loadskernel_sim_arbitrary_movable_baseline.py``
        (generic input marker: one control-point input per unique control point; hinge-moment marker:
        hinge-moment outputs per spanwise DLM panel, '<cp>_con' and 'Flaperon_<cp>' outputs and
        monitoring-point outputs; partials markers: finite-difference partials of AoA and
        command_eta w.r.t. the flap control points), then generates ``Optimise_<job_name>.py`` with
        flap design variables in [0, upper_downwash_flap], left/right roll design variables in
        [0, upper_downwash] / [lower_downwash, 0], zero-equality constraints on aileron control
        points that may not move, flaperon, AoA, elevator, roll-rate and limit-load constraints and
        zero initial guesses, imports it and runs it. Sets ``self.constrained_cps_left`` /
        ``self.constrained_cps_right``.

        Parameters
        ----------
        unconstrained_cps : array_like of int
            Indices of the spanwise aileron control points that are allowed to move.
        movable_regions : dict
            Movable-region definitions.
        analysis_params : dict
            Analysis settings (modified: 'dynamic_downwash_key').
        LK_params : dict
            Loads Kernel settings.
        baseline_params : dict
            Baseline parameters incl. limit loads, AoA/eta bounds and monitoring points.
        n_spanwise_DLM_movable_panels : int
            Number of spanwise DLM panels in the movable regions (per wing).

        Returns
        -------
        None
        """

        # print load factor used in the optimisation
        print('Load factor used in the optimisation: ', analysis_params['load_factor'])

        # Specify which dynamic downwash key to use
        analysis_params['dynamic_downwash_key'] = self.dynamic_downwash_key_roll

        # Extract limit loads, AoA, Eta limits, and reference conditions
        limit_loads = baseline_params['limit_loads']
        lower_AoA = baseline_params['lower_AoA']
        upper_AoA = baseline_params['upper_AoA']
        lower_eta = baseline_params['lower_eta']
        upper_eta = baseline_params['upper_eta']
        reference_conditions = baseline_params['reference_conditions']
        monpnt_name_lst = baseline_params['monpnt_name_lst']

        # Update the optimisation class to include all control points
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
                keys = [*keys][:-1]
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
                            jdx = 0
                            for i in range(n_control_points):

                                if chordwise_morphing:
                                    ## When using different chordwise values for the same spanwise position
                                    new_CP_line = '        self.add_input(\'%s\', val=0.0, desc= \'Control point %s\') \n' %(control_points[i], control_points[i])
                                    new_class_file.write(new_CP_line)

                                    try:
                                        if movable_regions[key]['symmetric'] == 'flap':
                                            flap_cp.append(control_points[i])
                                        elif movable_regions[key]['symmetric'] == 'flaperon':
                                            flap_cp.append(control_points[i])
                                        elif movable_regions[key]['symmetric'] == 'left_roll' or movable_regions[key]['symmetric'] == 'right_roll':
                                            aileron_cp.append(control_points[i])
                                    except Exception as e:
                                        print('Error determining flap and ail cps: ', e)

                                else:
                                    ## In case of using the same chordwise values for the same spanwise position
                                    if (i+1)%n_chordwise_positions == 0: # or i == 0:
                                        new_CP_line = '        self.add_input(\'%s\', val=0.0, desc= \'Control point %s\') \n' %(control_points[jdx], control_points[jdx])
                                        new_class_file.write(new_CP_line)

                                        try:
                                            if movable_regions[key]['symmetric'] == 'flap':
                                                flap_cp.append(control_points[jdx])
                                            elif movable_regions[key]['symmetric'] == 'flaperon':
                                                flap_cp.append(control_points[jdx])
                                            elif movable_regions[key]['symmetric'] == 'left_roll' or movable_regions[key]['symmetric'] == 'right_roll':
                                                aileron_cp.append(control_points[jdx])
                                        except Exception as e:
                                            print('Error determining flap and ail cps: ', e)

                                        jdx += 1
                                        # The jdx is updated when the number of chordwise positions is reached

                    else:
                        idx += 1
                        jdx = 0
                        for i in range(n_control_points):
                            if chordwise_morphing:
                                    ## When using different chordwise values for the same spanwise position
                                    new_CP_line = '        self.add_input(\'%s\', val=0.0, desc= \'Control point %s\') \n' %(control_points[i], control_points[i])
                                    new_class_file.write(new_CP_line)

                                    try:
                                        if movable_regions[key]['symmetric'] == 'flap':
                                            flap_cp.append(control_points[i])
                                        elif movable_regions[key]['symmetric'] == 'flaperon':
                                            flap_cp.append(control_points[i])
                                        elif movable_regions[key]['symmetric'] == 'left_roll' or movable_regions[key]['symmetric'] == 'right_roll':
                                            aileron_cp.append(control_points[i])
                                    except Exception as e:
                                        print('Error determining flap and ail cps: ', e)

                            else:
                                ## In case of using the same chordwise values for the same spanwise position
                                if (i+1)%n_chordwise_positions == 0: # or i == 0:
                                    new_CP_line = '        self.add_input(\'%s\', val=0.0, desc= \'Control point %s\') \n' %(control_points[jdx], control_points[jdx])
                                    new_class_file.write(new_CP_line)

                                    try:
                                        if movable_regions[key]['symmetric'] == 'flap':
                                            flap_cp.append(control_points[jdx])
                                        elif movable_regions[key]['symmetric'] == 'flaperon':
                                            flap_cp.append(control_points[jdx])
                                        elif movable_regions[key]['symmetric'] == 'left_roll' or movable_regions[key]['symmetric'] == 'right_roll':
                                            aileron_cp.append(control_points[jdx])
                                    except Exception as e:
                                        print('Error determining flap and ail cps: ', e)

                                    jdx += 1
                                    # The jdx is updated when the number of chordwise positions is reached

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
                keys = [*keys][:-1]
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
                                    ## When using different chordwise values for the same spanwise position
                                    new_CP_line = '        self.add_output(\'%s_con\', val=0.0, desc= \'Control point %s\') \n' %(control_points[i], control_points[i])
                                    new_class_file.write(new_CP_line)
                                else:
                                    ## In case of using the same chordwise values for the same spanwise position
                                    if (i+1)%n_chordwise_positions == 0: # or i == 0:
                                        new_CP_line = '        self.add_output(\'%s_con\', val=0.0, desc= \'Control point %s\') \n' %(control_points[jdx], control_points[jdx])
                                        new_class_file.write(new_CP_line)
                                        jdx += 1
                                        # The jdx is updated when the number of chordwise positions is reached

                    else:
                        idx += 1
                        jdx = 0
                        for i in range(n_control_points):
                            if chordwise_morphing:
                                    ## When using different chordwise values for the same spanwise position
                                    new_CP_line = '        self.add_output(\'%s_con\', val=0.0, desc= \'Control point %s\') \n' %(control_points[i], control_points[i])
                                    new_class_file.write(new_CP_line)
                            else:
                                ## In case of using the same chordwise values for the same spanwise position
                                if (i+1)%n_chordwise_positions == 0: # or i == 0:
                                    new_CP_line = '        self.add_output(\'%s_con\', val=0.0, desc= \'Control point %s\') \n' %(control_points[jdx], control_points[jdx])
                                    new_class_file.write(new_CP_line)
                                    jdx += 1
                                    # The jdx is updated when the number of chordwise positions is reached

                new_class_file.write('\n')

                # Add the output which is related to the flapperon behaviour (for the constraints the flapperon region is treated as one region) [Only for 6 regions, the sum of the aileron and flap inside the flaperon region needs to be less than the wj_lower and wj_upper]
                keys = movable_regions.keys()
                keys = [*keys][:-1]
                idx = 0
                for key in keys:
                    control_points = movable_regions[key]['control_points']
                    n_control_points = len(control_points)
                    n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                    chordwise_morphing = movable_regions[key]['chordwise_morphing']

                    if 'left_roll' in movable_regions[key]['symmetric'] or 'right_roll' in movable_regions[key]['symmetric']:
                        # The region is part of a flaperon region. We need to add an output for the flaperon region
                        # These outputs need to be added as they are used in the constraints to make sure the sum of the aileron and flap inside the flaperon region is less than the wj_lower and wj_upper_flap
                        jdx = 0
                        for i in range(n_control_points):
                            if chordwise_morphing:
                                    ## When using different chordwise values for the same spanwise position
                                    new_flaperon_line = '        self.add_output(\'Flaperon_%s\', val=0.0, desc=\'Flaperon region %s\') \n' %(control_points[i], control_points[i])
                                    new_class_file.write(new_flaperon_line)
                            else:
                                ## In case of using the same chordwise values for the same spanwise position
                                if (i+1)%n_chordwise_positions == 0: # or i == 0:
                                    new_flaperon_line = '        self.add_output(\'Flaperon_%s\', val=0.0, desc=\'Flaperon region %s\') \n' %(control_points[jdx], control_points[jdx])
                                    new_class_file.write(new_flaperon_line)
                                    jdx += 1
                                    # The jdx is updated when the number of chordwise positions is reached

                new_class_file.write('\n')
                ## Add outputs for the limit load constraints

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
                keys = [*keys][:-1]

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

                        for i in range(n_control_points):
                            # The region is part of a flaperon region. We need to add an output for the flaperon region
                            if chordwise_morphing:
                                    ## When using different chordwise values for the same spanwise position
                                    new_flaperon_line = '        outputs[\'Flaperon_%s\'] = flaperon_constraint_lst[%i] \n' %(control_points[i], jdx)
                                    new_class_file.write(new_flaperon_line)
                                    jdx += 1
                            else:
                                ## In case of using the same chordwise values for the same spanwise position
                                if (i+1)%n_chordwise_positions == 0: # or i == 0:
                                    new_flaperon_line = '        outputs[\'Flaperon_%s\'] = flaperon_constraint_lst[%i] \n' %(control_points[idx], jdx)
                                    new_class_file.write(new_flaperon_line)
                                    jdx += 1
                                    idx += 1
                                    # The jdx is updated when the number of chordwise positions is reached

                    ## Add outputs for the downwash value constraints on the ailerons
                    # Reset kdx
                    kdx = 0
                    if 'left_roll' in movable_regions[key]['symmetric']:
                        # add outputs for the downwash value constraints on the ailerons
                        for i in range(n_control_points):
                            if chordwise_morphing:
                                    ## When using different chordwise values for the same spanwise position
                                    new_downwash_line = '        outputs[\'%s_con\'] = inputs[\'%s\'] \n' %(control_points[i], control_points[i])
                                    new_class_file.write(new_downwash_line)

                            else:
                                ## In case of using the same chordwise values for the same spanwise position
                                if (i+1)%n_chordwise_positions == 0:
                                    new_downwash_line = '        outputs[\'%s_con\'] = inputs[\'%s\'] \n' %(control_points[kdx], control_points[kdx])
                                    new_class_file.write(new_downwash_line)
                                    kdx += 1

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

        # Specify if we have control points which cannot move (because they are part of the flap during low speed manoeuvres)
        num_aileron_cps = len(aileron_cp) # Number of spanwise control points
        self.constrained_cps_left = np.asarray(unconstrained_cps)
        self.constrained_cps_right = np.array([num_aileron_cps - 1]*len(unconstrained_cps)) - unconstrained_cps

        try:
            ## Create a new script containing the optimisation problem (including all the necessary design variables and constraints)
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
            ## Add derivative test before running the optimisation
            ## Print information on the MUMPS solver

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
            keys = [*keys][:-1]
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
                        jdx = 0
                        for i in range(n_control_points):
                                # Add design variable
                                # Because it is a flap, we deploy the flap to the maximum deflection angle
                                if chordwise_morphing:
                                    ## When using different chordwise values for the same spanwise position
                                    lines_to_write.append('    prob.model.add_design_var(\'%s\', lower=0, upper=upper_downwash_flap) \n' %control_points[i])

                                    # Add constraint on design variable (needs to have the same name)
                                else:

                                    if (i+1)%n_chordwise_positions == 0: # or i == 0:
                                        ## In case of using the same chordwise values for the same spanwise position
                                        lines_to_write.append('    prob.model.add_design_var(\'%s\', lower=0, upper=upper_downwash_flap) \n' %control_points[jdx])

                                        # Add constraint on design variable (needs to have the same name)
                                        jdx += 1
                                        # The idx is updated when the number of chordwise positions is reached

                        region_number += 1 # Update region number such that in the next loop the symmetry is checked

                    else:
                        prev_key = keys[int(key[-1]) - 1]
                        if movable_regions[key]['symmetric'] == movable_regions[prev_key]['symmetric']:
                            # The region is symmetric to a previously defined region, no need to update the control points
                            pass
                        else:
                            # Add design variables and constraints on design variables in first region
                            jdx = 0
                            for i in range(n_control_points):
                                    # Add design variable
                                    # Because it is a flap, we deploy the flap to the maximum deflection angle
                                    if chordwise_morphing:
                                        ## When using different chordwise values for the same spanwise position
                                        lines_to_write.append('    prob.model.add_design_var(\'%s\', lower=0, upper=upper_downwash_flap) \n' %control_points[i])

                                        # Add constraint on design variable (needs to have the same name)
                                    else:

                                        if (i+1)%n_chordwise_positions == 0: # or i == 0:
                                            ## In case of using the same chordwise values for the same spanwise position
                                            lines_to_write.append('    prob.model.add_design_var(\'%s\', lower=0, upper=upper_downwash_flap) \n' %control_points[jdx])

                                            # Add constraint on design variable (needs to have the same name)
                                            jdx += 1
                                            # The idx is updated when the number of chordwise positions is reached

                elif 'left_roll' in movable_regions[key]['symmetric']: # or 'right_roll' in movable_regions[key]['symmetric']:
                    # Apply a different constraint for the left and right roll regions. The left roll region is only allowed to deflect downwards and the right roll region is only allowed to deflect upwards
                    # --> left_roll region: lower bound is 0 and upper bound is the maximum deflection angle (wj_upper)
                    # --> right_roll region: lower bound is the maximum deflection angle (wj_lower) and upper bound is 0

                    if region_number == 0:
                        # Add design variables and constraints on design variables in first region
                        jdx = 0
                        for i in range(n_control_points):
                                # Add design variable

                                if chordwise_morphing:
                                    ## When using different chordwise values for the same spanwise position
                                    lines_to_write.append('    prob.model.add_design_var(\'%s\', lower=0, upper=upper_downwash) \n' %control_points[i])

                                    # Add constraint on design variable (only to CPs which cannot move)
                                    if i not in self.constrained_cps_left and len(self.constrained_cps_left) > 0:
                                        lines_to_write.append('    prob.model.add_constraint(\'%s_con\', equals = 0) \n' %control_points[i])
                                else:

                                    if (i+1)%n_chordwise_positions == 0: # or i == 0:

                                        # We need to have the same control point distribution for the movable regions, but some aileron points cannot be moved (are equal to zero). To achieve this,
                                        # we add a constraint on the control points that are not allowed to move. This constraint is equal to zero

                                        ## In case of using the same chordwise values for the same spanwise position
                                        lines_to_write.append('    prob.model.add_design_var(\'%s\', lower=0, upper=upper_downwash) \n' %control_points[jdx])

                                        # Add constraint on design variable (only to CPs which cannot move)
                                        if jdx not in self.constrained_cps_left and len(self.constrained_cps_left) > 0:
                                            lines_to_write.append('    prob.model.add_constraint(\'%s_con\', equals = 0) \n' %control_points[jdx])

                                        jdx += 1
                                        # The idx is updated when the number of chordwise positions is reached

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
                            jdx = 0
                            for i in range(n_control_points):
                                if chordwise_morphing:
                                    ## When using different chordwise values for the same spanwise position
                                    lines_to_write.append('    prob.model.add_design_var(\'%s\', lower=0, upper=upper_downwash) \n' %control_points[i])

                                    # Add constraint on design variable (only to CPs which cannot move)
                                    if i not in self.constrained_cps_left and len(self.constrained_cps_left) > 0:
                                        lines_to_write.append('    prob.model.add_constraint(\'%s_con\', equals = 0) \n' %control_points[i])
                                else:
                                    if (i+1)%n_chordwise_positions == 0: # or i == 0:
                                        ## In case of using the same chordwise values for the same spanwise position
                                        lines_to_write.append('    prob.model.add_design_var(\'%s\', lower=0, upper=upper_downwash) \n' %control_points[jdx])

                                        # Add constraint on design variable (only to CPs which cannot move)
                                        if jdx not in self.constrained_cps_left and len(self.constrained_cps_left) > 0:
                                            lines_to_write.append('    prob.model.add_constraint(\'%s_con\', equals = 0) \n' %control_points[jdx])
                                        jdx += 1
                                        # The idx is updated when the number of chordwise positions is reached

                elif 'right_roll' in movable_regions[key]['symmetric']:
                    # Apply a different constraint for the left and right roll regions. The left roll region is only allowed to deflect downwards and the right roll region is only allowed to deflect upwards
                    # --> left_roll region: lower bound is 0 and upper bound is the maximum deflection angle (wj_upper)
                    # --> right_roll region: lower bound is the maximum deflection angle (wj_lower) and upper bound is 0

                    if region_number == 0:
                        # Add design variables and constraints on design variables in first region
                        jdx = 0
                        for i in range(n_control_points):
                                # Add design variable

                                if chordwise_morphing:
                                    ## When using different chordwise values for the same spanwise position
                                    lines_to_write.append('    prob.model.add_design_var(\'%s\', lower=lower_downwash, upper=0) \n' %control_points[i])

                                    # Add constraint on design variable (only to CPs which cannot move)
                                    if i not in self.constrained_cps_right and len(self.constrained_cps_right) > 0:
                                        lines_to_write.append('    prob.model.add_constraint(\'%s_con\', equals = 0) \n' %control_points[i])

                                else:

                                    if (i+1)%n_chordwise_positions == 0: # or i == 0:
                                        ## In case of using the same chordwise values for the same spanwise position
                                        lines_to_write.append('    prob.model.add_design_var(\'%s\', lower=lower_downwash, upper=0) \n' %control_points[jdx])

                                        # Add constraint on design variable (only to CPs which cannot move)
                                        if jdx not in self.constrained_cps_right and len(self.constrained_cps_right) > 0:
                                            lines_to_write.append('    prob.model.add_constraint(\'%s_con\', equals = 0) \n' %control_points[jdx])

                                        jdx += 1
                                        # The idx is updated when the number of chordwise positions is reached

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
                            jdx = 0
                            for i in range(n_control_points):
                                if chordwise_morphing:
                                    ## When using different chordwise values for the same spanwise position
                                    lines_to_write.append('    prob.model.add_design_var(\'%s\', lower=lower_downwash, upper=0) \n' %control_points[i])

                                    # Add constraint on design variable (only to CPs which cannot move)
                                    if i not in self.constrained_cps_right and len(self.constrained_cps_right) > 0:
                                        lines_to_write.append('    prob.model.add_constraint(\'%s_con\', equals = 0) \n' %control_points[i])
                                else:
                                    if (i+1)%n_chordwise_positions == 0: # or i == 0:
                                        ## In case of using the same chordwise values for the same spanwise position
                                        lines_to_write.append('    prob.model.add_design_var(\'%s\', lower=lower_downwash, upper=0) \n' %control_points[jdx])

                                        # Add constraint on design variable (only to CPs which cannot move)
                                        if jdx not in self.constrained_cps_right and len(self.constrained_cps_right) > 0:
                                            lines_to_write.append('    prob.model.add_constraint(\'%s_con\', equals = 0) \n' %control_points[jdx])

                                        jdx += 1
                                        # The idx is updated when the number of chordwise positions is reached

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

                                    if (i+1)%n_chordwise_positions == 0: # or i == 0:
                                        ## In case of using the same chordwise values for the same spanwise position
                                        lines_to_write.append('    prob.model.add_design_var(\'%s\', lower=lower_downwash, upper=upper_downwash) \n' %control_points[jdx])

                                        # Add constraint on design variable (needs to have the same name)
                                        jdx += 1
                                        # The idx is updated when the number of chordwise positions is reached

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
                            jdx = 0
                            for i in range(n_control_points):
                                if chordwise_morphing:
                                    ## When using different chordwise values for the same spanwise position
                                    lines_to_write.append('    prob.model.add_design_var(\'%s\', lower=lower_downwash, upper=upper_downwash) \n' %control_points[i])

                                    # Add constraint on design variable (needs to have the same name)
                                else:
                                    if (i+1)%n_chordwise_positions == 0: # or i == 0:
                                        ## In case of using the same chordwise values for the same spanwise position
                                        lines_to_write.append('    prob.model.add_design_var(\'%s\', lower=lower_downwash, upper=upper_downwash) \n' %control_points[jdx])

                                        # Add constraint on design variable (needs to have the same name)
                                        jdx += 1
                                        # The idx is updated when the number of chordwise positions is reached

            # Add constraints on the design variables (downwash values in flaperon region)
            keys = movable_regions.keys()
            keys = [*keys][:-1]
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
                    for i in range(n_control_points):
                        if chordwise_morphing:
                            ## When using different chordwise values for the same spanwise position
                            lines_to_write.append('    prob.model.add_constraint(\'Flaperon_%s\', lower=wj_lower, upper=wj_upper_flap) \n' %control_points[i])
                        else:
                            if (i+1)%n_chordwise_positions == 0:
                                # Add constraint on design variable (needs to have the same name)
                                lines_to_write.append('    prob.model.add_constraint(\'Flaperon_%s\', lower=wj_lower, upper=wj_upper_flap) \n' %control_points[jdx])
                                jdx += 1

            lines_to_write.append('    print(\'Design variables added and constrained\')  \n')

            lines_to_write.append('    # Add constraints based on analysis outputs  \n')
            lines_to_write.append('    prob.model.add_constraint(\'AoA\', lower=lower_AoA, upper=upper_AoA)  \n')
            lines_to_write.append('    prob.model.add_constraint(\'command_eta\', lower=lower_eta, upper=upper_eta) # Elevator deflection angle \n')

            lines_to_write.append('    # Add Roll-rate constraint  \n')
            lines_to_write.append('    prob.model.add_constraint(\'steady_state_roll_rate\', lower=lower_steady_state_roll_rate)  \n')#, upper=lower_steady_state_roll_rate*1.05)  \n')

            lines_to_write.append('    # Add constraint on the limit loads  \n')

            for monpnt in monpnt_name_lst:
                # Run through all the monitoring points
                for load_type in self.load_types:
                    # Run through all the different load types (Fx, Fy, Fz, Mx, My, Mz)
                    lines_to_write.append('    prob.model.add_constraint(\'%s_%s\', lower=limit_loads[\'%s_%s_min\']/limit_loads[\'%s_%s_max\'], upper=limit_loads[\'%s_%s_max\']/limit_loads[\'%s_%s_max\'])  \n' %(load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt))

            # Alternatives (removed): yaw-rate constraint on yaw_rate_steady_state_roll and hinge-moment constraints per DLM panel

            lines_to_write.append('    print(\'Constraints added\')  \n')
            lines_to_write.append('    # Specify Objective  \n')
            lines_to_write.append('    prob.model.add_objective(objective)  \n')

            lines_to_write.append('    print(\'Objective added\')  \n')

            lines_to_write.append('    # Call setup  \n')
            lines_to_write.append('    prob.setup()  \n')

            lines_to_write.append('    # Set initial guess. It is always zero (clean wing) \n')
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
                                lines_to_write.append('    prob.set_val(\'%s\', %f) \n' %(control_points[i], 0.0))#CP_initial_guess_dict[control_points[i]]))#wj_upper_flap))

                            else:

                                if (i+1)%n_chordwise_positions == 0: # or i == 0:
                                    ## In case of using the same chordwise values for the same spanwise position
                                    lines_to_write.append('    prob.set_val(\'%s\', %f) \n' %(control_points[jdx], 0.0))#, CP_initial_guess_dict[control_points[jdx]]))#wj_upper_flap))
                                    jdx += 1
                                    # The idx is updated when the number of chordwise positions is reached

                        elif 'left_roll' in movable_regions[key]['symmetric']:
                            # The region behaves as an aileron. Hence the initial guess is the maximum deflection angle (wj_upper) (upwards on the right wing, multiplied with -1 on the left wing to get downward deflection on the left wing)
                            if chordwise_morphing:
                                ## When using different chordwise values for the same spanwise position
                                lines_to_write.append('    prob.set_val(\'%s\', %f) \n' %(control_points[i], 0.0))#, CP_initial_guess_dict[control_points[i]]))#wj_lower))

                            else:

                                if (i+1)%n_chordwise_positions == 0: # or i == 0:
                                    ## In case of using the same chordwise values for the same spanwise position
                                    lines_to_write.append('    prob.set_val(\'%s\', %f) \n' %(control_points[jdx], 0.0))#, CP_initial_guess_dict[control_points[jdx]]))#wj_lower))
                                    jdx += 1
                                    # The idx is updated when the number of chordwise positions is reached

                        elif 'flaperon_left' in movable_regions[key]['symmetric']:
                            # The region is a flaperon, the initial guess is 0
                            if chordwise_morphing:
                                ## When using different chordwise values for the same spanwise position
                                lines_to_write.append('    prob.set_val(\'%s\', %f) \n' %(control_points[i], 0.0))#, CP_initial_guess_dict[control_points[i]]))

                            else:

                                if (i+1)%n_chordwise_positions == 0:
                                    ## In case of using the same chordwise values for the same spanwise position
                                    lines_to_write.append('    prob.set_val(\'%s\', %f) \n' %(control_points[jdx], 0.0))#, CP_initial_guess_dict[control_points[jdx]]))
                                    jdx += 1
                                    # The idx is updated when the number of chordwise positions is reached

                        else:
                            # Arbitrary movable region, initial guess is zero
                            if chordwise_morphing:
                                ## When using different chordwise values for the same spanwise position
                                lines_to_write.append('    prob.set_val(\'%s\', %f) \n' %(control_points[i], 0.0))#, CP_initial_guess_dict[control_points[i]]))

                            else:

                                if (i+1)%n_chordwise_positions == 0: # or i == 0:
                                    ## In case of using the same chordwise values for the same spanwise position
                                    lines_to_write.append('    prob.set_val(\'%s\', %f) \n' %(control_points[jdx], 0.0))#, CP_initial_guess_dict[control_points[jdx]]))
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
                                lines_to_write.append('    prob.set_val(\'%s\', %f) \n' %(control_points[i], 0.0))#, CP_initial_guess_dict[control_points[i]]))

                            else:

                                if (i+1)%n_chordwise_positions == 0: # or i == 0:
                                    ## In case of using the same chordwise values for the same spanwise position
                                    lines_to_write.append('    prob.set_val(\'%s\', %f) \n' %(control_points[jdx], 0.0))#, CP_initial_guess_dict[control_points[jdx]]))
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

        ## Dynamically import new optimisation script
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

        ## Run the optimisation
        try:
            # Run the optimisation problem
            run_Optimisation(self.optimiser_driver, self.optimiser_name, self.objective, self.job_name, self.problem_name, self.lower_downwash, self.upper_downwash, self.upper_downwash_flap, self.wj_lower, self.wj_upper, lower_AoA, upper_AoA, lower_eta, upper_eta, limit_loads, self.lower_steady_state_roll_rate, self.lower_hinge_moment, self.upper_hinge_moment, analysis_params, LK_params, baseline_params, movable_regions, self.wj_upper_flap)
        except Exception as e:
            print('Error in running optimisation: ', e)
            raise ValueError('Error in running optimisation')

    def MLA_optimisation(self, epsilon, unconstrained_cps, movable_regions, analysis_params, LK_params, baseline_params, n_spanwise_DLM_movable_panels):
        """Generate and run the manoeuvre load alleviation (MLA) trim optimisation.

        Writes a problem-specific copy of ``loadskernel_trim_arbitrary_movable_baseline.py``
        (control-point inputs and '<cp>_con' outputs, hinge-moment outputs per spanwise DLM panel,
        monitoring-point outputs, normalised and absolute wing-root loads, 'Coupled_objective_MLA'
        and right-wing bending outputs), generates ``Optimise_<job_name>.py`` (design variables in
        [lower_downwash, upper_downwash], limit-load, AoA and elevator constraints; for objective
        'MLA' an equality constraint summed_hinge_moment = epsilon * summed hinge moment at maximum
        RBM reduction with objective 'Mx_root_right_norm'), imports it and runs it.
        Sets ``self.constrained_cps``.

        Parameters
        ----------
        epsilon : float
            Fraction of the reference summed hinge moment (epsilon-constraint method / Pareto front).
        unconstrained_cps : array_like of int
            Indices of the control points that are allowed to move (others constrained to zero).
        movable_regions : dict
            Movable-region definitions.
        analysis_params : dict
            Analysis settings (modified: 'dynamic_downwash_key').
        LK_params : dict
            Loads Kernel settings.
        baseline_params : dict
            Baseline parameters (modified: 'epsilon', 'optimisation_objective', ...).
        n_spanwise_DLM_movable_panels : int
            Number of spanwise DLM panels in the movable regions (per wing).

        Returns
        -------
        None
        """

        # print load factor used in the optimisation
        print('Load factor used in the optimisation: ', analysis_params['load_factor'])

        # Specify which dynamic downwash key to use
        analysis_params['dynamic_downwash_key'] = self.dynamic_downwash_key_MLA

        self.constrained_cps = unconstrained_cps

        # Extract limit loads, AoA, Eta limits, and reference conditions
        limit_loads = baseline_params['limit_loads']
        lower_AoA = baseline_params['lower_AoA']
        upper_AoA = baseline_params['upper_AoA']
        lower_eta = baseline_params['lower_eta']
        upper_eta = baseline_params['upper_eta']
        reference_conditions = baseline_params['reference_conditions']
        monpnt_name_lst = baseline_params['monpnt_name_lst']

        # Save epsilon inside the baseline_params
        baseline_params['epsilon'] = epsilon

        # Save optimisation objective inside the baseline_params
        baseline_params['optimisation_objective'] = self.objective

        # print objective
        print('Objective used in the optimisation: ', self.objective)

        # Specify the reference summed hinge moment during max. right wing RBM reduction
        if epsilon != 1:
            baseline_params['summed_hinge_moment_max_RBM_reduction'] = self.summed_hinge_moment_max_RBM_reduction

        # Update the optimisation class to include all control points

        try:

            baseline_class_file = open(self.path_output_baseline_class + 'loadskernel_trim_arbitrary_movable_baseline.py', 'r')
            print('Baseline class file opened')

            new_class_file_name = self.job_name

            new_class_file = open(self.path_output_new_baseline_class + new_class_file_name + '.py', 'w')

            lines = baseline_class_file.readlines()

            # Find the line where the control points are defined
            for line in lines:
                if 'self.add_input(' in line:
                    keys = movable_regions.keys()
                    keys = [*keys][:-1]
                    idx = 0
                    for key in keys:
                        control_points = movable_regions[key]['control_points']
                        n_control_points = len(control_points)
                        n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                        chordwise_morphing = movable_regions[key]['chordwise_morphing']

                        if idx != 0:
                            prev_key = keys[int(key[-1]) - 1]
                            if movable_regions[key]['symmetric'] == movable_regions[prev_key]['symmetric']:
                                # The region is symmetric to a previously defined region, no need to update the control points
                                pass
                            else:
                                jdx = 0
                                for i in range(n_control_points):

                                    if chordwise_morphing:
                                        ## When using different chordwise values for the same spanwise position
                                        new_CP_line = '        self.add_input(\'%s\', val=0.0, desc= \'Control point %s\') \n' %(control_points[i], control_points[i])
                                        new_class_file.write(new_CP_line)
                                    else:
                                        ## In case of using the same chordwise values for the same spanwise position
                                        if (i+1)%n_chordwise_positions == 0: # or i == 0:
                                            new_CP_line = '        self.add_input(\'%s\', val=0.0, desc= \'Control point %s\') \n' %(control_points[jdx], control_points[jdx])
                                            new_class_file.write(new_CP_line)
                                            jdx += 1
                                            # The idx is updated when the number of chordwise positions is reached

                        else:
                            idx += 1
                            jdx = 0
                            for i in range(n_control_points):
                                if chordwise_morphing:
                                        ## When using different chordwise values for the same spanwise position
                                        new_CP_line = '        self.add_input(\'%s\', val=0.0, desc= \'Control point %s\') \n' %(control_points[i], control_points[i])
                                        new_class_file.write(new_CP_line)
                                else:
                                    ## In case of using the same chordwise values for the same spanwise position
                                    if (i+1)%n_chordwise_positions == 0: # or i == 0:
                                        new_CP_line = '        self.add_input(\'%s\', val=0.0, desc= \'Control point %s\') \n' %(control_points[jdx], control_points[jdx])
                                        new_class_file.write(new_CP_line)
                                        jdx += 1
                                        # The idx is updated when the number of chordwise positions is reached

                    new_class_file.write('\n')

                    # Add the downwash inputs as outputs which can be constrained
                    keys = movable_regions.keys()
                    keys = [*keys][:-1]
                    idx = 0
                    for key in keys:
                        control_points = movable_regions[key]['control_points']
                        n_control_points = len(control_points)
                        n_chordwise_positions = movable_regions[key]['n_chordwise_positions']
                        chordwise_morphing = movable_regions[key]['chordwise_morphing']

                        if idx != 0:
                            prev_key = keys[int(key[-1]) - 1]
                            if movable_regions[key]['symmetric'] == movable_regions[prev_key]['symmetric']:
                                # The region is symmetric to a previously defined region, no need to update the control points
                                pass
                            else:
                                jdx = 0
                                for i in range(n_control_points):

                                    if chordwise_morphing:
                                        ## When using different chordwise values for the same spanwise position
                                        new_CP_line = '        self.add_output(\'%s_con\', val=0.0, desc= \'Control point %s constraint\') \n' %(control_points[i], control_points[i])
                                        new_class_file.write(new_CP_line)
                                    else:
                                        ## In case of using the same chordwise values for the same spanwise position
                                        if (i+1)%n_chordwise_positions == 0: # or i == 0:
                                            new_CP_line = '        self.add_output(\'%s_con\', val=0.0, desc= \'Control point %s constraint\') \n' %(control_points[jdx], control_points[jdx])
                                            new_class_file.write(new_CP_line)
                                            jdx += 1
                                            # The idx is updated when the number of chordwise positions is reached

                        else:
                            idx += 1
                            jdx = 0
                            for i in range(n_control_points):
                                if chordwise_morphing:
                                        ## When using different chordwise values for the same spanwise position
                                        new_CP_line = '        self.add_output(\'%s_con\', val=0.0, desc= \'Control point %s constraint\') \n' %(control_points[i], control_points[i])
                                        new_class_file.write(new_CP_line)
                                else:
                                    ## In case of using the same chordwise values for the same spanwise position
                                    if (i+1)%n_chordwise_positions == 0: # or i == 0:
                                        new_CP_line = '        self.add_output(\'%s_con\', val=0.0, desc= \'Control point %s constraint\') \n' %(control_points[jdx], control_points[jdx])
                                        new_class_file.write(new_CP_line)
                                        jdx += 1
                                        # The idx is updated when the number of chordwise positions is reached

                elif 'self.add_output(\'Hinge_moment\', val=0.0, desc=\'Hinge moment at maximum deflection\')' in line:
                    # Add the hinge moment output for each spanwise DLM panel position
                    for j in range(n_spanwise_DLM_movable_panels*2):
                        # We need to add the hinge moment for both the left and right wing (hence the *2)
                        # Order is from left tip to right tip
                        new_hinge_moment_line = '        self.add_output(\'Hinge_moment_%s\', val=0.0, desc=\'Hinge moment at maximum deflection for spanwise DLM panel %s\') \n' %(j, j)
                        new_class_file.write(new_hinge_moment_line)

                    new_class_file.write('\n')

                    ## Add outputs for the limit load constraints

                    # Add the outputs for the limit load constraints

                    for monpnt in monpnt_name_lst:
                        for load_type in self.load_types:
                            new_monpnt_line = '        self.add_output(\'%s_%s\', val=0.0, desc=\'Monitoring point %s_%s\') \n' %(load_type, monpnt, load_type, monpnt)
                            new_class_file.write(new_monpnt_line)

                    new_class_file.write('\n')

                    ## Add output for left and right root wing loads

                    # Normalised loads
                    # Left wing
                    new_class_file.write('        self.add_output(\'Fx_root_left_norm\', val=0.0, desc=\'Normalised Fx (fore-aft) left wing root\') \n')
                    new_class_file.write('        self.add_output(\'Fy_root_left_norm\', val=0.0, desc=\'Normalised Fy (towards tip) left wing root\') \n')
                    new_class_file.write('        self.add_output(\'Fz_root_left_norm\', val=0.0, desc=\'Normalised Vertical force at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'Mx_root_left_norm\', val=0.0, desc=\'Normalised Bending moment at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'My_root_left_norm\', val=0.0, desc=\'Normalised Torsion moment at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'Mz_root_left_norm\', val=0.0, desc=\'Normalised lead-lag moment at the root of the wing\') \n')

                    # Right wing
                    new_class_file.write('        self.add_output(\'Fx_root_right_norm\', val=0.0, desc=\'Normalised Fx (fore-aft) right wing root\') \n')
                    new_class_file.write('        self.add_output(\'Fy_root_right_norm\', val=0.0, desc=\'Normalised Fy (towards tip) right wing root\') \n')
                    new_class_file.write('        self.add_output(\'Fz_root_right_norm\', val=0.0, desc=\'Normalised Vertical force at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'Mx_root_right_norm\', val=0.0, desc=\'Normalised Bending moment at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'My_root_right_norm\', val=0.0, desc=\'Normalised Torsion moment at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'Mz_root_right_norm\', val=0.0, desc=\'Normalised lead-lag moment at the root of the wing\') \n')

                    new_class_file.write('\n')

                    # Absolute loads
                    # Left wing
                    new_class_file.write('        self.add_output(\'Fx_root_left\', val=0.0, desc=\'Fx (fore-aft) left wing root\') \n')
                    new_class_file.write('        self.add_output(\'Fy_root_left\', val=0.0, desc=\'Fy (towards tip) left wing root\') \n')
                    new_class_file.write('        self.add_output(\'Fz_root_left\', val=0.0, desc=\'Vertical force at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'Mx_root_left\', val=0.0, desc=\'Bending moment at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'My_root_left\', val=0.0, desc=\'Torsion moment at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'Mz_root_left\', val=0.0, desc=\'Lead-lag moment at the root of the wing\') \n')

                    # Right wing
                    new_class_file.write('        self.add_output(\'Fx_root_right\', val=0.0, desc=\'Fx (fore-aft) right wing root\') \n')
                    new_class_file.write('        self.add_output(\'Fy_root_right\', val=0.0, desc=\'Fy (towards tip) right wing root\') \n')
                    new_class_file.write('        self.add_output(\'Fz_root_right\', val=0.0, desc=\'Vertical force at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'Mx_root_right\', val=0.0, desc=\'Bending moment at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'My_root_right\', val=0.0, desc=\'Torsion moment at the root of the wing\') \n')
                    new_class_file.write('        self.add_output(\'Mz_root_right\', val=0.0, desc=\'Lead-lag moment at the root of the wing\') \n')

                    ## Create objective value (used for the optimisation): Summed hinge moment + sum of the right wing root bending moment (Mx_root_right)
                    new_class_file.write('        self.add_output(\'Coupled_objective_MLA\', val=0.0, desc=\'Objective value for the optimisation problem\') \n')

                    ## Add normalised bending moment in the right wing as an output
                    new_class_file.write('        self.add_output(\'Mx_right_wing_norm\', val=0.0, desc=\'Normalised bending moment of the summed Mx at the monitoring points inside right wing\') \n')
                    new_class_file.write('        self.add_output(\'Mx_right_wing\', val=0.0, desc=\'Bending moment of the summed Mx at the monitoring points inside right wing\') \n')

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
                                kdx = 0

                                # add outputs for the downwash value constraints on the ailerons
                                for i in range(n_control_points):
                                    if chordwise_morphing:
                                            ## When using different chordwise values for the same spanwise position
                                            new_downwash_line = '        outputs[\'%s_con\'] = inputs[\'%s\'] \n' %(control_points[i], control_points[i])
                                            new_class_file.write(new_downwash_line)

                                    else:
                                        ## In case of using the same chordwise values for the same spanwise position
                                        if (i+1)%n_chordwise_positions == 0:
                                            new_downwash_line = '        outputs[\'%s_con\'] = inputs[\'%s\'] \n' %(control_points[kdx], control_points[kdx])
                                            new_class_file.write(new_downwash_line)
                                            kdx += 1
                        else:
                            # Reset kdx when a new region is encountered
                            kdx = 0

                            # add outputs for the downwash value constraints on the ailerons
                            for i in range(n_control_points):
                                if chordwise_morphing:
                                        ## When using different chordwise values for the same spanwise position
                                        new_downwash_line = '        outputs[\'%s_con\'] = inputs[\'%s\'] \n' %(control_points[i], control_points[i])
                                        new_class_file.write(new_downwash_line)

                                else:
                                    ## In case of using the same chordwise values for the same spanwise position
                                    if (i+1)%n_chordwise_positions == 0:
                                        new_downwash_line = '        outputs[\'%s_con\'] = inputs[\'%s\'] \n' %(control_points[kdx], control_points[kdx])
                                        new_class_file.write(new_downwash_line)
                                        kdx += 1

                        idx += 1

                    new_class_file.write('\n')

                    ## Add outputs for the limit load constraints
                    for monpnt in monpnt_name_lst:
                        for load_type in self.load_types:
                            new_monpnt_line = '        outputs[\'%s_%s\'] = loads_dict_arbit[\'%s_%s\']/limit_loads[\'%s_%s_max\'] \n' %(load_type, monpnt, load_type, monpnt, load_type, monpnt)
                            new_class_file.write(new_monpnt_line)

                    new_class_file.write('\n')

                    ## Add output for left and right root wing loads

                    # Normalised loads
                    # Left wing
                    new_class_file.write('        outputs[\'Fx_root_left_norm\'] = loads_dict_arbit[\'Fx_MP_%i\']/baseline_params[\'Fx_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                    new_class_file.write('        outputs[\'Fy_root_left_norm\'] = loads_dict_arbit[\'Fy_MP_%i\']/baseline_params[\'Fy_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                    new_class_file.write('        outputs[\'Fz_root_left_norm\'] = loads_dict_arbit[\'Fz_MP_%i\']/baseline_params[\'Fz_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                    new_class_file.write('        outputs[\'Mx_root_left_norm\'] = loads_dict_arbit[\'Mx_MP_%i\']/baseline_params[\'Mx_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                    new_class_file.write('        outputs[\'My_root_left_norm\'] = loads_dict_arbit[\'My_MP_%i\']/baseline_params[\'My_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))
                    new_class_file.write('        outputs[\'Mz_root_left_norm\'] = loads_dict_arbit[\'Mz_MP_%i\']/baseline_params[\'Mz_MP_%i\'] \n' %(self.n_monpnt_per_wing-1, self.n_monpnt_per_wing-1))

                    # Right wing
                    new_class_file.write('        outputs[\'Fx_root_right_norm\'] = loads_dict_arbit[\'Fx_MP_%i\']/baseline_params[\'Fx_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'Fy_root_right_norm\'] = loads_dict_arbit[\'Fy_MP_%i\']/baseline_params[\'Fy_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'Fz_root_right_norm\'] = loads_dict_arbit[\'Fz_MP_%i\']/baseline_params[\'Fz_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'Mx_root_right_norm\'] = loads_dict_arbit[\'Mx_MP_%i\']/baseline_params[\'Mx_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'My_root_right_norm\'] = loads_dict_arbit[\'My_MP_%i\']/baseline_params[\'My_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'Mz_root_right_norm\'] = loads_dict_arbit[\'Mz_MP_%i\']/baseline_params[\'Mz_MP_%i\'] \n' %(self.n_monpnt_per_wing, self.n_monpnt_per_wing))

                    new_class_file.write('\n')

                    ## Add output for left and right root wing loads
                    # Left wing
                    new_class_file.write('        outputs[\'Fx_root_left\'] = loads_dict_arbit[\'Fx_MP_%i\'] \n' %(self.n_monpnt_per_wing-1))
                    new_class_file.write('        outputs[\'Fy_root_left\'] = loads_dict_arbit[\'Fy_MP_%i\'] \n' %(self.n_monpnt_per_wing-1))
                    new_class_file.write('        outputs[\'Fz_root_left\'] = loads_dict_arbit[\'Fz_MP_%i\'] \n' %(self.n_monpnt_per_wing-1))
                    new_class_file.write('        outputs[\'Mx_root_left\'] = loads_dict_arbit[\'Mx_MP_%i\'] \n' %(self.n_monpnt_per_wing-1))
                    new_class_file.write('        outputs[\'My_root_left\'] = loads_dict_arbit[\'My_MP_%i\'] \n' %(self.n_monpnt_per_wing-1))
                    new_class_file.write('        outputs[\'Mz_root_left\'] = loads_dict_arbit[\'Mz_MP_%i\'] \n' %(self.n_monpnt_per_wing-1))

                    # Right wing
                    new_class_file.write('        outputs[\'Fx_root_right\'] = loads_dict_arbit[\'Fx_MP_%i\'] \n' %(self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'Fy_root_right\'] = loads_dict_arbit[\'Fy_MP_%i\'] \n' %(self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'Fz_root_right\'] = loads_dict_arbit[\'Fz_MP_%i\'] \n' %(self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'Mx_root_right\'] = loads_dict_arbit[\'Mx_MP_%i\'] \n' %(self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'My_root_right\'] = loads_dict_arbit[\'My_MP_%i\'] \n' %(self.n_monpnt_per_wing))
                    new_class_file.write('        outputs[\'Mz_root_right\'] = loads_dict_arbit[\'Mz_MP_%i\'] \n' %(self.n_monpnt_per_wing))


                    new_class_file.write('\n')
                    ## Create objective value (used for the optimisation): Summed hinge moment + sum of the right wing root bending moment (Mx_root_right)
                    new_class_file.write('        outputs[\'Coupled_objective_MLA\'] = (1-epsilon)*summed_hinge_moment + epsilon*Mx_right_wing_norm \n')

                else:
                    new_class_file.write(line)

            baseline_class_file.close()
            new_class_file.close()
        except Exception as err:
            print('Error: ', err)
            raise Exception('Error in updating the optimisation class')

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
            lines_to_write.append('from %s import LoadsKernel_trim_arbitrary_movable \n' %new_class_file_name)

            lines_to_write.append('# Optimisation function \n')
            lines_to_write.append('def run_Optimisation(epsilon, optimiser_driver, optimiser_name, objective, job_name, problem_name, lower_downwash, upper_downwash, lower_AoA, upper_AoA, lower_eta, upper_eta, limit_loads, lower_hinge_moment, upper_hinge_moment, analysis_params, LK_params, baseline_params, movable_regions):  \n')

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
            lines_to_write.append('    prob.model.add_subsystem(\'loads_kernel\', LoadsKernel_trim_arbitrary_movable(analysis_params=analysis_params, LK_params=LK_params, baseline_params=baseline_params, movable_regions=movable_regions), promotes_inputs=promotes_input_lst, promotes_outputs=promotes_output_lst); \n')

            lines_to_write.append('    #### Define the driver and optimization problem \n')

            lines_to_write.append('    # Optimiser properties \n')
            lines_to_write.append('    if optimiser_driver == \'pyOptSparse\': #optimiser_name == \'IPOPT\':  \n')
            lines_to_write.append('        prob.driver = om.pyOptSparseDriver() \n')
            lines_to_write.append('        prob.driver.options[\'optimizer\'] = optimiser_name \n')
            lines_to_write.append('        prob.driver.options[\'gradient_method\'] = \'openmdao\' #\'pyopt_fd\'  \n')
            lines_to_write.append('        prob.driver.options[\'hotstart_file\'] = path_output_history+"opt_hist_%s.out" %problem_name  \n')
            lines_to_write.append('        prob.driver.options[\'hist_file\'] = path_output_history+"opt_hist_%s.out" %problem_name  \n')
            # Store sensitivities in the history file --> Already True by default
            lines_to_write.append('    elif optimiser_driver ==  \'Scipy\': # optimiser_name == \'SLSQP\':  \n')
            lines_to_write.append('        prob.driver = om.ScipyOptimizeDriver() \n')
            lines_to_write.append('        prob.driver.options[\'optimizer\'] = optimiser_name \n')
            lines_to_write.append('        prob.driver.options[\'tol\'] = 1e-8 \n')

            lines_to_write.append('    elif optimiser_driver in [\'DoE\', \'DOE\', \'doe\']: \n') #== \'DoE\':  \n')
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

            keys = movable_regions.keys()
            keys = [*keys][:-1]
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
                            # Add design variable

                            if chordwise_morphing:
                                ## When using different chordwise values for the same spanwise position
                                lines_to_write.append('    prob.model.add_design_var(\'%s\', lower=lower_downwash, upper=upper_downwash) \n' %control_points[i])

                                # Add constraint on design variable (needs to have the same name)
                            else:

                                if (i+1)%n_chordwise_positions == 0: # or i == 0:
                                    ## In case of using the same chordwise values for the same spanwise position
                                    lines_to_write.append('    prob.model.add_design_var(\'%s\', lower=lower_downwash, upper=upper_downwash) \n' %control_points[jdx])

                                    # Add constraint on design variable (needs to have the same name)
                                    jdx += 1
                                    # The idx is updated when the number of chordwise positions is reached

                            region_number += 1 # Update region number such that in the next loop the symmetry is checked
                else:
                    prev_key = keys[int(key[-1]) - 1]
                    if movable_regions[key]['symmetric'] == movable_regions[prev_key]['symmetric']:
                        # The region is symmetric to a previously defined region, no need to update the control points
                        pass
                    else:
                        jdx = 0
                        for i in range(n_control_points):
                            if chordwise_morphing:
                                ## When using different chordwise values for the same spanwise position. Also use the lower and upper limits of the design variable as the bounds of the design variable
                                lines_to_write.append('    prob.model.add_design_var(\'%s\', lower=lower_downwash, upper=upper_downwash) \n' %control_points[i])

                                 # Add constraint on design variable (only to CPs which cannot move)
                                if i not in self.constrained_cps and len(self.constrained_cps) > 0:
                                    lines_to_write.append('    prob.model.add_constraint(\'%s_con\', equals = 0) \n' %control_points[i])

                            else:

                                if (i+1)%n_chordwise_positions == 0: # or i == 0:
                                    ## In case of using the same chordwise values for the same spanwise position
                                    lines_to_write.append('    prob.model.add_design_var(\'%s\', lower=lower_downwash, upper=upper_downwash) \n' %control_points[jdx])

                                    # Add constraint on design variable (only to CPs which cannot move)
                                    if jdx not in self.constrained_cps and len(self.constrained_cps) > 0:
                                        lines_to_write.append('    prob.model.add_constraint(\'%s_con\', equals = 0) \n' %control_points[jdx])

                                    jdx += 1
                                    # The idx is updated when the number of chordwise positions is reached

            lines_to_write.append('    # Add constraints based on analysis outputs  \n')
            load_constraints_lst = []
            for monpnt in monpnt_name_lst:
                # Run through all the monitoring points
                for load_type in self.load_types:
                    # Run through all the different load types (Fx, Fy, Fz, Mx, My, Mz)
                    # Load constraint normalised by the maximum limit load: min/max <= load/max <= 1
                    lines_to_write.append('    prob.model.add_constraint(\'%s_%s\', lower=limit_loads[\'%s_%s_min\']/limit_loads[\'%s_%s_max\'], upper=limit_loads[\'%s_%s_max\']/limit_loads[\'%s_%s_max\'])  \n' %(load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt))
                    load_constraints_lst.append('%s_%s' %(load_type, monpnt))

            lines_to_write.append('    prob.model.add_constraint(\'AoA\', lower=lower_AoA, upper=upper_AoA)  \n')
            lines_to_write.append('    prob.model.add_constraint(\'command_eta\', lower=lower_eta, upper=upper_eta) # Elevator deflection angle \n')

            optimisation_objective = baseline_params['optimisation_objective']
            if optimisation_objective == 'MLA':
               # Add equality constraint on the right wing root Mx value, as this is used to determine the pareto front
               # The Mx value is determined at 2.5g loading, and is a fraction of the clean Mx value (outputs['Mx_right_wing_root_norm'] = loads_dict_trim['Mx_right_wing_root']/Mx_right_wing_root_clean)
                lines_to_write.append('    summed_hinge_moment_max_RBM_reduction = baseline_params[\'summed_hinge_moment_max_RBM_reduction\']  \n') # The summed hinge moment seen during a maximum reduction of the RBM
                lines_to_write.append('    prob.model.add_constraint(\'summed_hinge_moment\', equals=summed_hinge_moment_max_RBM_reduction*epsilon)  \n') # Add constraint on the summed hinge moment, which is a fraction of the maximum hinge moment seen during a maximum reduction of the RBM
                lines_to_write.append('    objective = \'Mx_root_right_norm\'   \n') # Specify the objective to be the RBM of the right wing root (Normalised Mx value, with the normalisation factor being the clean Mx value)
            elif optimisation_objective == 'Cruise_perf':
               # Add equality constraint on the Cdind, as this is used to determine the pareto front
               # The Cdind value is determined at 1g level flight, and is a fraction of the clean Cdind value (outputs['Cd_ind_norm'] = Cd_ind/Cd_ind_clean)
               lines_to_write.append('    Cd_ind_goal = baseline_params[\'Cd_ind_goal\']  \n')
               lines_to_write.append('    prob.model.add_constraint(\'Cd_in_norm\', equals=Cd_ind_goal)  \n')
            else:
               lines_to_write.append('    print(\'No multi-objective optimisation objective defined\') \n')

            lines_to_write.append('    # Specify Objective  \n')
            lines_to_write.append('    print(objective)  \n')
            lines_to_write.append('    prob.model.add_objective(objective)  \n')

            lines_to_write.append('    # Call setup  \n')
            lines_to_write.append('    prob.setup()  \n')

            lines_to_write.append('    # Set initial guess. Initial guess is always 0. \n')
            keys = movable_regions.keys()
            keys = [*keys][:-1]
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

                        if chordwise_morphing:
                            ## When using different chordwise values for the same spanwise position
                            lines_to_write.append('    prob.set_val(\'%s\', %f) \n' %(control_points[i], 0))#, CP_initial_guess_dict[control_points[i]]))

                        else:

                            if (i+1)%n_chordwise_positions == 0:
                                ## In case of using the same chordwise values for the same spanwise position
                                lines_to_write.append('    prob.set_val(\'%s\', %f) \n' %(control_points[jdx], 0))#, CP_initial_guess_dict[control_points[jdx]]))
                                jdx += 1
                                # The jdx is updated when the number of chordwise positions is reached

                    region_number += 1 # Update region number such that in the next loop the symmetry is checked
                else:
                    prev_key = keys[int(key[-1]) - 1]
                    if movable_regions[key]['symmetric'] == movable_regions[prev_key]['symmetric']:
                        # The region is symmetric to a previously defined region, no need to update the control points
                        pass
                    else:
                        # Add design variables and constraints on design variables in the next region (when no symmetry is present)
                        jdx = 0
                        for i in range(n_control_points):
                            if chordwise_morphing:
                                ## When using different chordwise values for the same spanwise position
                                lines_to_write.append('    prob.set_val(\'%s\', %f) \n' %(control_points[i], 0))#, CP_initial_guess_dict[control_points[i]]))

                            else:

                                if (i+1)%n_chordwise_positions == 0:
                                    ## In case of using the same chordwise values for the same spanwise position
                                    lines_to_write.append('    prob.set_val(\'%s\', %f) \n' %(control_points[jdx], 0))#, CP_initial_guess_dict[control_points[jdx]]))
                                    jdx += 1
                                    # The jdx is updated when the number of chordwise positions is reached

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
            # NOTE (cleanup): self.upper_downwash_flap is passed as upper_downwash (earlier variants passed
            # self.upper_downwash); check whether this is intended.
            run_Optimisation(epsilon, self.optimiser_driver, self.optimiser_name, self.objective, self.job_name, self.problem_name, self.lower_downwash, self.upper_downwash_flap, lower_AoA, upper_AoA, lower_eta, upper_eta, limit_loads, self.lower_hinge_moment, self.upper_hinge_moment, analysis_params, LK_params, baseline_params, movable_regions)

        except Exception as e:
            print('Error in running the optimisation: ', e)
