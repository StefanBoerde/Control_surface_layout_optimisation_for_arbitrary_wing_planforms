#
# Created on Fri Jan 17 2025
#
# Copyright (c) 2025 Aerospace Structures and Materials, TU Delft Aerospace Engineering
# Created by Stefan de Boer
# Group De Breuker
#

"""
Example run script for the Handling Qualities (HQ) / MLA optimisation at M = 0.20, FL000.

Purpose
-------
Collects all user settings (optimiser, file paths on the HPC cluster, DLM panelling, movable
region geometry, B-spline parameterisation and trim case) into four dictionaries
(``analysis_props``, ``LK_params``, ``movable_props`` and ``model_gen_info``) and hands them to
:func:`loadskernel.MLA_HQ_optimisation.Run_HQ_MLA_opt.main`, which generates the Loads Kernel
model, writes the OpenMDAO class/scripts and runs the roll-performance (HQ) and manoeuvre load
alleviation (MLA) optimisation of the movable (morphing) control-surface regions.

How to run
----------
Run as a script on the cluster (``python Run_HQ_M20_FL000.py``); all settings are hard-coded
in the ``if __name__ == '__main__':`` block. The paths point to the HPC12 scratch drive
(``/home/scratch/stefanboer/Models/<analysis_id>/Anti_sym/``). Results are written to
``<global_file_location>/results/<job_name>/`` by the called ``main`` function.

Notes
-----
Near-duplicate of ``Run_GLA_M78_FL300.py`` and ``Run_HQ_MLA_M45_FL100.py``. This version
differs in:

- calls ``Run_HQ_MLA_opt.main`` (the M45 script uses ``Run_HQ_MLA_opt_V2.main``);
- trajectory point M = 0.20, FL000 and ``job_name`` tag ``DoE``;
- ``roll_rate`` is NOT converted from deg/s to rad/s (see NOTE in the code);
- dynamic downwash keys ``'Optimise_downwash_roll_approach'`` (roll) and
  ``'Optimise_downwash_steady'`` (MLA) instead of ``'pitch'``;
- no gust: ``dt = 0.05`` s, ``t_final = 2.0`` s, ``gust = False``, older masses in
  ``gust_para`` and no ``N_FIR_coefficients`` entry.

The original also imported ``Optimisation`` from ``Optimisation_HQ_MLA`` (and matplotlib /
OpenMDAO) without using them; these unused imports were removed.
"""

import numpy as np

# For the conversion of Mach number to true airspeed
from loadskernel.units import Ma2tas

# Import optimisation function
from loadskernel.MLA_HQ_optimisation.Run_HQ_MLA_opt import main


print('Packages imported')


if __name__ == '__main__':

    # ===================================================================================
    # Parameters for the optimisation
    # ===================================================================================

    # --- Optimiser properties ---
    optimiser_name = 'SLSQP'  # Alternative: 'IPOPT'
    optimiser_driver = 'Scipy'  # Alternative: 'pyOptSparse'

    # Is the roll axis anti-symmetric (i.e., is the surface of the right aileron mirrored
    # w.r.t. the left aileron or not)
    anti_symmetric_roll = True
    analysis_id = 'UPWING_phase2'

    # Chordwise fraction of the movable regions
    chord_fraction = 0.2  # Fraction of the chord where the movable region is placed
    # Spanwise fractions of the movable regions
    span_fraction_tip = 1  # Fraction of the semi-span where the movable region starts at the tip
    span_fraction_root = 0.0  # Fraction of the semi-span where the movable region stops at the root

    # Specify trajectory point
    Mach_number = 0.2
    Altitude_key = 'FL000'

    # NOTE (cleanup): job_name is tagged 'DoE' although this script runs a single HQ/MLA
    # optimisation (Run_HQ_MLA_opt.main); probably a leftover from the DoE script.
    job_name = 'Optimisation_anti_sym_M_%i_%s_%s_DoE_%s_%ic' % (Mach_number*100, Altitude_key, optimiser_name, analysis_id, chord_fraction*100)

    # Convert lowest Mach number to true airspeed (Vmin) using the Ma2tas function from the
    # units.py file inside the loadskernel package
    Vmin = Ma2tas(0.2, 0)  # Minimum velocity in [m/s]. M=0.2, FL000, altitude is provided in meters

    f_max = 21  # Maximum frequency considered in [Hz]. 18th mode (12th elastic mode) is at 21 Hz for the UPWING model

    # --- File paths (on the cluster, using the scratch drive on HPC12) ---
    if anti_symmetric_roll:
        global_file_location = '/home/scratch/stefanboer/Models/' + analysis_id + '/Anti_sym/'
    else:
        global_file_location = '/home/scratch/stefanboer/Models/' + analysis_id + '/Arbitrary/'

    # Location where the output files are saved
    path_output = global_file_location + 'Anti_sym_output/'
    path_output_history = global_file_location + 'Anti_sym_optimisation_history/'

    # Directory of the start file needed to generate the model (input)
    path_input = global_file_location + 'Anti_sym_input/'
    # Location of the JCLs
    path_input_JCL = global_file_location + 'Anti_sym_JCLs/'

    # Location where the results are saved
    path_destination = global_file_location + 'results/'
    destination_folder = path_destination + "%s/" % (job_name)

    # Location where the optimisation reports are saved
    reports_folder = '/home/stefanboer/PhD/PBS_scripts/reports/'

    # Location where the baseline optimisation class is stored
    path_output_baseline_class = '/home/stefanboer/PhD/LoadsKernel_2024/loadskernel/Movable_Parameterisation/openMDAO_scripts/'
    # Location where the new optimisation class will be stored
    path_output_new_baseline_class = '/home/scratch/stefanboer/Models/Class_files_and_optimisation_scripts/'

    # Location of the Nastran executable (local system)
    nastran_exe_location = 'C:/Program Files/MSC.Software/MSC_Nastran/2020/bin/nast20200.exe'
    # On cluster
    run_cluster = True

    # ===================================================================================
    # Model generation properties
    # ===================================================================================
    # --- CAERO1 cards ---
    ignore_eids = [19020000, 19030000]  # CAERO1 cards to be ignored (on top of the fuselage, inboard region of the wing)
    wing_eids = [19040000, 19050000]  # CAERO1 cards which form the outboard regions of the wing
    # For the determination of the monitoring points (MONPNT1 cards), the eids of the wing and
    # ignore CAERO1 cards are used, as closer to the centre of the wing, the higher the bending moment
    vtp_eids = [29020000]  # CAERO1 cards which form the VTP
    htp_eids = [39020000, 39030000]  # CAERO1 cards which form the HTP
    moving_htp_eids = htp_eids  # CAERO1 cards which form the moving HTP

    # Number of monitoring points (starting at tip continuing to the root on the left wing and
    # vice versa on the right wing)
    num_monpoints_per_wing = 31
    # idx = num_monpoints_per_wing - 1 is the centre of the wing (50% chord position) at the root for the left wing
    # idx = num_monpoints_per_wing is the centre of the wing (50% chord position) at the root for the right wing

    # Number of spanwise and chordwise panels for the different CAERO1 cards
    n_span_htp = 9
    n_chord_htp = 10

    n_span_vtp = 10
    n_chord_vtp = 10

    n_span_wing = 39
    # Panel size in the chordwise direction must adhere to the condition Delta < 0.08V/f
    # (0.02V/f is needed for converged stability derivatives), where V is the minimum velocity,
    # and f, in Hertz, is the maximum frequency to be analysed.
    n_chord_wing = 20

    DLM_panels = np.array([n_span_wing, n_chord_wing, n_span_htp, n_chord_htp, n_span_vtp, n_chord_vtp])

    n_regions_roll = 4  # Number of regions for the roll control surface (overlapping aileron and flap)
    n_regions_MLA = 2  # Number of regions for the MLA control surface

    # One manual step needs to be performed, which is the determination of the hinge axis
    # coordinate system for the elevator (AESURF card). If multiple AESURF cards need to be
    # generated, the hinge axis coordinate system for each of the AESURF cards needs to be
    # determined, and the card needs to be created. Additionally, the AELIST function needs to
    # be updated, and the AESURF cards need to be written.

    # ===================================================================================
    # Analysis properties
    # ===================================================================================

    # Scaling factor for summed hinge moment
    hinge_moment_scaling_factor = 10**4  # Updated inside main

    # Roll rate constraint
    lower_steady_state_roll_rate = 15  # deg/s

    # Downwash limits: 30 deg up (wj_lower), 30 deg down (wj_upper)
    wj_lower = -0.4
    wj_upper = 0.4

    # Flap deflection limit
    wj_upper_flap = 0.55

    # --- B-spline properties ---
    # Order of B-spline in x and y directions
    polyOrderX = 3
    polyOrderY = 3

    # Sample size of the B-spline
    n_spanwise_panels = n_span_wing*2
    sample_size = n_spanwise_panels*2

    # If True, the number of spanwise control points equals n_spanwise_positions_user.
    # If False, it is determined by spanwise_spacing.
    fixed_spanwise_positions = False
    n_spanwise_positions_user = 12  # User specified number of spanwise control points
    spanwise_spacing = 3  # [m] Spacing between the spanwise positions of the movable regions

    # Number of chordwise control points in the movable region (originally fixed at 4; the
    # inputGrid generation now uses linspace so other values are allowed)
    n_chordwise_positions = 4

    # If True, the chordwise positions can morph (different downwash levels in the chordwise
    # direction). If False, the chordwise values are assigned to the same value.
    chordwise_morphing = False

    # --- Trim properties (1g level flight roll case) ---
    load_factor = 1

    load_factor_MLA = 2.5  # Load factor for the MLA optimisation (max. load factor with HQ deployed)

    pitch_rate = 0.0  # rad/s
    yaw_rate = 0.0  # rad/s
    # NOTE (cleanup): unlike the sibling scripts, the roll rate is not converted from deg/s to
    # rad/s here (no *np.pi/180), although the comment states rad/s. Possibly a bug.
    roll_rate = lower_steady_state_roll_rate  # rad/s
    roll_acceleration = 0.0  # rad/s^2
    pitch_acceleration = 0.0  # rad/s^2
    yaw_acceleration = 0.0  # rad/s^2

    Aero_key = 'VC'  # Available keys see JCL file

    Mass_key = 'M1'  # Available keys see JCL file

    Mach_num_cruise = 0.78
    altitude_FL_cruise = 'FL300'

    # Available trimcases, see trimcases.py. 'pitch' is the condition before the roll manoeuvre
    # starts (level flight). Other option is 'pitch&yaw' which trims the yaw rate (not required by CS-25).
    manoeuvre = 'pitch'

    # Dynamic downwash keys select the set of equations in Loads Kernel (roll / load alleviation).
    # For roll, the input (X) and output (Y) vectors are also updated to allow for solving for a roll rate.
    dynamic_downwash_key = 'Optimise_downwash_roll_approach'
    # Available control points. When using dynamic simulations there is no need to specify the
    # control points; they are automatically determined from the input file.
    avail_control_points = ''

    dynamic_downwash_key_roll = 'Optimise_downwash_roll_approach'
    dynamic_downwash_key_MLA = 'Optimise_downwash_steady'

    # --- Simulation parameters ---
    dt = 0.05  # Time step size of the output in [s] (alternative: 0.01)
    t_final = 2.0  # Final simulation time in [s]
    gust = False  # True or False, enables 1-cosine gust according to CS-25
    gust_gradient = 0.0  # Gust gradient H (half gust length) in [m]
    # Orientation of the gust in [deg], 0/360 = gust from bottom, 180 = gust from top,
    # 90 = gust from the right, 270 = gust from the left, arbitrary values possible
    # (rotation of gust direction vector about Nastran's x-axis pointing backwards)
    gust_orientation = 0.0
    # Gust parameters according to CS-25 to calculate the gust velocity (see JCL overview file)
    gust_para = {'Z_mo': 12500.0, 'MLW': 72500.0, 'MTOW': 85200.0, 'MZFW': 68400.0, 'MD': 0.87, 'T1': 0.00}
    turbulence = False  # True or False, enables continuous turbulence excitation
    limit_turbulence = False  # True or False, calculates limit turbulence according to CS-25
    cs_signal = False  # True or False, enables playback of control surface signals via efcs
    controller = False  # True or False, enables a generic controller e.g. to maintain p, q and r
    landinggear = False  # True or False, enables a generic landing gear
    derivatives = False  # True or False, enables calculation of rigid and elastic derivatives
    flutter = False  # True or False, enables flutter check with k, ke or pk method
    flutter_para = {}  # Flutter parameters (see JCL overview file)

    # ===================================================================================
    # Dictionaries containing all analysis and Loads Kernel settings (global settings; some
    # of them are updated inside main())
    # ===================================================================================
    analysis_props = {
                    'manoeuvre': manoeuvre,
                    'load_factor': load_factor,
                    'load_factor_MLA': load_factor_MLA,
                    'Mach_number': Mach_number,
                    'Mach_number_cruise': Mach_num_cruise,
                    'Altitude_key': Altitude_key,
                    'Altitude_FL_cruise': altitude_FL_cruise,
                    'Mass_key': Mass_key,
                    'roll_rate': roll_rate,
                    'pitch_rate': pitch_rate,
                    'yaw_rate': yaw_rate,
                    'roll_acceleration': roll_acceleration,
                    'pitch_acceleration': pitch_acceleration,
                    'yaw_acceleration': yaw_acceleration,
                    'dynamic_downwash_key_roll': dynamic_downwash_key_roll,
                    'dynamic_downwash_key_MLA': dynamic_downwash_key_MLA,
                    'avail_control_points': avail_control_points,
                    'dt': dt,
                    't_final': t_final,
                    'gust': gust,
                    'gust_gradient': gust_gradient,
                    'gust_orientation': gust_orientation,
                    'gust_para': gust_para,
                    'turbulence': turbulence,
                    'limit_turbulence': limit_turbulence,
                    'cs_signal': cs_signal,
                    'controller': controller,
                    'landinggear': landinggear,
                    'derivatives': derivatives,
                    'flutter': flutter,
                    # Alternative flutter_para: {'method': 'k', 'k_red': np.linspace(2.0, 0.001, 1000)} or {'method': 'pk', 'Vtas': np.linspace(100.0, 500.0, 100)}
                    'flutter_para': flutter_para,
                    'baseline_file': analysis_id,
                    'optimiser_driver': optimiser_driver,
                    'optimiser_name': optimiser_name,
                    'lower_steady_state_roll_rate': lower_steady_state_roll_rate,
                    'hinge_moment_scaling_factor': hinge_moment_scaling_factor,
                    'anti_symmetric_roll': anti_symmetric_roll,
                    }

    LK_params = {'job_name': job_name,
                 'problem_name': job_name,
                 'path_input': path_input,
                 'path_output': path_output,
                 'path_input_JCL': path_input_JCL,
                 'path_output_history': path_output_history,
                 'path_destination': path_destination,
                 'reports_folder': reports_folder,
                 'destination_folder': destination_folder,
                 'path_output_baseline_class': path_output_baseline_class,
                 'path_output_new_baseline_class': path_output_new_baseline_class,
                 'global_file_location': global_file_location,
                 }

    # Create a dictionary with the movable properties
    movable_props = {
                    'n_regions_roll': n_regions_roll,
                    'n_regions_MLA': n_regions_MLA,
                    'span_fraction_tip': span_fraction_tip,
                    'span_fraction_root': span_fraction_root,
                    'chord_fraction': chord_fraction,
                    'fixed_spanwise_positions': fixed_spanwise_positions,
                    'n_spanwise_positions_user': n_spanwise_positions_user,
                    'spanwise_spacing': spanwise_spacing,
                    'n_chordwise_positions': n_chordwise_positions,
                    'sample_size': sample_size,
                    'polyOrderX': polyOrderX,
                    'polyOrderY': polyOrderY,
                    'chordwise_morphing': chordwise_morphing,
                    'wj_lower': wj_lower,
                    'wj_upper': wj_upper,
                    'wj_upper_flap': wj_upper_flap,
                    }

    # Create model_gen_info dictionary
    model_gen_info = {
                    'analysis_id': analysis_id,
                    'input_location': path_input,
                    'nastran_exe_location': nastran_exe_location,
                    'run_cluster': run_cluster,
                    'ignore_eids': ignore_eids,
                    'wing_eids': wing_eids,
                    'vtp_eids': vtp_eids,
                    'htp_eids': htp_eids,
                    'moving_htp_eids': moving_htp_eids,
                    'DLM_panels': DLM_panels,
                    'Vmin': Vmin,
                    'f_max': f_max
                    }

    # Set hinge moment constraints --> Not used currently
    movable_props['lower_hinge_moment'] = -1300  # Nm/m2
    movable_props['upper_hinge_moment'] = 1300  # Nm/m2

    # Run main
    main(num_monpoints_per_wing, movable_props, DLM_panels, analysis_props, LK_params, model_gen_info)
