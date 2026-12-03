"""
Example run script for a Design of Experiments (DoE) on the spanwise position of the movable
regions (HQ / MLA study) at M = 0.78, FL300.

Purpose
-------
Sets up an OpenMDAO problem containing a single
:class:`loadskernel.MLA_HQ_optimisation.Position_Optimisation.PositionOptimisation` component
with the spanwise start/stop fractions of the movable region (``span_fraction_start``,
``span_fraction_stop``) as design variables and evaluates the cases listed in
``<path_output_history>/saved_DoE_cases.csv`` with an ``om.DOEDriver``/``om.CSVGenerator``.
All driver data are recorded to ``<path_output_history>/cases_<job_name>.sql``.

How to run
----------
Run as a script on the cluster (``python Run_HQ_DoE_M78_FL300.py``). Note that, unlike the
other example scripts, all settings and the call to :func:`run_main` are executed at module
level (there is no ``if __name__ == '__main__':`` guard), so importing this module starts the
DoE. Paths point to ``/home/scratch/stefanboer/Models/<analysis_id>/DoE/`` on HPC12.

Main functions
--------------
run_main
    Loops (sequentially) over the job names and calls :func:`run_optimise_position`.
run_optimise_position
    Builds, runs and cleans up the OpenMDAO DoE problem for one job.

Notes
-----
The settings block resembles ``Run_HQ_M20_FL000.py`` / ``Run_HQ_MLA_M45_FL100.py`` (same
UPWING_phase2 model, DLM panelling, B-spline settings and ``Optimise_downwash_*`` keys, no
gust), but differs in: no movable span/chord fractions are fixed (they are set per DoE case),
``hinge_moment_scaling_factor = 10**3``, ``spanwise_spacing = 2`` m, ``roll_rate = 0``, no
``model_gen_info``/``f_max``/``Vmin``, and ``LK_params`` has no ``problem_name``.

Results of the pyOptSparse optimiser can be read with ``pyoptsparse.History``
(GitHub: https://github.com/mdolab/pyoptsparse, docs:
https://mdolab-pyoptsparse.readthedocs-hosted.com/en/latest/index.html).
Unused imports (data_handling, pyoptsparse, GenerateMatricesAndCards, multiprocessing,
concurrent.futures) were removed during cleanup.
"""

import numpy as np

# openMDAO
import openmdao.api as om

from time import time

from loadskernel.MLA_HQ_optimisation.Position_Optimisation import PositionOptimisation


def run_main(job_name_lst, LK_params, analysis_props, movable_props, num_monpoints_per_wing, DLM_panels, chord_fraction_lst, lower_span_start_lst, upper_span_start_lst, lower_span_stop_lst, upper_span_stop_lst):
    """Run the position DoE for every job in ``job_name_lst``.

    The cases are run sequentially (a parallel ``ProcessPoolExecutor`` variant was considered
    but is not used). For each index the chord fraction and the bounds of the spanwise
    start/stop fractions are taken from the lists and :func:`run_optimise_position` is called.

    Parameters
    ----------
    job_name_lst : array_like of str (n_cases,)
        Job names, one per DoE run.
    LK_params : dict
        Loads Kernel paths/settings (see the module-level ``LK_params``); ``'job_name'`` is
        overwritten for each case.
    analysis_props : dict
        Analysis settings (trim, simulation, optimiser settings).
    movable_props : dict
        Movable region settings; ``'chord_fraction'`` is overwritten for each case.
    num_monpoints_per_wing : int
        Number of monitoring points per wing.
    DLM_panels : numpy.ndarray (6,)
        Number of spanwise/chordwise DLM panels for wing, HTP and VTP.
    chord_fraction_lst : array_like of float (n_cases,)
        Chordwise fraction of the movable region per case.
    lower_span_start_lst, upper_span_start_lst : array_like of float (n_cases,)
        Lower/upper bounds of the spanwise start fraction per case.
    lower_span_stop_lst, upper_span_stop_lst : array_like of float (n_cases,)
        Lower/upper bounds of the spanwise stop fraction per case.

    Returns
    -------
    None
    """
    n_cases = len(job_name_lst)
    for idx in range(n_cases):

        job_name = job_name_lst[idx]
        print(job_name)
        chord_fraction = chord_fraction_lst[idx]
        lower_start = lower_span_start_lst[idx]
        upper_start = upper_span_start_lst[idx]
        lower_stop = lower_span_stop_lst[idx]
        upper_stop = upper_span_stop_lst[idx]

        run_optimise_position(job_name, LK_params, analysis_props, movable_props, num_monpoints_per_wing, DLM_panels, chord_fraction, lower_start, upper_start, lower_stop, upper_stop)


def run_optimise_position(job_name, LK_params, analysis_props, movable_props, num_monpoints_per_wing, DLM_panels, chord_fraction, lower_start, upper_start, lower_stop, upper_stop):
    """Build and run the OpenMDAO DoE on the spanwise position of the movable region.

    Steps: set ``movable_props['chord_fraction']`` and ``LK_params['job_name']`` (the dicts
    are modified in place), create an ``om.Problem`` with a ``PositionOptimisation``
    subsystem (all inputs/outputs promoted), add ``span_fraction_start`` and
    ``span_fraction_stop`` as design variables, set the initial values (0.5 and 1.0), use an
    ``om.DOEDriver`` with the cases from ``<path_output_history>saved_DoE_cases.csv``, record
    everything to ``<path_output_history>cases_<job_name>.sql``, run the driver and clean up.
    No constraints or objective are added (pure DoE).

    Parameters
    ----------
    job_name : str
        Name of the job / OpenMDAO problem.
    LK_params : dict
        Loads Kernel paths/settings; needs ``'path_output_history'``.
    analysis_props : dict
        Analysis settings, forwarded to ``PositionOptimisation``.
    movable_props : dict
        Movable region settings, forwarded to ``PositionOptimisation``.
    num_monpoints_per_wing : int
        Number of monitoring points per wing.
    DLM_panels : numpy.ndarray (6,)
        Number of DLM panels for wing, HTP and VTP.
    chord_fraction : float
        Chordwise fraction of the movable region.
    lower_start, upper_start : float
        Bounds of the design variable ``span_fraction_start``.
    lower_stop, upper_stop : float
        Bounds of the design variable ``span_fraction_stop``.

    Returns
    -------
    None
        (The driver failure flag ``fail`` is computed but not returned.)
    """
    # Extract the necessary properties
    lower_steady_state_roll_rate = analysis_props['lower_steady_state_roll_rate']

    movable_props['chord_fraction'] = chord_fraction

    # Create the DoE design space
    print('Start DoE')

    LK_params['job_name'] = job_name

    path_output_history = LK_params['path_output_history']

    # --- Create the optimisation problem, promoting all inputs and outputs ---
    prob = om.Problem(name=job_name)
    promotes_input_lst = ['*']
    promotes_output_lst = ['*']

    prob.model.add_subsystem('PositionOptimisation', PositionOptimisation(LK_params=LK_params, analysis_props=analysis_props, movable_props=movable_props, num_monpoints_per_wing=num_monpoints_per_wing, DLM_panels=DLM_panels), promotes_inputs=promotes_input_lst, promotes_outputs=promotes_output_lst)

    # --- Design variables ---
    prob.model.add_design_var('span_fraction_start', lower=lower_start, upper=upper_start)
    prob.model.add_design_var('span_fraction_stop', lower=lower_stop, upper=upper_stop)

    # Setup the problem
    prob.setup()

    # Set initial guess
    prob.set_val('span_fraction_start', 0.5)
    prob.set_val('span_fraction_stop', 1.0)

    # Use predefined cases (in the .csv file)
    prob.driver = om.DOEDriver(om.CSVGenerator(path_output_history + 'saved_DoE_cases.csv'))
    # Alternative (parallel DoE): prob.driver.options['run_parallel'] = True; prob.driver.options['procs_per_model'] = 1

    # --- Recorder ---
    prob.driver.recording_options['includes'] = ['*']
    prob.driver.recording_options['record_objectives'] = True
    prob.driver.recording_options['record_constraints'] = True
    prob.driver.recording_options['record_desvars'] = True
    prob.driver.recording_options['record_inputs'] = True
    prob.driver.recording_options['record_outputs'] = True
    prob.driver.recording_options['record_residuals'] = True
    prob.driver.add_recorder(om.SqliteRecorder(path_output_history+"cases_%s.sql" % (job_name)))

    # Run the DoE
    fail = prob.run_driver()
    # Reset all optimisation properties and allow for new optimisation
    prob.cleanup()

    return


# =======================================================================================
# Parameters for the DoE (executed at module level)
# =======================================================================================

# --- Optimiser properties ---
optimiser_name = 'SLSQP'  # Alternative: 'IPOPT'
optimiser_driver = 'Scipy'  # Alternative: 'pyOptSparse'

# Is the roll axis anti-symmetric (i.e., is the surface of the right aileron mirrored w.r.t.
# the left aileron or not)
anti_symmetric_roll = True
analysis_id = 'UPWING_phase2'

# On cluster
input_location = '/home/stefanboer/PhD/Models/Model_creation_testing/%s/DoE_input/' % analysis_id

# --- Trim properties (1g level flight roll case) ---
Mach_number = 0.78
Altitude_key = 'FL300'  # Available keys see JCL file
load_factor = 1

load_factor_MLA = 2.5  # Load factor for the MLA optimisation (max. load factor with HQ deployed)

pitch_rate = 0.0  # rad/s
yaw_rate = 0.0  # rad/s
roll_rate = 0.0  # rad/s
roll_acceleration = 0.0  # rad/s^2
pitch_acceleration = 0.0  # rad/s^2
yaw_acceleration = 0.0  # rad/s^2

chord_frac = 0.2

# Job name for the optimisation
job_name = 'Model_%s_DoE_analysis_M_%i_%s_%s_%s_%ic' % (analysis_id, Mach_number*100, Altitude_key, optimiser_driver, optimiser_name, chord_frac*100)

job_name_lst = [job_name]

# Convert to numpy arrays
job_name_lst = np.array(job_name_lst)

# The following 2 arrays are currently not used, and are dummy values
upper_chord_lst = np.array([0.2, 0.3, 0.4, 0.5])
lower_chord_lst = np.array([0.2, 0.3, 0.4, 0.5])

chord_fraction_lst = np.array([chord_frac]*len(job_name_lst))

upper_span_start_lst = np.array([0.7]*len(job_name_lst))
lower_span_start_lst = np.array([0.]*len(job_name_lst))

upper_span_stop_lst = np.array([1.]*len(job_name_lst))
lower_span_stop_lst = np.array([0.8]*len(job_name_lst))

# --- File paths (on the cluster, using the scratch drive on HPC12) ---
global_file_location = '/home/scratch/stefanboer/Models/' + analysis_id + '/DoE/'

# Location where the output files are saved
path_output = global_file_location + 'DoE_output/'
path_output_history = global_file_location + 'DoE_optimisation_history/'

# Directory of the start file needed to generate the model (input)
path_input = global_file_location + 'DoE_input/'
# Location of the JCLs
path_input_JCL = global_file_location + 'DoE_JCLs/'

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

# =======================================================================================
# Model properties
# =======================================================================================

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

n_regions_roll = 4  # Number of regions for the roll control surface (overlapping aileron and flap); alternative: 2 (just ailerons)
n_regions_MLA = 2  # Number of regions for the MLA control surface

# One manual step needs to be performed, which is the determination of the hinge axis
# coordinate system for the elevator (AESURF card). If multiple AESURF cards need to be
# generated, the hinge axis coordinate system for each of the AESURF cards needs to be
# determined, and the card needs to be created. Additionally, the AELIST function needs to be
# updated, and the AESURF cards need to be written.

# =======================================================================================
# Analysis properties
# =======================================================================================

# Scaling factor for summed hinge moment
hinge_moment_scaling_factor = 10**3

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
spanwise_spacing = 2  # [m] Spacing between the spanwise positions of the movable regions

# Number of chordwise control points in the movable region (originally fixed at 4; the
# inputGrid generation now uses linspace so other values are allowed)
n_chordwise_positions = 4

# If True, the chordwise positions can morph (different downwash levels in the chordwise
# direction). If False, the chordwise values are assigned to the same value.
chordwise_morphing = False

# --- Analysis keys ---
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
dt = 0.05  # Time step size of the output in [s]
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

# =======================================================================================
# Dictionaries containing all analysis and Loads Kernel settings (global settings; some of
# them are updated inside run_optimise_position())
# =======================================================================================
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

# --- Movable properties ---
# Chord and span fractions (which are varied in the DoE)
span_fraction_tip = None
span_fraction_root = None
chord_fraction = None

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

# Set hinge moment constraints --> Not used currently
movable_props['lower_hinge_moment'] = -1300  # Nm/m2
movable_props['upper_hinge_moment'] = 1300  # Nm/m2


print(job_name_lst)
# Run the main function
start = time()

run_main(job_name_lst, LK_params, analysis_props, movable_props, num_monpoints_per_wing, DLM_panels, chord_fraction_lst, lower_span_start_lst, upper_span_start_lst, lower_span_stop_lst, upper_span_stop_lst)


print('Took %.3f seconds.' % (time() - start))
print('Took %.3f minutes.' % ((time() - start)/60))
print('Took %.3f hours.' % ((time() - start)/3600))
