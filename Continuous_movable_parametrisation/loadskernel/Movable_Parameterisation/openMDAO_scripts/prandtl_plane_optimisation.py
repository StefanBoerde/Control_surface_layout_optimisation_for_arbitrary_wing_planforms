# Import necessary packages and functions
"""
OpenMDAO roll optimisation of the Prandtl plane with movable (morphing) control surfaces.

Standalone script (runs on import). It loads the movable regions and model properties saved for the
problem ``prandtl_plane_roll`` (``movable_regions_<problem>.npy``, ``model_props_<problem>.npy`` in
the output folder), imports the generated component ``PrandtlPlaneOptimisation`` from
``prandtl_plane_optimisation_opt_script.py`` (located in ``global_path``, added to ``sys.path``)
and sets up and runs the optimisation:

* design variables: elevator, roll (aileron) and flap control points;
* constraints: flaperon control-point downwash limits and the angle of attack of the roll case;
* objective: the summed hinge moment of the roll case.

The driver is pyOptSparse/IPOPT by default (Scipy and DOE drivers are also available). All driver
iterations are recorded to ``optimisation_history/cases_<problem>.sql``; the pyOptSparse history /
hot-start file is ``optimisation_history/opt_hist_<problem>.out``.
"""
import numpy as np
import openmdao.api as om

# Import the new class file. The new class file is generated in the class folder which is located inside the optimisation script folder
import sys

global_path = 'C:/Users/stefanboer/OneDrive - Delft University of Technology/PhD/Prandtl Plane/LoadsKernel_files/'

sys.path.append(global_path)

from prandtl_plane_optimisation_opt_script import PrandtlPlaneOptimisation

optimiser_driver = 'pyOptSparse'  # Alternatives: 'Scipy', 'DoE'
optimiser_name = 'IPOPT'  # Alternatives: 'SLSQP', 'DOE'
problem_name = 'prandtl_plane_roll'


path_output_history = global_path + 'optimisation_history/'
path_input = global_path + 'input/'
path_output = global_path + 'output/'
path_JCLs = global_path + 'JCLs/'

analysis_params = {}

LK_params = {}

baseline_params = {}

movable_regions = np.load(path_output + 'movable_regions_%s.npy' %problem_name, allow_pickle=True).item()
model_props = np.load(path_output + 'model_props_%s.npy' %problem_name, allow_pickle=True).item()


## LK params
LK_params['job_name'] = problem_name
LK_params['job_name_global'] = problem_name
LK_params['path_input'] = path_input
LK_params['path_output'] = path_output
LK_params['path_input_JCL'] = path_JCLs
LK_params['pre'] = False
LK_params['main'] = True
LK_params['post'] = False
LK_params['test'] = False

## Analysis params (to be specified by the user)
analysis_params['model_props'] = model_props
analysis_params['manoeuvre'] = 'roll'
analysis_params['load_factor'] = 1.0
analysis_params['Mach_number'] = 0.79
analysis_params['Altitude_key'] = 'FL360'
analysis_params['Mass_key'] = 'M1'
analysis_params['roll_rate'] = 0.0 # rad/s
analysis_params['pitch_rate'] = 0.0 # rad/s
analysis_params['yaw_rate'] = 0.0 # rad/s
analysis_params['dynamic_downwash_key'] = 'off'
analysis_params['avail_control_points'] = ''
analysis_params['n_spanwise_panels'] = model_props['n_spanwise_panels']  # Specified by the user
analysis_params['n_chordwise_panels'] = model_props['n_chordwise_panels']  # Specified by user
analysis_params['n_wing_panels'] = model_props['n_wing_panels']
analysis_params['flap_downwash'] = 0.4
analysis_params['aileron_downwash'] = 0


## Control point values
# Elevator
elevator_initial = 0.1
eta_lower = -0.4
eta_upper = 0.4

# Aileron
roll_initial = 0.1
xi_lower = -0.4
xi_upper = 0.4

# Flap
flap_initial = 0.0
beta_upper = 0.4

# Downwash constraints
wj_lower = -0.4
wj_upper = 0.4

# Angle of attack constraints
lower_AoA = -10.0
upper_AoA = 10.0

job_name = problem_name


# Create a new optimisation problem and add the Loads Kernel component (promote all inputs and outputs)
prob = om.Problem(name = problem_name)
promotes_input_lst = ['*']
promotes_output_lst = ['*']
prob.model.add_subsystem('loads_kernel', PrandtlPlaneOptimisation(analysis_params=analysis_params, LK_params=LK_params, baseline_params=baseline_params, movable_regions=movable_regions), promotes_inputs=promotes_input_lst, promotes_outputs=promotes_output_lst)

#### Define the driver and optimisation problem
if optimiser_driver == 'pyOptSparse':
    prob.driver = om.pyOptSparseDriver()
    prob.driver.options['optimizer'] = optimiser_name
    prob.driver.options['gradient_method'] = 'openmdao'  # Alternative: 'pyopt_fd'
    prob.driver.options['hotstart_file'] = path_output_history+"opt_hist_%s.out" %problem_name
    prob.driver.options['hist_file'] = path_output_history+"opt_hist_%s.out" %problem_name
elif optimiser_driver ==  'Scipy':
    prob.driver = om.ScipyOptimizeDriver()
    prob.driver.options['optimizer'] = optimiser_name
    prob.driver.options['tol'] = 1e-8
elif optimiser_driver in ['DoE', 'DOE', 'doe']:
    prob.driver = om.DOEDriver(om.UniformGenerator(num_samples=1000))

# Recording options
prob.driver.recording_options['includes'] = ['*']
prob.driver.recording_options['record_objectives'] = True
prob.driver.recording_options['record_constraints'] = True
prob.driver.recording_options['record_desvars'] = True
prob.driver.recording_options['record_inputs'] = True
prob.driver.recording_options['record_outputs'] = True
prob.driver.recording_options['record_residuals'] = True
prob.driver.add_recorder(om.SqliteRecorder(path_output_history+"cases_%s.sql" %(problem_name)))


## Design variables (control points) and their bounds
# The number of design variables depends on the user input (n_spanwise_positions * n_chordwise_positions
# * n_regions), on the symmetry of the problem and on whether the regions are rigid.
prob.model.add_design_var('cp_a_elevator', lower=eta_lower, upper=eta_upper)
prob.model.add_design_var('cp_b_elevator', lower=eta_lower, upper=eta_upper)
prob.model.add_design_var('cp_c_elevator', lower=eta_lower, upper=eta_upper)
prob.model.add_design_var('cp_d_elevator', lower=eta_lower, upper=eta_upper)
prob.model.add_design_var('cp_e_elevator', lower=eta_lower, upper=eta_upper)
prob.model.add_design_var('cp_u_elevator', lower=eta_lower, upper=eta_upper)
prob.model.add_design_var('cp_v_elevator', lower=eta_lower, upper=eta_upper)
prob.model.add_design_var('cp_w_elevator', lower=eta_lower, upper=eta_upper)
prob.model.add_design_var('cp_x_elevator', lower=eta_lower, upper=eta_upper)
prob.model.add_design_var('cp_y_elevator', lower=eta_lower, upper=eta_upper)
prob.model.add_design_var('cp_z_elevator', lower=eta_lower, upper=eta_upper)
prob.model.add_design_var('cp_ss_roll', lower=xi_lower, upper=xi_upper)
prob.model.add_design_var('cp_tt_roll', lower=xi_lower, upper=xi_upper)
prob.model.add_design_var('cp_uu_roll', lower=xi_lower, upper=xi_upper)
prob.model.add_design_var('cp_vv_roll', lower=xi_lower, upper=xi_upper)
prob.model.add_design_var('cp_ww_roll', lower=xi_lower, upper=xi_upper)
prob.model.add_design_var('cp_mmm_roll', lower=xi_lower, upper=xi_upper)
prob.model.add_design_var('cp_nnn_roll', lower=xi_lower, upper=xi_upper)
prob.model.add_design_var('cp_ooo_roll', lower=xi_lower, upper=xi_upper)
prob.model.add_design_var('cp_ppp_roll', lower=xi_lower, upper=xi_upper)
prob.model.add_design_var('cp_qqq_roll', lower=xi_lower, upper=xi_upper)
prob.model.add_design_var('cp_rrr_roll', lower=xi_lower, upper=xi_upper)
prob.model.add_design_var('cp_kkkk_flap', lower=0, upper=beta_upper)
prob.model.add_design_var('cp_llll_flap', lower=0, upper=beta_upper)
prob.model.add_design_var('cp_mmmm_flap', lower=0, upper=beta_upper)
prob.model.add_design_var('cp_nnnn_flap', lower=0, upper=beta_upper)
prob.model.add_design_var('cp_oooo_flap', lower=0, upper=beta_upper)
prob.model.add_design_var('cp_eeeee_flap', lower=0, upper=beta_upper)
prob.model.add_design_var('cp_fffff_flap', lower=0, upper=beta_upper)
prob.model.add_design_var('cp_ggggg_flap', lower=0, upper=beta_upper)
prob.model.add_design_var('cp_hhhhh_flap', lower=0, upper=beta_upper)
prob.model.add_design_var('cp_iiiii_flap', lower=0, upper=beta_upper)
prob.model.add_design_var('cp_jjjjj_flap', lower=0, upper=beta_upper)

## Constraints (downwash of the flaperon control points)
prob.model.add_constraint('flaperon_cp_ss', lower=wj_lower, upper=wj_upper)
prob.model.add_constraint('flaperon_cp_tt', lower=wj_lower, upper=wj_upper)
prob.model.add_constraint('flaperon_cp_uu', lower=wj_lower, upper=wj_upper)
prob.model.add_constraint('flaperon_cp_vv', lower=wj_lower, upper=wj_upper)
prob.model.add_constraint('flaperon_cp_ww', lower=wj_lower, upper=wj_upper)
prob.model.add_constraint('flaperon_cp_iii', lower=wj_lower, upper=wj_upper)
prob.model.add_constraint('flaperon_cp_jjj', lower=wj_lower, upper=wj_upper)
prob.model.add_constraint('flaperon_cp_kkk', lower=wj_lower, upper=wj_upper)
prob.model.add_constraint('flaperon_cp_lll', lower=wj_lower, upper=wj_upper)
prob.model.add_constraint('flaperon_cp_eee', lower=wj_lower, upper=wj_upper)
prob.model.add_constraint('flaperon_cp_mmm', lower=wj_lower, upper=wj_upper)
prob.model.add_constraint('flaperon_cp_nnn', lower=wj_lower, upper=wj_upper)
prob.model.add_constraint('flaperon_cp_ooo', lower=wj_lower, upper=wj_upper)
prob.model.add_constraint('flaperon_cp_ppp', lower=wj_lower, upper=wj_upper)
prob.model.add_constraint('flaperon_cp_qqq', lower=wj_lower, upper=wj_upper)
prob.model.add_constraint('flaperon_cp_rrr', lower=wj_lower, upper=wj_upper)
prob.model.add_constraint('flaperon_cp_gggg', lower=wj_lower, upper=wj_upper)
prob.model.add_constraint('flaperon_cp_hhhh', lower=wj_lower, upper=wj_upper)
prob.model.add_constraint('flaperon_cp_iiii', lower=wj_lower, upper=wj_upper)
prob.model.add_constraint('flaperon_cp_jjjj', lower=wj_lower, upper=wj_upper)
prob.model.add_constraint('flaperon_cp_cccc', lower=wj_lower, upper=wj_upper)
prob.model.add_constraint('flaperon_cp_dddd', lower=wj_lower, upper=wj_upper)

prob.model.add_constraint('AoA_roll', lower=lower_AoA, upper=upper_AoA)

## Objective
prob.model.add_objective('summed_hinge_moment_roll')

prob.setup()

## Initial values for the design variables
prob.set_val('cp_a_elevator', elevator_initial)
prob.set_val('cp_b_elevator', elevator_initial)
prob.set_val('cp_c_elevator', elevator_initial)
prob.set_val('cp_d_elevator', elevator_initial)
prob.set_val('cp_e_elevator', elevator_initial)
prob.set_val('cp_u_elevator', -elevator_initial)
prob.set_val('cp_v_elevator', -elevator_initial)
prob.set_val('cp_w_elevator', -elevator_initial)
prob.set_val('cp_x_elevator', -elevator_initial)
prob.set_val('cp_y_elevator', -elevator_initial)
prob.set_val('cp_z_elevator', -elevator_initial)
prob.set_val('cp_ss_roll', roll_initial)
prob.set_val('cp_tt_roll', roll_initial)
prob.set_val('cp_uu_roll', roll_initial)
prob.set_val('cp_vv_roll', roll_initial)
prob.set_val('cp_ww_roll', roll_initial)
prob.set_val('cp_mmm_roll', roll_initial)
prob.set_val('cp_nnn_roll', roll_initial)
prob.set_val('cp_ooo_roll', roll_initial)
prob.set_val('cp_ppp_roll', roll_initial)
prob.set_val('cp_qqq_roll', roll_initial)
prob.set_val('cp_rrr_roll', roll_initial)
prob.set_val('cp_kkkk_flap', flap_initial)
prob.set_val('cp_llll_flap', flap_initial)
prob.set_val('cp_mmmm_flap', flap_initial)
prob.set_val('cp_nnnn_flap', flap_initial)
prob.set_val('cp_oooo_flap', flap_initial)
prob.set_val('cp_eeeee_flap', flap_initial)
prob.set_val('cp_fffff_flap', flap_initial)
prob.set_val('cp_ggggg_flap', flap_initial)
prob.set_val('cp_hhhhh_flap', flap_initial)
prob.set_val('cp_iiiii_flap', flap_initial)
prob.set_val('cp_jjjjj_flap', flap_initial)

print('Run Optimisation')
# Run the optimisation and clean up afterwards (allows for a new optimisation)
try:
    fail = prob.run_driver()
    prob.cleanup()
except Exception as e:
    print(job_name, ': Error in running optimisation: ', e)
    raise Exception('Error in running optimisation')
