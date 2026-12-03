# HQ_GLA_optimisation_toplevel.py
#
# Code FRAGMENT (not an importable module on its own): an older, top-level (unindented) copy of the
# method ``Optimisation.HQ_GLA_downwash_optimisation`` from MLA_HQ_optimisation/MLA_HQ_optimisation.py
# (that file contains the newer version, which additionally supports discrete movable regions, the HTP
# leading-edge position, command-rate limits and time delays). It takes ``self`` and relies on the names
# imported in that module (np, os, importlib.util as ``util``, create_LK_model, get_model_props) and on
# Optimisation methods/attributes (define_movable_regions, get_movable_regions, determine_limit_loads,
# generate_CP_initial_guess, constrained_cps, alpha_lower/alpha_upper/beta_upper, ...).
#
# Workflow: model creation -> baseline parameters -> roll and GLA movable regions -> generated OpenMDAO
# component from a template (marker lines replaced by generated inputs/outputs) -> limit loads and
# reference conditions -> generated ``Optimise_<job_name>.py`` -> dynamic import and run.
# See the NOTE (cleanup) comments: in its current state this fragment cannot run (undefined
# movable_regions, class-name mismatch with the template, wrong FIR lower bound format).


def HQ_GLA_downwash_optimisation(self, N_FIR_coefficients, epsilon):#, flaperon_single_iter):
    """Set up and run the combined roll (HQ) + gust load alleviation (GLA) optimisation.

    Creates the Loads Kernel model, builds two sets of movable regions (anti-symmetric roll regions
    and GLA regions) via define_movable_regions, writes a problem-specific copy of the OpenMDAO
    template ``loadskernel_steady_roll_GLA_arbitrary_movable_baseline.py`` (control-point inputs for
    the roll case, FIR-coefficient inputs ``<cp>_h<j>`` / ``elevator_h<j>`` for the GLA controller,
    hinge-moment outputs for both cases, flaperon / flaperon-delta, monitoring-point, wing-root and
    delta wing-root load outputs and a coupled objective), determines or loads the limit loads and
    reference conditions, generates ``Optimise_<job_name>.py`` with a ``run_Optimisation`` function,
    imports it dynamically and runs it.

    Side effects: writes the generated component and optimisation scripts to
    ``path_output_new_baseline_class``, may write ``limits_<job_name>.npy``, sets
    ``self.objective``, ``self.wj_lower_dict`` and ``self.wj_upper_dict`` (empty dicts).

    Parameters
    ----------
    N_FIR_coefficients : int
        Number of FIR filter coefficients per control point (and for the elevator).
    epsilon : float
        Weighting factor of the coupled objective
        (1-epsilon)*summed_hinge_moment + epsilon*Mx_root/Mx_root_clean.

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
                    'roll_acceleration': self.roll_acceleration,
                    'pitch_acceleration': self.pitch_acceleration,
                    'yaw_acceleration': self.yaw_acceleration,
                    'dynamic_downwash_key_roll': self.dynamic_downwash_key_roll,
                    'dynamic_downwash_key_GLA': self.dynamic_downwash_key_GLA,
                    'avail_control_points': self.avail_control_points,
                    'n_wing_panels': self.n_wing_panels,
                    'N_FIR_coefficients': N_FIR_coefficients, # Number of FIR coefficients per control point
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
    baseline_params['HQ'] = False #self.HQ_MLA_question # Specify that the load alleviation (MLA/GLA) analysis is being run
    baseline_params['optimisation_objective'] = self.objective
    baseline_params['hinge_moment_scaling_factor'] = self.hinge_moment_scaling_factor

    # Multi-objective output: 'Coupled_objective' = (1-epsilon)*summed_hinge_moment + epsilon*Mx_root/Mx_root_clean,
    # hence epsilon is stored inside the baseline parameters
    baseline_params['epsilon'] = epsilon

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
    model_props = get_model_props(self.job_name, self.path_output, self.n_spanwise_panels, self.n_chordwise_panels, self.n_spanwise_panels_VTP, self.n_chordwise_panels_VTP, self.n_spanwise_panels_HTP, self.n_chordwise_panels_HTP)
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

        # The number of spanwise control points follows from the spanwise spacing
        global_spanwise_spacing = self.spanwise_spacing # [m] Spacing between the spanwise positions of the movable regions (typically 1.5-2 m)

        # Number of chordwise control points in the movable region
        # DO NOT CHANGE THIS. IT WILL BREAK THE inputGrid GENERATION --> Has been updated to allow for different chordwise positions (changed to linspace inside inputGrid generation)
        n_chordwise_positions = self.n_chordwise_positions# 4

        # Order of B-spline in x and y directions
        global_polyOrderX = self.polyOrderX
        global_polyOrderY = self.polyOrderY

        # Sample size of the B-spline
        global_sample_size = self.n_spanwise_panels*2

        spanwise_spacing = np.array([global_spanwise_spacing]*n_regions)
        polyOrderX = np.array([global_polyOrderX]*n_regions)
        polyOrderY = np.array([global_polyOrderY]*n_regions)
        sample_size = np.array([global_sample_size]*n_regions)

        # NOTE (cleanup): this branch only defines movable_regions, but everything below uses
        # movable_regions_roll / movable_regions_GLA, which are then undefined (NameError).
        movable_regions, n_spanwise_DLM_movable_panels = self.get_movable_regions(n_regions, start_pos, stop_pos, chord_fraction, movable_type, rigid_list, chordwise_morphing, spanwise_spacing, n_chordwise_positions, polyOrderX, polyOrderY, sample_size, model_props)
    else:
        # The movable regions are defined as one movable region
        baseline_params['HQ'] = True # Specify that the HQ analysis is being run
        movable_regions_roll, n_spanwise_DLM_movable_panels = self.define_movable_regions(model_props, baseline_params)
        baseline_params['HQ'] = False # Specify that the GLA/MLA analysis is being run
        movable_regions_GLA, n_spanwise_DLM_movable_panels = self.define_movable_regions(model_props, baseline_params)

    print('Movable regions created')

    # Step 4: Update the optimisation class to include all control points

    try:

        baseline_class_file = open(self.path_output_baseline_class + 'loadskernel_steady_roll_GLA_arbitrary_movable_baseline.py', 'r')
        print('Baseline class file opened')

        new_class_file_name = self.job_name

        new_class_file = open(self.path_output_new_baseline_class + new_class_file_name + '.py', 'w')

        lines = baseline_class_file.readlines()

        # Find the line where the control points are defined
        for line in lines:
            if 'self.add_input(\'baseline_key\', val=\'baseline\', desc=\'Key to update the control points\')' in line:
                ## Add HQ control points
                # NOTE (cleanup): when split_movables is False, movable_regions is undefined here (only
                # movable_regions_roll / movable_regions_GLA exist), so this raises a NameError; the newer
                # version in MLA_HQ_optimisation.py uses movable_regions_roll.keys() instead.
                keys = movable_regions.keys()
                keys = [*keys][:-1]
                idx = 0
                for key in keys:
                    control_points = movable_regions_roll[key]['control_points']
                    n_control_points = len(control_points)
                    n_chordwise_positions = movable_regions_roll[key]['n_chordwise_positions']
                    chordwise_morphing = movable_regions_roll[key]['chordwise_morphing']

                    if idx != 0:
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

                ## Add GLA controller parameters
                # First add the FIR coefficients for the elevator
                for j in range(N_FIR_coefficients):
                    new_CP_line = '        self.add_input(\'elevator_h%i\', val=0.0, desc=\'FIR coefficient elevator_h%i\') \n' %(j, j)
                    new_class_file.write(new_CP_line)

                new_class_file.write('\n')

                keys = movable_regions_GLA.keys()
                keys = [*keys][:-1]
                idx = 0
                for key in keys:
                    control_points = movable_regions_GLA[key]['control_points']
                    n_control_points = len(control_points)
                    n_chordwise_positions = movable_regions_GLA[key]['n_chordwise_positions']
                    chordwise_morphing = movable_regions_GLA[key]['chordwise_morphing']

                    if idx != 0:
                        # When we are not in the first movable region, we need to check if the region is symmetric to a previously defined region
                        prev_key = keys[int(key[-1]) - 1]
                        if (movable_regions_GLA[key]['symmetric'] == movable_regions_GLA[prev_key]['symmetric']):
                            # The region is symmetric to a previously defined region, no need to update the control points
                            pass
                        elif 'flaperon_right' in movable_regions_GLA[key]['symmetric'] and 'flaperon_left' in movable_regions_GLA[prev_key]['symmetric']:
                            # The region is the flap component of the flaperon. The control points are symmetric and hence, we do not need to update the control points
                            pass

                        elif 'right_roll' in movable_regions_GLA[key]['symmetric'] and 'left_roll' in movable_regions_GLA[prev_key]['symmetric'] and self.anti_symmetric_roll:
                            # The aileron component of the flaperon region. The control points are anti-symmetric and hence, we do not need to update the control points
                            pass
                        else:
                            jdx = 0
                            for i in range(n_control_points):
                                # Loop over number of FIR coefficients (at each control point)
                                for j in range(N_FIR_coefficients):
                                    if chordwise_morphing:
                                        ## When using different chordwise values for the same spanwise position
                                        new_CP_line = '        self.add_input(\'%s_h%i\', val=0.0, desc= \'FIR coefficient %s_h%i\') \n' %(control_points[i], j, control_points[i], j)
                                        new_class_file.write(new_CP_line)
                                    else:
                                        ## In case of using the same chordwise values for the same spanwise position
                                        if (i+1)%n_chordwise_positions == 0: # or i == 0:
                                            new_CP_line = '        self.add_input(\'%s_h%i\', val=0.0, desc= \'FIR coefficient %s_h%i\') \n' %(control_points[jdx], j, control_points[jdx], j)
                                            new_class_file.write(new_CP_line)
                                if (i+1)%n_chordwise_positions == 0: # or i == 0:
                                    jdx += 1
                                    # The idx is updated when the number of chordwise positions is reached

                    else:
                        # When we are in the first movable region, we need to update the control points
                        idx += 1
                        jdx = 0
                        for i in range(n_control_points):
                            # Loop over number of FIR coefficients (at each control point)
                            for j in range(N_FIR_coefficients):
                                if chordwise_morphing:
                                    ## When using different chordwise values for the same spanwise position
                                    new_CP_line = '        self.add_input(\'%s_h%i\', val=0.0, desc= \'FIR coefficient %s_h%i\') \n' %(control_points[i], j, control_points[i], j)
                                    new_class_file.write(new_CP_line)
                                else:
                                    ## In case of using the same chordwise values for the same spanwise position
                                    if (i+1)%n_chordwise_positions == 0: # or i == 0:
                                        new_CP_line = '        self.add_input(\'%s_h%i\', val=0.0, desc= \'FIR coefficient %s_h%i\') \n' %(control_points[jdx], j, control_points[jdx], j)
                                        new_class_file.write(new_CP_line)
                            if (i+1)%n_chordwise_positions == 0: # or i == 0:
                                jdx += 1
                                # The idx is updated when the number of chordwise positions is reached

                new_class_file.write('\n')

                ## Add the outputs for the control points (downwash value at each control point)
                keys = movable_regions_roll.keys()
                keys = [*keys][:-1]
                idx = 0
                for key in keys:
                    control_points = movable_regions_roll[key]['control_points']
                    n_control_points = len(control_points)
                    n_chordwise_positions = movable_regions_roll[key]['n_chordwise_positions']
                    chordwise_morphing = movable_regions_roll[key]['chordwise_morphing']

                    if 'left_roll' in movable_regions_roll[key]['symmetric'] or 'right_roll' in movable_regions_roll[key]['symmetric']:
                        # The region is part of a flaperon region. We need to add an output for the flaperon region
                        # These outputs need to be added as they are used in the constraints to make sure the sum of the aileron and flap inside the flaperon region is less than the wj_lower and wj_upper_flap
                        jdx = 0
                        for i in range(n_control_points):
                            if chordwise_morphing:
                                    ## When using different chordwise values for the same spanwise position
                                    new_flaperon_line = '        self.add_output(\'Flaperon_%s\', val=0.0, desc=\'Flaperon region %s\') \n' %(control_points[i], control_points[i])
                                    new_class_file.write(new_flaperon_line)

                                    ## Add output which provides the delta between the GLA and HQ downwash values
                                    new_flaperon_line = '        self.add_output(\'Flaperon_delta_%s\', val=0.0, desc=\'Delta between GLA and HQ downwash values for flaperon region %s\') \n' %(control_points[i], control_points[i])
                                    new_class_file.write(new_flaperon_line)
                            else:
                                ## In case of using the same chordwise values for the same spanwise position
                                if (i+1)%n_chordwise_positions == 0: # or i == 0:
                                    new_flaperon_line = '        self.add_output(\'Flaperon_%s\', val=0.0, desc=\'Flaperon region %s\') \n' %(control_points[jdx], control_points[jdx])
                                    new_class_file.write(new_flaperon_line)

                                    ## Add output which provides the delta between the GLA and HQ downwash valuess
                                    new_flaperon_line = '        self.add_output(\'Flaperon_delta_%s\', val=0.0, desc=\'Delta between GLA and HQ downwash values for flaperon region %s\') \n' %(control_points[jdx], control_points[jdx])
                                    new_class_file.write(new_flaperon_line)

                                    jdx += 1
                                    # The jdx is updated when the number of chordwise positions is reached

                    new_class_file.write('\n')

            elif 'self.add_output(\'Hinge_moment_roll\', val=0.0, desc=\'Hinge moment at maximum deflection\')' in line:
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

                ## Add outputs for the limit load constraints

                # Read the monitoring points names from the monpnt_name_lst.npy file inside the input folder
                monpnt_name_lst = np.load(self.path_input + 'monpnt_name_lst.npy', allow_pickle=True)

                # Note: the wingtip monitoring points (zero loads) are kept in the list here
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

            elif 'outputs[\'Hinge_moment_roll\'] = hinge_moments[0]' in line:
                # Update the hinge moment output for each spanwise DLM panel position
                for j in range(n_spanwise_DLM_movable_panels*2):
                    # We need to add the hinge moment for both the left and right wing (hence the *2)
                    # Order is from left tip to the right tip
                    new_hinge_moment_line = '        outputs[\'Hinge_moment_roll_%s\'] = hinge_moments[%s] \n' %(j, j)
                    new_class_file.write(new_hinge_moment_line)

                new_class_file.write('\n')

            elif 'outputs[\'Hinge_moment_GLA\'] = hinge_moments[0]' in line:
                # Update the hinge moment output for each spanwise DLM panel position
                for j in range(n_spanwise_DLM_movable_panels*2):
                    # We need to add the hinge moment for both the left and right wing (hence the *2)
                    # Order is from left tip to the right tip
                    new_hinge_moment_line = '        outputs[\'Hinge_moment_GLA_%s\'] = hinge_moments[%s] \n' %(j, j)
                    new_class_file.write(new_hinge_moment_line)

                new_class_file.write('\n')

                keys = movable_regions_roll.keys()
                keys = [*keys][:-1]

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
                        # ['flap', 'flap', 'left_roll', 'right_roll', 'flaperon_left', 'flaperon_right']

                        for i in range(n_control_points):
                            # The region is part of a flaperon region. We need to add an output for the flaperon region
                            if chordwise_morphing:
                                    ## When using different chordwise values for the same spanwise position
                                    new_flaperon_line = '        outputs[\'Flaperon_%s\'] = flaperon_constraint_lst[%i] \n' %(control_points[i], jdx)
                                    new_class_file.write(new_flaperon_line)

                                    ## Add output which provides the delta between the GLA and HQ downwash values
                                    new_flaperon_line = '        outputs[\'Flaperon_delta_%s\'] = control_points_delta[%i] \n' %(control_points[i], jdx)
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

                        # In case we are in the left roll region, we add the delta output for the left roll region
                        # NOTE (cleanup): uses movable_regions (undefined when split_movables is False) instead of
                        # movable_regions_roll. In the chordwise_morphing case the delta outputs are also written twice.
                        if 'left_roll' in movable_regions[key]['symmetric']:
                            for i in range(n_control_points):
                                if chordwise_morphing:
                                    ## When using different chordwise values for the same spanwise position
                                    ## Add output which provides the delta between the GLA and HQ downwash values
                                    new_flaperon_line = '        outputs[\'Flaperon_delta_%s\'] = control_points_delta[%i] \n' %(control_points[i], kdx)
                                    new_class_file.write(new_flaperon_line)

                                    kdx += 1

                                else:
                                    ## In case of using the same chordwise values for the same spanwise position
                                    if (i+1)%n_chordwise_positions == 0: # or i == 0:
                                        ## Add output which provides the delta between the GLA and HQ downwash values
                                        new_flaperon_line = '        outputs[\'Flaperon_delta_%s\'] = control_points_delta[%i] \n' %(control_points[mdx], kdx)
                                        new_class_file.write(new_flaperon_line)
                                        kdx += 1
                                        mdx += 1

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

                # Debug print statements written into the generated component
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
        # NOTE (cleanup): movable_regions is undefined here when split_movables is False (see above).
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
    # NOTE (cleanup): movable_regions is undefined here when split_movables is False (see above).
    CP_initial_guess_dict = self.generate_CP_initial_guess(movable_regions, LK_params)

    ## Update the downwash limits for the movable regions using the HQ results
    # Save the upper and lower limits in the self. variables (to be used in the MLA optimisation)
    self.wj_lower_dict = {}#wj_lower_dict
    self.wj_upper_dict = {}# wj_upper_dict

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
        # NOTE (cleanup): the template loadskernel_steady_roll_GLA_arbitrary_movable_baseline.py defines the class
        # LoadsKernel_steady_sim_arbitrary_movable, not LoadsKernel_sim_arbitrary_movable (likely ImportError).
        lines_to_write.append('from %s import LoadsKernel_sim_arbitrary_movable \n' %new_class_file_name)

        lines_to_write.append('# Optimisation function \n')
        lines_to_write.append('def run_Optimisation(optimiser_driver, optimiser_name, objective, job_name, problem_name, lower_downwash, upper_downwash, wj_lower_dict, wj_upper_dict, lower_AoA, upper_AoA, lower_eta, upper_eta, limit_loads, lower_hinge_moment, upper_hinge_moment, analysis_params, LK_params, baseline_params, movable_regions_roll, movable_regions_GLA, alpha_lower, alpha_upper, beta_upper, wj_lower, wj_upper_flap):  \n')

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
        lines_to_write.append('    prob.model.add_subsystem(\'loads_kernel\', LoadsKernel_sim_arbitrary_movable(analysis_params=analysis_params, LK_params=LK_params, baseline_params=baseline_params, movable_regions_roll=movable_regions_roll, movable_regions_GLA = movable_regions_GLA), promotes_inputs=promotes_input_lst, promotes_outputs=promotes_output_lst); \n')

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

        lines_to_write.append('\n')
        ## Add design variables and constraints

        ## Design variables for the HQ control points
        keys = movable_regions_roll.keys()
        keys = [*keys][:-1]
        region_number = 0
        for key in keys:
            # Get control points
            control_points = movable_regions_roll[key]['control_points']
            n_control_points = len(control_points)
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
                                lines_to_write.append('    prob.model.add_design_var(\'%s\', lower=0, upper=beta_upper) \n' %(control_points[i]))
                            else:
                                lines_to_write.append('    prob.model.add_design_var(\'%s\', lower=0, upper=beta_upper) \n' %(control_points[i]))

                        else:

                            if (i+1)%n_chordwise_positions == 0: # or i == 0:
                                ## In case of using the same chordwise values for the same spanwise position

                                # Add constraint on design variable (only to CPs which cannot move) --> During MLA, the constrainted CPs can only move downwards --> Have flap like behaviour
                                if jdx in self.constrained_cps and len(self.constrained_cps) > 0:
                                    lines_to_write.append('    prob.model.add_design_var(\'%s\', lower=0, upper=beta_upper) \n' %(control_points[jdx]))
                                else:
                                    lines_to_write.append('    prob.model.add_design_var(\'%s\', lower=0, upper=beta_upper) \n' %(control_points[jdx]))

                                jdx += 1

                        region_number += 1 # Update region number such that in the next loop the symmetry is checked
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
                    jdx = 0
                    for i in range(n_control_points):
                        if chordwise_morphing:
                            ## When using different chordwise values for the same spanwise position. Also use the lower and upper limits of the design variable as the bounds of the design variable

                            # Add constraint on design variable (only to CPs which cannot move)
                            if i in self.constrained_cps and len(self.constrained_cps) > 0:
                                lines_to_write.append('    prob.model.add_design_var(\'%s\', lower=0, upper=beta_upper) \n' %(control_points[i]))
                            else:
                                lines_to_write.append('    prob.model.add_design_var(\'%s\', lower=alpha_lower, upper=alpha_upper) \n' %(control_points[i]))

                        else:

                            if (i+1)%n_chordwise_positions == 0: # or i == 0:
                                ## In case of using the same chordwise values for the same spanwise position

                                if jdx in self.constrained_cps and len(self.constrained_cps) > 0:
                                    lines_to_write.append('    prob.model.add_design_var(\'%s\', lower=0, upper=beta_upper) \n' %(control_points[jdx]))
                                else:
                                    lines_to_write.append('    prob.model.add_design_var(\'%s\', lower=0, upper=alpha_upper) \n' %(control_points[jdx]))

                                jdx += 1
                                # The idx is updated when the number of chordwise positions is reached

        # Add design variables for FIR filter of the elevator
        lines_to_write.append('    # Add design variables for the FIR filter of the elevator  \n')
        for j in range(N_FIR_coefficients):
            lines_to_write.append('    prob.model.add_design_var(\'elevator_h%i\', lower=-10, upper=10) \n' %j)

        lines_to_write.append('\n')

        # Add design variables for the FIR filter of the continuous movables on the wing
        keys = movable_regions_GLA.keys()
        keys = [*keys][:-1]
        region_number = 0
        for key in keys:
            # Get control points
            control_points = movable_regions_GLA[key]['control_points']
            n_control_points = len(control_points)
            n_chordwise_positions = movable_regions_GLA[key]['n_chordwise_positions']
            chordwise_morphing = movable_regions_GLA[key]['chordwise_morphing']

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
                                lines_to_write.append('    prob.model.add_design_var(\'%s_h%i\', lower=%.2f, upper=%.2f) \n' %(control_points[i], j, -10, 10))
                            else:
                                lines_to_write.append('    prob.model.add_design_var(\'%s_h%i\', lower=%.2f, upper=%.2f) \n' %(control_points[i], j, -10, 10))

                        else:

                            if (i+1)%n_chordwise_positions == 0: # or i == 0:
                                ## In case of using the same chordwise values for the same spanwise position

                                # Add constraint on design variable (only to CPs which cannot move) --> During MLA, the constrainted CPs can only move downwards --> Have flap like behaviour
                                # NOTE (cleanup): the format 'lower=-%.2f' combined with the value -10 writes 'lower=--10.00', i.e.
                                # a lower bound of +10 (equal to the upper bound) instead of -10. The chordwise_morphing branch uses 'lower=%.2f'.
                                if jdx in self.constrained_cps and len(self.constrained_cps) > 0:
                                    lines_to_write.append('    prob.model.add_design_var(\'%s_h%i\', lower=-%.2f, upper=%.2f) \n' %(control_points[jdx], j, -10, 10))
                                else:
                                    lines_to_write.append('    prob.model.add_design_var(\'%s_h%i\', lower=-%.2f, upper=%.2f) \n' %(control_points[jdx], j, -10, 10))

                    if (i+1)%n_chordwise_positions == 0: # or i == 0:
                        jdx += 1
                        # The idx is updated when the number of chordwise positions is reached

                region_number += 1 # Update region number such that in the next loop the symmetry is checked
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
                                    lines_to_write.append('    prob.model.add_design_var(\'%s_h%i\', lower=%.2f, upper=%.2f) \n' %(control_points[i], j, -10, 10))
                                else:
                                    lines_to_write.append('    prob.model.add_design_var(\'%s_h%i\', lower=%.2f, upper=%.2f) \n' %(control_points[i], j, -10, 10))

                            else:

                                if (i+1)%n_chordwise_positions == 0: # or i == 0:
                                    ## In case of using the same chordwise values for the same spanwise position

                                    # Add constraint on design variable (only to CPs which cannot move) --> During MLA, the constrainted CPs can only move downwards --> Have flap like behaviour
                                    # NOTE (cleanup): 'lower=-%.2f' with -10 gives 'lower=--10.00' (= +10), see above.
                                    if jdx in self.constrained_cps and len(self.constrained_cps) > 0:
                                        lines_to_write.append('    prob.model.add_design_var(\'%s_h%i\', lower=-%.2f, upper=%.2f) \n' %(control_points[jdx], j, -10, 10))
                                    else:
                                        lines_to_write.append('    prob.model.add_design_var(\'%s_h%i\', lower=-%.2f, upper=%.2f) \n' %(control_points[jdx], j, -10, 10))

                        if (i+1)%n_chordwise_positions == 0: # or i == 0:
                            jdx += 1
                            # The idx is updated when the number of chordwise positions is reached

        lines_to_write.append('\n')

        lines_to_write.append('    # Add constraints based on analysis outputs  \n')
        # Add constraints on the design variables (downwash values in flaperon region)
        keys = movable_regions_roll.keys()
        keys = [*keys][:-1]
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
                jdx = 0
                for i in range(n_control_points):
                    if chordwise_morphing:
                        ## When using different chordwise values for the same spanwise position
                        lines_to_write.append('    prob.model.add_constraint(\'Flaperon_%s\', lower=wj_lower, upper=wj_upper) \n' %control_points[i])
                    else:
                        if (i+1)%n_chordwise_positions == 0:
                            # Add constraint on design variable (needs to have the same name)
                            lines_to_write.append('    prob.model.add_constraint(\'Flaperon_%s\', lower=wj_lower, upper=wj_upper) \n' %control_points[jdx])
                            jdx += 1

            # In case we are in the left roll region, we add the delta output for the left roll region
            if 'left_roll' in movable_regions_roll[key]['symmetric']:
                mdx = 0
                for i in range(n_control_points):
                    if chordwise_morphing:
                        ## When using different chordwise values for the same spanwise position
                        ## Add output which provides the delta between the GLA and HQ downwash values
                        lines_to_write.append('    prob.model.add_constraint(\'Flaperon_delta_%s\', upper=0) \n' %control_points[i])
                    else:
                        ## In case of using the same chordwise values for the same spanwise position
                        if (i+1)%n_chordwise_positions == 0: # or i == 0:
                            # Add output which provides the delta between the GLA and HQ downwash values
                            lines_to_write.append('    prob.model.add_constraint(\'Flaperon_delta_%s\', upper=0) \n' %control_points[mdx])
                            mdx += 1

        load_constraints_lst = []
        for monpnt in monpnt_name_lst:
            # Run through all the monitoring points
            for load_type in self.load_types:
                # Run through all the different load types (Fx, Fy, Fz, Mx, My, Mz)
                # Load constraint normalised by the maximum limit load: min/max <= load/max <= 1
                lines_to_write.append('    prob.model.add_constraint(\'%s_%s\', lower=limit_loads[\'%s_%s_min\']/limit_loads[\'%s_%s_max\'], upper=limit_loads[\'%s_%s_max\']/limit_loads[\'%s_%s_max\'])  \n' %(load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt, load_type, monpnt))
                load_constraints_lst.append('%s_%s' %(load_type, monpnt))

        # Constraint on the applied aileron_downwash. It needs to be at least equivalent to approx. 5 degrees deflection (approx. 0.1 downwash)
        # The upper value is the maximum downwash value allowed for the aileron
        lines_to_write.append('    prob.model.add_constraint(\'aileron_downwash_roll\', lower=0.1, upper=upper_downwash)  \n' )

        lines_to_write.append('    prob.model.add_constraint(\'AoA_roll\', lower=lower_AoA, upper=upper_AoA)  \n')
        lines_to_write.append('    prob.model.add_constraint(\'command_eta_roll\', lower=lower_eta, upper=upper_eta) # Elevator deflection angle \n')
        lines_to_write.append('    prob.model.add_constraint(\'command_eta_GLA\', lower=lower_eta, upper=upper_eta) # Elevator deflection angle \n')

        lines_to_write.append('    # Specify Objective  \n')
        lines_to_write.append('    print(objective)  \n')
        lines_to_write.append('    prob.model.add_objective(objective)  \n')

        lines_to_write.append('    # Call setup  \n')
        lines_to_write.append('    prob.setup()  \n')

        lines_to_write.append('    # Set initial guess. Using initial guesses in list in script used to generate this .py script \n')

        lines_to_write.append('    # Set initial guess for the elevator design variables  \n')
        for j in range(N_FIR_coefficients):
            lines_to_write.append('    prob.set_val(\'elevator_h%i\', %f) \n' %(j, 0))#1/N_FIR_coefficients))
            # Initial guess 0. Alternative: 1/N_FIR_coefficients (sum of FIR coefficients close to 1 preserves constant signals,
            # see https://dsp.stackexchange.com/questions/25320/filter-coefficients-to-know-high-pass-and-low-pass-filter)

        keys = movable_regions_GLA.keys()
        keys = [*keys][:-1]
        region_number = 0
        for key in keys:
            # Get control points
            control_points = movable_regions_GLA[key]['control_points']
            n_control_points = len(control_points)
            chordwise_morphing = movable_regions_GLA[key]['chordwise_morphing']
            n_chordwise_positions = movable_regions_GLA[key]['n_chordwise_positions']

            if region_number == 0:
                # Add initial guess in first region
                jdx = 0
                for i in range(n_control_points):
                    # Loop through the number of FIR filter coefficients
                    for j in range(N_FIR_coefficients):
                        # Add initial guess for the design variable
                        if chordwise_morphing:
                            lines_to_write.append('    prob.set_val(\'%s_h%i\', %f) \n' %(control_points[i], j, 0))# 1/N_FIR_coefficients))
                            # Set initial guess to 1/N_FIR_coefficients, as the sum of the FIR coefficients should be close to 1 to preserve constant signals
                            # https://dsp.stackexchange.com/questions/25320/filter-coefficients-to-know-high-pass-and-low-pass-filter

                        else:
                            if (i+1)%n_chordwise_positions == 0:
                                ## In case of using the same chordwise values for the same spanwise position
                                lines_to_write.append('    prob.set_val(\'%s_h%i\', %f) \n' %(control_points[jdx], j, 0))# 1/N_FIR_coefficients))

                    if (i+1)%n_chordwise_positions == 0: # or i == 0:
                        jdx += 1
                        # The idx is updated when the number of chordwise positions is reached

                region_number += 1 # Update region number such that in the next loop the symmetry is checked
            else:
                prev_key = keys[int(key[-1]) - 1]
                if movable_regions_GLA[key]['symmetric'] == movable_regions_GLA[prev_key]['symmetric']:
                    # The region is symmetric to a previously defined region, no need to update the control points
                    pass
                else:
                    # Add design variables and constraints on design variables in the next region (when no symmetry is present)
                    jdx = 0
                    for i in range(n_control_points):
                        # Loop through the number of FIR filter coefficients
                        for j in range(N_FIR_coefficients):
                            # Add initial guess for the design variable
                            if chordwise_morphing:
                                lines_to_write.append('    prob.set_val(\'%s_h%i\', %f) \n' %(control_points[i], j, 0))#1/N_FIR_coefficients))

                            else:
                                if (i+1)%n_chordwise_positions == 0:
                                    ## In case of using the same chordwise values for the same spanwise position
                                    lines_to_write.append('    prob.set_val(\'%s_h%i\', %f) \n' %(control_points[jdx], j, 0))# 1/N_FIR_coefficients))

                        if (i+1)%n_chordwise_positions == 0: # or i == 0:
                            jdx += 1
                            # The idx is updated when the number of chordwise positions is reached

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
        run_Optimisation(self.optimiser_driver, self.optimiser_name, self.objective, self.job_name, self.problem_name, self.lower_downwash, self.upper_downwash, self.wj_lower_dict, self.wj_upper_dict, lower_AoA, upper_AoA, lower_eta, upper_eta, limit_loads, self.lower_hinge_moment, self.upper_hinge_moment, analysis_params, LK_params, baseline_params, movable_regions_roll, movable_regions_GLA, self.alpha_lower, self.alpha_upper, self.beta_upper, self.wj_lower, self.wj_upper_flap)
    except Exception as e:
        print('Error in running the optimisation: ', e)
