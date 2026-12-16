#
# Created on Mon Mar 25 2024
#
# Copyright (c) 2024 Aerospace Structures and Materials, TU Delft Aerospace Engineering
# Created by Stefan de Boer
# Group De Breuker
#

"""
Creation of Loads Kernel models/JCL files and handling of the result files of an optimisation.

Workflow
--------
* ``create_LK_model`` writes a job-specific JCL file by copying a baseline JCL file line by line,
  replacing the marker lines (the Mach-number line marked as trajectory-point velocity and the
  baseline ``job_name`` line), and then runs the Loads Kernel pre-processing to generate the model
  (``model_<job_name>.hdf5``). For parallel finite differencing of unsteady runs, one JCL file and
  one copy of the model file are created per MPI rank (``<job_name>_rank_<i>``).
* ``copy_results`` moves all result, history, report, log, JCL, case and generated class files of a
  job into a destination folder and deletes them from their working locations.
* ``get_initial_guess`` reads the last driver case of a previous (stopped) OpenMDAO run to restart
  an optimisation.

Imported by ``MLA_HQ_optimisation/MLA_HQ_optimisation.py`` (``create_LK_model``,
``get_initial_guess``), ``Create_baseline_parameters.py`` and by the optimisation scripts generated
by the MLA/HQ/GLA drivers (``copy_results``).
"""

# To move to the directory of the start file needed to generate the model (input)
# (contextlib.chdir is not used because it was not available/working in this environment)
from contextlib_chdir import chdir

# For running of LoadsKernel
from loadskernel import program_flow

import numpy as np
import os
import shutil

# openMDAO
import openmdao.api as om


def create_LK_model(LK_params, baseline_file):
    """Create the JCL file(s) of a job from a baseline JCL file and generate the Loads Kernel model.

    If no output file and JCL file containing ``job_name`` exist yet, the function

    1. saves a dummy case list (one empty trimcase and simcase) to
       ``<path_input><job_name>_case_lst.npy``;
    2. copies ``<baseline_file>.py`` in ``path_input_JCL`` line by line to ``<job_name>.py``,
       replacing the Mach-number marker line by ``'Ma': [Ma_analysis - 0.05]`` (if
       ``LK_params['Ma_analysis']`` exists) and the baseline job-name line by the new job name and
       ``path_to_cases = path_input``;
    3. for ``num_par_fd > 1`` and unsteady runs, writes the same file for every rank
       (``<job_name>_rank_<i>.py``);
    4. runs the Loads Kernel pre-processing (``pre=True``) to create ``model_<job_name>.hdf5``
       and, for parallel unsteady runs, copies the model file for every rank.

    Parameters
    ----------
    LK_params : dict
        Loads Kernel settings: ``'job_name'``, ``'path_input'``, ``'path_output'``,
        ``'path_input_JCL'`` and optionally ``'num_par_fd'`` (default 1), ``'unsteady'``
        (default False) and ``'Ma_analysis'``.
    baseline_file : str
        Name (without ``.py``) of the baseline JCL file in ``path_input_JCL``.

    Returns
    -------
    None
    """
    # Extract parameters
    job_name = LK_params['job_name']
    path_input = LK_params['path_input']
    path_output = LK_params['path_output']
    path_input_JCL = LK_params['path_input_JCL']

    try:
        num_par_fd = LK_params['num_par_fd']
    except Exception:
        num_par_fd = 1

    try:
        unsteady = LK_params['unsteady']
    except Exception:
        unsteady = False

    print('Number of processes for parallel finite difference: ', num_par_fd)

    # --- Check if the model exists ---
    # NOTE (cleanup): plain substring test, so e.g. 'job_1' also matches files of 'job_10'.
    model_exists = False
    files = os.listdir(path_output)
    files_JCL = os.listdir(path_input_JCL)

    for file in files:
        for jcl_file in files_JCL:
            if job_name in file and job_name in jcl_file:
                # Model already exists, do not generate
                model_exists = True

    if not model_exists:
        # Model does not exist. Generate the model
        pre = True
        main = False
        post = False
        test = False

        # Create dummy trim and simcase
        trimcase_lst = []
        simcase_lst = []

        trimcase = {}
        simcase = {}

        trimcase_lst.append(trimcase)
        simcase_lst.append(simcase)

        # Save trim and simcase to a dummy npy file
        case_lst = [trimcase_lst, simcase_lst]

        np.save(path_input + job_name + '_case_lst.npy', case_lst)
        print(path_input + job_name + '_case_lst.npy')
        print('Path input JCL: ', path_input_JCL)

        # Move to the directory which contains the JCL files
        with chdir(path_input_JCL):
            # Create a new JCL file specific for the job from the baseline file
            base_file = open(baseline_file + ".py", 'r')
            Lines = base_file.readlines()

            # Always create a JCL file (also for num_par_fd = 1), as the job_name and path to cases need to be updated
            job_name_new = job_name
            new_file = open(job_name_new + ".py", 'w')

            for line in Lines:
                # Replace the Mach number in the aero settings with the trajectory point value
                if "# update to trajectory point velocity" in line:
                    try:
                        # NOTE (cleanup): 0.05 is subtracted from the requested Mach number; the reason is not documented.
                        Ma_analysis = LK_params['Ma_analysis'] - 0.05
                        new_file.write("                     'Ma': [%.2f], # update to trajectory point velocity \n" %Ma_analysis) # Spacing is necessary for the correct indentation. Round Ma_analysis to 2 decimal places
                    except Exception:
                        print('No Ma_analysis value given')
                        new_file.write(line)

                # Replace the job_name in the baseline file with the job_name of the new job
                elif "job_name = 'baseline'" in line:
                    new_file.write("        job_name = '" + job_name + "' \n") # two tabs are necessary for the correct indentation
                    # update the path to the cases
                    new_file.write("        path_to_cases = \'%s\' \n" %path_input) # two tabs are necessary for the correct indentation
                else:
                    new_file.write(line)

            new_file.close()
            base_file.close()

            # If num_par_fd > 1, create one JCL file per MPI process
            if num_par_fd > 1 and unsteady:
                for jdx in range(num_par_fd):
                    base_file = open(baseline_file + ".py", 'r')
                    Lines = base_file.readlines()

                    job_name_new = job_name + '_rank_%i' %jdx
                    new_file = open(job_name_new + ".py", 'w')

                    for line in Lines:
                        # Replace the Mach number in the aero settings with the trajectory point value
                        if "# update to trajectory point velocity" in line:
                            try:
                                Ma_analysis = LK_params['Ma_analysis'] - 0.05
                                new_file.write("                     'Ma': [%.2f], # update to trajectory point velocity \n" %Ma_analysis) # Spacing is necessary for the correct indentation. Round Ma_analysis to 2 decimal places
                            except Exception:
                                print('No Ma_analysis value given')
                                new_file.write(line)

                        # Replace the job_name in the baseline file with the job_name of the new job
                        elif "job_name = 'baseline'" in line:
                            new_file.write("        job_name = '" + job_name_new + "' \n") # two tabs are necessary for the correct indentation
                            # update the path to the cases
                            new_file.write("        path_to_cases = \'%s\' \n" %path_input) # two tabs are necessary for the correct indentation
                        else:
                            new_file.write(line)

                    new_file.close()
                    base_file.close()

        # Move to the directory which contains all the files necessary for the model generation
        with chdir(path_input):
            # Run LoadsKernel (and create the model)
            k = program_flow.Kernel(job_name, pre=pre, main=main, post=post, test=test,
                            path_input = path_input_JCL,
                            path_output = path_output)
            k.run()

        # Copy the model file to one file per rank (for parallel finite difference)
        if num_par_fd > 1 and unsteady:
            for jdx in range(num_par_fd):
                job_name_new = job_name + '_rank_%i' %jdx
                shutil.copy(path_output + 'model_' + job_name + ".hdf5", path_output + 'model_' + job_name_new + ".hdf5")


def copy_results(LK_params):
    """Move all files of a finished job to its destination folder and clean up working folders.

    Copies (and then deletes) the files containing the job name from the output folder (including
    the ``<job_name>_trim`` files of the roll simulation), the optimisation history folder, the
    report directories (``job_name_report``), the JCL folder and the ``.npy`` case files in the
    input folder. Log files of the job are deleted, as are the generated class and optimisation
    scripts in ``path_output_new_baseline_class``.

    Parameters
    ----------
    LK_params : dict
        Requires ``'job_name'``, ``'job_name_report'``, ``'path_output'``,
        ``'path_output_history'``, ``'destination_folder'``, ``'reports_folder'``,
        ``'path_input_JCL'``, ``'path_input'`` and ``'path_output_new_baseline_class'``.

    Returns
    -------
    None
    """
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

    os.makedirs(destination_folder, exist_ok=True)

    files = os.listdir(path_output)
    files_history = os.listdir(path_output_history)

    # Output files. For the roll simulation two files are generated: one for the simulation and one for a
    # trim analysis at the steady-state roll rate (to get the global aerodynamic properties)
    for file in files:
        if job_name in file or job_name_trim in file:
            shutil.copy(path_output + file, destination_folder + file)
            os.remove(path_output + file)
    print('Moved files from output and deleted files')

    # History files
    for file in files_history:
        if job_name in file:
            shutil.copy(path_output_history + file, destination_folder + file)
            os.remove(path_output_history + file)

    print('Moved files from history and deleted files')

    # Report files; afterwards the report directory is deleted
    directories = os.listdir(reports_folder)
    for dir in directories:
        if job_name_report in dir:
            files = os.listdir(reports_folder + dir)

            for file in files:
                shutil.copy(reports_folder + dir + '/' + file, destination_folder + file)

            try:
                shutil.rmtree(reports_folder + dir)
            except OSError as e:
                print("Error: %s - %s." % (e.filename, e.strerror))

    # Delete all log files of the job (output/log directory)
    files_log = os.listdir(path_output + '/log')
    for file in files_log:
        if job_name in file:
            os.remove(path_output + '/log/' + file)

    # Move the JCL files (both the unsteady and the steady/trim JCL file)
    files_JCL = os.listdir(path_input_JCL)
    for file in files_JCL:
        if job_name in file or job_name_trim in file:
            shutil.copy(path_input_JCL + file, destination_folder + file)
            os.remove(path_input_JCL + file)

    # Move the .npy case files from the input folder
    files_input = os.listdir(path_input)
    for file in files_input:
        if job_name in file and '.npy' in file:
            shutil.copy(path_input + file, destination_folder + file)
            os.remove(path_input + file)

    # Delete the generated class and optimisation scripts
    files_class = os.listdir(path_output_new_baseline_class)
    for file in files_class:
        if job_name in file:
            os.remove(path_output_new_baseline_class + file)

    print('Moved files from report directory and deleted directory')


def get_initial_guess(LK_params):
    """Get the design variables of the last driver iteration of a previous (stopped) run.

    Reads ``<path_output_history>cases_<job_name>.sql`` with an OpenMDAO ``CaseReader`` and returns
    the design-variable values of the last driver case, to be used as initial guess when restarting
    the optimisation. (Copying of the IPOPT/history files to a ``partial/`` results folder is no
    longer done.)

    Parameters
    ----------
    LK_params : dict
        Requires ``'job_name'``, ``'job_name_report'``, ``'path_output'``,
        ``'path_output_history'``, ``'destination_folder'``, ``'reports_folder'``,
        ``'path_input_JCL'`` and ``'path_input'``.

    Returns
    -------
    CP_initial_guess_dict : dict
        Design-variable name -> value (numpy array) of the last driver case.
    """
    job_name = LK_params['job_name']
    job_name_trim = job_name + '_trim'
    job_name_report = LK_params['job_name_report']
    path_output = LK_params['path_output']
    path_output_history = LK_params['path_output_history']
    reports_folder = LK_params['reports_folder']
    path_input_JCL = LK_params['path_input_JCL']
    path_input = LK_params['path_input']

    destination_folder = LK_params['destination_folder']
    destination_folder = destination_folder + 'partial/'

    # Read cases and get the design variables at the last step
    cr = om.CaseReader(path_output_history + "cases_%s.sql" %job_name)
    driver_cases = cr.list_cases('driver')
    case = cr.get_case(driver_cases[-1])
    wj_vals = case.get_design_vars()

    CP_initial_guess_dict = {}

    # Keys associated with the design variables
    wj_keys = wj_vals.keys()
    wj_keys = [*wj_keys]

    for key in wj_keys:
        try:
            CP_initial_guess_dict[key] = wj_vals[key]
        except Exception:
            pass

    return CP_initial_guess_dict
