# Control surface layout optimisation for arbitrary wing planforms

Python code supporting the PhD thesis titled *Control Surface Layout Optimisation for Arbitrary Wing Planforms*.

The code necessary for the continuous movable parametrisation consists of two main components:

- [DLR LoadsKernel](https://github.com/DLR-AE/LoadsKernel). This is the aeroelastic solver used to model the free-flying aeroelastic behaviour.
- The continuous movable layout parametrisation methodology.

The continuous movable layout parametrisation methodology consists of multiple components:

- The parametrisation methodology itself. The developed methodology is described in more detail in *S. de Boer, R. De Breuker, and J. Sodja, Continuous parameterisation of wing movable layout for optimisation, [Aerospace Science and Technology 177, 112842](https://doi.org/10.1016/j.ast.2026.112842)*.
- The general optimisation framework, which utilises [OpenMDAO](https://openmdao.org/) to perform the optimisation.
- The extension to include gust load alleviation (GLA) inside the optimisation framework. A detailed description of the GLA implementation is presented in *S. de Boer, J. Sodja, and R. De Breuker, Continuous Movable Layout Parameterisation for Gust Load Alleviation, [Engineering Proceedings 133, 6](https://doi.org/10.3390/engproc2026133006)*.
- The discretisation process to convert the continuous optimised downwash to a set of discrete movables.

> **Status:** Currently in the process of cleaning up and refactoring the code to allow for use by others. The cleaned code has not yet been tested with Loads Kernel, NASTRAN or MPI. See [Known limitations](#known-limitations).

## Contents

- [Repository layout](#repository-layout)
- [Continuous movable parametrisation](#continuous-movable-parametrisation)
- [Optimisation framework](#optimisation-framework)
- [Discretisation](#discretisation)
- [Getting started](#getting-started)
- [Modifications to DLR LoadsKernel](#modifications-to-dlr-loadskernel)
- [Additional files](#additional-files)
- [Known limitations](#known-limitations)
- [Contributing](#contributing)
- [Citation](#citation)
- [License and acknowledgements](#license-and-acknowledgements)

## Repository layout

| Folder | Contents |
|---|---|
| [`LoadsKernel/`](LoadsKernel) | Complete Loads Kernel package, including the modifications and additional files. Install this folder to use the code. |
| [`Continuous_movable_parametrisation/`](Continuous_movable_parametrisation) | Only the files that were modified or added for this work, in the same folder structure. Use this folder to see what differs from the DLR source code. |
| [`Discretisation/`](Discretisation) | Functions to convert the continuous downwash to discrete movables. |

## Continuous movable parametrisation

The movables are not modelled as hinged surfaces. Instead, a downwash field is applied to the aerodynamic (DLM) panels inside one or more movable regions. The downwash in each region is a B-spline surface, and its control points are the design variables. A region can also be rigid, in which case all its panels get the same downwash.

The parametrisation works as follows:

1. `Create_Movable_regions.py` defines the movable regions on the DLM mesh and names their control points.
2. `Create_B_spline_V2.py` creates the B-spline surface of a region and maps it to the DLM panels.
3. `Movable_parameterisation_V4.py` and `Movable_parameterisation_V5.py` combine the downwash of all regions.
4. The equations in `equations/` and the `Movable_param_*.py` files add the resulting forces to the aircraft model. `trimcase['dynamic_downwash']` selects which equations are used.
5. `Determine_hinge_moment.py` calculates the hinge moments from the panel forces.

## Optimisation framework

The framework can optimise the movables for several goals:

- **HQ:** handling qualities, i.e. steady roll performance and hinge moments
- **MLA:** manoeuvre load alleviation
- **GLA:** gust load alleviation with FIR-filter control laws
- combinations of these: HQ + MLA, HQ + GLA and HQ + GLA + MLA, including Pareto-front studies

### How it works

```text
 case script (Opt_example_script/*.py)
        │  builds movable_props, analysis_props, LK_params, model_gen_info, DLM panels
        ▼
 Run_*_opt.py  ── main(...) ──►  Optimisation  (MLA_HQ_optimisation.py)
                                      │
            1. create Loads Kernel model(s)
            2. define movable regions + B-spline control points
            3. copy an OpenMDAO template class (openMDAO_scripts/loadskernel_*.py)
               and insert generated inputs / outputs at marker lines
            4. determine limit loads and reference conditions
            5. generate the driver script  Optimise_<job>.py
                                      │
             serial:   imported and run straight away
             parallel: run separately, e.g.  mpirun -n N python Optimise_<job>.py
                                      ▼
                    extract_results → <job>_<suffix>.npy
```

The `Optimisation` class is a code generator. For each problem it writes an OpenMDAO component and a driver script that are tailored to the chosen movable regions, load cases and constraints. `Run_HQ_opt.py` and `Run_MLA_opt.py` use the older class in `Optimisation_HQ_MLA.py`.

### Main methods of `Optimisation`

| Method | Use | Key arguments |
|---|---|---|
| `HQ_optimisation` | Roll performance with a hinge-moment objective | `constrained_cps` |
| `steady_downwash_optimisation` | Steady roll, MLA, or roll + MLA | `case` (`'roll'`, `'MLA'` or `'roll_MLA'`), `parallel` |
| `HQ_MLA_optimisation` | HQ + MLA over several HQ flight points | `load_cases`, `use_nastran`, `max_hinge_moment` |
| `FIR_downwash_optimisation` | HQ + GLA (+ MLA) with FIR control laws | `region_sets`, `parallel`, `use_nastran`, `MLA_value` (Pareto) |
| `Gust_downwash_optimisation`, `GLA_downwash_optimisation_parallel` | GLA only | `N_FIR_coefficients`, `epsilon` |
| `run_MLA_optimisation` | Run an MLA optimisation and extract its results | `load_factor`, `job_suffix` |

Older method names still work as thin wrappers. The docstring of each method lists its steps, the files it writes and its side effects.

### Required input

**Settings.** A case script collects all settings and passes them to `main(...)`. Most drivers take these inputs; `Run_MLA_opt.py` does not use `model_gen_info`.

| Input | Contents |
|---|---|
| `movable_props` | Span and chord fractions of the regions, number of regions, B-spline order and control-point spacing, downwash limits |
| `analysis_props` | Flight condition, load factors, roll rate, gust and simulation settings, optimiser |
| `LK_params` | Job name and the paths for input, output, templates and results |
| `model_gen_info` | Model name, NASTRAN location, element IDs of the wing and tail surfaces, minimum velocity and maximum frequency |
| `DLM_panels` | Number of spanwise and chordwise panels on the wing, horizontal tail and vertical tail |
| `num_monpoints_per_wing` | Number of monitoring points on each wing |

**Model files.** These are not included in this repository:

- **NASTRAN model:** includes `SOL103.nas` for the structural matrices and `get_grid.nas` for the geometry. NASTRAN is not needed if the matrices already exist.
- **Loads Kernel job control (JCL) file:** a baseline file for the aircraft. See [`jcl_template.py`](LoadsKernel/doc/jcl_template.py).
- **Flight control (EFCS) module:** besides the standard functions in [`efcs_template.py`](LoadsKernel/doc/efcs_template.py), it must define `wj_mapping` for continuous movables and `FIR_controller` for GLA.

### Outputs

| File | Contents |
|---|---|
| `<path_output_new_baseline_class>/<job_name>.py` | Generated OpenMDAO component |
| `<path_output_new_baseline_class>/Optimise_<job_name>.py` | Generated driver script |
| `<path_input>/Opt_info_<job_name>.npy` | Settings for a separately run (parallel) driver |
| `<path_output_history>/limits_<job_name>.npy` | Cached limit loads and reference conditions |
| `<path_output_history>/<job_name>_<suffix>.npy` | Extracted optimisation results |

## Discretisation

[`Discretisation_functions.py`](Discretisation/Discretisation_functions.py) contains functions to convert the optimised continuous downwash to discrete movables:

| Function | Description |
|---|---|
| `f` | Fused-lasso objective, which promotes a sparse and piecewise-constant downwash distribution. |
| `f1`, `f2` | The same objective with only the sparsity term (`f1`) or only the difference term (`f2`). |
| `merge_list` | Merges values into at most `k` groups that do not overlap in position, using the sum or average. |
| `split_into_group_sizes`, `compute_non_overlapping_boundaries` | Helper functions for `merge_list`. |
| `convex_hull_2d`, `extract_outline` | Outline of a set of points, used for plotting the fuselage. |

It requires `cvxpy`, `numpy`, `scipy` and `matplotlib`. Importing it also changes the global matplotlib settings to use LaTeX, so a LaTeX installation is needed for plotting.

## Getting started

### Requirements

- Python 3.10 (the version used during development)
- `numba`, `geomdl`, `openmdao`, `pyNastran` and `contextlib-chdir`, in addition to the standard Loads Kernel dependencies
- NASTRAN, to extract the structural matrices and for the `_NASTRAN_` templates
- `mpi4py` and an MPI implementation, for the parallel variants and the position optimisation
- Optional: `pyoptsparse`, for optimisers other than those in SciPy
- `cvxpy`, for the discretisation only

### Installation

```bash
git clone https://github.com/StefanBoerde/Control_surface_layout_optimisation_for_arbitrary_wing_planforms.git
cd Control_surface_layout_optimisation_for_arbitrary_wing_planforms

conda create -n loadskernel python=3.10
conda activate loadskernel

pip install -e ./LoadsKernel
pip install openmdao pyNastran geomdl contextlib-chdir cvxpy
# optional: conda install -c conda-forge pyoptsparse mpi4py
```

Do not copy the files into the latest DLR version. Loads Kernel has been restructured since the version used here, and several files that this code needs have been renamed or removed.

### Quick start

1. Prepare the [required input](#required-input) for your aircraft.
2. Copy a script from [`Opt_example_script/`](Continuous_movable_parametrisation/loadskernel/MLA_HQ_optimisation/Opt_example_script), for example `Run_HQ_MLA_M45_FL100.py`.
3. Set the paths, aircraft model, flight condition and element IDs.
4. Set the movable regions and B-spline properties, which are passed on in `movable_props`.
5. If needed, change the objective and `epsilon` in the `Run_*_opt.py` driver. `epsilon` is the weight between the hinge moment (0) and the loads (1).
6. Run the script:

   ```bash
   python Run_HQ_MLA_M45_FL100.py
   ```

7. For a parallel variant, run the generated driver with MPI afterwards:

   ```bash
   mpirun -n 4 python <path_output_new_baseline_class>/Optimise_<job_name>.py
   ```

The `Optimisation` class can also be called directly:

```python
from loadskernel.MLA_HQ_optimisation.MLA_HQ_optimisation import Optimisation

opt = Optimisation(num_monpoints_per_wing, movable_props, DLM_panels, analysis_props, LK_params, flap_ail=True)
opt.create_model()

# The drivers set further attributes here, such as the job name, objective and manoeuvre.
# See Run_HQ_GLA_opt_V2.py for a complete example.

# HQ + GLA with 5 FIR coefficients and parallel finite differences
opt.FIR_downwash_optimisation(N_FIR_coefficients=5, epsilon=0.5)
```

## Modifications to DLR LoadsKernel

The implementation of the continuous movable parametrisation framework required several changes to the existing LoadsKernel implementation. The differences are relative to DLR commit [`a3b43fe`](https://github.com/DLR-AE/LoadsKernel/commit/a3b43fe) (14 February 2024). In total, 20 files were modified and none were deleted. Line counts ignore line endings.

### Top level and `modelviewer/`

| File | Lines | Modification |
|---|---|---|
| `setup.py` | +4 / −0 | Adds the dependencies `numba` (B-splines), `dill` (optimisation history) and `numexpr` (for pandas). `pyoptsparse` is listed as a comment because it needs a conda install. |
| `modelviewer/plotting.py` | +1 / −1 | Fixes the point scale `pscale` at 0.25 instead of deriving it from the model size. |
| `modelviewer/view.py` | +8 / −2 | Catches errors when listing control surfaces, so models without them can be opened. Prints the moment-to-lift ratios used for the aerodynamic centre. |

### `loadskernel/`

| File | Lines | Modification |
|---|---|---|
| `auxiliary_output.py` | +13 / −0 | Writes `downwash_level` to the trim results. The value comes from the response or, if absent, from the last entry of the state vector. |
| `build_splinegrid.py` | +2 / −0 | Commented-out debug prints only; no functional change. |
| `gather_loads.py` | +33 / −0 | Stores inertia, external, aerodynamic (DLM) and CFD loads separately for each monitoring station, next to the total loads. |
| `plotting_extra.py` | +12 / −3 | Adds the x, y and z position to the time-history plots. Fixes the point scale of the animations at 0.05. |
| `plotting_standard.py` | +25 / −1 | Adds 3D plots of the structural grid with the aerodynamic forces, including the movable forces `Pk_wj`. |
| `post_processing.py` | +11 / −0 | Calculates the separate load components at the monitoring stations: `Pmon_iner`, `Pmon_ext`, `Pmon_aero` and `Pmon_cfd`. |
| `program_flow.py` | +162 / −3 | Uses `solution_sequences_Movable_parameterisation_V2`. Passes the control points of the movable regions to the solver for `dynamic_downwash = 'roll'`. Adds the `extract_nodal_loads` option, which writes nodal loads as NASTRAN `FORCE` cards without full post-processing. Turns off the built-in multiprocessing so that MPI can be used for parallel finite differences, with each process saving its own responses. |
| `solution_sequences.py` | +30 / −5 | Imports the movable parameterisation classes. Replaced in practice by the V2 file; see [Known limitations](#known-limitations). |
| `trim_conditions.py` | +3 / −0 | Comment only; no functional change. The extended version is `trim_conditions_v2.py`. |
| `units.py` | +5 / −0 | Adds `Ma2tas(Ma, h)`, which converts Mach number to true airspeed. |

### `loadskernel/equations/`

| File | Lines | Modification |
|---|---|---|
| `common.py` | +138 / −1 | Takes precomputed downwash fields (`wj_wj`, `wj_wj_ailerons`, `wj_wj_HLD`) from the solution sequence. Adds the `EFCS_test` controller, the Prandtl Plane aerodynamic functions (`*_prandtl`) and the functions that get the continuous movable commands (`get_continuous_wj`, `get_continuous_wj_prandtl`). Passes sensor responses and force coefficients to the controller. |
| `steady.py` | +87 / −0 | Calculates the position, velocity and acceleration of the sensor points in x, y and z. Adds these and the control surface downwash `wj_cs` to the response. |
| `unsteady.py` | +104 / −1 | Adds a feedforward FIR controller, selected with `simcase['FIR_controller']`. Adds the same sensor outputs and `wj_cs` as in `steady.py`. Passes the sensor response and aerodynamic coefficients to the controller. |

### `loadskernel/io_functions/` and `loadskernel/utils/`

| File | Lines | Modification |
|---|---|---|
| `io_functions/bdf_cards.py` | +32 / −0 | Adds the `StringCard` class and the `INCLUDE` card. Identical to the DLR 2024.02 release. |
| `io_functions/read_bdf.py` | +44 / −16 | Processes files one by one and resolves `INCLUDE` paths relative to the including file. Nearly identical to the DLR 2024.02 release; it only keeps some unused older code. |
| `io_functions/data_handling.py` | +1 / −0 | Comment only; no functional change. |
| `utils/filter.py` | +13 / −0 | Adds a Butterworth high-pass filter (`butter_highpass`, `butter_highpass_filter`). |

## Additional files

In total, 95 files were added. The files marked † have been cleaned up and documented; their docstrings give more detail.

### `loadskernel/`

| File | Description |
|---|---|
| `solution_sequences_Movable_parameterisation_V1.py` | First extension of `solution_sequences.py`. Selects the movable equations from `trimcase['dynamic_downwash']` for roll, load alleviation and downwash optimisation. Superseded by V2. |
| `solution_sequences_Movable_parameterisation_V2.py` | Current version, used by `program_flow.py`. Adds steady roll and MLA with continuous movables, roll at approach with high-lift devices, continuous and discrete GLA, and Prandtl Plane trim. Uses a fixed time step for the GLA simulations. |
| `trim_conditions_v2.py` | Extension of `trim_conditions.py`, used by V2. Adds downwash inputs for aileron, flap, elevator and rudder, and B-spline control points and actuation effort as trim variables. Adds the manoeuvres `Bspline_roll`, `Bspline_MLA`, `prandtl_*`, `pilot_pull`/`pilot_push` and `pilot_roll_pull`/`pilot_roll_push`. |

### `loadskernel/equations/`

| File | Description |
|---|---|
| `steady_continuous_movables.py` † | Steady trim equations with continuous aileron and flap downwash. Used for roll and MLA. |
| `steady_continuous_GLA.py` † | Steady starting state for the GLA simulations. The movable downwash is zero, and sensor outputs are included. |
| `steady_continuous_prandtl_plane.py` † | Steady trim equations for the Prandtl Plane, with continuous aileron, flap and elevator on the front and rear wing. |
| `unsteady_continuous_movables.py` † | Time-domain GLA equations in which an FIR controller drives the continuous movables. |
| `unsteady_discrete_movables.py` † | Variant of the previous file that takes the movable values from precomputed time series instead of evaluating the controller. |

### `loadskernel/Movable_Parameterisation/`

<details>
<summary><b>Show the files</b></summary>

#### Movable regions and hinge moments

| File | Description |
|---|---|
| `Create_Movable_regions.py` † | Reads the model geometry, defines the movable regions on the DLM mesh, and creates and names their control points. Main functions: `get_model_props`, `create_movable_regions_dict` (and `_V2`, `_prandtl_plane`), `movable_panels`. |
| `Determine_hinge_moment.py` † | Calculates the hinge moment per spanwise strip from the DLM panel forces, for leading-edge and trailing-edge movables and the Prandtl Plane. Main functions: `determine_hinge_moment` (and `_V2`, `_prandtl`). |

#### B-spline surfaces

| File | Description |
|---|---|
| `Create_B_spline_V2.py` † | Current version. Creates a B-spline downwash surface inside one movable region and maps it to the DLM panels, accelerated with numba. Main function: `Bspline_Surface_on_DLM_mesh`. |
| `Create_B_spline.py` † | Earlier version with one B-spline surface over the whole wing. |
| `Create_B_spline_old.py` † | Original implementation based on a `BSplineSurface` class. Kept for reference. |

#### Applying the downwash to the DLM mesh

| File | Description |
|---|---|
| `Movable_parameterisation_V5.py` † | Current version. Control-point values are fractions that are scaled by the solver inputs for aileron and flap. Includes a Prandtl Plane version. Main functions: `create_downwash_surface`, `create_downwash_surface_prandtl`. |
| `Movable_parameterisation_V4.py` † | Applies rigid or B-spline downwash for each movable region, with a separate function for high-lift devices. Main functions: `create_downwash_surface`, `create_downwash_surface_HLDs`, `fill_movable_regions`. |
| `Movable_parameterisation_V3.py` † | Whole-wing B-spline surface for optimisation, with symmetric or independent trailing-edge control points. |
| `Movable_parameterisation_V2.py` † | Downwash surfaces for roll, load alleviation and optimisation, including the force calculation. |
| `Movable_parameterisation.py` † | First version, with hard-coded and user-defined surfaces and Chebyshev shape functions. |

#### Equations with movable downwash

| File | Description |
|---|---|
| `Movable_param_steady.py` † | Steady trim in which the solver finds the control-point values. |
| `Movable_param_steady_LA.py` † | Steady trim with the load alleviation downwash surface. |
| `Movable_param_steady_optimise.py` † | Steady trim with a downwash field calculated once beforehand, to speed up optimisation. |
| `Movable_param_steady_optimise_symmetric.py` † | Steady trim for optimisation with a symmetric downwash surface. |
| `Movable_param_unsteady_optimise.py` † | Time-domain equations with movable downwash. |
| `Movable_param_unsteady_optimise_roll.py` † | Unsteady and steady equations with precomputed aileron and high-lift downwash, used for roll. |

#### Notebooks

These are development and test notebooks; the optimisation workflow does not need them.

| File | Description |
|---|---|
| `arbitrary_movable_region.ipynb` | Development of arbitrary movable regions: region layout, conversion of a reference layout, hinge lines, trim runs, and movable size versus deflection. |
| `B-spline_generation.ipynb` | Tests B-spline generation with numba and geomdl, including timing. |
| `Bspline_numba_testing.ipynb` | Tests the numba version of the B-spline code and its mapping to the wing. |
| `Bspline_surface_testing.ipynb` | Tests a single B-spline surface over the wing, interpolated to the DLM mesh. |
| `Chebyshev_polynomials_plotting_test.ipynb` | Plots Chebyshev shape functions on the wing planform. |
| `continuous_changing_Bspline_surface_testing.ipynb` | Tests a changing B-spline surface in optimisation and root finding. |
| `Create_B_spline_arbitrary_region.ipynb` | Development of a B-spline inside an arbitrary movable region. |
| `Generate_B_spline.ipynb` | Development of the B-spline functions and the mapping to the DLM mesh. |
| `MPI_testing_and_result_plotting.ipynb` | Plots loads and responses, recreates the B-spline from results and tests MPI. |

#### `openMDAO_scripts/`

`MLA_HQ_optimisation.py` and `Optimisation_HQ_MLA.py` read the template files line by line and insert code at marker lines. Do not change those marker lines.

The components inherit from the OpenMDAO `ExplicitComponent` class. Templates with `_parallel` in their name are MPI versions that use parallel finite differences.

**Helper files**

| File | Description |
|---|---|
| `Create_LK_model.py` † | Creates the job (JCL) file and the Loads Kernel model, moves result files and retrieves initial guesses for a restart. Main functions: `create_LK_model`, `copy_results`, `get_initial_guess`. |
| `Create_baseline_parameters.py` † | Runs trim analyses of the clean aircraft to determine limit loads and reference values. Main functions: `baseline_analysis`, `create_baseline_loads`. |
| `LK_model_creation_test.ipynb` | Tests the model creation in `Create_LK_model.py`. |

**Trim and roll components**

| File | Description |
|---|---|
| `loadskernel_trim.py` † | Static trim with 28 fixed downwash control points. |
| `loadskernel_trim_arbitrary_movable.py` † | Static trim with arbitrary movable regions. |
| `loadskernel_trim_arbitrary_movable_baseline.py` † | Template version of the previous file. |
| `loadskernel_steady_arbitrary_movable_baseline.py` † | Template for steady trim with aileron, flap and flaperon regions. |
| `loadskernel_sim.py` † | Roll time simulation with the 28 fixed control points. |
| `loadskernel_sim_arbitrary_movable_baseline.py` † | Template for a roll time simulation with arbitrary movable regions. |

**Gust templates (GLA)**

| File | Description |
|---|---|
| `loadskernel_gust_arbitrary_movable_baseline.py` † | Gust simulation with the FIR coefficients as design variables. |
| `loadskernel_GLA_arbitrary_movable_baseline_parallel.py` † | MPI-parallel gust simulation with FIR-controlled elevator and movables. |

**Combined templates**

| File | Description |
|---|---|
| `loadskernel_steady_roll_MLA_arbitrary_movable_baseline.py` † | Steady roll and 2.5 g MLA. |
| `loadskernel_steady_roll_MLA_arbitrary_movable_baseline_parallel.py` † | MPI version of the previous file. |
| `loadskernel_steady_roll_GLA_arbitrary_movable_baseline.py` † | Steady roll and GLA. |
| `loadskernel_steady_roll_GLA_arbitrary_movable_baseline_parallel.py` † | MPI version of the previous file. |
| `loadskernel_steady_roll_GLA_MLA_arbitrary_movable_baseline_parallel.py` † | Steady roll, GLA and MLA; MPI version. |
| `loadskernel_multiple_HQ_GLA_arbitrary_movable_baseline.py` † | Roll and GLA with NASTRAN. |
| `loadskernel_HQ_MLA_multiple_HQ_conditions_arbitrary_movable_baseline_parallel.py` † | Roll at approach and cruise, and MLA; MPI version. |
| `loadskernel_HQ_MLA_multiple_HQ_conditions_NASTRAN_arbitrary_movable_baseline_parallel.py` † | As the previous file, with NASTRAN load recovery. |
| `loadskernel_HQ_MLA_multiple_HQ_conditions_NASTRAN_arbitrary_movable_baseline.py` † | Roll at approach and cruise, and MLA at 2.5 g and −1 g, with NASTRAN. |
| `loadskernel_HQ_MLA_cruise_HQ_conditions_NASTRAN_arbitrary_movable_baseline.py` † | Roll at cruise only, and MLA, with NASTRAN. |
| `loadskernel_HQ_MLA_GLA_multiple_HQ_conditions_NASTRAN_arbitrary_movable_baseline.py` † | Roll at approach and cruise, MLA and GLA, with NASTRAN. Incomplete; see [Known limitations](#known-limitations). |

**Prandtl Plane**

| File | Description |
|---|---|
| `loadskernel_prandtl_steady_baseline_parallel.py` † | MPI-parallel template for the steady roll of the Prandtl Plane. |
| `prandtl_plane_optimisation_opt_script.py` † | OpenMDAO component for the steady roll of the Prandtl Plane. |
| `prandtl_plane_optimisation.py` † | Standalone script that runs the roll optimisation with the previous component. |

</details>

### `loadskernel/MLA_HQ_optimisation/`

<details>
<summary><b>Show the files</b></summary>

#### Main classes and model generation

| File | Description |
|---|---|
| `MLA_HQ_optimisation.py` † | Main `Optimisation` class for HQ, MLA, GLA and their combinations. Creates models and movable regions, determines limit loads, generates and runs the optimisation scripts, and extracts results. |
| `Optimisation_HQ_MLA.py` † | Older `Optimisation` class for HQ and MLA only. Used by `Run_HQ_opt.py` and `Run_MLA_opt.py`. |
| `Optimise_HQ_MLA.py` † | OpenMDAO components that vary the spanwise position of the movable region and run the HQ and MLA optimisations for each position. |
| `Position_Optimisation.py` † | Variant in which the region starts at the root and the aileron position is set by constraining control points. |
| `Generate_matrices_and_cards.py` † | Extracts the structural matrices with NASTRAN and writes the Loads Kernel input cards. |
| `Generate_LK_input.py` † | Short script that calls `Generate_matrices_and_cards.py`. The input parameters must be filled in first. |
| `Generate_LK_input.ipynb` | Notebook version of the previous script. |

#### Driver scripts

Each `Run_*` script defines `main(...)`, which a case script calls.

| File | Description |
|---|---|
| `Run_HQ_opt.py` † | HQ optimisation with the older class, minimising the hinge moment. |
| `Run_MLA_opt.py` † | MLA optimisation with the older class, and a study of the weighting factor epsilon. |
| `Run_GLA_opt.py` † | GLA optimisation with an FIR controller. |
| `Run_HQ_MLA_opt.py` † | HQ optimisation with the main class. Despite its name, it does not run an MLA optimisation. |
| `Run_HQ_MLA_opt_V2.py` † | Combined steady roll and MLA optimisation. |
| `Run_HQ_MLA_opt_V3.py` † | Parallel version of V2, with epsilon and the maximum hinge moment as arguments. |
| `Run_HQ_MLA_opt_V4.py` † | As V3, but minimises the mid-span instead of the root bending moment. |
| `Run_HQ_GLA_opt.py` † | Combined HQ and GLA optimisation. |
| `Run_HQ_GLA_opt_V2.py` † | Parallel version that reuses an existing model. |
| `Run_HQ_GLA_MLA_opt.py` † | Parallel combined HQ, GLA and MLA optimisation using the root bending moment. |
| `Run_HQ_GLA_MLA_opt_V2.py` † | As the previous file, but with the mid-span bending moment. |

#### Example case scripts: `Opt_example_script/`

| File | Description |
|---|---|
| `Run_GLA_M78_FL300.py` † | GLA at Mach 0.78, FL300. |
| `Run_HQ_DoE_M78_FL300.py` † | Design of experiments on the spanwise movable position at Mach 0.78, FL300. |
| `Run_HQ_M20_FL000.py` † | HQ at Mach 0.20, FL000. Calls `Run_HQ_MLA_opt.py`. |
| `Run_HQ_MLA_M45_FL100.py` † | HQ and MLA at Mach 0.45, FL100. Calls `Run_HQ_MLA_opt_V2.py`. |

#### Fragments and leftover files

| File | Description |
|---|---|
| `Gust_initialise_optimisation_test.py` † | Older test copy of one GLA method. It is a code fragment and cannot be imported. |
| `HQ_GLA_optimisation_toplevel.py` † | Older copy of the HQ and GLA method. It is a code fragment and does not run by itself. |
| `pyNastran_crash.bdf` | NASTRAN input deck for matrix extraction; the name suggests pyNastran wrote it after a read error. |

</details>

### Generated and editor files

<details>
<summary><b>Show the files</b></summary>

These files contain no source code of their own and can normally be left out of a repository.

| File | Description |
|---|---|
| `LoadsKernel.egg-info/PKG-INFO` | Package metadata created during installation. |
| `LoadsKernel.egg-info/SOURCES.txt` | List of packaged files. |
| `LoadsKernel.egg-info/dependency_links.txt` | Dependency links. |
| `LoadsKernel.egg-info/entry_points.txt` | Command entry points. |
| `LoadsKernel.egg-info/requires.txt` | Package requirements. |
| `LoadsKernel.egg-info/top_level.txt` | Top-level package names. |
| `.vscode/settings.json` | VS Code setting that selects conda as environment manager. |
| `.virtual_documents/loadskernel/Movable_Parameterisation/MPI_testing_and_result_plotting.ipynb` | Plain-text code copy of the notebook with the same name, created by the editor. |
| `loadskernel/Movable_Parameterisation/.ipynb_checkpoints/arbitrary_movable_region-checkpoint.ipynb` | Autosaved older notebook version. |
| `loadskernel/Movable_Parameterisation/.ipynb_checkpoints/Bspline_numba_testing-checkpoint.ipynb` | Autosaved older notebook version. |
| `loadskernel/Movable_Parameterisation/.ipynb_checkpoints/Chebyshev_polynomials_plotting_test-checkpoint.ipynb` | Autosaved notebook version. |
| `loadskernel/Movable_Parameterisation/.ipynb_checkpoints/MPI_testing_and_result_plotting-checkpoint.ipynb` | Empty autosaved notebook. |

</details>

## Known limitations

**Required settings and model data**

- **Job file keys:** the code needs `dynamic_downwash` in the trimcase. `unsteady.py`, `unsteady_continuous_movables.py` and `unsteady_discrete_movables.py` also need `FIR_controller` in the simcase. Original DLR job files do not contain these keys.
- **Sensors:** the same three files fail if the model has no sensor grid.
- **Number of regions:** layouts with 10 or more movable regions are not supported, because only the last character of the region name is read.
- **NASTRAN path:** with `run_cluster = True`, `Generate_matrices_and_cards.py` uses a fixed NASTRAN location for the TU Delft cluster instead of `nastran_exe_location`.

**Incomplete code**

- **Syntax error:** `solution_sequences.py` has an `elif` without an `if` in `exec_sim_time_dom`, so it cannot be imported. `program_flow.py` uses `solution_sequences_Movable_parameterisation_V2.py` instead.
- **Missing template:** `loadskernel_steady_roll_movable_baseline_parallel.py`, which `steady_downwash_optimisation(parallel=True)` uses, is not available.
- **Incomplete template:** `loadskernel_HQ_MLA_GLA_multiple_HQ_conditions_NASTRAN_arbitrary_movable_baseline.py` was cut off in the original. It was only changed so that it can be parsed.
- **Other suspected bugs:** these are marked in the code with `NOTE (cleanup)`.

**Testing**

- There are no automated tests for the added code. The merged methods in `MLA_HQ_optimisation.py` were only compared with the originals using a test setup that replaces the Loads Kernel calls.

## Contributing

Issues and pull requests are welcome. Keep the **marker lines** in `openMDAO_scripts/loadskernel_*.py` exactly as they are. Examples are `self.add_input('baseline_key', ...)`, the `Hinge_moment` outputs and `self.declare_partials(`. The code generator uses these lines to find where to insert code.

## Citation

If you use this code in academic work, please cite the relevant paper.

For the continuous movable parametrisation:

```bibtex
@article{deBoer2026parameterisation,
  author  = {de Boer, S. and De Breuker, R. and Sodja, J.},
  title   = {Continuous parameterisation of wing movable layout for optimisation},
  journal = {Aerospace Science and Technology},
  volume  = {177},
  pages   = {112842},
  year    = {2026},
  doi     = {10.1016/j.ast.2026.112842}
}
```

For the gust load alleviation extension:

```bibtex
@article{deBoer2026gust,
  author  = {de Boer, S. and Sodja, J. and De Breuker, R.},
  title   = {Continuous Movable Layout Parameterisation for Gust Load Alleviation},
  journal = {Engineering Proceedings},
  volume  = {133},
  pages   = {6},
  year    = {2026},
  doi     = {10.3390/engproc2026133006}
}
```

## License and acknowledgements

The code developed for this work is licensed under the [MIT License](LICENSE).

It builds on [Loads Kernel](https://github.com/DLR-AE/LoadsKernel) by the DLR Institute of Aeroelasticity. Loads Kernel, including the DLR files modified here, is distributed under the [BSD 3-Clause License](LoadsKernel/LICENSE).

&copy; Stefan de Boer 2026
