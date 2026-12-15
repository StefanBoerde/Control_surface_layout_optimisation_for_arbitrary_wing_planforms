# Control surface layout optimisation for arbitrary wing planforms
Python code supporting the PhD Thesis titled Control Surface Layout Optimisation for Arbitrary Wing Planforms.

The code necessary for the continuous movable parametrisation consists of two main components:
- [DLR LoadsKernel](https://github.com/DLR-AE/LoadsKernel). This is the aeroelastic solver used to model the free-flying aeroelastic behaviour.
- The continuous movable layout parametrisation methodology.

The continuous movable layout parametrisation methodology consists of multiple components.
- The parametrisation methodology itself. The developed methodology is described in more detail in *S. de Boer, R. De Breuker, and J. Sodja, Continuous parameterisation of wing movable layout for optimisation, [Aerospace Science and Technology 177, 112842](https://doi.org/10.1016/j.ast.2026.112842)*

- The general optimisation framework, which utlises [OpenMDAO](https://openmdao.org/) to perform the optimisation.

- The extension to include GLA inside the optimisation framework. A detailed description of the GLA implementation is presented in *S. de Boer, J. Sodja, and R. De Breuker, Continuous Movable Layout Parameterisation for Gust Load Alleviation, [Engineering Proceedings 133, 6](https://doi.org/10.3390/engproc2026133006)*.

- The discretisation process to convert the continuous optimised downwash to a set of discrete movables.

> **Status:** Currently in the process of cleaning up and refactoring the code to allow for use by others.


## Continuous movable parametrisation

## Modifications to DLR LoadsKernel
The implementation of the continuous movable parametrisation framework required several changes to the existing LoadsKernel implementation. 

#### Additional files
in LoadsKernel_2024/loadskernel/equations/
- steady_continuous_movables.py -- file including the parametrisation methodology for steady simulations (such as trimming)
- steady_continuous_GLA.py -- Initialisation file for trim case before encountering gust
- steady_continuous_prandtl_plane.py -- PrandtlPlane implementation
- unsteady_continuous_movables.py -- Inclusion of parametrisation methodology in unsteady simulations, such as a gust encounter. Necessary for GLA.
- unsteady_discrete_movables.py -- Unsteady simulation using discretised movables

in LoadsKernel_2024/loadskernel/Movable_Parameterisation/


#### Modified files
in loadskernel/equations/
- common.py



## Optimisation Framework

Required input



&copy; Stefan de Boer 2026


# Movable-surface load alleviation and handling-qualities optimisation for Loads Kernel

Extensions to the [Loads Kernel](https://github.com/DLR-AE/LoadsKernel) aeroelastic loads tool for
**optimising the deflection of arbitrary, spline-parameterised movable surfaces** on a wing. One
framework covers several goals:

- **HQ:** handling qualities, i.e. steady roll performance and hinge moments;
- **MLA:** manoeuvre load alleviation;
- **GLA:** gust load alleviation with FIR-filter control laws;
- combinations of these, such as HQ + MLA, HQ + GLA and HQ + GLA + MLA, including Pareto-front studies.

The optimisations are driven by [OpenMDAO](https://openmdao.org/) (SLSQP through pyOptSparse or
SciPy). Optionally they use parallel finite differences under MPI, and NASTRAN-based
multiple-load-case models.

> **Status:** research code from a PhD project (TU Delft, Aerospace Structures and Materials).
> It is documented and refactored but has not been packaged or tested as a library. See
> [Known limitations](#known-limitations).

---

## How it works

```text
 case script (Opt_example_script/*.py)
        │  builds movable_props, analysis_props, LK_params, DLM panels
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

The `Optimisation` class is a code generator. For each problem it writes an OpenMDAO component
and a driver script that are tailored to the chosen movable regions, load cases and constraints.

## Repository layout

| Path | Contents |
|---|---|
| `MLA_HQ_optimisation/MLA_HQ_optimisation.py` | The `Optimisation` class: model set-up, movable regions, limit loads, code generation, result extraction. |
| `MLA_HQ_optimisation/Run_*_opt.py` | One driver per optimisation type (`Run_HQ_opt`, `Run_MLA_opt`, `Run_GLA_opt`, `Run_HQ_MLA_opt*`, `Run_HQ_GLA_opt*`, `Run_HQ_GLA_MLA_opt*`). Each defines `main(...)`. |
| `MLA_HQ_optimisation/Opt_example_script/` | Example case scripts (aircraft, Mach number, flight level) that build the inputs and call a driver. |
| `MLA_HQ_optimisation/Generate_*.py` | Generation of Loads Kernel input, matrices and cards. |
| `Movable_Parameterisation/` | Movable-region creation, B-spline downwash parameterisation, hinge moments. |
| `Movable_Parameterisation/openMDAO_scripts/` | OpenMDAO **template** classes (`loadskernel_*.py`) and model or baseline helpers. |
| `equations/` | Loads Kernel equation sets for steady and unsteady, continuous and discrete movables, and GLA. |

## Main entry points

The optimisation types map onto a few methods of `Optimisation`. The older method names still
work as thin wrappers.

| Method | Use | Key flags |
|---|---|---|
| `HQ_optimisation` | Roll performance with a hinge-moment objective | – |
| `steady_downwash_optimisation` | Steady roll, MLA, or roll + MLA | `case='roll' \| 'MLA' \| 'roll_MLA'`, `parallel` |
| `HQ_MLA_optimisation` | HQ + MLA over several HQ flight points | `load_cases`, `use_nastran`, `max_hinge_moment` |
| `FIR_downwash_optimisation` | HQ + GLA (+ MLA) with FIR control laws | `region_sets`, `parallel`, `use_nastran`, `MLA_value` (Pareto) |
| `Gust_downwash_optimisation`, `GLA_downwash_optimisation_parallel` | GLA only | – |
| `run_MLA_optimisation` | Run an MLA optimisation and extract its results | `load_factor`, `job_suffix` |

Every method has a NumPy-style docstring that lists its steps, the files it writes and its side effects.

## `Movable_Parameterisation` at a glance

<details>
<summary><b>Movable regions and hinge moments</b></summary>

| File | Function | Description |
|---|---|---|
| `Create_Movable_regions.py` | `get_model_props` | Read a Loads Kernel model and collect its properties (panels, geometry). |
| | `create_movable_regions_dict` / `_V2` / `_prandtl_plane` | Build the movable-regions dictionary from 4 corner points (V1), LE/TE polylines (V2) or for the PrandtlPlane. |
| | `movable_panels`, `movable_panels_side` | Indices of the DLM panels inside a region (horizontal or vertical surfaces). |
| | `get_movable_boundaries`, `get_linear_coef`, `func` | Region boundaries as straight lines `x = a*y + b`. |
| | `determine_movable_LE_and_TE_loc`, `determine_movable_inputgrid` | LE/TE position at a spanwise station; control-point grid of a region. |
| `Determine_hinge_moment.py` | `determine_hinge_moment` / `_V2` / `_prandtl` | Strip-wise hinge moments from DLM panel forces, with the hinge at the LE, at the TE, or for the PrandtlPlane. |

</details>

<details>
<summary><b>B-spline downwash surfaces</b></summary>

| File | Function | Description |
|---|---|---|
| `Create_B_spline_V2.py` (current) | `Bspline_Surface_on_DLM_mesh` | B-spline downwash surface on one movable region, mapped to its DLM panels. |
| | `fill_inputGrid`, `extract_control_points` | Fill the control-point grid; split it into x, y, wj arrays. |
| | `downwash_mapping` | Map the sampled surface to the panel collocation points. |
| | `generate_knot_vector`, `find_span_linear`, `basis_functions`, `get_spans_and_basis_functions`, `get_eval_points`, `evaluate` | B-spline evaluation (knots, spans, basis functions, tensor-product surface; geomdl-style). |
| `Create_B_spline.py` | same core + `control_point_matrix` | Earlier version: one surface on the whole wing planform. |
| `Create_B_spline_old.py` | `BSplineSurface`, `calcSplineKnots2`, `calcSplineBlend2`, `interpolate_numba` | Original Bourke-style B-spline implementation (numba). |

</details>

<details>
<summary><b>Downwash parameterisation (applying movables to the DLM mesh)</b></summary>

| File | Function | Description |
|---|---|---|
| `Movable_parameterisation_V5.py` (current) | `create_downwash_surface` | Aileron-like and flap-like downwash of all regions, scaled by solver inputs. |
| | `create_downwash_surface_prandtl` | Same for the PrandtlPlane (front and rear wing, elevator). |
| `Movable_parameterisation_V4.py` | `create_downwash_surface`, `create_downwash_surface_HLDs`, `fill_movable_regions` | Downwash of the movable regions or of the high-lift devices only; fill the control points from the state vector. |
| `Movable_parameterisation_V3.py` | `create_downwash_surface_optimise_symmetric` / `_all_CP` | Wing downwash for symmetric or fully independent TE control points. |
| `Movable_parameterisation_V2.py` | `create_downwash_surface_roll` / `_LA` / `_optimise_*`, `extract_loads`, B-spline helpers | Roll, load-alleviation and optimisation downwash surfaces plus force computation. |
| `Movable_parameterisation.py` | `dynamic_downwash`, `downwash_surface*`, `mode_shape`, `poly_func`, `store_rates`, `plot_panel_ID`, `BSplineSurface` | First version: hard-coded and user-defined downwash surfaces, Chebyshev mode shapes, plotting. |

</details>

<details>
<summary><b>Equations of motion with movable downwash</b></summary>

Each class provides `equations` (evaluate the equations of motion for state `X`), `eval_equations` (wrapper for the trim solver and time simulation) and, for steady classes, `eval_equations_iteratively` (relaxed structural-deformation loop).

| File | Class | Use |
|---|---|---|
| `Movable_param_steady.py` | `Movable_param_Steady` | Steady trim with parameterised movables. |
| `Movable_param_steady_LA.py` | `Movable_param_Steady_LA` | Steady trim with the load-alleviation surface. |
| `Movable_param_steady_optimise.py` | `Movable_param_Steady_Optimise` | Steady trim with precomputed downwash (optimisation). |
| `Movable_param_steady_optimise_symmetric.py` | `Movable_param_Steady_Optimise_Symmetric` | As above, symmetric surface. |
| `Movable_param_unsteady_optimise.py` | `Movable_param_Unsteady_Optimise` | Time-domain simulation with movable downwash. |
| `Movable_param_unsteady_optimise_roll.py` | `Movable_param_Unsteady_Optimise_roll`, `Movable_param_Steady_Optimise_roll` | Unsteady / steady with pre-generated movable, HLD and aileron downwash (roll, GLA). |

</details>

<details>
<summary><b><code>openMDAO_scripts/</code>: model helpers and template components</b></summary>

| File | Function | Description |
|---|---|---|
| `Create_LK_model.py` | `create_LK_model` | Write the JCL file(s) of a job from a baseline JCL and build the Loads Kernel model. |
| | `copy_results` | Move a finished job's files to its destination folder and clean up. |
| | `get_initial_guess` | Design variables of the last iteration of a stopped run (hot start). |
| `Create_baseline_parameters.py` | `baseline_analysis` | Baseline trims giving limit loads and reference conditions. |
| | `create_baseline_loads` | Maximum loads at fixed monitoring stations from a baseline file. |

The `loadskernel_*.py` files are OpenMDAO `ExplicitComponent` **templates**. Each has `initialize` (options), `setup` (inputs and outputs), `setup_partials` (finite differences), `compute` (assign design variables, run Loads Kernel, fill outputs) and a module-level `run_LoadsKernel_trim` / `run_LoadsKernel_sim` / `run_LoadsKernel_gust` / `run_LoadsKernel` that runs one case and extracts the results.

| Template | Analysis |
|---|---|
| `loadskernel_trim*.py` | Static trim (MLA / HQ), with or without arbitrary movables. |
| `loadskernel_steady_arbitrary_movable_baseline.py` | Steady trim with arbitrary movables. |
| `loadskernel_sim*.py` | Roll time simulation. |
| `loadskernel_gust_*`, `loadskernel_GLA_*_parallel.py` | Gust simulation with FIR-controlled movables (GLA). |
| `loadskernel_steady_roll_MLA_*` | Steady roll (HQ) + MLA trim. |
| `loadskernel_steady_roll_GLA_*`, `..._GLA_MLA_*` | Steady roll + gust (GLA) [+ MLA]. |
| `loadskernel_HQ_MLA_*` | HQ at approach and cruise + MLA; `_NASTRAN_` versions add NASTRAN SOL101 load recovery. |
| `loadskernel_multiple_HQ_GLA_*` | HQ + GLA with NASTRAN. |
| `loadskernel_prandtl_*`, `prandtl_plane_optimisation*.py` | PrandtlPlane steady roll optimisation. |

`_parallel` = MPI version (parallel finite differences).

</details>

## Requirements

- Python 3.10+ (developed in a conda environment)
- [Loads Kernel](https://github.com/DLR-AE/LoadsKernel). This code is imported as
  `loadskernel.MLA_HQ_optimisation`, `loadskernel.Movable_Parameterisation` and so on, so the
  folders must sit inside the `loadskernel` package.
- `numpy`, `scipy`, `pandas`, `numba`, `psutil`, `h5py`
- `openmdao` and, optionally, `pyoptsparse`
- `mpi4py` and an MPI implementation, for the parallel variants
- `pyNastran` and MSC/NX NASTRAN, for the NASTRAN variants
- `geomdl`, for the B-spline parameterisation

## Installation

```bash
git clone https://github.com/DLR-AE/LoadsKernel.git
cd LoadsKernel
# copy (or symlink) the folders of this repository into the loadskernel package
cp -r <this-repo>/MLA_HQ_optimisation <this-repo>/Movable_Parameterisation <this-repo>/equations loadskernel/

conda create -n loadskernel python=3.10
conda activate loadskernel
pip install -e .
pip install openmdao pyNastran geomdl numba psutil
# optional: conda install -c conda-forge pyoptsparse mpi4py
```

## Quick start

1. Copy one of the scripts in `MLA_HQ_optimisation/Opt_example_script/`, for example
   `Run_HQ_MLA_M45_FL100.py`.
2. Set the paths (`path_input`, `path_output`, the JCL and template folders), the aircraft model
   and the flight condition (Mach number, altitude, mass case).
3. Define the movable regions in `movable_props`: region tags such as `left_roll`/`right_roll`,
   `flaperon_left`/`flaperon_right` and `flap_LE_left`, the number of control points and chordwise
   morphing.
4. Choose the objective (`'MLA'`, `'Cruise_perf'`, `'Mx_root_right'`, …) and epsilon, the weight
   between hinge moment and loads.
5. Run the script:

   ```bash
   python Run_HQ_MLA_M45_FL100.py
   ```

   For a parallel variant, run the generated driver under MPI afterwards:

   ```bash
   mpirun -n 4 python <path_output_new_baseline_class>/Optimise_<job_name>.py
   ```

A minimal call from Python looks like this:

```python
from loadskernel.MLA_HQ_optimisation.MLA_HQ_optimisation import Optimisation

opt = Optimisation(n_monpnt_per_wing, movable_props, DLM_panels, analysis_props, LK_params, flap_ail)
opt.create_model()

# HQ + GLA with 5 FIR coefficients, parallel finite differences
opt.FIR_downwash_optimisation(N_FIR_coefficients=5, epsilon=0.5)

# Pareto point of HQ + GLA + MLA with a fixed MLA root-bending-moment value
opt.FIR_downwash_optimisation(5, 0.5, region_sets=('roll', 'GLA', 'MLA'), MLA_value=0.9)
```

## Outputs

| File | Contents |
|---|---|
| `<path_output_new_baseline_class>/<job_name>.py` | Generated OpenMDAO component |
| `<path_output_new_baseline_class>/Optimise_<job_name>.py` | Generated driver script |
| `<path_input>/Opt_info_<job_name>.npy` | Settings for a separately run (parallel) driver |
| `<path_output_history>/limits_<job_name>.npy` | Cached limit loads and reference conditions |
| `<path_output_history>/<job_name>_<suffix>.npy` | Extracted optimisation results |

## Known limitations

- **Region names:** `prev_key = keys[int(key[-1]) - 1]` uses only the last character of the region
  name, so layouts with 10 or more movable regions are not supported.
- **Missing template:** `loadskernel_steady_roll_movable_baseline_parallel.py`, which
  `steady_downwash_optimisation(parallel=True)` uses, is missing.
- **Truncated template:**
  `loadskernel_HQ_MLA_GLA_multiple_HQ_conditions_NASTRAN_arbitrary_movable_baseline.py` was
  truncated in the source and has been patched only so that it parses.
- **Other suspected bugs:** these are marked in the code with `# NOTE (cleanup):`. Search for that
  string to find them all.
- **No automated tests:** the scripts launch Loads Kernel, NASTRAN or MPI jobs, so they have not
  been run. The refactorings were checked with a harness that stubs the Loads Kernel calls.

## Contributing

Issues and pull requests are welcome. Please keep the **marker lines** in
`openMDAO_scripts/loadskernel_*.py` byte-identical. These include
`self.add_input('baseline_key', ...)`, the `Hinge_moment` outputs and `self.declare_partials(`.
The code generator finds its insertion points by matching these strings.

## Citation

If you use this code in academic work, please cite:

```bibtex
@misc{<key>,
  author = {<authors>},
  title  = {<title of the thesis / paper>},
  year   = {<year>},
  note   = {TU Delft, Faculty of Aerospace Engineering}
}
```

## License

This project is licensed under the [MIT License](LICENSE).

Loads Kernel itself is distributed under its own license (BSD-3-Clause); see the Loads Kernel
repository.

## Acknowledgements

Built on [Loads Kernel](https://github.com/DLR-AE/LoadsKernel) by DLR, Institute of
Aeroelasticity.

