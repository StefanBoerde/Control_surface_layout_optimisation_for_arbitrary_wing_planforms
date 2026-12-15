# Proposal for merging methods in MLA_HQ_optimisation.py

This proposal applies to `LK_cleaned/MLA_HQ_optimisation/MLA_HQ_optimisation.py`, which has one class, `Optimisation`, with 32 methods. The file was about 24,600 lines when the proposal was written.

## Status

| Step | Status |
|---|---|
| Step 0 – shared control-point loop helper | **Done**, using two helpers instead of the single `_iter_control_points` proposed below. See "What was implemented". |
| Merge D – `run_MLA_*` wrappers | **Done** |
| Merge A – HQ+MLA family | **Done** for the five `HQ_MLA_opt_*` methods. `Steady_downwash_optimisation_Roll_MLA_parallel` was left separate. See "Merge A" below. |
| Merge B – HQ+GLA FIR family | **Done** for the five `HQ_GLA_*` methods (5 → 1). The optional Gust/GLA-only methods were left separate. See "Merge B" below. |
| Merge C – steady (trim) family | **Done** for all four methods, including the optional `Steady_downwash_optimisation_Roll_MLA` (4 → 1). See "Merge C" below. |

### What was implemented

**Step 0.** The 141 region loops turned out to come in 52 different shapes. They use different counters (`jdx`, `idx`, `kdx`, `mdx`, `region_number`), different filters and two different sets of mirror rules. A single `_iter_control_points(region_filter, skip_mirrored)` would therefore only fit a small part of them.
Two smaller helpers were used instead. Together they fit many more loops, and each loop keeps its own region filter:

| Helper / variable | Meaning |
|---|---|
| `_region_control_points(control_points, n_chordwise_positions, chordwise_morphing)` | Yields the independent control points of one region. It replaces the `if chordwise_morphing: … control_points[i] … elif (i + 1) % n_chordwise_positions == 0: … control_points[jdx] …; jdx += 1` structure, which wrote the same code twice. |
| `cp_index` (yielded) | Index of the independent control point in its region: the control-point index `i` with chordwise morphing, otherwise the spanwise-station counter. It is used by the `self.constrained_cps` checks. |
| `cp_name` (yielded) | Name of the control point, used to build input, output and design-variable names. |
| `_mirrors_previous_region(movable_regions, keys, key, check_flaperon_roll=True)` | True if the region mirrors the previous one, so no code is generated for it. It replaces the `prev_key = …; if equal tag: pass elif flaperon pair: pass elif anti-symmetric roll pair: pass else: <code>` chain and the copy of `<code>` in the first-region branch. |
| `check_flaperon_roll` | `True`: apply all three mirror rules (equal tag, flaperon pair, anti-symmetric roll pair). `False`: only the equal-tag rule, which some of the FIR/GLA loops use. |

Result:
- 147 call sites use `_region_control_points` and 31 use `_mirrors_previous_region`.
- The file shrank from 24,645 to 21,987 lines.
- 57 inner loops were left unchanged on purpose: in 22 the two branches really differ, 18 have extra statements, and 17 have a different structure. Merging those would change behaviour, or needs a decision from you first.

How this was checked:
- `refactor_tools/equiv_test.py` runs every changed region loop, old and new, on 4 synthetic region layouts × 2 `anti_symmetric_roll` values × 2 `constrained_cps` settings. All 124 changed loops gave identical generated text, stdout, exceptions and variable values.
- The only exceptions are the loop counters (`idx`, `jdx`, `kdx`, `mdx`, `region_number`, `prev_key`). Their final value can differ, but the test checked that the rest of the method never reads them afterwards.
- Everything outside the region loops is unchanged; this was confirmed by comparing syntax trees.
- To show the test does catch faults, two deliberately broken versions of the helpers were run through it, and both were detected.
- `refactor_tools/transform.py` is the rewriting script. `refactor_tools/MLA_HQ_optimisation_before_step0.py` is the file as it was before this refactoring.

**Merge D.** `run_MLA_optimisation(..., load_factor=None, job_suffix='_MLA')` replaces the three methods.
- `run_MLA_optimisation_Nz_25` and `run_MLA_optimisation_Nz_m1` are kept as one-line wrappers, because `Optimise_HQ_MLA.py` and `Position_Optimisation.py` call them. With stub calls, both wrappers returned the same values and left the object in the same state as before.
- The default call now returns 7 values and no longer raises the `ValueError` it used to. Nothing in `LK_current` calls it.

**Merge A.** `HQ_MLA_optimisation(epsilon, max_hinge_moment=None, load_cases=('HQ_approach', 'HQ_cruise', 'MLA'), use_nastran=False, template=None)` replaces five methods. They are kept as thin wrappers with their old names:

| Former method | Wrapper call |
|---|---|
| `HQ_MLA_opt_multiple_HQ_conditions_parallel` | defaults |
| `HQ_MLA_opt_NASTRAN_multiple_HQ_conditions_parallel` | `use_nastran=True` |
| `HQ_MLA_opt_NASTRAN_multiple_HQ_conditions` | `use_nastran=True`, `load_cases=(…, 'MLA_pushover')` |
| `HQ_MLA_opt_NASTRAN_cruise_HQ_conditions` | `use_nastran=True`, `load_cases=('HQ_cruise', 'MLA')` |
| `HQ_MLA_GLA_opt_NASTRAN_multiple_HQ_conditions` | `use_nastran=True`, `load_cases=(…, 'GLA')` |

New variables:

| Variable | Meaning |
|---|---|
| `load_cases` (argument) | The load cases to set up. Only three things are checked: whether `'HQ_approach'`, `'MLA_pushover'` and `'GLA'` are in it. `'HQ_cruise'` and `'MLA'` are always present. |
| `use_nastran` (argument) | NASTRAN version: MONPNT3 monitoring-point outputs and the NASTRAN templates. |
| `template` (argument) | Template class file. `None` lets the new helper `_HQ_MLA_template(load_cases, use_nastran)` pick the file the former variant used. |
| `has_approach`, `has_pushover`, `has_GLA` (locals) | Short names for the three `load_cases` checks. |
| `parallel` (local) | True for a `*_parallel.py` template. The script then uses `num_par_fd` parallel finite differences (one model per process). |
| `check_LE_pairs` (new argument of `_mirrors_previous_region`, default `False`) | Also treat `flap_LE_right` / `flaperon_LE_right` after their `_left` partner as mirrored. Only `HQ_MLA_optimisation` turns it on, so the other methods are unchanged. |

Differences from the proposal:
- **`shared_control_points` was not added.** `Steady_downwash_optimisation_Roll_MLA_parallel` differs too much from the other five: it has separate `_HQ` and `_MLA` control points, `command_eta` constraints and one model instead of three, giving 183 differing code lines. It stays a separate method.
- **`parallel` is derived from the template, not passed in.** The parallel and non-parallel variants differ only in their template and in what follows from it.

**Quirk clean-up (after merge A, decided by you).** The merge first reproduced every difference between the former variants. Afterwards, these differences were removed. Each changes the generated scripts of the variants listed:

| Change | Variants whose output changes |
|---|---|
| MONPNT3 outputs are named `<load>_<M3>_<case>` everywhere. Before, NASTRAN-parallel used `<M3>_<case>` and added each output once per load type, so the same output was added 3 times. Its MLA monitoring-point outputs were assigned as `_HQ_MLA`, which did not match the declared `_MLA` outputs and constraints; they are now `_MLA`. | NASTRAN-parallel |
| Mirrored `flap_LE` / `flaperon_LE` pairs share one set of control points, in the inputs, design variables and initial guesses. Before, only the push-over variant did this, and only for the inputs. | all, for layouts with LE regions |
| HQ flaperon outputs (`Flaperon_<cp>_HQ_approach` / `_HQ_cruise`) are created for the `flaperon_left` regions, as the MLA flaperon constraint is. Before, some variants used the `left_roll` regions. | base, NASTRAN-parallel |
| The `MLA_flap_downwash` design variable and its initial value were removed. Its template has no such input. | NASTRAN-parallel |
| The `Coupled_objective` compute line is generated everywhere. | NASTRAN-parallel |
| `Opt_info`: the AoA and elevator limits come from `determine_limit_loads` (or the limits file). Before, push-over and cruise stored ±`self.AoA_upper_limit` and ±`self.eta_upper_limit`. | push-over, cruise |
| Cosmetic: the `leFad-lag` typo in a description, a duplicate debug print of the MONPNT3 list, the duplicate `baseline_params['monpnt_name_lst']` assignments and the duplicated epsilon/objective block. | (description text and stdout only) |

**Kept on purpose:** the cruise variant's initial guess, which uses `cp_initial` with the inverted `>` test for flaperon regions. The other variants start at 0.

How the clean-up was checked (`refactor_tools/quirk_check.py`):
- Every former variant was run before merge A and now, over all 72 harness settings per variant.
- Every differing line of the generated files belongs to one of the changes above.
- The models created and the final object state are unchanged. Stdout lost only the debug print.
- A spot check confirmed the intended results:
  - no duplicate outputs and no `_HQ_MLA` names in the generated code;
  - no `MLA_flap_downwash` variable;
  - no inputs or design variables for the right-hand LE regions;
  - the same AoA limits in every variant.

Size: `HQ_MLA_optimisation` is now about 1,580 lines. The file went from 17,407 to about 17,010 lines.

How it was built and checked:
- The merged body was first generated, not written by hand, by `refactor_tools/merge_gen.py`; the quirk clean-up above was then done by hand. It parses the five methods into statement trees and aligns them, so shared code appears once. Where the variants differ, it writes an `if`/`elif` with the simplest condition in the variables above. Marker branches that only some variants have become `elif <flag> and <marker test>:`.
- Result: 1,908 lines, replacing the 5 × ~1,250 lines of the five methods. The file went from 21,987 to 17,407 lines.
- `refactor_tools/method_harness.py` runs a whole method with stubbed Loads Kernel calls and real templates, and captures every file written, stdout, the models created and the final attributes.
- `refactor_tools/merge_check.py` compared each former method (in `refactor_tools/MLA_HQ_optimisation_before_mergeA.py`) with `HQ_MLA_optimisation` using that method's settings. It covered 3 region layouts × 3 objectives × 2 `anti_symmetric_roll` values × 2 `constrained_cps` settings × with and without `max_hinge_moment`. All 360 runs were identical, and so were the five wrappers.
- Passing the flags of a different variant was detected in all 20 combinations. The harness was also used to confirm that step 0 left all six methods unchanged.
- **Limitation:** the harness only exercises paths these settings reach. For example, `split_movables=True` and existing limit-load files were not exercised. Those paths are shared text, though, so they would only differ if the generator had misplaced a branch.

**Merge B.** `FIR_downwash_optimisation(N_FIR_coefficients, epsilon, region_sets=('roll', 'GLA'), parallel=True, use_nastran=False, MLA_value=None, template=None)` replaces five methods. They are kept as thin wrappers with their old names and signatures:

| Former method | Wrapper call |
|---|---|
| `HQ_GLA_downwash_optimisation_parallel` | defaults |
| `HQ_GLA_downwash_optimisation` | `parallel=False` |
| `HQ_GLA_NASTRAN_downwash_optimisation` | `parallel=False, use_nastran=True` |
| `HQ_GLA_MLA_downwash_optimisation_parallel` | `region_sets=('roll', 'GLA', 'MLA')` |
| `HQ_GLA_MLA_downwash_optimisation_pareto_parallel` | `region_sets=('roll', 'GLA', 'MLA'), MLA_value=MLA_value` |

New variables:

| Variable | Meaning |
|---|---|
| `region_sets` (argument) | Movable-region sets. Only whether `'MLA'` is in it is checked. |
| `parallel` (argument) | Parallel finite differences, `Opt_info` saved for a separate (MPI) run. |
| `use_nastran` (argument) | NASTRAN multiple-load-case version. |
| `MLA_value` (argument) | `None`: normal. A value: Pareto mode with an equality constraint on the MLA root bending moment. |
| `template` (argument) | Template class file. `None` lets the new helper `_FIR_template(region_sets, parallel, use_nastran)` pick the file the former variant used. |
| `has_MLA`, `pareto` (locals) | `'MLA' in region_sets`, `MLA_value is not None`. |
| `run_in_process` (local) | `not parallel and not use_nastran`: the script is written as `run_Optimisation(...)`, imported and run straight away (the former serial method). |
| `script_indent` (local) | Extra indentation of the generated script lines: 4 spaces when `run_in_process`, else empty. It replaces the separate, indented copies of each generated line in the serial method. |

Decision on the optional Gust/GLA-only methods: `Gust_downwash_optimisation` and `GLA_downwash_optimisation_parallel` were tried as extra variants. Adding them would save only about 280 lines and would add about 20 more conditional blocks, so they stay separate.

How it was built and checked:
- Generated by `refactor_tools/merge_gen.py` with `refactor_tools/merge_spec_B.py` (per-variant settings and a normalisation step for the `script_indent` lines). The generator gained dict-literal merging (`**({...} if cond else {})`, keeping key order).
- Result: 2,438 lines with 52 conditional blocks, replacing about 5,950 lines. The file went from 17,014 to 13,648 lines.
- `refactor_tools/merge_check_B.py` compared each former method (in `refactor_tools/MLA_HQ_optimisation_before_mergeB.py`) with `FIR_downwash_optimisation` over 36 harness settings each: all 180 runs were identical, and so were the five wrappers. `Gust_downwash_optimisation` and `HQ_MLA_optimisation` are unchanged.
- Passing the flags of a different variant was detected in every combination.
- No quirks were removed in merge B: the generated scripts are exactly those of the former methods. The same harness limitation as for merge A applies.

**Merge C.** `steady_downwash_optimisation(epsilon, flaperon_single_iter=None, case='roll', parallel=False, template=None)` replaces four methods. They are kept as thin wrappers with their old names and signatures:

| Former method | Wrapper call |
|---|---|
| `Steady_downwash_optimisation` | defaults |
| `MLA_optimisation` | `flaperon_single_iter, case='MLA'` |
| `Steady_downwash_optimisation_Roll_MLA` | `case='roll_MLA'` |
| `Steady_roll_downwash_optimisation_parallel` | `parallel=True` |

New variables:

| Variable | Meaning |
|---|---|
| `case` (argument) | `'roll'`, `'MLA'` or `'roll_MLA'`, as in the proposal. |
| `parallel` (argument) | Parallel finite differences, `Opt_info` saved for a separate run. Only valid with `case='roll'`. |
| `flaperon_single_iter` (argument) | Now optional; required (and only used) for `case='MLA'`. |
| `template` (argument) | Template class file. `None` lets the new helper `_steady_template(case, parallel)` pick the file the former variant used. |
| `has_roll`, `has_MLA` (locals) | `case` in `('roll', 'roll_MLA')` / in `('MLA', 'roll_MLA')`. |
| `script_indent` (local) | As in merge B: 4 spaces for the serial (in-process) versions, else empty. |

Invalid combinations (unknown `case`, `parallel=True` with MLA, `case='MLA'` without flaperon results) raise a `ValueError`; the former methods could not be called that way.

**Found while merging:** the template of `Steady_roll_downwash_optimisation_parallel`, `loadskernel_steady_roll_movable_baseline_parallel.py`, is not in the project (neither in `LK_current` nor in `LK_cleaned`), so that method, and now `parallel=True`, stops with "Error in updating the optimisation class". Nothing in the project calls it. For the check, the harness used `loadskernel_steady_arbitrary_movable_baseline.py` as a stand-in, which has the same marker lines.

How it was built and checked:
- Generated by `refactor_tools/merge_gen.py` with `refactor_tools/merge_spec_C.py`, without hand edits.
- Result: 1,815 lines with 17 conditional blocks, replacing about 3,390 lines. The file went from 13,648 to 12,204 lines.
- `refactor_tools/merge_check_C.py` compared each former method (in `refactor_tools/MLA_HQ_optimisation_before_mergeC.py`) with `steady_downwash_optimisation` over 36 harness settings each: all 144 runs were identical, and so were the four wrappers. Merge A and B methods are unchanged.
- Passing the flags of a different variant was detected in all 12 combinations.
- The harness got two options for this: the stand-in template above, and synthetic HQ flaperon results (and `CP_names`) so that `update_downwash_limits` runs for `case='MLA'`.
- No quirks were removed; the generated scripts are exactly those of the former methods.

The rest of this document is the original proposal.

## 1. How the methods were compared

- **Similarity:** each method body was compared with every other, with comments and docstrings left out. The comparison uses Python `difflib`, and the score is the percentage of matching lines.
- **Differences:** the closest pairs were then diffed line by line to see exactly what differs.
- **Callers:** every script in `LK_current` was searched to find out which of them call each method.

All 18 large optimisation methods (536 to 1,056 lines each) follow the same skeleton:

| Step | What happens | Differs between methods in |
|---|---|---|
| 0 | Build the `analysis_params` / `LK_params` / `baseline_params` dicts | a few keys (FIR, gust, cruise or approach conditions) |
| 1–3 | Create the Loads Kernel model(s) and movable regions, and set the initial guess | number of models and their job-name suffixes; one or more region sets |
| 4 | Copy the template `openMDAO_scripts/loadskernel_*.py` and insert the control-point inputs, outputs and compute lines at the marker lines | template file name; output suffixes (`_HQ_approach`, `_MLA`, …); FIR coefficients `_h<j>`; MONPNT3 outputs |
| 5 | Limit loads and reference loads for normalisation | which load cases |
| 6 | Generate `Optimise_<job>.py` (design variables, constraints, objective, driver) | the same switches as step 4 |
| 7–8 | Either import and run the generated script in-process (older methods) or save `Opt_info_<job>.npy` for a separate MPI run (`_parallel` / NASTRAN methods) | run mode |

Inside step 4 and step 6, one loop is copied **4 to 11 times per method, about 150 times in the whole file**. It looks like this:
`keys = [*keys][:-2]` → for each region, skip it if it mirrors the previous region (symmetric, flaperon, or anti-symmetric roll) → for each control point (only one per spanwise position if there is no chordwise morphing) → write a formatted line.
This copied loop accounts for most of the duplication.

### Similarity of the large methods (%)

```
                                              0   1   2   3   4   5   6   7   8   9  10  11  12  13  14  15  16  17
 0 HQ_optimisation                          100  64  65  59  61  56  45  40  46  44  42  39  44  42  53  38  39  34
 1 MLA_optimisation                          61 100  85  74  78  67  51  50  56  54  52  47  54  51  69  47  46  45
 2 Steady_downwash_optimisation              65  85 100  84  79  72  54  52  63  59  57  52  59  56  79  47  46  46
 3 Steady_downwash_optimisation_Roll_MLA     59  74  84 100  69  65  48  47  75  68  65  60  65  65  68  44  44  40
 4 Gust_downwash_optimisation                64  78  79  69 100  76  59  57  55  52  50  49  52  50  64  53  52  49
 5 HQ_GLA_downwash_optimisation              56  67  72  65  76 100  78  75  50  47  46  42  47  46  57  67  66  47
 6 HQ_GLA_downwash_optimisation_parallel     45  51  53  49  59  78 100  94  64  61  59  56  62  60  68  83  80  69
 7 HQ_GLA_NASTRAN_downwash_optimisation      40  49  51  48  57  75  94 100  64  62  62  59  65  63  65  81  78  68
 8 Steady_downwash_opt_Roll_MLA_parallel     46  56  63  75  55  50  64  64 100  87  84  77  85  83  77  60  58  59
 9 HQ_MLA_opt_multiple_HQ_cond_parallel      43  53  59  68  52  48  61  62  87 100  96  88  90  95  73  57  55  56
10 HQ_MLA_opt_NASTRAN_multiple_HQ_cond_par   42  51  57  65  50  46  59  62  84  96 100  90  91  97  71  56  53  54
11 HQ_MLA_opt_NASTRAN_multiple_HQ_cond       39  47  52  60  48  42  55  59  77  88  90 100  87  92  64  53  50  50
12 HQ_MLA_opt_NASTRAN_cruise_HQ_cond         44  53  59  65  52  48  61  65  85  90  91  87 100  92  73  58  55  57
13 HQ_MLA_GLA_opt_NASTRAN_multiple_HQ_cond   42  51  56  65  50  46  59  63  83  95  97  92  92 100  70  56  53  54
14 Steady_roll_downwash_opt_parallel         53  69  79  68  64  57  68  65  77  73  71  64  73  70 100  61  60  64
15 HQ_GLA_MLA_downwash_opt_parallel          37  44  46  44  48  67  83  81  60  57  56  53  58  56  61 100  96  60
16 HQ_GLA_MLA_downwash_opt_pareto_parallel   37  43  46  43  48  66  80  78  58  55  54  51  55  54  60  96 100  57
17 GLA_downwash_optimisation_parallel        34  45  45  40  49  48  69  68  59  56  54  51  58  54  64  59  56 100
```

Four groups stand out: the **HQ+MLA family** (8–13, 77–97 %), the **HQ+GLA FIR family** (5–7, 15, 16, 75–96 %), the **older in-process steady family** (1–4, 14, 69–85 %) and the **`run_*` wrappers**.

### Which methods are called from `LK_current`

| Method | Called by |
|---|---|
| `HQ_optimisation` | `Run_HQ_opt`, `Run_HQ_MLA_opt` |
| `MLA_optimisation` | `Run_MLA_opt` |
| `Steady_downwash_optimisation` | 7 `Run_*` scripts |
| `Steady_downwash_optimisation_Roll_MLA` | `Run_HQ_MLA_opt`, `_V2` |
| `Steady_downwash_optimisation_Roll_MLA_parallel` | `Run_HQ_MLA_opt_V3`, `_V4` |
| `Gust_downwash_optimisation` | `Run_GLA_opt` |
| `HQ_GLA_downwash_optimisation` / `_parallel` | `Run_HQ_GLA_opt` / `_V2` |
| `HQ_GLA_MLA_downwash_optimisation_parallel` | `Run_HQ_GLA_MLA_opt`, `_V2` |
| `run_HQ_optimisation`, `run_MLA_optimisation_Nz_25`, `run_MLA_optimisation_Nz_m1` | `Optimise_HQ_MLA`, `Position_Optimisation` |
| all five `HQ_MLA_opt_*`, `HQ_GLA_NASTRAN_…`, `…_pareto_parallel`, `GLA_downwash_optimisation_parallel`, `Steady_roll_downwash_optimisation_parallel`, `run_MLA_optimisation` | **nothing in `LK_current`**. They are probably called from scripts outside this folder, so check before removing them. |

---

## 2. Proposed merges

The first step makes every other merge much smaller, so do it first.

### Step 0 – Shared helper for the control-point loop (no new behaviour)

Add one private generator method and use it in place of the roughly 150 copied loops:

```python
def _iter_control_points(self, movable_regions, region_filter=None, skip_mirrored=True):
    """Yield (region_key, cp_name) for every independent control point."""
```

| New variable | Meaning |
|---|---|
| `region_filter` | `None` (all regions) or a substring that a region's `'symmetric'` tag must contain, e.g. `'left_roll'` or `'flaperon_left'`. This replaces the `if 'left_roll' in movable_regions[key]['symmetric']` blocks. |
| `skip_mirrored` | `True` reproduces the existing logic that skips symmetric, flaperon and anti-symmetric-roll regions; `False` visits every region. Some loops in the originals do not skip, which is why this switch is needed. |

Each copy then becomes `for key, cp in self._iter_control_points(regions, 'left_roll'): new_class_file.write(fmt % (cp, cp))`.
The helper also gives one place to fix the `keys[int(key[-1]) - 1]` bug (10 or more regions) and the `control_points[jdx]` vs `control_points[i]` inconsistency.
**This alone should shrink each large method by roughly 40–60 %.**

### Merge A – the HQ+MLA family (6 → 1)

Methods merged:
`HQ_MLA_opt_multiple_HQ_conditions_parallel`, `HQ_MLA_opt_NASTRAN_multiple_HQ_conditions_parallel`, `HQ_MLA_opt_NASTRAN_multiple_HQ_conditions`, `HQ_MLA_opt_NASTRAN_cruise_HQ_conditions`, `HQ_MLA_GLA_opt_NASTRAN_multiple_HQ_conditions`, and optionally `Steady_downwash_optimisation_Roll_MLA_parallel`.

```python
def HQ_MLA_optimisation(self, epsilon, max_hinge_moment=None,
                        load_cases=('HQ_approach', 'HQ_cruise', 'MLA'),
                        use_nastran=False,
                        shared_control_points=True,
                        template=None):
```

| New variable | Type | Meaning, and what it replaces |
|---|---|---|
| `load_cases` | tuple of str | Ordered list of the analyses in the coupled problem. Each entry creates one model (`self.job_name = job_name_global + '_' + case; self.create_model()`), one set of `<output>_<case>` outputs and constraints, and one set of reference loads. The case type is read from the name: `HQ_*` is a steady roll trim (roll-rate constraint), `MLA*` is a steady manoeuvre trim (load constraint), `GLA` is an unsteady gust simulation. This one variable covers the differences between the five methods: `('HQ_approach','HQ_cruise','MLA')`, `+'MLA_pushover'`, `('HQ_cruise','MLA')` and `+'GLA'`. |
| `use_nastran` | bool | `True` adds the MONPNT3 block (reads `monpnt3_name_lst.npy` and adds `<monpnt3>_<case>` outputs), adds the `MLA_flap_downwash` design variable [0, 0.55] and leaves out `Coupled_objective`. This is the whole difference between methods 9 and 10 (96 % similar). |
| `shared_control_points` | bool | `True`: one set of `<cp>_HQ` design variables is used for every case. `False`: separate `<cp>_HQ` and `<cp>_MLA` design variables plus `command_eta` constraints, as in `Steady_downwash_optimisation_Roll_MLA_parallel`. |
| `template` | str or None | Name of the `openMDAO_scripts` template. `None` builds it from the other three variables, e.g. `'loadskernel_HQ_MLA_multiple_HQ_conditions' + ('_NASTRAN' if use_nastran else '') + '_arbitrary_movable_baseline' + ('_parallel' if parallel else '') + '.py'`. Passing it explicitly keeps full control. |

`max_hinge_moment` and `epsilon` stay as they are.

Things to decide while merging (from the cleanup NOTEs):
- **Initial-guess condition:** the cruise variant uses `i > n_chordwise_positions*3` while the multiple-HQ variant uses `<`. One of the two has to be chosen.
- **Push-over hinge moments:** in the multiple-HQ NASTRAN method they overwrite the MLA ones.
- **`_MLA` vs `_HQ_MLA` naming:** this mismatch in the NASTRAN methods would be fixed once instead of five times.

### Merge B – the HQ+GLA FIR family (5 → 1, optionally 7 → 1)

Methods merged:
`HQ_GLA_downwash_optimisation`, `HQ_GLA_downwash_optimisation_parallel`, `HQ_GLA_NASTRAN_downwash_optimisation`, `HQ_GLA_MLA_downwash_optimisation_parallel` and `HQ_GLA_MLA_downwash_optimisation_pareto_parallel`.
Optionally also `Gust_downwash_optimisation` and `GLA_downwash_optimisation_parallel`.

```python
def FIR_downwash_optimisation(self, N_FIR_coefficients, epsilon,
                              region_sets=('roll', 'GLA'),
                              parallel=True,
                              use_nastran=False,
                              MLA_value=None):
```

| New variable | Type | Meaning, and what it replaces |
|---|---|---|
| `region_sets` | tuple of str | Which movable-region sets are created and optimised: `'roll'` (steady HQ roll, static design variables), `'GLA'` (FIR coefficients `<cp>_h<j>` plus the elevator), `'MLA'` (steady manoeuvre). `('roll','GLA')` gives HQ_GLA, `('roll','GLA','MLA')` gives HQ_GLA_MLA, and `('GLA',)` gives the GLA-only methods. Each set brings its own block of inputs, outputs, design variables and constraints. |
| `parallel` | bool | `False`: one unsteady model, a template without the `_parallel` suffix, and the generated script is imported and run straight away (old `HQ_GLA_downwash_optimisation`). `True`: multiple models for parallel finite differences, the `_parallel` template, the reduced monitoring-point list, and `Opt_info_<job>.npy` is saved for a separate MPI run. |
| `use_nastran` | bool | Same meaning as in merge A, plus the extras this family needs: HQ design variables get the `_HQ` suffix, roll constraints are split into approach and cruise, and the hinge-moment outputs are dropped. That is the whole difference between methods 6 and 7 (94 % similar). |
| `MLA_value` | float or None | `None` is normal operation. A value switches on the Pareto mode of `…_pareto_parallel`: the equality constraint `Mx_MP_<n>_MLA == MLA_value`, the full monitoring-point list, `argmax` instead of `logsumexp`, and no `abs()` on root outputs. Those extra differences only occur together in the Pareto method, so tying them to one variable is safe. |

Things to decide while merging:
- **FIR bounds:** `lower=-%.2f` vs `lower=%.2f` differ between branches (double negation).
- **`eta_*` constraints:** they use the AoA bounds.
- **`split_movables`:** when it is set, the region sets are undefined.
- **GLA-only methods:** they use a different marker (`## Outputs for simulations`) and one control point per even region. Including them takes one more small switch, so treat that as optional.

### Merge C – the older in-process steady family (3–4 → 1)

Methods merged:
`MLA_optimisation`, `Steady_downwash_optimisation` and `Steady_roll_downwash_optimisation_parallel`; `Steady_downwash_optimisation_Roll_MLA` is optional.

```python
def steady_downwash_optimisation(self, epsilon, flaperon_single_iter=None,
                                 case='roll', parallel=False):
```

| New variable | Type | Meaning, and what it replaces |
|---|---|---|
| `case` | `'roll'`, `'MLA'` or `'roll_MLA'` | `'MLA'`: trim template, MLA constraints and HQ-derived downwash bounds via `update_downwash_limits(flaperon_single_iter)` (old `MLA_optimisation`). `'roll'`: steady template, `Flaperon_<cp>` outputs and constraints, `aileron_downwash` constraint (old `Steady_downwash_optimisation`). `'roll_MLA'`: both, with every output doubled using the `_roll` suffix (old `…_Roll_MLA`, 84 % similar). |
| `parallel` | bool | Same meaning as in merge B. `True` gives `Steady_roll_downwash_optimisation_parallel`, which is 79 % similar to the serial roll method. |

`flaperon_single_iter` already exists; it becomes optional and is only used when `case='MLA'`.
`'roll_MLA'` with `parallel=True` is the same problem as merge A with `load_cases=('HQ','MLA'), shared_control_points=False`. This shows that merges A and C overlap, and could later become one method.
Most `Run_*` scripts call `Steady_downwash_optimisation`, so keep that name as a thin wrapper (see section 3).

### Merge D – the `run_*` wrappers (3 → 1)

`run_MLA_optimisation`, `run_MLA_optimisation_Nz_25` and `run_MLA_optimisation_Nz_m1` are about 12 lines each and differ only in the load factor and the job-name suffix.

```python
def run_MLA_optimisation(self, epsilon, flaperon_single_iter, objective, constrained_cps,
                         load_factor=None, job_suffix=None):
```

| New variable | Type | Meaning |
|---|---|---|
| `load_factor` | float or None | `None` uses `self.load_factor_MLA` (current `run_MLA_optimisation`); `2.5` and `-1.0` reproduce the `_Nz_25` and `_Nz_m1` methods. |
| `job_suffix` | str or None | Suffix appended to `job_name` and `problem_name`. `None` builds it from the load factor (`'_MLA'`, `'_MLA_Nz_25'`, `'_MLA_Nz_m1'`), so result folders keep their current names. |

The merged method always unpacks the 8 values `extract_results` returns and always returns `AoA` and `command_eta` as well. This also fixes the ValueError in the current `run_MLA_optimisation`.
`run_HQ_optimisation` follows the same pattern and could be folded in with `case='HQ'`, but it calls a different optimiser. That gain is small, so keep it separate.

### What should stay separate

- **`HQ_optimisation`:** an unsteady roll simulation with the `sim` template, and at most 65 % similar to anything else. It is also the base of `run_HQ_optimisation`.
- **Small helpers:** `define_movable_regions`, `get_movable_regions`, `generate_CP_initial_guess`, `determine_limit_loads`, `extract_results`, `update_downwash_limits`, `copy_results`, `create_model` and `generate_baseline` each do one job already.
- **Possible small merge:** `get_movable_regions` could be called from `define_movable_regions`, because the region-building code is partly copied there. The gain is small.

---

## 3. Expected result and how to keep existing scripts working

| | Before | After merges A–D |
|---|---|---|
| Large optimisation methods | 18 | 4 (`HQ_optimisation`, `HQ_MLA_optimisation`, `FIR_downwash_optimisation`, `steady_downwash_optimisation`) |
| `run_MLA_*` wrappers | 3 | 1 |
| Size of the large methods | ~14,300 code lines | rough estimate: ~3,000–4,000 lines including the helper from step 0 |
| New variables | – | 12 in total: `region_filter`, `skip_mirrored`, `load_cases`, `use_nastran`, `shared_control_points`, `template`, `region_sets`, `parallel`, `MLA_value`, `case`, `load_factor`, `job_suffix` |

`use_nastran` and `parallel` mean the same thing in every method, which keeps the number of concepts small.

To avoid breaking the `Run_*` scripts, keep each old method name as a one-line wrapper. For example:

```python
def HQ_MLA_opt_NASTRAN_cruise_HQ_conditions(self, epsilon, max_hinge_moment=None):
    """Deprecated alias – see HQ_MLA_optimisation."""
    return self.HQ_MLA_optimisation(epsilon, max_hinge_moment,
                                    load_cases=('HQ_cruise', 'MLA'), use_nastran=True)
```

Recommended order:
1. Add the step 0 helper.
2. Do merge D, which is trivial.
3. Do merge A, which covers the newest NASTRAN methods.
4. Do merge B.
5. Do merge C.

After each step, run one existing case per merged method and compare the generated `<job>.py` and `Optimise_<job>.py` files with those from the old method. These generated files are plain text, so a `diff` of them tests the merge directly without running Loads Kernel or the optimiser. Where a merge has to settle one of the inconsistencies above, the diff will show it, and you can decide which behaviour to keep.
