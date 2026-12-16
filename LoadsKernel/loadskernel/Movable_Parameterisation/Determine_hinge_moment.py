#
# Created on Fri Sep 20 2024
#
# Copyright (c) 2024 Aerospace Structures and Materials, TU Delft Aerospace Engineering
# Created by Stefan de Boer
# Group De Breuker
#

"""
Hinge moments of arbitrary movable (morphing) regions from DLM panel forces.

Determines the hinge moment at each spanwise position (DLM panel strip) inside every movable
region. For a strip at spanwise position y the hinge moment at time step n is

    M_h(y, t_n) = sum_k |f_z,k(t_n)| * (x_k - x_hinge(y))

where the sum runs over the DLM panels k of that strip inside the region, f_z,k is the vertical
panel force (``Pk[set_k[:, 2]]``) and x_k the x-coordinate of the panel collocation point. The
hinge line is the leading edge of the movable region (``determine_hinge_moment`` and
``determine_hinge_moment_prandtl``) or its trailing edge with |x_k - x_hinge| as arm
(``determine_hinge_moment_V2``). x_hinge(y) comes from a linear fit through the region corner
points (``get_linear_coef`` / ``func`` from ``Create_Movable_regions``, x = a*y + b), or for
arbitrary wings (``model_props['arbit_wing']``) from linear interpolation between the two nearest
points of the region's LE/TE polyline. Two load sets are evaluated: the total aerodynamic force
``Pk_aero`` and the force due to the movable downwash only ``Pk_wj``. The maximum over all time
steps is kept per strip.

The per-strip results of selected regions (``Region_<n>``) are collected into one DataFrame
sorted by spanwise position. Used by the OpenMDAO scripts in ``openMDAO_scripts/`` (hinge-moment
outputs/constraints) and ``Create_baseline_parameters.py``.

The three functions are near-duplicates; they differ only in the hinge line (LE vs TE) and in
which regions are reported (``determine_hinge_moment_prandtl`` uses regions 0-3, or 0-1 when
``model_props['front_wing_only']``).

Cleanup: commented-out older symmetric-region comparison code, debug prints, unused empty
lists, a no-op normalisation assignment and an unused ``time_idx = -1`` were removed.
"""

from loadskernel.Movable_Parameterisation.Create_Movable_regions import get_linear_coef, func
import pandas as pd
import numpy as np


def determine_hinge_moment(Pk_aero, Pk_wj, model_props, movable_regions):
    """Compute strip-wise hinge moments with the movable LE as hinge line.

    Regions reported depend on the number of regions: 2 or 4 -> regions 0, 1; 6 -> 2, 0, 1, 3;
    12 (Prandtl plane) -> 0-3.

    Parameters
    ----------
    Pk_aero : ndarray (n_time, 6 * n_panels)
        Total aerodynamic panel forces per time step (one row for a steady case).
    Pk_wj : ndarray (n_time, 6 * n_panels)
        Panel forces due to the movable downwash only.
    model_props : dict
        Model data: 'downwash_point_j_x/y/z' (collocation point coordinates), 'set_k_0/1/2'
        (force DOF indices of the aero grid), 'DLM_panel_area', 'arbit_wing' (bool).
    movable_regions : dict
        Per region key 'Region_<n>': 'movable_panel_idx_lst' and either corner points
        'P1'..'P4' or polylines 'LE_DLM'; the last two entries of the dict are not regions.

    Returns
    -------
    hinge_moment_df : pandas.DataFrame
        One row per strip of the reported regions, sorted by 'Span_pos', with the per-strip
        moment due to Pk_aero and Pk_wj (columns ending in '_1' and '_mov_1') and their
        NaN-cleaned maxima (columns ending in '_max' and '_mov_max') [Nm].
    """
    downwash_point_j_x = model_props['downwash_point_j_x']
    downwash_point_j_y = model_props['downwash_point_j_y']
    downwash_point_j_z = model_props['downwash_point_j_z']

    set_k_0 = model_props['set_k_0']
    set_k_1 = model_props['set_k_1']
    set_k_2 = model_props['set_k_2']

    DLM_panel_area = model_props['DLM_panel_area']

    arbit_wing = model_props['arbit_wing']

    ## Calculate movable forces
    movable_forces = {}
    # Extract the forces inside the movable regions

    keys = movable_regions.keys()
    keys = [*keys][:-2]
    for key in keys:
        panel_idx = movable_regions[key]['movable_panel_idx_lst']

        # Extract the boundaries of the movable region
        if not arbit_wing:
            P1 = movable_regions[key]['P1']
            P2 = movable_regions[key]['P2']
            P3 = movable_regions[key]['P3']
            P4 = movable_regions[key]['P4']

            # Get linear function for LE and TE
            LE_coefficients = get_linear_coef(P1, P4)

            a_LE = LE_coefficients[0]
            b_LE = LE_coefficients[1]

        elif arbit_wing:
            LE_DLM = movable_regions[key]['LE_DLM']

        # coordinates of the downwash collocation points
        x = downwash_point_j_x[panel_idx]
        y = downwash_point_j_y[panel_idx]
        z = downwash_point_j_z[panel_idx]

        # Determine the number of spanwise DLM panels inside the movable region
        span_pos_lst = np.unique(y)

        # Area of DLM panels inside movable region
        movable_panel_area = DLM_panel_area[panel_idx]

        # Dictionary to store the different hinge moments inside the movable regions
        movable_load_df = pd.DataFrame()

        span_load_lst = []
        span_mov_load_lst = []
        hinge_moment_lst = []
        hinge_moment_mov_lst = []

        for span_pos in span_pos_lst:
            # Determine the index of the common spanwise positions of the DLM panels inside the movable region
            idx = np.where(y == span_pos)

            if not arbit_wing:
                # Determine LE postion (x) at the spanwise position (y)
                LE_pos = func(span_pos, a_LE, b_LE)
            elif arbit_wing:
                # Determine LE position (x) at the spanwise position (y)
                # Do a linear interpolation between the two closest DLM points
                # LE
                LE_array_y = np.asarray(LE_DLM[:, 1])
                LE_array_x = np.asarray(LE_DLM[:, 0])
                diff = LE_array_y - span_pos
                mdx = (np.abs(diff)).argmin()
                # mask min value in diff
                mask = np.ones_like(diff, dtype=bool)
                mask[mdx] = False
                diff2 = diff[mask]
                mdx2 = (np.abs(diff2)).argmin()

                min_val_1 = LE_array_y[mdx]
                min_val_2 = LE_array_y[mask][mdx2]

                # Determine chordwise (x) values corresponding to min values
                min_val_1_x = LE_array_x[mdx]
                min_val_2_x = LE_array_x[mask][mdx2]

                # Sort min values
                min_vals = np.array([min_val_1, min_val_2])
                min_vals_x = np.array([min_val_1_x, min_val_2_x])
                sort_idx = np.argsort(min_vals)

                # Sorted min values used for linear interpolation for determination of chordwise position
                min_vals_y_LE = min_vals[sort_idx]
                min_vals_x_LE = min_vals_x[sort_idx]

                # Determine chordwise position
                LE_pos = np.interp(span_pos, min_vals_y_LE, min_vals_x_LE)

            # List containing the information at each time step
            span_load_lst_time = []
            span_mov_load_lst_time = []
            hinge_moment_lst_time = []
            hinge_moment_mov_lst_time = []

            for time_idx in range(Pk_aero.shape[0]):
                # Start at 0, as the first time step (0) is the initial condition where we only apply flap deflection
                # Extract the forces inside the movable regions at each time step

                # make sure the extracted forces are absolute values, as the forces can be negative

                # Total aerodynamic forces
                fz = Pk_aero[time_idx][set_k_2][panel_idx]
                fz = np.abs(fz)

                # Aerodynamic forces due to downwash application
                fz_mov = Pk_wj[time_idx][set_k_2][panel_idx]
                fz_mov = np.abs(fz_mov)

                # Load (summed chordwise) at each spanwise position of the movable (i.e., at each spanwise DLM panel)
                span_load_time = np.sum(fz[idx])
                span_mov_load_time = np.sum(fz_mov[idx])

                span_load_lst_time.append(span_load_time)
                span_mov_load_lst_time.append(span_mov_load_time)

                hinge_moment = 0
                hinge_moment_mov = 0
                for kdx, moment_arm in enumerate(x[idx]):
                    hinge_moment_arm_single_x = moment_arm - LE_pos
                    hinge_moment_single = hinge_moment_arm_single_x*fz[idx][kdx]

                    # Optional per-area normalisation (disabled): divide by movable_panel_area[idx][kdx]
                    hinge_moment += hinge_moment_single

                    hinge_moment_arm_single_x_mov = moment_arm - LE_pos
                    hinge_moment_single_mov = hinge_moment_arm_single_x_mov*fz_mov[idx][kdx]
                    # Optional per-area normalisation (disabled): divide by movable_panel_area[idx][kdx]

                    hinge_moment_mov += hinge_moment_single_mov

                # Save the hinge moment at each spanwise position of the movable (i.e., at each spanwise DLM panel) at each time step
                hinge_moment_lst_time.append(hinge_moment)
                hinge_moment_mov_lst_time.append(hinge_moment_mov)

            # Determine max hinge moment at each spanwise position of the movable (ignoring nan values)
            # This is necessary, as the hinge moments are time dependent and we want to minimise the hinge moment
            hinge_moment_all_max = np.nanmax(hinge_moment_lst_time)
            hinge_moment_mov_max = np.nanmax(hinge_moment_mov_lst_time)

            span_load_lst_all_max = np.nanmax(span_load_lst_time)
            span_mov_load_lst_all_max = np.nanmax(span_mov_load_lst_time)

            # Append the max hinge moment to the list
            hinge_moment_lst.append(hinge_moment_all_max)
            hinge_moment_mov_lst.append(hinge_moment_mov_max)

            span_load_lst.append(span_load_lst_all_max)
            span_mov_load_lst.append(span_mov_load_lst_all_max)

        # Store information in the dataframe
        # Spanwise position of each DLM panel inside the movable region
        movable_load_df['Span_pos'] = np.array(span_pos_lst)
        # Load (summed chordwise) at each spanwise position of the movable (i.e., at each spanwise DLM panel)
        # Due to Pk_aero
        movable_load_df['Total_aero_load'] = np.array(span_load_lst)
        # Due to Pk_wj
        movable_load_df['Total_movable_load'] = np.array(span_mov_load_lst)

        # Hinge moment at each spanwise position of the movable (i.e., at each spanwise DLM panel)
        # Due to Pk_aero
        movable_load_df['spanwise_hinge_moment'] = np.array(hinge_moment_lst)
        # Due to Pk_wj
        movable_load_df['spanwise_hinge_moment_mov'] = np.array(hinge_moment_mov_lst)

        # Units of load are N, units of moment are Nm, units of moment arm are m

        # Dictionary to store the different hinge moments inside the movable regions
        movable_forces[key] = movable_load_df

    ## Determine the hinge moment acting at symmetric DLM positions
    hinge_moment_similar_span_lst_1 = []
    hinge_moment_similar_span_mov_lst_1 = []
    pos_lst = []
    hinge_moment_max_lst = []
    hinge_moment_mov_max_lst = []

    hinge_moment_df = pd.DataFrame()

    keys = movable_regions.keys()
    keys = [*keys][:-2]

    # Determine the number of keys
    len_keys = len(keys)
    # Because we have a regions on the left and right wing (which are symmetric in their spanwise positions and chordwise positions) --> Loads are the same for any overlapping regions
    # Hence, we need to determine the hinge moments at each of the spanwise positions of the movable region for both regions
    calc_for_regions = int(len_keys)
    if calc_for_regions == 2:
        calc_for_regions_lst = np.array([0, 1])
    elif calc_for_regions == 4:
        # order of regions: left wing, right wing, left wing, right wing
        calc_for_regions_lst = np.array([0, 1])
    elif calc_for_regions == 6:
        # order of regions: inboard left wing, inboard right wing, outboard left wing, outboard right wing, outboard left wing, outboard right wing
        calc_for_regions_lst = np.array([2, 0, 1, 3])

    elif calc_for_regions == 12:
        # Prandtl-plane. Calculate for the four regions (front wing left, front wing right, rear wing left, rear wing right)
        calc_for_regions_lst = np.array([0, 1, 2, 3])
    # NOTE (cleanup): any other number of regions leaves calc_for_regions_lst undefined -> NameError below.

    for kdx in calc_for_regions_lst:
        key = 'Region_'+str(kdx)

        # We always have n*2 regions, as we have a region on the left and right wing (which are symmetric in their spanwise positions and chordwise positions) --> Loads are the same for any overlapping regions
        # Hence, we need to determine the hinge moments at each of the spanwise positions of the movable region for both regions

        n_round = 1 # Round to 1 decimal place to make sure the spanwise positions are the same for both regions. This is necessary for comparison
        # This however, requires a panel span which is large enough. Using the CAERO1 card determination with a panel AR >= 4 is recommended

        span_pos_reg = np.round(movable_forces[key]['Span_pos'].to_numpy(), n_round)

        # Start assigning the hinge moments to the same spanwise positions

        # Determine the index of the spanwise positions that are common to both regions
        for idx, span_pos in enumerate(span_pos_reg):

            # Hinge moment due to Pk_aero
            hinge_moment_1 = movable_forces[key]['spanwise_hinge_moment'][idx]

            # Hinge moment due to Pk_wj
            hinge_moment_mov_1 = movable_forces[key]['spanwise_hinge_moment_mov'][idx]

            # Determine max hinge moment (ignoring nan values)
            hinge_moment_max_mov = np.nanmax([hinge_moment_mov_1]) # Using Pk_wj (downwash application)
            hinge_moment_max = np.nanmax([hinge_moment_1]) # Using Pk_aero (total aerodynamic force)
            if np.isnan(hinge_moment_max):
                hinge_moment_max = 0
            if np.isnan(hinge_moment_max_mov):
                hinge_moment_max_mov = 0

            # Append moments to list
            hinge_moment_max_lst.append(hinge_moment_max)
            hinge_moment_mov_max_lst.append(hinge_moment_max_mov)

            hinge_moment_similar_span_lst_1.append(hinge_moment_1)

            hinge_moment_similar_span_mov_lst_1.append(hinge_moment_mov_1)

            pos_lst.append(span_pos)

    # Add lists to dataframe. Dataframe contains the hinge moments at symmetric spanwise positions and determines the max hinge moment at each spanwise position
    hinge_moment_df['Span_pos'] = pos_lst
    hinge_moment_df['Hinge_moment_1'] = hinge_moment_similar_span_lst_1
    hinge_moment_df['Hinge_moment_mov_1'] = hinge_moment_similar_span_mov_lst_1
    hinge_moment_df['Hinge_moment_max'] = hinge_moment_max_lst
    hinge_moment_df['Hinge_moment_mov_max'] = hinge_moment_mov_max_lst

    # Sort dataframe based on spanwise position. Sorting from tip to root
    hinge_moment_df = hinge_moment_df.sort_values(by=['Span_pos'], ignore_index=True, ascending=True)

    return hinge_moment_df

def determine_hinge_moment_V2(Pk_aero, Pk_wj, model_props, movable_regions):
    """Compute strip-wise hinge moments with the movable TE as hinge line.

    Same as ``determine_hinge_moment`` but the moment arm is |x_k - x_TE(y)|.

    Parameters
    ----------
    Pk_aero : ndarray (n_time, 6 * n_panels)
        Total aerodynamic panel forces per time step (one row for a steady case).
    Pk_wj : ndarray (n_time, 6 * n_panels)
        Panel forces due to the movable downwash only.
    model_props : dict
        Model data: 'downwash_point_j_x/y/z' (collocation point coordinates), 'set_k_0/1/2'
        (force DOF indices of the aero grid), 'DLM_panel_area', 'arbit_wing' (bool).
    movable_regions : dict
        Per region key 'Region_<n>': 'movable_panel_idx_lst' and either corner points
        'P1'..'P4' or polylines 'LE_DLM'/'TE_DLM'; the last two entries of the dict are not regions.

    Returns
    -------
    hinge_moment_df : pandas.DataFrame
        One row per strip of the reported regions, sorted by 'Span_pos', with the per-strip
        moment due to Pk_aero and Pk_wj (columns ending in '_1' and '_mov_1') and their
        NaN-cleaned maxima (columns ending in '_max' and '_mov_max') [Nm].
    """

    downwash_point_j_x = model_props['downwash_point_j_x']
    downwash_point_j_y = model_props['downwash_point_j_y']
    downwash_point_j_z = model_props['downwash_point_j_z']

    set_k_0 = model_props['set_k_0']
    set_k_1 = model_props['set_k_1']
    set_k_2 = model_props['set_k_2']

    DLM_panel_area = model_props['DLM_panel_area']

    arbit_wing = model_props['arbit_wing']

    ## Calculate movable forces
    movable_forces = {}
    # Extract the forces inside the movable regions

    keys = movable_regions.keys()
    keys = [*keys][:-2]
    for key in keys:
        panel_idx = movable_regions[key]['movable_panel_idx_lst']

        # Extract the boundaries of the movable region
        if not arbit_wing:
            P1 = movable_regions[key]['P1']
            P2 = movable_regions[key]['P2']
            P3 = movable_regions[key]['P3']
            P4 = movable_regions[key]['P4']

            # Get linear function for LE and TE
            LE_coefficients = get_linear_coef(P1, P4)
            TE_coefficients = get_linear_coef(P2, P3)

            a_LE = LE_coefficients[0]
            b_LE = LE_coefficients[1]

            a_TE = TE_coefficients[0]
            b_TE = TE_coefficients[1]

        elif arbit_wing:
            LE_DLM = movable_regions[key]['LE_DLM']
            TE_DLM = movable_regions[key]['TE_DLM']

        # coordinates of the downwash collocation points
        x = downwash_point_j_x[panel_idx]
        y = downwash_point_j_y[panel_idx]
        z = downwash_point_j_z[panel_idx]

        # Determine the number of spanwise DLM panels inside the movable region
        span_pos_lst = np.unique(y)

        # Area of DLM panels inside movable region
        movable_panel_area = DLM_panel_area[panel_idx]

        # Dictionary to store the different hinge moments inside the movable regions
        movable_load_df = pd.DataFrame()

        span_load_lst = []
        span_mov_load_lst = []
        hinge_moment_lst = []
        hinge_moment_mov_lst = []

        for span_pos in span_pos_lst:
            # Determine the index of the common spanwise positions of the DLM panels inside the movable region
            idx = np.where(y == span_pos)

            if not arbit_wing:
                # Determine LE postion (x) at the spanwise position (y)
                LE_pos = func(span_pos, a_LE, b_LE)
                # Determine TE position (x) at the spanwise position (y)
                TE_pos = func(span_pos, a_TE, b_TE)
            elif arbit_wing:
                # Determine LE position (x) at the spanwise position (y)
                # Do a linear interpolation between the two closest DLM points
                # LE
                LE_array_y = np.asarray(LE_DLM[:, 1])
                LE_array_x = np.asarray(LE_DLM[:, 0])
                diff = LE_array_y - span_pos
                mdx = (np.abs(diff)).argmin()
                # mask min value in diff
                mask = np.ones_like(diff, dtype=bool)
                mask[mdx] = False
                diff2 = diff[mask]
                mdx2 = (np.abs(diff2)).argmin()

                min_val_1 = LE_array_y[mdx]
                min_val_2 = LE_array_y[mask][mdx2]

                # Determine chordwise (x) values corresponding to min values
                min_val_1_x = LE_array_x[mdx]
                min_val_2_x = LE_array_x[mask][mdx2]

                # Sort min values
                min_vals = np.array([min_val_1, min_val_2])
                min_vals_x = np.array([min_val_1_x, min_val_2_x])
                sort_idx = np.argsort(min_vals)

                # Sorted min values used for linear interpolation for determination of chordwise position
                min_vals_y_LE = min_vals[sort_idx]
                min_vals_x_LE = min_vals_x[sort_idx]

                # Determine chordwise position
                LE_pos = np.interp(span_pos, min_vals_y_LE, min_vals_x_LE)

                # TE
                TE_array_y = np.asarray(TE_DLM[:, 1])
                TE_array_x = np.asarray(TE_DLM[:, 0])
                diff_TE = TE_array_y - span_pos
                mdx_TE = (np.abs(diff_TE)).argmin()
                # mask min value in diff_TE
                mask_TE = np.ones_like(diff_TE, dtype=bool)
                mask_TE[mdx_TE] = False
                diff2_TE = diff_TE[mask_TE]
                mdx2_TE = (np.abs(diff2_TE)).argmin()

                min_val_1_TE = TE_array_y[mdx_TE]
                min_val_2_TE = TE_array_y[mask_TE][mdx2_TE]

                # Determine chordwise (x) values corresponding to min values
                min_val_1_x_TE = TE_array_x[mdx_TE]
                min_val_2_x_TE = TE_array_x[mask_TE][mdx2_TE]

                # Sort min values
                min_vals_TE = np.array([min_val_1_TE, min_val_2_TE])
                min_vals_x_TE = np.array([min_val_1_x_TE, min_val_2_x_TE])
                sort_idx_TE = np.argsort(min_vals_TE)

                # Sorted min values used for linear interpolation for determination of chordwise position
                min_vals_y_TE = min_vals_TE[sort_idx_TE]
                min_vals_x_TE = min_vals_x_TE[sort_idx_TE]

                # Determine chordwise position
                TE_pos = np.interp(span_pos, min_vals_y_TE, min_vals_x_TE)

            # List containing the information at each time step
            span_load_lst_time = []
            span_mov_load_lst_time = []
            hinge_moment_lst_time = []
            hinge_moment_mov_lst_time = []

            for time_idx in range(Pk_aero.shape[0]):
                # Start at 0, as the first time step (0) is the initial condition where we only apply flap deflection
                # Extract the forces inside the movable regions at each time step

                # make sure the extracted forces are absolute values, as the forces can be negative

                # Total aerodynamic forces
                fz = Pk_aero[time_idx][set_k_2][panel_idx]
                fz = np.abs(fz)

                # Aerodynamic forces due to downwash application
                fz_mov = Pk_wj[time_idx][set_k_2][panel_idx]
                fz_mov = np.abs(fz_mov)

                # Load (summed chordwise) at each spanwise position of the movable (i.e., at each spanwise DLM panel)
                span_load_time = np.sum(fz[idx])
                span_mov_load_time = np.sum(fz_mov[idx])

                span_load_lst_time.append(span_load_time)
                span_mov_load_lst_time.append(span_mov_load_time)

                hinge_moment = 0
                hinge_moment_mov = 0
                for kdx, moment_arm in enumerate(x[idx]):
                    hinge_moment_arm_single_x = np.abs(moment_arm - TE_pos) # abs needed to have a positive moment arm
                    hinge_moment_single = hinge_moment_arm_single_x*fz[idx][kdx]

                    # Optional per-area normalisation (disabled): divide by movable_panel_area[idx][kdx]
                    hinge_moment += hinge_moment_single

                    hinge_moment_arm_single_x_mov = np.abs(moment_arm - TE_pos) # abs needed to have a positive moment arm
                    hinge_moment_single_mov = hinge_moment_arm_single_x_mov*fz_mov[idx][kdx]
                    # Optional per-area normalisation (disabled): divide by movable_panel_area[idx][kdx]

                    hinge_moment_mov += hinge_moment_single_mov

                # Save the hinge moment at each spanwise position of the movable (i.e., at each spanwise DLM panel) at each time step
                hinge_moment_lst_time.append(hinge_moment)
                hinge_moment_mov_lst_time.append(hinge_moment_mov)

            # Determine max hinge moment at each spanwise position of the movable (ignoring nan values)
            # This is necessary, as the hinge moments are time dependent and we want to minimise the hinge moment
            hinge_moment_all_max = np.nanmax(hinge_moment_lst_time)
            hinge_moment_mov_max = np.nanmax(hinge_moment_mov_lst_time)

            span_load_lst_all_max = np.nanmax(span_load_lst_time)
            span_mov_load_lst_all_max = np.nanmax(span_mov_load_lst_time)

            # Append the max hinge moment to the list
            hinge_moment_lst.append(hinge_moment_all_max)
            hinge_moment_mov_lst.append(hinge_moment_mov_max)

            span_load_lst.append(span_load_lst_all_max)
            span_mov_load_lst.append(span_mov_load_lst_all_max)

        # Store information in the dataframe
        # Spanwise position of each DLM panel inside the movable region
        movable_load_df['Span_pos'] = np.array(span_pos_lst)
        # Load (summed chordwise) at each spanwise position of the movable (i.e., at each spanwise DLM panel)
        # Due to Pk_aero
        movable_load_df['Total_aero_load'] = np.array(span_load_lst)
        # Due to Pk_wj
        movable_load_df['Total_movable_load'] = np.array(span_mov_load_lst)

        # Hinge moment at each spanwise position of the movable (i.e., at each spanwise DLM panel)
        # Due to Pk_aero
        movable_load_df['spanwise_hinge_moment'] = np.array(hinge_moment_lst)
        # Due to Pk_wj
        movable_load_df['spanwise_hinge_moment_mov'] = np.array(hinge_moment_mov_lst)

        # Units of load are N, units of moment are Nm, units of moment arm are m

        # Dictionary to store the different hinge moments inside the movable regions
        movable_forces[key] = movable_load_df

    ## Determine the hinge moment acting at symmetric DLM positions
    hinge_moment_similar_span_lst_1 = []
    hinge_moment_similar_span_mov_lst_1 = []
    pos_lst = []
    hinge_moment_max_lst = []
    hinge_moment_mov_max_lst = []

    hinge_moment_df = pd.DataFrame()

    keys = movable_regions.keys()
    keys = [*keys][:-2]

    # Determine the number of keys
    len_keys = len(keys)
    # Because we have a regions on the left and right wing (which are symmetric in their spanwise positions and chordwise positions) --> Loads are the same for any overlapping regions
    # Hence, we need to determine the hinge moments at each of the spanwise positions of the movable region for both regions
    calc_for_regions = int(len_keys)
    if calc_for_regions == 2:
        calc_for_regions_lst = np.array([0, 1])
    elif calc_for_regions == 4:
        # order of regions: left wing, right wing, left wing, right wing
        calc_for_regions_lst = np.array([0, 1])
    elif calc_for_regions == 6:
        # order of regions: inboard left wing, inboard right wing, outboard left wing, outboard right wing, outboard left wing, outboard right wing
        calc_for_regions_lst = np.array([2, 0, 1, 3])

    elif calc_for_regions == 12:
        # Prandtl-plane. Calculate for the four regions (front wing left, front wing right, rear wing left, rear wing right)
        calc_for_regions_lst = np.array([0, 1, 2, 3])
    # NOTE (cleanup): any other number of regions leaves calc_for_regions_lst undefined -> NameError below.

    for kdx in calc_for_regions_lst:
        key = 'Region_'+str(kdx)

        # We always have n*2 regions, as we have a region on the left and right wing (which are symmetric in their spanwise positions and chordwise positions) --> Loads are the same for any overlapping regions
        # Hence, we need to determine the hinge moments at each of the spanwise positions of the movable region for both regions

        n_round = 1 # Round to 1 decimal place to make sure the spanwise positions are the same for both regions. This is necessary for comparison
        # This however, requires a panel span which is large enough. Using the CAERO1 card determination with a panel AR >= 4 is recommended

        span_pos_reg = np.round(movable_forces[key]['Span_pos'].to_numpy(), n_round)

        # Start assigning the hinge moments to the same spanwise positions

        # Determine the index of the spanwise positions that are common to both regions
        for idx, span_pos in enumerate(span_pos_reg):

            # Hinge moment due to Pk_aero
            hinge_moment_1 = movable_forces[key]['spanwise_hinge_moment'][idx]

            # Hinge moment due to Pk_wj
            hinge_moment_mov_1 = movable_forces[key]['spanwise_hinge_moment_mov'][idx]

            # Determine max hinge moment (ignoring nan values)
            hinge_moment_max_mov = np.nanmax([hinge_moment_mov_1]) # Using Pk_wj (downwash application)
            hinge_moment_max = np.nanmax([hinge_moment_1]) # Using Pk_aero (total aerodynamic force)
            if np.isnan(hinge_moment_max):
                hinge_moment_max = 0
            if np.isnan(hinge_moment_max_mov):
                hinge_moment_max_mov = 0

            # Append moments to list
            hinge_moment_max_lst.append(hinge_moment_max)
            hinge_moment_mov_max_lst.append(hinge_moment_max_mov)

            hinge_moment_similar_span_lst_1.append(hinge_moment_1)

            hinge_moment_similar_span_mov_lst_1.append(hinge_moment_mov_1)

            pos_lst.append(span_pos)

    # Add lists to dataframe. Dataframe contains the hinge moments at symmetric spanwise positions and determines the max hinge moment at each spanwise position
    hinge_moment_df['Span_pos'] = pos_lst
    hinge_moment_df['Hinge_moment_1'] = hinge_moment_similar_span_lst_1
    hinge_moment_df['Hinge_moment_mov_1'] = hinge_moment_similar_span_mov_lst_1
    hinge_moment_df['Hinge_moment_max'] = hinge_moment_max_lst
    hinge_moment_df['Hinge_moment_mov_max'] = hinge_moment_mov_max_lst

    # Sort dataframe based on spanwise position. Sorting from tip to root
    hinge_moment_df = hinge_moment_df.sort_values(by=['Span_pos'], ignore_index=True, ascending=True)

    return hinge_moment_df

def determine_hinge_moment_prandtl(Pk_aero, Pk_wj, model_props, movable_regions):
    """Compute strip-wise hinge moments (LE hinge line) for Prandtl-plane models.

    Always reports regions 0-3 (front left/right, rear left/right), or only 0-1 when
    ``model_props.get('front_wing_only')`` is True.

    Parameters
    ----------
    Pk_aero : ndarray (n_time, 6 * n_panels)
        Total aerodynamic panel forces per time step (one row for a steady case).
    Pk_wj : ndarray (n_time, 6 * n_panels)
        Panel forces due to the movable downwash only.
    model_props : dict
        Model data: 'downwash_point_j_x/y/z' (collocation point coordinates), 'set_k_0/1/2'
        (force DOF indices of the aero grid), 'DLM_panel_area', 'arbit_wing' (bool), optional 'front_wing_only'.
    movable_regions : dict
        Per region key 'Region_<n>': 'movable_panel_idx_lst' and either corner points
        'P1'..'P4' or polylines 'LE_DLM'; the last two entries of the dict are not regions.

    Returns
    -------
    hinge_moment_df : pandas.DataFrame
        One row per strip of the reported regions, sorted by 'Span_pos', with the per-strip
        moment due to Pk_aero and Pk_wj (columns ending in '_1' and '_mov_1') and their
        NaN-cleaned maxima (columns ending in '_max' and '_mov_max') [Nm].
    """

    downwash_point_j_x = model_props['downwash_point_j_x']
    downwash_point_j_y = model_props['downwash_point_j_y']
    downwash_point_j_z = model_props['downwash_point_j_z']

    set_k_0 = model_props['set_k_0']
    set_k_1 = model_props['set_k_1']
    set_k_2 = model_props['set_k_2']

    DLM_panel_area = model_props['DLM_panel_area']

    arbit_wing = model_props['arbit_wing']

    ## Calculate movable forces
    movable_forces = {}
    # Extract the forces inside the movable regions

    keys = movable_regions.keys()
    keys = [*keys][:-2]
    for key in keys:
        panel_idx = movable_regions[key]['movable_panel_idx_lst']

        # Extract the boundaries of the movable region
        if not arbit_wing:
            P1 = movable_regions[key]['P1']
            P2 = movable_regions[key]['P2']
            P3 = movable_regions[key]['P3']
            P4 = movable_regions[key]['P4']

            # Get linear function for LE and TE
            LE_coefficients = get_linear_coef(P1, P4)

            a_LE = LE_coefficients[0]
            b_LE = LE_coefficients[1]

        elif arbit_wing:
            LE_DLM = movable_regions[key]['LE_DLM']

        # coordinates of the downwash collocation points
        x = downwash_point_j_x[panel_idx]
        y = downwash_point_j_y[panel_idx]
        z = downwash_point_j_z[panel_idx]

        # Determine the number of spanwise DLM panels inside the movable region
        span_pos_lst = np.unique(y)

        # Area of DLM panels inside movable region
        movable_panel_area = DLM_panel_area[panel_idx]

        # Dictionary to store the different hinge moments inside the movable regions
        movable_load_df = pd.DataFrame()

        span_load_lst = []
        span_mov_load_lst = []
        hinge_moment_lst = []
        hinge_moment_mov_lst = []

        for span_pos in span_pos_lst:
            # Determine the index of the common spanwise positions of the DLM panels inside the movable region
            idx = np.where(y == span_pos)

            if not arbit_wing:
                # Determine LE postion (x) at the spanwise position (y)
                LE_pos = func(span_pos, a_LE, b_LE)
            elif arbit_wing:
                # Determine LE position (x) at the spanwise position (y)
                # Do a linear interpolation between the two closest DLM points
                # LE
                LE_array_y = np.asarray(LE_DLM[:, 1])
                LE_array_x = np.asarray(LE_DLM[:, 0])
                diff = LE_array_y - span_pos
                mdx = (np.abs(diff)).argmin()
                # mask min value in diff
                mask = np.ones_like(diff, dtype=bool)
                mask[mdx] = False
                diff2 = diff[mask]
                mdx2 = (np.abs(diff2)).argmin()

                min_val_1 = LE_array_y[mdx]
                min_val_2 = LE_array_y[mask][mdx2]

                # Determine chordwise (x) values corresponding to min values
                min_val_1_x = LE_array_x[mdx]
                min_val_2_x = LE_array_x[mask][mdx2]

                # Sort min values
                min_vals = np.array([min_val_1, min_val_2])
                min_vals_x = np.array([min_val_1_x, min_val_2_x])
                sort_idx = np.argsort(min_vals)

                # Sorted min values used for linear interpolation for determination of chordwise position
                min_vals_y_LE = min_vals[sort_idx]
                min_vals_x_LE = min_vals_x[sort_idx]

                # Determine chordwise position
                LE_pos = np.interp(span_pos, min_vals_y_LE, min_vals_x_LE)

            # List containing the information at each time step
            span_load_lst_time = []
            span_mov_load_lst_time = []
            hinge_moment_lst_time = []
            hinge_moment_mov_lst_time = []

            for time_idx in range(Pk_aero.shape[0]):
                # Start at 0, as the first time step (0) is the initial condition where we only apply flap deflection
                # Extract the forces inside the movable regions at each time step

                # make sure the extracted forces are absolute values, as the forces can be negative

                # Total aerodynamic forces
                fz = Pk_aero[time_idx][set_k_2][panel_idx]
                fz = np.abs(fz)

                # Aerodynamic forces due to downwash application
                fz_mov = Pk_wj[time_idx][set_k_2][panel_idx]
                fz_mov = np.abs(fz_mov)

                # Load (summed chordwise) at each spanwise position of the movable (i.e., at each spanwise DLM panel)
                span_load_time = np.sum(fz[idx])
                span_mov_load_time = np.sum(fz_mov[idx])

                span_load_lst_time.append(span_load_time)
                span_mov_load_lst_time.append(span_mov_load_time)

                hinge_moment = 0
                hinge_moment_mov = 0
                for kdx, moment_arm in enumerate(x[idx]):
                    hinge_moment_arm_single_x = moment_arm - LE_pos
                    hinge_moment_single = hinge_moment_arm_single_x*fz[idx][kdx]

                    # Optional per-area normalisation (disabled): divide by movable_panel_area[idx][kdx]
                    hinge_moment += hinge_moment_single

                    hinge_moment_arm_single_x_mov = moment_arm - LE_pos
                    hinge_moment_single_mov = hinge_moment_arm_single_x_mov*fz_mov[idx][kdx]
                    # Optional per-area normalisation (disabled): divide by movable_panel_area[idx][kdx]

                    hinge_moment_mov += hinge_moment_single_mov

                # Save the hinge moment at each spanwise position of the movable (i.e., at each spanwise DLM panel) at each time step
                hinge_moment_lst_time.append(hinge_moment)
                hinge_moment_mov_lst_time.append(hinge_moment_mov)

            # Determine max hinge moment at each spanwise position of the movable (ignoring nan values)
            # This is necessary, as the hinge moments are time dependent and we want to minimise the hinge moment
            hinge_moment_all_max = np.nanmax(hinge_moment_lst_time)
            hinge_moment_mov_max = np.nanmax(hinge_moment_mov_lst_time)

            span_load_lst_all_max = np.nanmax(span_load_lst_time)
            span_mov_load_lst_all_max = np.nanmax(span_mov_load_lst_time)

            # Append the max hinge moment to the list
            hinge_moment_lst.append(hinge_moment_all_max)
            hinge_moment_mov_lst.append(hinge_moment_mov_max)

            span_load_lst.append(span_load_lst_all_max)
            span_mov_load_lst.append(span_mov_load_lst_all_max)

        # Store information in the dataframe
        # Spanwise position of each DLM panel inside the movable region
        movable_load_df['Span_pos'] = np.array(span_pos_lst)
        # Load (summed chordwise) at each spanwise position of the movable (i.e., at each spanwise DLM panel)
        # Due to Pk_aero
        movable_load_df['Total_aero_load'] = np.array(span_load_lst)
        # Due to Pk_wj
        movable_load_df['Total_movable_load'] = np.array(span_mov_load_lst)

        # Hinge moment at each spanwise position of the movable (i.e., at each spanwise DLM panel)
        # Due to Pk_aero
        movable_load_df['spanwise_hinge_moment'] = np.array(hinge_moment_lst)
        # Due to Pk_wj
        movable_load_df['spanwise_hinge_moment_mov'] = np.array(hinge_moment_mov_lst)

        # Units of load are N, units of moment are Nm, units of moment arm are m

        # Dictionary to store the different hinge moments inside the movable regions
        movable_forces[key] = movable_load_df

    ## Determine the hinge moment acting at symmetric DLM positions
    hinge_moment_similar_span_lst_1 = []
    hinge_moment_similar_span_mov_lst_1 = []
    pos_lst = []
    hinge_moment_max_lst = []
    hinge_moment_mov_max_lst = []

    hinge_moment_df = pd.DataFrame()

    keys = movable_regions.keys()
    keys = [*keys][:-2]

    # # Determine the number of keys
    # # Because we have a regions on the left and right wing (which are symmetric in their spanwise positions and
    # # Hence, we need to determine the hinge moments at each of the spanwise positions of the movable region for both regions

    # Prandtl-plane. Calculate for the four regions (front wing left, front wing right, rear wing left, rear wing right)
    try:
        front_wing_only = model_props['front_wing_only']
    except Exception:
        front_wing_only = False

    if front_wing_only:
        calc_for_regions_lst = np.array([0, 1])
    else:
        # Prandtl-plane. Calculate for the four regions (front wing left, front wing right, rear wing left, rear wing right)
        calc_for_regions_lst = np.array([0, 1, 2, 3])

    for kdx in calc_for_regions_lst:
        key = 'Region_'+str(kdx)

        # We always have n*2 regions, as we have a region on the left and right wing (which are symmetric in their spanwise positions and chordwise positions) --> Loads are the same for any overlapping regions
        # Hence, we need to determine the hinge moments at each of the spanwise positions of the movable region for both regions

        n_round = 1 # Round to 1 decimal place to make sure the spanwise positions are the same for both regions. This is necessary for comparison
        # This however, requires a panel span which is large enough. Using the CAERO1 card determination with a panel AR >= 4 is recommended

        span_pos_reg = np.round(movable_forces[key]['Span_pos'].to_numpy(), n_round)

        # Start assigning the hinge moments to the same spanwise positions

        # Determine the index of the spanwise positions that are common to both regions
        for idx, span_pos in enumerate(span_pos_reg):

            # Hinge moment due to Pk_aero
            hinge_moment_1 = movable_forces[key]['spanwise_hinge_moment'][idx]

            # Hinge moment due to Pk_wj
            hinge_moment_mov_1 = movable_forces[key]['spanwise_hinge_moment_mov'][idx]

            # Determine max hinge moment (ignoring nan values)
            hinge_moment_max_mov = np.nanmax([hinge_moment_mov_1]) # Using Pk_wj (downwash application)
            hinge_moment_max = np.nanmax([hinge_moment_1]) # Using Pk_aero (total aerodynamic force)
            if np.isnan(hinge_moment_max):
                hinge_moment_max = 0
            if np.isnan(hinge_moment_max_mov):
                hinge_moment_max_mov = 0

            # Append moments to list
            hinge_moment_max_lst.append(hinge_moment_max)
            hinge_moment_mov_max_lst.append(hinge_moment_max_mov)

            hinge_moment_similar_span_lst_1.append(hinge_moment_1)

            hinge_moment_similar_span_mov_lst_1.append(hinge_moment_mov_1)

            pos_lst.append(span_pos)

    # Add lists to dataframe. Dataframe contains the hinge moments at symmetric spanwise positions and determines the max hinge moment at each spanwise position
    hinge_moment_df['Span_pos'] = pos_lst
    hinge_moment_df['Hinge_moment_1'] = hinge_moment_similar_span_lst_1
    hinge_moment_df['Hinge_moment_mov_1'] = hinge_moment_similar_span_mov_lst_1
    hinge_moment_df['Hinge_moment_max'] = hinge_moment_max_lst
    hinge_moment_df['Hinge_moment_mov_max'] = hinge_moment_mov_max_lst

    # Sort dataframe based on spanwise position. Sorting from tip to root
    hinge_moment_df = hinge_moment_df.sort_values(by=['Span_pos'], ignore_index=True, ascending=True)

    return hinge_moment_df
