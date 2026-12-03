#
# Created on Wed Apr 10 2024
#
# Copyright (c) 2024 Aerospace Structures and Materials, TU Delft Aerospace Engineering
# Created by Stefan de Boer
# Group De Breuker
#


"""
In this file the downwash of the movable regions is applied to the DLM mesh, scaled by solver inputs.

Version 5 of the movable parameterisation (successor of ``Movable_parameterisation_V4.py``).
As in V4, the downwash of each movable region in ``self.trimcase['movable_regions']`` is either
constant over the region (``rigid == True``, value of the first control point) or a B-spline
surface between the region's LE/TE lines mapped onto the region's DLM panels
(``Create_B_spline_V2.Bspline_Surface_on_DLM_mesh``).

What V5 changes/adds with respect to V4:

* The control-point values stored in ``movable_regions`` are now *fractions* (between -1 and 1)
  that are multiplied by a scalar downwash amplitude supplied by the solver/optimiser
  (``aileron_downwash``, ``flap_downwash``, ``elevator_downwash``). This allows the shape (design
  variables) and the deflection magnitude (trim/control variable) to be separated.
* Separate downwash vectors are returned per movable type (aileron-like, flap-like, elevator-like)
  instead of a single ``wj``, together with the scaled control-point values of selected regions
  (used for plotting / hinge-moment and post-processing).
* ``create_downwash_surface`` handles both ailerons and flaps (V4 had a separate
  ``create_downwash_surface_HLDs``); ``create_downwash_surface_prandtl`` is a new variant for a
  PrandtlPlane (box-wing) configuration with front and rear wings and roll/flap/elevator regions.
* ``fill_movable_regions`` of V4 is not present.

Region types are recognised from the region's 'symmetric' label (substring test).
"""


# Packages necessary
import numpy as np

# For B-spline surface
from loadskernel.Movable_Parameterisation.Create_B_spline_V2 import Bspline_Surface_on_DLM_mesh


def create_downwash_surface(self, aileron_downwash, flap_downwash):
    """Compute the aileron-like and flap-like downwash of all movable regions.

    For every movable region (all keys of ``movable_regions`` except the last two):

    * regions whose 'symmetric' label does not contain 'flap'/'flaperon' are treated as
      aileron-like; their control-point fractions are multiplied by ``aileron_downwash`` and the
      result is added to ``wj_aileron``;
    * flap/flaperon regions are multiplied by ``flap_downwash`` and added to ``wj_flap``.

    The scaled control-point values of regions 'Region_0' and 'Region_2' (the left-wing regions
    for the supported orderings [flap, flap, aileron, aileron] or [aileron, aileron, flap, flap])
    are also collected (only for B-spline, i.e. non-rigid, regions).

    Parameters
    ----------
    self : Loads Kernel equation / model object
        Provides ``aerogrid`` (or ``model['aerogrid']``) and ``trimcase`` with 'n_spanwise_panels',
        'n_chordwise_panels' and 'movable_regions' (must contain 'Region_0').
    aileron_downwash : float
        Downwash amplitude applied to the aileron-like regions (from the solver).
    flap_downwash : float
        Downwash amplitude applied to the flap regions (maximum allowed downwash, e.g. 0.55,
        representing a downward deflection).

    Returns
    -------
    wj_aileron : numpy.ndarray (n_aero_panels,)
        Downwash due to the aileron-like regions.
    wj_flap : numpy.ndarray (n_aero_panels,)
        Downwash due to the flap regions.
    flap_control_point_lst : numpy.ndarray (n_cp,)
        Scaled control-point values of the left flap region.
    aileron_control_point_lst : numpy.ndarray (n_cp,)
        Scaled control-point values of the left aileron region.
    """

    # Global model properties
    # Depending on when the downwash surface generation is called, the aerogrid might not be available yet (it is always available in the model)
    try:
        aerogrid = self.aerogrid
    except Exception:
        aerogrid = self.model['aerogrid']

    number_of_panels = np.prod(aerogrid['n'])
    # pre-assign downwash array
    wj_aileron = np.zeros(number_of_panels)
    wj_flap = np.zeros(number_of_panels)

    n_spanwise_panels = self.trimcase['n_spanwise_panels']
    n_chordwise_panels = self.trimcase['n_chordwise_panels']

    n_wing_panels = n_spanwise_panels*n_chordwise_panels # total number of wing panels

    ## Collect all locations of point j (downwash collocation point) in DLM mesh
    # coordinates of point j (point at which downwash is applied on each panel)
    downwash_point_j = aerogrid['offset_j'][:n_wing_panels]

    downwash_point_j_x = downwash_point_j[:, 0]
    downwash_point_j_y = downwash_point_j[:, 1]

    movable_regions = self.trimcase['movable_regions']

    # Loop over all movable regions
    keys = movable_regions.keys()
    keys = [*keys][:-2]

    control_points_region = movable_regions['Region_0']['control_points']

    flap_control_point_lst = np.zeros(len(control_points_region)) # List containing the assigned downwash values to each control point of the flap --> Used to generate the B-spline surface
    aileron_control_point_lst = np.zeros(len(control_points_region)) # List containing the assigned downwash values to each control point of the aileron --> Used to generate the B-spline surface

    for key in keys:
        # Downwash level at all control points
        control_points_region = movable_regions[key]['control_points']
        n_control_points = len(control_points_region)

        n_spanwise_positions = movable_regions[key]['n_spanwise_positions']
        n_chordwise_positions = movable_regions[key]['n_chordwise_positions']

        # Determine if the movable region is not a high-lift device (flap)

        # Aileron like control surface
        if 'flap' not in movable_regions[key]['symmetric'] and 'flaperon_right' not in movable_regions[key]['symmetric'] and 'flaperon_left' not in movable_regions[key]['symmetric'] and 'flaperon' not in movable_regions[key]['symmetric']:
            # If rigid == True, all panels inside the movable region are assigned the same downwash
            if movable_regions[key]['rigid']:
                # Find the panels inside the movable region
                movable_panel_idx_lst = movable_regions[key]['movable_panel_idx_lst']

                # number of panels
                n_panels = len(movable_panel_idx_lst)
                # Create an array with the same downwash level for all panels inside the movable region
                # Apply the aileron downwash to the aileron panels
                grid_z1 = np.array([movable_regions[key][control_points_region[0]]*aileron_downwash]*n_panels)
                # Assign the downwash to the panels inside the movable region
                # Add downwash to the panels inside the movable region, necessary in case we have overlapping regions
                wj_aileron[movable_panel_idx_lst] += grid_z1

            else:
                # Find the panels inside the movable region
                movable_panel_idx_lst = movable_regions[key]['movable_panel_idx_lst']
                # Create control points array of shape (n_spanwise_positions, n_chordwise_positions) which will be used to generate the B-spline surface
                control_points = np.array([[np.nan]*n_chordwise_positions]*n_spanwise_positions)
                i = 0
                for idx in range(n_spanwise_positions):
                    for jdx in range(n_chordwise_positions):
                        # movable_regions[key][control_points_region[i]] is the fraction of the aileron downwash level at the control point, and varies between -1 and 1. It
                        #  is multiplied by the aileron downwash level to get the downwash level at the control point.
                        # The aileron downwash level is multiplied by the fraction of the aileron downwash level at the control point
                        # The aileron_downwash is a value coming from the solver
                        control_points[idx, jdx] = movable_regions[key][control_points_region[i]]*aileron_downwash

                        if key in ['Region_0', 'Region_2']: # Only for the aileron regions on the left wing. When no flap, this is key == 'Region_0' and if we have a flap, this is'Region_2'
                            # Store the control points for the aileron B-spline surface
                            aileron_control_point_lst[i] = movable_regions[key][control_points_region[i]]*aileron_downwash

                        i += 1

                        # In case that I want to only influence the spanwise downwash levels, and have the same downwash level for all chordwise positions use the following
                        # control_points[idx, jdx] = movable_regions[key][control_points_region[idx]]
                        # It will also require an update to the control_points_region dictionary inside the movable_regions dictionary

                # Create B-spline surface on DLM mesh
                polyOrderX = movable_regions[key]['PolyOrderX']
                polyOrderY = movable_regions[key]['PolyOrderY']
                sample_size = movable_regions[key]['sample_size']
                LE = movable_regions[key]['LE_inputGrid']
                TE = movable_regions[key]['TE_inputGrid']

                grid_z1, downwash_surface, inputGrid = Bspline_Surface_on_DLM_mesh(control_points, LE, TE, downwash_point_j_x, downwash_point_j_y, n_spanwise_positions, n_chordwise_positions, movable_panel_idx_lst, polyOrderX, polyOrderY, sample_size)

                # Assign downwash to all panels inside the movable region
                # Add downwash to the panels inside the movable region, necessary in case we have overlapping regions
                wj_aileron[movable_panel_idx_lst] += grid_z1

        # Determine if the movable region is a high-lift device (flap)
        # Flap like control surface
        elif 'flap' in movable_regions[key]['symmetric'] or 'flaperon_right' in movable_regions[key]['symmetric'] or 'flaperon_left' in movable_regions[key]['symmetric'] or 'flaperon' in movable_regions[key]['symmetric']:

            # If rigid == True, all panels inside the movable region are assigned the same downwash
            if movable_regions[key]['rigid']:
                # Find the panels inside the movable region
                movable_panel_idx_lst = movable_regions[key]['movable_panel_idx_lst']

                # number of panels
                n_panels = len(movable_panel_idx_lst)
                # Create an array with the same downwash level for all panels inside the movable region
                grid_z1 = np.array([movable_regions[key][control_points_region[0]]*flap_downwash]*n_panels)
                # Assign the downwash to the panels inside the movable region
                # Add downwash to the panels inside the movable region, necessary in case we have overlapping regions
                wj_flap[movable_panel_idx_lst] += grid_z1

            else:
                # Find the panels inside the movable region
                movable_panel_idx_lst = movable_regions[key]['movable_panel_idx_lst']
                # Create control points array of shape (n_spanwise_positions, n_chordwise_positions) which will be used to generate the B-spline surface
                control_points = np.array([[np.nan]*n_chordwise_positions]*n_spanwise_positions)
                i = 0
                for idx in range(n_spanwise_positions):
                    for jdx in range(n_chordwise_positions):
                        # movable_regions[key][control_points_region[i]] is the fraction of the flap downwash level at the control point, and varies between -1 and 1. It
                        #  is multiplied by the flap downwash level to get the downwash level at the control point.
                        # The flap downwash level, is the maximum downwash level allowed (0.55) and represent a downward deflection.
                        # The movable_regions[key][control_points_region[i]], is a design variable determining how much flap deflection is applied at the control point
                        control_points[idx, jdx] = movable_regions[key][control_points_region[i]]*flap_downwash

                        if key in ['Region_0', 'Region_2']:
                            # Only for the flap regions on the left wing. When we have a flap, this is key == 'Region_0'.
                            # Now we allow for the following orders of movable types:
                            # [flap, flap, aileron, aileron] --> Region_0 is flap, Region_1 is flap, Region_2 is aileron, Region_3 is aileron
                            # [aileron, aileron, flap, flap] --> Region_0 is aileron, Region_1 is aileron, Region_2 is flap, Region_3 is flap
                            # Store the control points for the flap B-spline surface
                            flap_control_point_lst[i] = movable_regions[key][control_points_region[i]]*flap_downwash

                        i += 1

                        # In case that I want to only influence the spanwise downwash levels, and have the same downwash level for all chordwise positions use the following
                        # control_points[idx, jdx] = movable_regions[key][control_points_region[idx]]
                        # It will also require an update to the control_points_region dictionary inside the movable_regions dictionary

                # Create B-spline surface on DLM mesh
                polyOrderX = movable_regions[key]['PolyOrderX']
                polyOrderY = movable_regions[key]['PolyOrderY']
                sample_size = movable_regions[key]['sample_size']
                LE = movable_regions[key]['LE_inputGrid']
                TE = movable_regions[key]['TE_inputGrid']

                grid_z1, downwash_surface, inputGrid = Bspline_Surface_on_DLM_mesh(control_points, LE, TE, downwash_point_j_x, downwash_point_j_y, n_spanwise_positions, n_chordwise_positions, movable_panel_idx_lst, polyOrderX, polyOrderY, sample_size)

                # Assign downwash to all panels inside the movable region
                # Add downwash to the panels inside the movable region, necessary in case we have overlapping regions
                wj_flap[movable_panel_idx_lst] += grid_z1


    return wj_aileron, wj_flap, flap_control_point_lst, aileron_control_point_lst


def create_downwash_surface_prandtl(self, aileron_downwash, flap_downwash, elevator_downwash):
    """Compute the aileron, flap and elevator downwash for a PrandtlPlane (front + rear wing).

    The collocation points of both wings (``2 * n_spanwise_panels * n_chordwise_panels`` panels)
    are used. Regions are classified by their 'symmetric' label: 'roll' -> aileron (scaled by
    ``aileron_downwash``), 'flap' -> flap (``flap_downwash``), 'elevator' -> elevator
    (``elevator_downwash``). The scaled control-point values are collected per region for the
    hard-coded region numbering: elevators Region_0..3 (front left/right, rear left/right),
    ailerons Region_4..7, flaps Region_8..11. Prints the number of aerodynamic panels and, for
    B-spline elevator regions, the panel indices.

    Parameters
    ----------
    self : Loads Kernel equation / model object
        Provides ``aerogrid`` (or ``model['aerogrid']``) and ``trimcase`` with 'n_spanwise_panels',
        'n_chordwise_panels', 'movable_regions', 'movable_regions_front' (with 'Region_0') and
        'movable_regions_rear' (with 'Region_2').
    aileron_downwash, flap_downwash, elevator_downwash : float
        Downwash amplitudes applied to the roll, flap and elevator regions.

    Returns
    -------
    wj_aileron, wj_flap, wj_elevator : numpy.ndarray (n_aero_panels,)
        Downwash due to the aileron, flap and elevator regions.
    aileron_front_control_point_lst, aileron_rear_control_point_lst : numpy.ndarray (2*n_cp,)
        Scaled control-point values (left then right) of the front/rear ailerons.
    flap_front_control_point_lst, flap_rear_control_point_lst : numpy.ndarray (2*n_cp,)
        Same for the flaps.
    elevator_front_control_point_lst, elevator_rear_control_point_lst : numpy.ndarray (2*n_cp,)
        Same for the elevators.
    """

    # Global model properties
    # Depending on when the downwash surface generation is called, the aerogrid might not be available yet (it is always available in the model)
    try:
        aerogrid = self.aerogrid
    except Exception:
        aerogrid = self.model['aerogrid']

    number_of_panels = np.prod(aerogrid['n'])
    print(aerogrid['n'], number_of_panels)
    # pre-assign downwash array
    wj_aileron = np.zeros(number_of_panels)
    wj_flap = np.zeros(number_of_panels)
    wj_elevator = np.zeros(number_of_panels)

    n_spanwise_panels = self.trimcase['n_spanwise_panels']
    n_chordwise_panels = self.trimcase['n_chordwise_panels']

    n_wing_panels = n_spanwise_panels*n_chordwise_panels # total number of wing panels

    front_wing_panels = n_wing_panels
    rear_wing_panels = n_wing_panels

    ## Collect all locations of point j (downwash collocation point) in DLM mesh
    # coordinates of point j (point at which downwash is applied on each panel)
    downwash_point_j = aerogrid['offset_j'][:front_wing_panels + rear_wing_panels]

    downwash_point_j_x = downwash_point_j[:, 0]
    downwash_point_j_y = downwash_point_j[:, 1]

    movable_regions = self.trimcase['movable_regions']
    movable_regions_front = self.trimcase['movable_regions_front']
    movable_regions_rear = self.trimcase['movable_regions_rear']

    # Loop over all movable regions
    keys = movable_regions.keys()
    keys = [*keys][:-2]

    # Front wing
    control_points_region = movable_regions_front['Region_0']['control_points']

    flap_front_left_control_point_lst = np.zeros(len(control_points_region)) # List containing the assigned downwash values to each control point of the flap for the front wing --> Used to generate the B-spline surface
    flap_front_right_control_point_lst = np.zeros(len(control_points_region)) # List containing the assigned downwash values to each control point of the flap for the front wing --> Used to generate the B-spline surface
    aileron_front_left_control_point_lst = np.zeros(len(control_points_region)) # List containing the assigned downwash values to each control point of the aileron for the front wing --> Used to generate the B-spline surface
    aileron_front_right_control_point_lst = np.zeros(len(control_points_region)) # List containing the assigned downwash values to each control point of the aileron for the front wing --> Used to generate the B-spline surface
    elevator_front_left_control_point_lst = np.zeros(len(control_points_region)) # List containing the assigned downwash values to each control point of the elevator for the front wing --> Used to generate the B-spline surface
    elevator_front_right_control_point_lst = np.zeros(len(control_points_region)) # List containing the assigned downwash values to each control point of the elevator for the front wing --> Used to generate the B-spline surface

    # Rear wing
    control_points_region = movable_regions_rear['Region_2']['control_points']

    flap_rear_left_control_point_lst = np.zeros(len(control_points_region)) # List containing the assigned downwash values to each control point of the flap for the rear wing --> Used to generate the B-spline surface
    flap_rear_right_control_point_lst = np.zeros(len(control_points_region)) # List containing the assigned downwash values to each control point of the flap for the rear wing --> Used to generate the B-spline surface
    aileron_rear_left_control_point_lst = np.zeros(len(control_points_region)) # List containing the assigned downwash values to each control point of the aileron for the rear wing --> Used to generate the B-spline surface
    aileron_rear_right_control_point_lst = np.zeros(len(control_points_region)) # List containing the assigned downwash values to each control point of the aileron for the rear wing --> Used to generate the B-spline surface
    elevator_rear_left_control_point_lst = np.zeros(len(control_points_region)) # List containing the assigned downwash values to each control point of the elevator for the rear wing --> Used to generate the B-spline surface
    elevator_rear_right_control_point_lst = np.zeros(len(control_points_region)) # List containing the assigned downwash values to each control point of the elevator for the rear wing --> Used to generate the B-spline surface

    for key in keys:
        # Downwash level at all control points
        control_points_region = movable_regions[key]['control_points']
        n_control_points = len(control_points_region)

        n_spanwise_positions = movable_regions[key]['n_spanwise_positions']
        n_chordwise_positions = movable_regions[key]['n_chordwise_positions']

        # Determine if the movable region is not a high-lift device (flap)

        # Aileron like control surface
        if 'roll' in movable_regions[key]['symmetric']:
            # If rigid == True, all panels inside the movable region are assigned the same downwash
            if movable_regions[key]['rigid']:
                # Find the panels inside the movable region
                movable_panel_idx_lst = movable_regions[key]['movable_panel_idx_lst']

                # number of panels
                n_panels = len(movable_panel_idx_lst)
                # Create an array with the same downwash level for all panels inside the movable region
                # Apply the aileron downwash to the aileron panels
                grid_z1 = np.array([movable_regions[key][control_points_region[0]]*aileron_downwash]*n_panels)
                # Assign the downwash to the panels inside the movable region
                # Add downwash to the panels inside the movable region, necessary in case we have overlapping regions
                wj_aileron[movable_panel_idx_lst] += grid_z1

            else:
                # Find the panels inside the movable region
                movable_panel_idx_lst = movable_regions[key]['movable_panel_idx_lst']
                # Create control points array of shape (n_spanwise_positions, n_chordwise_positions) which will be used to generate the B-spline surface
                control_points = np.array([[np.nan]*n_chordwise_positions]*n_spanwise_positions)
                i = 0
                for idx in range(n_spanwise_positions):
                    for jdx in range(n_chordwise_positions):
                        # movable_regions[key][control_points_region[i]] is the fraction of the aileron downwash level at the control point, and varies between -1 and 1. It
                        #  is multiplied by the aileron downwash level to get the downwash level at the control point.
                        # The aileron downwash level is multiplied by the fraction of the aileron downwash level at the control point
                        # The aileron_downwash is a value coming from the solver
                        control_points[idx, jdx] = movable_regions[key][control_points_region[i]]*aileron_downwash

                        if key in ['Region_4']: # Only for the aileron regions on the left wing. When no flap, this is key == 'Region_0' and if we have a flap, this is'Region_2'
                            # Store the control points for the aileron B-spline surface
                            aileron_front_left_control_point_lst[i] = movable_regions[key][control_points_region[i]]*aileron_downwash
                        elif key in ['Region_5']:
                            aileron_front_right_control_point_lst[i] = movable_regions[key][control_points_region[i]]*aileron_downwash
                        elif key in ['Region_6']:
                            aileron_rear_left_control_point_lst[i] = movable_regions[key][control_points_region[i]]*aileron_downwash
                        elif key in ['Region_7']:
                            aileron_rear_right_control_point_lst[i] = movable_regions[key][control_points_region[i]]*aileron_downwash

                        i += 1

                        # In case that I want to only influence the spanwise downwash levels, and have the same downwash level for all chordwise positions use the following
                        # control_points[idx, jdx] = movable_regions[key][control_points_region[idx]]
                        # It will also require an update to the control_points_region dictionary inside the movable_regions dictionary

                # Create B-spline surface on DLM mesh
                polyOrderX = movable_regions[key]['PolyOrderX']
                polyOrderY = movable_regions[key]['PolyOrderY']
                sample_size = movable_regions[key]['sample_size']
                LE = movable_regions[key]['LE_inputGrid']
                TE = movable_regions[key]['TE_inputGrid']

                grid_z1, downwash_surface, inputGrid = Bspline_Surface_on_DLM_mesh(control_points, LE, TE, downwash_point_j_x, downwash_point_j_y, n_spanwise_positions, n_chordwise_positions, movable_panel_idx_lst, polyOrderX, polyOrderY, sample_size)

                # Assign downwash to all panels inside the movable region
                # Add downwash to the panels inside the movable region, necessary in case we have overlapping regions
                wj_aileron[movable_panel_idx_lst] += grid_z1

        # Determine if the movable region is a high-lift device (flap)
        # Flap like control surface
        elif 'flap' in movable_regions[key]['symmetric']:

            # If rigid == True, all panels inside the movable region are assigned the same downwash
            if movable_regions[key]['rigid']:
                # Find the panels inside the movable region
                movable_panel_idx_lst = movable_regions[key]['movable_panel_idx_lst']

                # number of panels
                n_panels = len(movable_panel_idx_lst)
                # Create an array with the same downwash level for all panels inside the movable region
                grid_z1 = np.array([movable_regions[key][control_points_region[0]]*flap_downwash]*n_panels)
                # Assign the downwash to the panels inside the movable region
                # Add downwash to the panels inside the movable region, necessary in case we have overlapping regions
                wj_flap[movable_panel_idx_lst] += grid_z1

            else:
                # Find the panels inside the movable region
                movable_panel_idx_lst = movable_regions[key]['movable_panel_idx_lst']
                # Create control points array of shape (n_spanwise_positions, n_chordwise_positions) which will be used to generate the B-spline surface
                control_points = np.array([[np.nan]*n_chordwise_positions]*n_spanwise_positions)
                i = 0
                for idx in range(n_spanwise_positions):
                    for jdx in range(n_chordwise_positions):
                        # movable_regions[key][control_points_region[i]] is the fraction of the flap downwash level at the control point, and varies between -1 and 1. It
                        #  is multiplied by the flap downwash level to get the downwash level at the control point.
                        # The flap downwash level, is the maximum downwash level allowed (0.55) and represent a downward deflection.
                        # The movable_regions[key][control_points_region[i]], is a design variable determining how much flap deflection is applied at the control point
                        control_points[idx, jdx] = movable_regions[key][control_points_region[i]]*flap_downwash

                        if key in ['Region_8']:
                            # Only for the flap regions on the left wing. When we have a flap, this is key == 'Region_0'.
                            # Now we allow for the following orders of movable types:
                            # [flap, flap, aileron, aileron] --> Region_0 is flap, Region_1 is flap, Region_2 is aileron, Region_3 is aileron
                            # [aileron, aileron, flap, flap] --> Region_0 is aileron, Region_1 is aileron, Region_2 is flap, Region_3 is flap
                            # Store the control points for the flap B-spline surface
                            flap_front_left_control_point_lst[i] = movable_regions[key][control_points_region[i]]*flap_downwash
                        elif key in ['Region_9']:
                            flap_front_right_control_point_lst[i] = movable_regions[key][control_points_region[i]]*flap_downwash
                        elif key in ['Region_10']:
                            flap_rear_left_control_point_lst[i] = movable_regions[key][control_points_region[i]]*flap_downwash
                        elif key in ['Region_11']:
                            flap_rear_right_control_point_lst[i] = movable_regions[key][control_points_region[i]]*flap_downwash

                        i += 1

                        # In case that I want to only influence the spanwise downwash levels, and have the same downwash level for all chordwise positions use the following
                        # control_points[idx, jdx] = movable_regions[key][control_points_region[idx]]
                        # It will also require an update to the control_points_region dictionary inside the movable_regions dictionary

                # Create B-spline surface on DLM mesh
                polyOrderX = movable_regions[key]['PolyOrderX']
                polyOrderY = movable_regions[key]['PolyOrderY']
                sample_size = movable_regions[key]['sample_size']
                LE = movable_regions[key]['LE_inputGrid']
                TE = movable_regions[key]['TE_inputGrid']

                grid_z1, downwash_surface, inputGrid = Bspline_Surface_on_DLM_mesh(control_points, LE, TE, downwash_point_j_x, downwash_point_j_y, n_spanwise_positions, n_chordwise_positions, movable_panel_idx_lst, polyOrderX, polyOrderY, sample_size)

                # Assign downwash to all panels inside the movable region
                # Add downwash to the panels inside the movable region, necessary in case we have overlapping regions
                wj_flap[movable_panel_idx_lst] += grid_z1

        # Determine if the movable region is an elevator
        # Elevator like control surface
        elif 'elevator' in movable_regions[key]['symmetric']:

            # If rigid == True, all panels inside the movable region are assigned the same downwash
            if movable_regions[key]['rigid']:
                # Find the panels inside the movable region
                movable_panel_idx_lst = movable_regions[key]['movable_panel_idx_lst']

                # number of panels
                n_panels = len(movable_panel_idx_lst)
                # Create an array with the same downwash level for all panels inside the movable region
                grid_z1 = np.array([movable_regions[key][control_points_region[0]]*elevator_downwash]*n_panels)
                # Assign the downwash to the panels inside the movable region
                # Add downwash to the panels inside the movable region, necessary in case we have overlapping regions
                wj_elevator[movable_panel_idx_lst] += grid_z1

            else:
                # Find the panels inside the movable region
                movable_panel_idx_lst = movable_regions[key]['movable_panel_idx_lst']
                # Create control points array of shape (n_spanwise_positions, n_chordwise_positions) which will be used to generate the B-spline surface
                control_points = np.array([[np.nan]*n_chordwise_positions]*n_spanwise_positions)
                i = 0
                for idx in range(n_spanwise_positions):
                    for jdx in range(n_chordwise_positions):
                        # movable_regions[key][control_points_region[i]] is the fraction of the flap downwash level at the control point, and varies between -1 and 1. It
                        #  is multiplied by the flap downwash level to get the downwash level at the control point.
                        # The flap downwash level, is the maximum downwash level allowed (0.55) and represent a downward deflection.
                        # The movable_regions[key][control_points_region[i]], is a design variable determining how much flap deflection is applied at the control point
                        control_points[idx, jdx] = movable_regions[key][control_points_region[i]]*elevator_downwash

                        if key in ['Region_0']:
                            # Only for the flap regions on the left wing. When we have a flap, this is key == 'Region_0'.
                            # Now we allow for the following orders of movable types:
                            # [flap, flap, aileron, aileron] --> Region_0 is flap, Region_1 is flap, Region_2 is aileron, Region_3 is aileron
                            # [aileron, aileron, flap, flap] --> Region_0 is aileron, Region_1 is aileron, Region_2 is flap, Region_3 is flap
                            # Store the control points for the flap B-spline surface
                            elevator_front_left_control_point_lst[i] = movable_regions[key][control_points_region[i]]*elevator_downwash
                        elif key in ['Region_1']:
                            elevator_front_right_control_point_lst[i] = movable_regions[key][control_points_region[i]]*elevator_downwash
                        elif key in ['Region_2']:
                            elevator_rear_left_control_point_lst[i] = movable_regions[key][control_points_region[i]]*elevator_downwash
                        elif key in ['Region_3']:
                            elevator_rear_right_control_point_lst[i] = movable_regions[key][control_points_region[i]]*elevator_downwash

                        i += 1

                        # In case that I want to only influence the spanwise downwash levels, and have the same downwash level for all chordwise positions use the following
                        # control_points[idx, jdx] = movable_regions[key][control_points_region[idx]]
                        # It will also require an update to the control_points_region dictionary inside the movable_regions dictionary

                # Create B-spline surface on DLM mesh
                polyOrderX = movable_regions[key]['PolyOrderX']
                polyOrderY = movable_regions[key]['PolyOrderY']
                sample_size = movable_regions[key]['sample_size']
                LE = movable_regions[key]['LE_inputGrid']
                TE = movable_regions[key]['TE_inputGrid']

                print(key, movable_panel_idx_lst)

                grid_z1, downwash_surface, inputGrid = Bspline_Surface_on_DLM_mesh(control_points, LE, TE, downwash_point_j_x, downwash_point_j_y, n_spanwise_positions, n_chordwise_positions, movable_panel_idx_lst, polyOrderX, polyOrderY, sample_size)

                # Assign downwash to all panels inside the movable region
                # Add downwash to the panels inside the movable region, necessary in case we have overlapping regions
                wj_elevator[movable_panel_idx_lst] += grid_z1


    flap_front_control_point_lst = np.concatenate((flap_front_left_control_point_lst, flap_front_right_control_point_lst))
    flap_rear_control_point_lst = np.concatenate((flap_rear_left_control_point_lst, flap_rear_right_control_point_lst))
    aileron_front_control_point_lst = np.concatenate((aileron_front_left_control_point_lst, aileron_front_right_control_point_lst))
    aileron_rear_control_point_lst = np.concatenate((aileron_rear_left_control_point_lst, aileron_rear_right_control_point_lst))
    elevator_front_control_point_lst = np.concatenate((elevator_front_left_control_point_lst, elevator_front_right_control_point_lst))
    elevator_rear_control_point_lst = np.concatenate((elevator_rear_left_control_point_lst, elevator_rear_right_control_point_lst))

    return wj_aileron, wj_flap, wj_elevator, aileron_front_control_point_lst, aileron_rear_control_point_lst, flap_front_control_point_lst, flap_rear_control_point_lst, elevator_front_control_point_lst, elevator_rear_control_point_lst

