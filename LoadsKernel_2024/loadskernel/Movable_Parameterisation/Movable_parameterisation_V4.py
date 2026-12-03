#
# Created on Wed Apr 10 2024
#
# Copyright (c) 2024 Aerospace Structures and Materials, TU Delft Aerospace Engineering
# Created by Stefan de Boer
# Group De Breuker
#

"""
In this file the downwash of the movable regions is applied to the DLM mesh.

Using the ``movable_regions`` dictionary (``self.trimcase['movable_regions']``, created by
``Create_Movable_regions.py``) the downwash is applied to the DLM mesh for each movable region
separately and the contributions are summed (overlapping regions add up):

* ``rigid == True``: all DLM panels inside the movable region get the same downwash, the value of
  the region's first control point (a rigid, "discrete" control surface).
* ``rigid == False``: the control-point values are arranged in an
  ``(n_spanwise_positions, n_chordwise_positions)`` array (row-major in the order of the region's
  ``'control_points'`` list) and a B-spline surface between the region's LE and TE lines is
  created and mapped onto the region's panels by
  ``Create_B_spline_V2.Bspline_Surface_on_DLM_mesh`` (degrees ``PolyOrderX``/``PolyOrderY``,
  ``sample_size`` evaluation points per direction).

Each region entry is expected to contain: 'control_points' (list of control-point names, the
value of each is stored under its name in the same dict), 'n_spanwise_positions',
'n_chordwise_positions', 'symmetric' (string label, e.g. containing 'flap'/'flaperon' for
high-lift devices), 'rigid', 'movable_panel_idx_lst', 'PolyOrderX', 'PolyOrderY', 'sample_size',
'LE_inputGrid' and 'TE_inputGrid'. The last two entries of ``movable_regions`` are not regions
(they are skipped with ``[:-2]``).

Functions
---------
* ``create_downwash_surface``: downwash of all regions that are not high-lift devices.
* ``create_downwash_surface_HLDs``: downwash of the high-lift devices (flaps/flaperons) only.
* ``fill_movable_regions``: (testing, not working) copy control-point values from the state vector.

Used by the equation classes ``Movable_param_steady*.py`` / ``Movable_param_unsteady_optimise.py``
and by the solution sequences / optimisation drivers that precompute ``wj_wj``.
Compared to ``Movable_parameterisation_V3.py`` (fixed hard-coded wing regions) this version is
fully driven by the generic ``movable_regions`` dictionary.
"""

import numpy as np

# For B-spline surface
from loadskernel.Movable_Parameterisation.Create_B_spline_V2 import Bspline_Surface_on_DLM_mesh


def create_downwash_surface(self):
    """Compute the downwash on all DLM panels due to the (non high-lift) movable regions.

    Loops over all movable regions whose 'symmetric' label does not contain 'flap', 'flaperon',
    'flaperon_left' or 'flaperon_right', and adds either a constant (rigid region) or B-spline
    (flexible region) downwash to the panels inside the region.

    Parameters
    ----------
    self : Loads Kernel equation / model object
        Must provide ``aerogrid`` (or ``model['aerogrid']``) and ``trimcase`` with the keys
        'n_spanwise_panels', 'n_chordwise_panels' and 'movable_regions'.

    Returns
    -------
    wj : numpy.ndarray (n_aero_panels,)
        Downwash at every aerodynamic panel (zero outside the movable regions).
    """
    # Global model properties
    # Depending on when the downwash surface generation is called, the aerogrid might not be available yet (it is always available in the model)
    try:
        aerogrid = self.aerogrid
    except Exception:
        aerogrid = self.model['aerogrid']

    number_of_panels = np.prod(aerogrid['n'])
    # pre-assign downwash array
    wj = np.zeros(number_of_panels)

    n_spanwise_panels = self.trimcase['n_spanwise_panels']
    n_chordwise_panels = self.trimcase['n_chordwise_panels']

    n_wing_panels = n_spanwise_panels*n_chordwise_panels  # total number of wing panels

    # Coordinates of point j (downwash collocation point) of the wing panels in the DLM mesh
    downwash_point_j = aerogrid['offset_j'][:n_wing_panels]

    downwash_point_j_x = downwash_point_j[:, 0]
    downwash_point_j_y = downwash_point_j[:, 1]

    movable_regions = self.trimcase['movable_regions']

    # Loop over all movable regions (the last two entries are not regions)
    keys = movable_regions.keys()
    keys = [*keys][:-2]

    for key in keys:
        # Downwash level at all control points
        control_points_region = movable_regions[key]['control_points']
        n_control_points = len(control_points_region)

        n_spanwise_positions = movable_regions[key]['n_spanwise_positions']
        n_chordwise_positions = movable_regions[key]['n_chordwise_positions']

        # Only regions which are not high-lift devices (flaps); HLDs are handled in create_downwash_surface_HLDs
        if 'flap' not in movable_regions[key]['symmetric'] and 'flaperon_right' not in movable_regions[key]['symmetric'] and 'flaperon_left' not in movable_regions[key]['symmetric'] and 'flaperon' not in movable_regions[key]['symmetric']:
            # If rigid == True, all panels inside the movable region are assigned the same downwash
            if movable_regions[key]['rigid']:
                # Find the panels inside the movable region
                movable_panel_idx_lst = movable_regions[key]['movable_panel_idx_lst']

                # number of panels
                n_panels = len(movable_panel_idx_lst)
                # Create an array with the same downwash level for all panels inside the movable region
                grid_z1 = np.array([movable_regions[key][control_points_region[0]]]*n_panels)
                # Add downwash to the panels inside the movable region (necessary in case of overlapping regions)
                wj[movable_panel_idx_lst] += grid_z1

            else:
                # Find the panels inside the movable region
                movable_panel_idx_lst = movable_regions[key]['movable_panel_idx_lst']
                # Control points array of shape (n_spanwise_positions, n_chordwise_positions) used to generate the B-spline surface
                control_points = np.array([[np.nan]*n_chordwise_positions]*n_spanwise_positions)
                i = 0
                for idx in range(n_spanwise_positions):
                    for jdx in range(n_chordwise_positions):
                        control_points[idx, jdx] = movable_regions[key][control_points_region[i]]
                        i += 1
                        # Alternative (same downwash for all chordwise positions, requires a matching
                        # 'control_points' list): control_points[idx, jdx] = movable_regions[key][control_points_region[idx]]

                # Create B-spline surface on DLM mesh
                polyOrderX = movable_regions[key]['PolyOrderX']
                polyOrderY = movable_regions[key]['PolyOrderY']
                sample_size = movable_regions[key]['sample_size']
                LE = movable_regions[key]['LE_inputGrid']
                TE = movable_regions[key]['TE_inputGrid']

                grid_z1, downwash_surface, inputGrid = Bspline_Surface_on_DLM_mesh(control_points, LE, TE, downwash_point_j_x, downwash_point_j_y, n_spanwise_positions, n_chordwise_positions, movable_panel_idx_lst, polyOrderX, polyOrderY, sample_size)

                # Add downwash to the panels inside the movable region (necessary in case of overlapping regions)
                wj[movable_panel_idx_lst] += grid_z1

    return wj


def create_downwash_surface_HLDs(self):
    """Compute the downwash on all DLM panels due to the high-lift devices (flaps) only.

    Same as ``create_downwash_surface`` but only for movable regions whose 'symmetric' label
    contains 'flap', 'flaperon_right', 'flaperon_left' or 'flaperon'.

    Parameters
    ----------
    self : Loads Kernel equation / model object
        Must provide ``aerogrid`` (or ``model['aerogrid']``) and ``trimcase`` with the keys
        'n_spanwise_panels', 'n_chordwise_panels' and 'movable_regions'.

    Returns
    -------
    wj : numpy.ndarray (n_aero_panels,)
        Downwash at every aerodynamic panel due to the high-lift devices.
    """
    # Global model properties
    # Depending on when the downwash surface generation is called, the aerogrid might not be available yet (it is always available in the model)
    try:
        aerogrid = self.aerogrid
    except Exception:
        aerogrid = self.model['aerogrid']

    number_of_panels = np.prod(aerogrid['n'])
    # pre-assign downwash array
    wj = np.zeros(number_of_panels)

    n_spanwise_panels = self.trimcase['n_spanwise_panels']
    n_chordwise_panels = self.trimcase['n_chordwise_panels']

    n_wing_panels = n_spanwise_panels*n_chordwise_panels  # total number of wing panels

    # Coordinates of point j (downwash collocation point) of the wing panels in the DLM mesh
    downwash_point_j = aerogrid['offset_j'][:n_wing_panels]

    downwash_point_j_x = downwash_point_j[:, 0]
    downwash_point_j_y = downwash_point_j[:, 1]

    movable_regions = self.trimcase['movable_regions']

    # Loop over all movable regions (the last two entries are not regions)
    keys = movable_regions.keys()
    keys = [*keys][:-2]

    for key in keys:
        # Downwash level at all control points
        control_points_region = movable_regions[key]['control_points']
        n_control_points = len(control_points_region)

        n_spanwise_positions = movable_regions[key]['n_spanwise_positions']
        n_chordwise_positions = movable_regions[key]['n_chordwise_positions']

        # Determine if the movable region is a high-lift device (flap)
        if 'flap' in movable_regions[key]['symmetric'] or 'flaperon_right' in movable_regions[key]['symmetric'] or 'flaperon_left' in movable_regions[key]['symmetric'] or 'flaperon' in movable_regions[key]['symmetric']:

            # If rigid == True, all panels inside the movable region are assigned the same downwash
            if movable_regions[key]['rigid']:
                # Find the panels inside the movable region
                movable_panel_idx_lst = movable_regions[key]['movable_panel_idx_lst']

                # number of panels
                n_panels = len(movable_panel_idx_lst)
                # Create an array with the same downwash level for all panels inside the movable region
                grid_z1 = np.array([movable_regions[key][control_points_region[0]]]*n_panels)
                # Add downwash to the panels inside the movable region (necessary in case of overlapping regions)
                wj[movable_panel_idx_lst] += grid_z1

            else:
                # Find the panels inside the movable region
                movable_panel_idx_lst = movable_regions[key]['movable_panel_idx_lst']
                # Control points array of shape (n_spanwise_positions, n_chordwise_positions) used to generate the B-spline surface
                control_points = np.array([[np.nan]*n_chordwise_positions]*n_spanwise_positions)
                i = 0
                for idx in range(n_spanwise_positions):
                    for jdx in range(n_chordwise_positions):
                        control_points[idx, jdx] = movable_regions[key][control_points_region[i]]
                        i += 1
                        # Alternative (same downwash for all chordwise positions, requires a matching
                        # 'control_points' list): control_points[idx, jdx] = movable_regions[key][control_points_region[idx]]

                # Create B-spline surface on DLM mesh
                polyOrderX = movable_regions[key]['PolyOrderX']
                polyOrderY = movable_regions[key]['PolyOrderY']
                sample_size = movable_regions[key]['sample_size']
                LE = movable_regions[key]['LE_inputGrid']
                TE = movable_regions[key]['TE_inputGrid']

                grid_z1, downwash_surface, inputGrid = Bspline_Surface_on_DLM_mesh(control_points, LE, TE, downwash_point_j_x, downwash_point_j_y, n_spanwise_positions, n_chordwise_positions, movable_panel_idx_lst, polyOrderX, polyOrderY, sample_size)

                # Add downwash to the panels inside the movable region (necessary in case of overlapping regions)
                wj[movable_panel_idx_lst] += grid_z1

        # Other regions: no downwash needed, wj is initialised with zeros

    return wj


def fill_movable_regions(self, X):
    """Fill the movable-region control-point values with the values stored in the state vector X.

    TESTING, CURRENTLY NOT WORKING. For every region the control-point names are sorted
    (alphabetically, then by string length) and control point ``i`` gets the value
    ``X[self.solution.idx_Bspline_control_points[i]]``. The updated dictionary is written back to
    ``self.trimcase['movable_regions']`` and printed, after which the function deliberately
    stops via an undefined name.

    Parameters
    ----------
    self : Loads Kernel equation object
        Provides ``trimcase['movable_regions']`` and ``solution.idx_Bspline_control_points``.
    X : numpy.ndarray (n_states,)
        State vector.

    Returns
    -------
    None
    """
    movable_regions = self.trimcase['movable_regions']

    # Loop over all movable regions (the last two entries are not regions)
    keys = movable_regions.keys()
    keys = [*keys][:-2]

    for key in keys:
        # Downwash level at all control points
        control_points_region = movable_regions[key]['control_points']
        n_control_points = len(control_points_region)

        # Sort control points alphabetically and on length of the string (shortest first)
        control_points_region = sorted(control_points_region)
        control_points_region = sorted(control_points_region, key=len)

        # NOTE (cleanup): the state index restarts at i = 0 for every region, so all regions read
        # the same entries of X (likely an offset per region is missing).
        for i in range(n_control_points):
            i_new = self.solution.idx_Bspline_control_points[i]
            movable_regions[key][control_points_region[i]] = X[i_new]

    self.trimcase['movable_regions'] = movable_regions
    print(movable_regions)
    # NOTE (cleanup): 'stop' is an undefined name used as a debug breakpoint; it raises NameError,
    # so this function never returns normally.
    stop

    return
