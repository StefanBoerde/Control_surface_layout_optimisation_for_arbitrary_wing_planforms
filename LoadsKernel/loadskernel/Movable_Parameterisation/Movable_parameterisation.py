"""
First version of the movable (morphing control-surface) parameterisation for the Loads Kernel.

Written by Stefan de Boer, TU Delft Aerospace Engineering, ASM, Group De Breuker.

Purpose
-------
Instead of modelling conventional hinged control surfaces, a *downwash field* ``wj`` is imposed
directly on the Doublet-Lattice-Method (DLM) aerodynamic panels of the main wing. ``wj`` is the
non-dimensional normal-wash (w/V, i.e. an equivalent local angle of attack) at the downwash
collocation point ``j`` (``aerogrid['offset_j']``, the 3/4-chord point) of every panel. The
resulting aerodynamic panel forces follow from the Loads Kernel AIC matrix via
``Common.calc_Pk``::

    f_l = q_dyn * N^T * A * (Qjj @ wj)

where ``N`` are the panel normals, ``A`` the panel areas and ``Qjj`` the AIC matrix.

The downwash field is described by a B-spline surface whose control points are placed on the
wing planform:

* spanwise: at selected spanwise panel strips (``index_wing``, from the left tip to the right tip);
* chordwise: 4 control points per strip, at the leading-edge collocation point, 1/3 and 2/3 of
  the local chord, and the trailing-edge collocation point.

Each control point is a 3-vector ``(x, y, wj)``; the B-spline surface therefore blends the
planform coordinates *and* the downwash value. The surface is sampled on a regular parameter
grid and mapped to the DLM collocation points with nearest-neighbour interpolation
(``scipy.interpolate.griddata(method='nearest')``). Only the first ``n_wing_panels`` entries of
``wj`` (the wing) are filled; tail panels keep ``wj = 0``.

Hard-coded model assumptions: 29 spanwise panel strips per wing half (58 in total) and
10 chordwise panels per strip, with panels ordered strip by strip (chordwise index fastest).

Workflow
--------
* ``downwash_surface_generate_outside_LK`` is called *before* a Loads Kernel run on the loaded
  ``model`` to precompute the downwash vectors ``aerogrid['wj_roll' / 'wj_MLA' / 'wj_GLA']``.
* ``dynamic_downwash`` is called from the Loads Kernel equations (imported by
  ``Movable_param_steady.py`` / ``Movable_param_steady_LA.py``) during the solution to select the
  precomputed vector according to ``trimcase['dynamic_downwash']`` and compute the panel forces.
* ``downwash_surface`` / ``downwash_surface_iteration`` are earlier, hard-coded test variants that
  write ``aerogrid['wj']`` (a fixed roll-type downwash of +/- ``control_downwash_top_level``).
* ``store_rates`` post-processes simulation responses (roll/pitch/yaw rates and steady-state roll
  rate); it is run when the file is executed as a script.
* ``poly_func`` / ``mode_shape`` / ``planform`` are an older, unfinished approach using Chebyshev
  polynomial shape functions instead of B-splines.
* ``BSplineSurface`` is a pure-Python B-spline surface evaluator (after A. Jaeger / P. Bourke).

See ``Movable_parameterisation_V2.py`` for the later version (control points taken from the
solution vector / JCL, numba-accelerated B-spline evaluation).

Cleanup notes
-------------
* A large commented-out older version of ``dynamic_downwash`` (tip-panel downwash and shape
  function tests) was removed, as were commented-out debug prints/plots.
* Unused imports (``matplotlib.pyplot`` at module level, ``h5py``, ``ConvergenceError``) removed;
  ``store_rates`` imports ``matplotlib.pyplot`` locally.
* Tabs in ``BSplineSurface`` converted to spaces.
"""

import numpy as np

from loadskernel.equations.common import Common
from loadskernel.io_functions import data_handling

# For shape functions (complex square root in the Chebyshev polynomials)
import cmath as cm

# For interpolation of the continuous B-spline surface onto the DLM collocation points
from scipy.interpolate import griddata


# Hard-coded downwash level at the active control points of the test variants
# (downwash_surface / downwash_surface_iteration). On the left wing the control point value is
# positive and on the right wing negative (anti-symmetric, i.e. a rolling downwash).
control_downwash_top_level = 0.1


def dynamic_downwash(self, n_wing_panels, q_dyn):
    """Select the precomputed movable downwash vector and compute the resulting panel forces.

    The downwash vector is chosen according to ``self.trimcase['dynamic_downwash']``:

    * ``'none'``: no movable downwash (``wj = 0``);
    * ``'pos_roll'``: ``self.aerogrid['wj_roll']``;
    * ``'manoeuvre_load_allevation'``: ``self.aerogrid['wj_MLA']``;
    * ``'gust_load_allevation'``: ``self.aerogrid['wj_GLA']``.

    These vectors are created beforehand with ``downwash_surface_generate_outside_LK``. The panel
    forces are then ``Pk = Common.calc_Pk(self, q_dyn, wj)``.

    Parameters
    ----------
    self : Loads Kernel equations object (e.g. ``loadskernel.equations.common.Common`` subclass)
        Provides ``aerogrid``, ``trimcase``, ``Qjj`` etc.
    n_wing_panels : int
        Number of wing panels (unused; kept for interface compatibility).
    q_dyn : float
        Dynamic pressure [Pa].

    Returns
    -------
    Pk : ndarray (6 * n_panels,)
        Aerodynamic forces/moments on the aero grid due to the movable downwash.
    wj : ndarray (n_panels,)
        Downwash vector applied to all aerodynamic panels.
    """
    n = self.aerogrid['n']
    # pre-assign downwash array
    wj = np.zeros(n)

    if self.trimcase['dynamic_downwash'] == 'none':
        # do not add any movable downwash
        pass

    elif self.trimcase['dynamic_downwash'] == 'pos_roll':
        # Downwash surface for roll analysis (assigned before the solution loop)
        wj = self.aerogrid['wj_roll']

    elif self.trimcase['dynamic_downwash'] == 'manoeuvre_load_allevation':
        # Downwash surface for manoeuvre load alleviation (assigned before the solution loop)
        wj = self.aerogrid['wj_MLA']

    elif self.trimcase['dynamic_downwash'] == 'gust_load_allevation':
        # Downwash surface for gust load alleviation (assigned before the solution loop)
        wj = self.aerogrid['wj_GLA']

    # Calculate aerodynamic force
    Pk = Common.calc_Pk(self, q_dyn, wj)

    return Pk, wj


def downwash_surface(self, model, n_wing_panels):
    """Create a hard-coded roll-type downwash surface and store it in ``model['aerogrid']['wj']``.

    Test variant. Builds a B-spline control grid of size ``(len(index_wing), 4)`` with
    ``index_wing`` the (hard-coded) spanwise strips used as control stations, and 4 chordwise
    control points per station (LE, 1/3 chord, 2/3 chord, TE). The downwash value of the LE and
    1/3-chord points is 0; the 2/3-chord and TE points get ``+control_downwash_top_level`` at
    strips 6, 8, 10 (left wing) and ``-control_downwash_top_level`` at strips -11, -9, -7 (mirror
    positions on the right wing), i.e. an anti-symmetric (rolling) trailing-edge downwash.

    The B-spline surface (order 3 in both directions) is evaluated on a
    ``(2 * n_spanwise_panels, n_chordwise_panels)`` parameter grid and the downwash at each wing
    collocation point is taken from the nearest surface sample.

    Parameters
    ----------
    self : object
        Unused (kept for interface compatibility; the model dictionary is used instead).
    model : dict-like (e.g. h5py group / dict)
        Loads Kernel model; ``model['aerogrid']`` must contain ``'n'`` and ``'offset_j'``.
    n_wing_panels : int
        Number of wing panels (first ``n_wing_panels`` entries of the aero grid).

    Returns
    -------
    None
        ``model['aerogrid']['wj']`` is created, or updated in place if it already exists.
    """
    # Use the model aerogrid (surface created once, outside of the solution loop)
    aerogrid = model['aerogrid']

    # pre-assign downwash array
    n = np.array(aerogrid['n'])
    wj = np.zeros(n)

    # Coordinates of point j (downwash collocation point) of each wing panel in the DLM mesh
    downwash_point_j = aerogrid['offset_j'][:n_wing_panels]

    downwash_point_j_x = downwash_point_j[:, 0]
    downwash_point_j_y = downwash_point_j[:, 1]
    downwash_point_j_z = downwash_point_j[:, 2]

    n_spanwise_panels = 29 * 2  # 29 panels per wing half
    n_chordwise_panels = 10

    # Collocation points of the first (LE) and last (TE) chordwise panel of each strip
    LE_wj_x = downwash_point_j_x[::n_chordwise_panels]
    LE_wj_y = downwash_point_j_y[::n_chordwise_panels]

    TE_wj_x = downwash_point_j_x[n_chordwise_panels-1::n_chordwise_panels]
    TE_wj_y = downwash_point_j_y[n_chordwise_panels-1::n_chordwise_panels]

    # --- B-spline surface generation (single downwash surface for the whole wing) ---
    # Parameters are hard-coded for testing purposes.
    # Matrix of size MxN to which the B-spline surface is outputted (spanwise, chordwise)
    outputMatrixSize = (n_spanwise_panels*2, n_chordwise_panels)
    # Order in X and Y direction
    polyOrderX = 3
    polyOrderY = 3

    # Indices of control points (each control point is based on the spanwise position of the
    # collocation points), from left tip to right tip
    index_wing = np.array([0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 29, -27, -25, -23, -21, -19, -17, -15, -13, -11, -9, -7, -5, -3, -1])
    # TODO: Check which locations of control points I want to use and how many

    # Control point grid: (number of spanwise positions, 4 chordwise positions), each entry (x, y, z)
    # The first and last chordwise entries ([i, 0] and [i, 3]) correspond to the LE and TE so that
    # the B-spline surface follows the wing shape.
    inputGrid = np.zeros((index_wing.shape[0], 4), dtype=(float, 3))
    i = 0
    for idx in index_wing:

        # Control point at 1/3 of chord (zero downwash)
        one_third_chord_loc_x = (TE_wj_x[idx] - LE_wj_x[idx])/3 + LE_wj_x[idx]
        one_third_chord_loc_y = LE_wj_y[idx]

        control_downwash = 0

        inputGrid[i, 1] = [one_third_chord_loc_x, one_third_chord_loc_y, control_downwash]

        # Hard-coded downwash level at the aft control points (to become a user-defined matrix of
        # size (index_wing.shape[0] x 4) with the downwash at each spanwise/chordwise control point)
        if idx == 6 or idx == 8 or idx == 10:
            control_downwash = control_downwash_top_level
        elif idx == -11 or idx == -9 or idx == -7:
            control_downwash = -control_downwash_top_level
        else:
            control_downwash = 0

        # Control point at 2/3 of chord
        two_third_chord_loc_x = (TE_wj_x[idx] - LE_wj_x[idx]) * 2/3 + LE_wj_x[idx]
        two_third_chord_loc_y = LE_wj_y[idx]

        inputGrid[i, 2] = [two_third_chord_loc_x, two_third_chord_loc_y, control_downwash]

        # LE and TE control points at the collocation points of the LE and TE panels
        inputGrid[i, 0] = [LE_wj_x[idx], LE_wj_y[idx], 0]
        inputGrid[i, 3] = [TE_wj_x[idx], TE_wj_y[idx], control_downwash]

        i += 1

    # Generate B-spline surface for wing
    bss = BSplineSurface(inputGrid)
    downwash_surface = bss.interpolate(outputMatrixSize, polyOrderX, polyOrderY)

    # --- Map B-spline surface to DLM mesh ---
    # The sampled surface points (x, y) with value wj are interpolated (griddata) at the
    # collocation points.
    size_of_downwash_surface = downwash_surface.shape
    total_size = size_of_downwash_surface[0]*size_of_downwash_surface[1]
    # Pre-assign arrays
    x_coord = np.array([])
    y_coord = np.array([])
    wj_coord = np.array([])
    points = np.empty((0, 2), float)

    for idx in range(downwash_surface.shape[0]):

        # Save the downwash surface in 3 vectors (x-position, y-position, wj)
        x_coords_span_pos = downwash_surface[idx][:, 0]
        y_coords_span_pos = downwash_surface[idx][:, 1]
        wj_vals_span_pos = downwash_surface[idx][:, 2]

        points_span_pos = []
        for jdx in range(x_coords_span_pos.shape[0]):
            points_span_pos.append([x_coords_span_pos[jdx], y_coords_span_pos[jdx]])

        # Save to global list
        x_coord = np.hstack((x_coord, x_coords_span_pos))
        y_coord = np.hstack((y_coord, y_coords_span_pos))
        wj_coord = np.hstack((wj_coord, wj_vals_span_pos))
        points = np.vstack((points, np.asarray(points_span_pos)))

    # Specify locations at which interpolation is to be performed
    grid_x = downwash_point_j_x
    grid_y = downwash_point_j_y

    # Perform interpolation
    # Alternative: method='linear' or method='cubic'
    grid_z1 = griddata(points, wj_coord, (grid_x, grid_y), method='nearest')

    # TODO: Determine which type of interpolation will be used
    wj_wing = grid_z1
    # Save wing downwash surface to the total downwash vector (which includes wing, HTP and VTP)
    wj[:wj_wing.shape[0]] = wj_wing

    # Save downwash surface in the aerogrid: create the entry, or update it in place if it
    # already exists (h5py raises on assignment to an existing key)
    try:
        aerogrid['wj'] = wj
    except Exception:
        wj_prev = aerogrid['wj']
        wj_prev[...] = wj

    return


def downwash_surface_generate_outside_LK(model, n_wing_panels, n_spanwise_panels, n_chordwise_panels, index_wing, control_points_array, downwash_type):
    """Create a downwash surface from user-defined control points and store it in the model.

    Used before a Loads Kernel run to precompute the downwash vectors that ``dynamic_downwash``
    later selects. For every control station ``idx`` in ``index_wing`` (a spanwise strip index,
    negative indices count from the right tip) four control points are created::

        P0 = (x_LE,             y_LE, w0)
        P1 = (x_LE + c/3,       y_LE, w1)
        P2 = (x_LE + 2c/3,      y_LE, w2)
        P3 = (x_TE,             y_TE, w3)

    with ``x_LE``/``x_TE`` the collocation points of the first/last chordwise panel of the strip,
    ``c = x_TE - x_LE`` and ``(w0, w1, w2, w3) = control_points_array[idx]``. A B-spline surface
    (order 3 x 3) through these control points is sampled on a
    ``(2 * n_spanwise_panels, n_chordwise_panels)`` grid and mapped to the wing collocation
    points by nearest-neighbour interpolation.

    Parameters
    ----------
    model : dict-like (e.g. h5py group / dict)
        Loads Kernel model; ``model['aerogrid']`` must contain ``'n'`` and ``'offset_j'``.
    n_wing_panels : int
        Number of wing panels (first entries of the aero grid).
    n_spanwise_panels : int
        Total number of spanwise panel strips of the wing (both halves).
    n_chordwise_panels : int
        Number of chordwise panels per strip.
    index_wing : ndarray of int
        Strip indices used as spanwise control stations (left tip to right tip).
    control_points_array : ndarray (..., 4)
        Downwash values of the 4 chordwise control points, indexed by the strip index ``idx``.
    downwash_type : str
        ``'roll'``, ``'MLA'`` or ``'GLA'``; selects the aerogrid entry ``'wj_roll'``,
        ``'wj_MLA'`` or ``'wj_GLA'`` to write.

    Returns
    -------
    None
        The selected ``model['aerogrid']['wj_*']`` entry is created, or updated in place if it
        already exists.
    """
    # Use the model aerogrid (surface created once, outside of the solution loop)
    aerogrid = model['aerogrid']

    # pre-assign downwash array
    n = np.array(aerogrid['n'])
    wj = np.zeros(n)

    # Coordinates of point j (downwash collocation point) of each wing panel in the DLM mesh
    downwash_point_j = aerogrid['offset_j'][:n_wing_panels]

    downwash_point_j_x = downwash_point_j[:, 0]
    downwash_point_j_y = downwash_point_j[:, 1]
    downwash_point_j_z = downwash_point_j[:, 2]

    # Collocation points of the first (LE) and last (TE) chordwise panel of each strip
    LE_wj_x = downwash_point_j_x[::n_chordwise_panels]
    LE_wj_y = downwash_point_j_y[::n_chordwise_panels]

    TE_wj_x = downwash_point_j_x[n_chordwise_panels-1::n_chordwise_panels]
    TE_wj_y = downwash_point_j_y[n_chordwise_panels-1::n_chordwise_panels]

    # --- B-spline surface generation (single downwash surface for the whole wing) ---
    # Matrix of size MxN to which the B-spline surface is outputted (spanwise, chordwise)
    outputMatrixSize = (n_spanwise_panels*2, n_chordwise_panels)
    # Order in X and Y direction
    polyOrderX = 3
    polyOrderY = 3

    # TODO: Check which locations of control points I want to use and how many

    # Control point grid: (number of spanwise positions, 4 chordwise positions), each entry (x, y, z)
    # The first and last chordwise entries ([i, 0] and [i, 3]) correspond to the LE and TE so that
    # the B-spline surface follows the wing shape.
    inputGrid = np.zeros((index_wing.shape[0], 4), dtype=(float, 3))
    i = 0
    for idx in index_wing:

        # NOTE (cleanup): control_points_array is indexed with the strip index idx (which can be
        # negative or up to n_spanwise_panels-1), not with the running counter i as in
        # control_point_matrix of Movable_parameterisation_V2.py. The caller must therefore pass
        # an array with one row per strip; a 29-row array would fail/mis-assign for idx = 29.
        control_downwash = control_points_array[idx]

        # Control point at LE (collocation point of the LE panel)
        inputGrid[i, 0] = [LE_wj_x[idx], LE_wj_y[idx], control_downwash[0]]

        # Control point at 1/3 of chord
        one_third_chord_loc_x = (TE_wj_x[idx] - LE_wj_x[idx])/3 + LE_wj_x[idx]
        one_third_chord_loc_y = LE_wj_y[idx]

        inputGrid[i, 1] = [one_third_chord_loc_x, one_third_chord_loc_y, control_downwash[1]]

        # Control point at 2/3 of chord
        two_third_chord_loc_x = (TE_wj_x[idx] - LE_wj_x[idx]) * 2/3 + LE_wj_x[idx]
        two_third_chord_loc_y = LE_wj_y[idx]

        inputGrid[i, 2] = [two_third_chord_loc_x, two_third_chord_loc_y, control_downwash[2]]

        # Control point at TE (collocation point of the TE panel)
        inputGrid[i, 3] = [TE_wj_x[idx], TE_wj_y[idx], control_downwash[3]]

        i += 1

    # Generate B-spline surface for wing
    bss = BSplineSurface(inputGrid)
    downwash_surface = bss.interpolate(outputMatrixSize, polyOrderX, polyOrderY)

    # --- Map B-spline surface to DLM mesh ---
    size_of_downwash_surface = downwash_surface.shape
    total_size = size_of_downwash_surface[0]*size_of_downwash_surface[1]
    # Pre-assign arrays
    x_coord = np.array([])
    y_coord = np.array([])
    wj_coord = np.array([])
    points = np.empty((0, 2), float)

    for idx in range(downwash_surface.shape[0]):

        # Save the downwash surface in 3 vectors (x-position, y-position, wj)
        x_coords_span_pos = downwash_surface[idx][:, 0]
        y_coords_span_pos = downwash_surface[idx][:, 1]
        wj_vals_span_pos = downwash_surface[idx][:, 2]

        points_span_pos = []
        for jdx in range(x_coords_span_pos.shape[0]):
            points_span_pos.append([x_coords_span_pos[jdx], y_coords_span_pos[jdx]])

        # Save to global list
        x_coord = np.hstack((x_coord, x_coords_span_pos))
        y_coord = np.hstack((y_coord, y_coords_span_pos))
        wj_coord = np.hstack((wj_coord, wj_vals_span_pos))
        points = np.vstack((points, np.asarray(points_span_pos)))

    # Specify locations at which interpolation is to be performed
    grid_x = downwash_point_j_x
    grid_y = downwash_point_j_y

    # Perform interpolation
    # Alternative: method='linear' or method='cubic'
    grid_z1 = griddata(points, wj_coord, (grid_x, grid_y), method='nearest')

    # TODO: Determine which type of interpolation will be used
    wj_wing = grid_z1
    # Save wing downwash surface to the total downwash vector (which includes wing, HTP and VTP)
    wj[:wj_wing.shape[0]] = wj_wing

    # Save downwash surface in the aerogrid entry belonging to downwash_type: create the entry,
    # or update it in place if it already exists
    if downwash_type == 'roll':
        try:
            aerogrid['wj_roll'] = wj
        except Exception:
            wj_prev = aerogrid['wj_roll']
            wj_prev[...] = wj

    elif downwash_type == 'MLA':
        try:
            aerogrid['wj_MLA'] = wj
        except Exception:
            wj_prev = aerogrid['wj_MLA']
            wj_prev[...] = wj

    elif downwash_type == 'GLA':
        try:
            aerogrid['wj_GLA'] = wj
        except Exception:
            wj_prev = aerogrid['wj_GLA']
            wj_prev[...] = wj

    return


def downwash_surface_iteration(self, n_wing_panels):
    """Create the hard-coded roll-type downwash surface in ``self.aerogrid['wj']``.

    Identical to ``downwash_surface`` except that it works on ``self.aerogrid`` (so it can be
    called inside the Loads Kernel solution loop) instead of ``model['aerogrid']``. See
    ``downwash_surface`` for the control-point layout and the B-spline / mapping steps.

    Parameters
    ----------
    self : Loads Kernel equations object
        Provides ``aerogrid`` with ``'n'`` and ``'offset_j'``.
    n_wing_panels : int
        Number of wing panels (first ``n_wing_panels`` entries of the aero grid).

    Returns
    -------
    None
        ``self.aerogrid['wj']`` is created, or updated in place if it already exists.
    """
    aerogrid = self.aerogrid

    # pre-assign downwash array
    n = np.array(aerogrid['n'])
    wj = np.zeros(n)

    # Coordinates of point j (downwash collocation point) of each wing panel in the DLM mesh
    downwash_point_j = aerogrid['offset_j'][:n_wing_panels]

    downwash_point_j_x = downwash_point_j[:, 0]
    downwash_point_j_y = downwash_point_j[:, 1]
    downwash_point_j_z = downwash_point_j[:, 2]

    n_spanwise_panels = 29 * 2  # 29 panels per wing half
    n_chordwise_panels = 10

    # Collocation points of the first (LE) and last (TE) chordwise panel of each strip
    LE_wj_x = downwash_point_j_x[::n_chordwise_panels]
    LE_wj_y = downwash_point_j_y[::n_chordwise_panels]

    TE_wj_x = downwash_point_j_x[n_chordwise_panels-1::n_chordwise_panels]
    TE_wj_y = downwash_point_j_y[n_chordwise_panels-1::n_chordwise_panels]

    # --- B-spline surface generation (single downwash surface for the whole wing) ---
    # Parameters are hard-coded for testing purposes.
    # Matrix of size MxN to which the B-spline surface is outputted (spanwise, chordwise)
    outputMatrixSize = (n_spanwise_panels*2, n_chordwise_panels)
    # Order in X and Y direction
    polyOrderX = 3
    polyOrderY = 3

    # Indices of control points (each control point is based on the spanwise position of the
    # collocation points), from left tip to right tip
    index_wing = np.array([0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 29, -27, -25, -23, -21, -19, -17, -15, -13, -11, -9, -7, -5, -3, -1])
    # TODO: Check which locations of control points I want to use and how many

    # Control point grid: (number of spanwise positions, 4 chordwise positions), each entry (x, y, z)
    inputGrid = np.zeros((index_wing.shape[0], 4), dtype=(float, 3))
    i = 0
    for idx in index_wing:

        # Control point at 1/3 of chord (zero downwash)
        one_third_chord_loc_x = (TE_wj_x[idx] - LE_wj_x[idx])/3 + LE_wj_x[idx]
        one_third_chord_loc_y = LE_wj_y[idx]

        control_downwash = 0

        inputGrid[i, 1] = [one_third_chord_loc_x, one_third_chord_loc_y, control_downwash]

        # Hard-coded downwash level at the aft control points (anti-symmetric roll downwash)
        if idx == 6 or idx == 8 or idx == 10:
            control_downwash = control_downwash_top_level
        elif idx == -11 or idx == -9 or idx == -7:
            control_downwash = -control_downwash_top_level
        else:
            control_downwash = 0

        # Control point at 2/3 of chord
        two_third_chord_loc_x = (TE_wj_x[idx] - LE_wj_x[idx]) * 2/3 + LE_wj_x[idx]
        two_third_chord_loc_y = LE_wj_y[idx]

        inputGrid[i, 2] = [two_third_chord_loc_x, two_third_chord_loc_y, control_downwash]

        # LE and TE control points at the collocation points of the LE and TE panels
        inputGrid[i, 0] = [LE_wj_x[idx], LE_wj_y[idx], 0]
        inputGrid[i, 3] = [TE_wj_x[idx], TE_wj_y[idx], control_downwash]

        i += 1

    # Generate B-spline surface for wing
    bss = BSplineSurface(inputGrid)
    downwash_surface = bss.interpolate(outputMatrixSize, polyOrderX, polyOrderY)

    # --- Map B-spline surface to DLM mesh ---
    size_of_downwash_surface = downwash_surface.shape
    total_size = size_of_downwash_surface[0]*size_of_downwash_surface[1]
    # Pre-assign arrays
    x_coord = np.array([])
    y_coord = np.array([])
    wj_coord = np.array([])
    points = np.empty((0, 2), float)

    for idx in range(downwash_surface.shape[0]):

        # Save the downwash surface in 3 vectors (x-position, y-position, wj)
        x_coords_span_pos = downwash_surface[idx][:, 0]
        y_coords_span_pos = downwash_surface[idx][:, 1]
        wj_vals_span_pos = downwash_surface[idx][:, 2]

        points_span_pos = []
        for jdx in range(x_coords_span_pos.shape[0]):
            points_span_pos.append([x_coords_span_pos[jdx], y_coords_span_pos[jdx]])

        # Save to global list
        x_coord = np.hstack((x_coord, x_coords_span_pos))
        y_coord = np.hstack((y_coord, y_coords_span_pos))
        wj_coord = np.hstack((wj_coord, wj_vals_span_pos))
        points = np.vstack((points, np.asarray(points_span_pos)))

    # Specify locations at which interpolation is to be performed
    grid_x = downwash_point_j_x
    grid_y = downwash_point_j_y

    # Perform interpolation
    # Alternative: method='linear' or method='cubic'
    grid_z1 = griddata(points, wj_coord, (grid_x, grid_y), method='nearest')

    # TODO: Determine which type of interpolation will be used
    wj_wing = grid_z1
    # Save wing downwash surface to the total downwash vector (which includes wing, HTP and VTP)
    wj[:wj_wing.shape[0]] = wj_wing

    # Save downwash surface in the aerogrid: create the entry, or update it in place if it
    # already exists
    try:
        aerogrid['wj'] = wj
    except Exception:
        wj_prev = aerogrid['wj']
        wj_prev[...] = wj

    return


def plot_panel_ID(self):
    """Plot the aerodynamic panel centres with their panel IDs in 3D (mayavi).

    Debug helper to identify the ordering of the aerodynamic panels. Uses the force/load point
    ``aerogrid['offset_k']`` of every panel and annotates it with ``aerogrid['ID']``. Opens an
    interactive mayavi window (blocking).

    Parameters
    ----------
    self : Loads Kernel object
        Provides ``aerogrid`` with ``'offset_k'`` and ``'ID'``.

    Returns
    -------
    None
    """
    # For plotting of grid
    from mayavi import mlab
    # Get coordinates of middle of panels
    x = self.aerogrid['offset_k'][:, 0]
    y = self.aerogrid['offset_k'][:, 1]
    z = self.aerogrid['offset_k'][:, 2]

    # Panel ID
    panel_ID = self.aerogrid['ID']

    # Plot grid of middle of panels (rendering disabled while adding objects for speed)
    figure = mlab.figure('myfig')
    figure.scene.disable_render = True
    mlab.points3d(x, y, z, scale_factor=0.04)

    # Show panel ID corresponding to each node
    for i, x_val in enumerate(x):
        mlab.text3d(x[i], y[i], z[i], str(panel_ID[i]), scale=(0.1, 0.1, 0.1))

    figure.scene.disable_render = False
    mlab.show()

    return


def store_rates(job_name, path_output):
    """Plot the body rates of all responses and save the steady-state roll rates to CSV.

    Loads the time-domain responses of ``job_name`` from ``path_output`` (Loads Kernel HDF5
    output), plots the roll, pitch and yaw rates p, q, r [deg/s] (``response['X'][:, 9:12]``)
    for each response, and determines the steady-state roll rate as the first time step at which
    the change of p between consecutive time steps is below ``epsillon = 0.01`` deg/s.

    Parameters
    ----------
    job_name : str
        Loads Kernel job name.
    path_output : str
        Output directory of the Loads Kernel job (with trailing slash).

    Returns
    -------
    None
        Writes ``path_output + 'steady_state_roll_rate.csv'`` (one value per response for which a
        steady state was found) and shows one matplotlib figure per response.
    """
    import matplotlib.pyplot as plt
    import pandas as pd

    # Get responses
    responses = data_handling.load_hdf5_responses(job_name, path_output)

    steady_state_roll_rate_lst = []

    for response in responses:
        t = response['t']

        p = response['X'][:, 9]/np.pi*180.0  # roll rate p in deg/s
        q = response['X'][:, 10]/np.pi*180.0  # pitch rate q in deg/s
        r = response['X'][:, 11]/np.pi*180.0  # yaw rate r in deg/s

        plt.plot(t, p, label='p')
        plt.plot(t, q, label='q')
        plt.plot(t, r, label='r')

        plt.xlabel('Time [s]')
        plt.ylabel('Rate [deg/s]')

        plt.legend()

        plt.show()

        # Find steady-state roll rate
        epsillon = 0.01
        for idx, p_val in enumerate(p):
            if idx == 0:
                continue
            else:
                p_diff = p_val - p[idx-1]

                if abs(p_diff) < epsillon:
                    print('Steady-state roll rate is: ', p_val, ' deg/s')
                    steady_state_roll_rate = p_val
                    steady_state_roll_rate_lst.append(steady_state_roll_rate)
                    break

    # Save steady-state roll rate to file
    df = pd.DataFrame(steady_state_roll_rate_lst)
    df.to_csv(path_output + 'steady_state_roll_rate.csv', index=False, header=False)

    return


# --- Shape functions (Chebyshev polynomials); older, unfinished alternative to B-splines ---
def poly_func(eta, j):
    """Evaluate the Chebyshev polynomial of the first kind T_j at ``eta``.

    Uses the closed form valid for all real/complex arguments::

        T_j(eta) = [ (eta + sqrt(eta^2 - 1))^j + (eta - sqrt(eta^2 - 1))^j ] / 2

    (complex square root, so the result is complex with negligible imaginary part for
    ``|eta| <= 1``).

    Parameters
    ----------
    eta : float
        Normalised coordinate, typically in [-1, 1].
    j : int
        Polynomial order.

    Returns
    -------
    value : complex
        T_j(eta).
    """
    numerator = (eta + cm.sqrt(eta*eta - 1))**j + (eta - cm.sqrt(eta*eta - 1))**j
    denominator = 2
    return numerator/denominator


def mode_shape(i, j, n_span, n_chord):
    """Evaluate a 2D Chebyshev mode shape Z(xi, eta) = T_i(xi) * T_j(eta) on a regular grid.

    ``xi`` runs from -1 (local LE) to 1 (local TE) with ``n_chord`` points; ``eta`` from -1 to 1
    with ``n_span`` points (tip to tip for a symmetric lifting surface, or root to tip for a
    non-symmetric one).

    Parameters
    ----------
    i : int
        Chordwise polynomial order.
    j : int
        Spanwise polynomial order.
    n_span : int
        Number of points in spanwise direction.
    n_chord : int
        Number of points in chordwise direction.

    Returns
    -------
    poly_func_val : ndarray of complex (n_chord, n_span)
        Mode shape values; first index chordwise, second index spanwise.
    xi_lst : ndarray (n_chord,)
        Chordwise normalised coordinates.
    eta_lst : ndarray (n_span,)
        Spanwise normalised coordinates.
    """
    xi_lst = np.linspace(-1, 1, n_chord)  # from local leading edge to local trailing edge
    # from one tip to the other tip (symmetric lifting surface); from root to tip otherwise
    eta_lst = np.linspace(-1, 1, n_span)

    poly_func_val = np.zeros((xi_lst.shape[0], eta_lst.shape[0]), dtype=complex)

    for idx, xi in enumerate(xi_lst):
        for jdx, eta in enumerate(eta_lst):
            # idx indicates chordwise position, jdx indicates spanwise position
            poly_func_val[idx, jdx] = poly_func(xi, i) * poly_func(eta, j)

    return poly_func_val, xi_lst, eta_lst


def planform(xi_lst, eta_lst, poly_func_val, x_pos_lst, y_pos_lst):
    """Map mode-shape values to planform (x, y) positions (unfinished).

    Pairs every mode-shape value ``poly_func_val[idx, jdx]`` with the given planform coordinates
    ``x_pos_lst[idx, jdx]``, ``y_pos_lst[idx, jdx]``. The actual mapping of (xi, eta) to the
    planform is still a TODO; the inputs are simply copied. The origin of the wing is assumed at
    the LE of the root.

    Parameters
    ----------
    xi_lst : ndarray (n_chord,)
        Local chordwise coordinates (-1 at LE to 1 at TE).
    eta_lst : ndarray (n_span,)
        Local spanwise coordinates.
    poly_func_val : ndarray (n_chord, n_span)
        Mode-shape values.
    x_pos_lst : ndarray (n_chord, n_span)
        Planform x-positions.
    y_pos_lst : ndarray (n_chord, n_span)
        Planform y-positions.

    Returns
    -------
    mode_val_lst : ndarray (n_chord, n_span)
        Mode-shape values (copy of ``poly_func_val``).
    pos_val_lst : ndarray (2, n_chord, n_span)
        Stacked x and y positions.
    x_pos_single_val : ndarray (n_chord * n_span,)
        Flattened x-positions (spanwise-major order).
    y_pos_single_val : ndarray (n_chord * n_span,)
        Flattened y-positions.
    last_y : float
        Last flattened y-position (intended as the semi-span).
    mode_val_single_val : list
        Flattened mode-shape values.
    """
    mode_val_lst = np.zeros_like(poly_func_val)
    x_pos_val_lst = np.zeros_like(poly_func_val)
    y_pos_val_lst = np.zeros_like(poly_func_val)

    x_pos_single_val = []
    y_pos_single_val = []
    mode_val_single_val = []

    x_pos_num = poly_func_val.shape[0]

    for jdx, eta in enumerate(eta_lst):
        for idx, xi in enumerate(xi_lst):

            # Map into array of x and y positions
            mode_val_lst[idx, jdx] = poly_func_val[idx, jdx]
            x_pos_val_lst[idx, jdx] = x_pos_lst[idx, jdx]
            y_pos_val_lst[idx, jdx] = y_pos_lst[idx, jdx]

            # Save x and y positions in separate arrays
            x_pos_single_val.append(x_pos_lst[idx, jdx])
            y_pos_single_val.append(y_pos_lst[idx, jdx])
            mode_val_single_val.append(poly_func_val[idx, jdx])

        # TODO: Fix mapping of xi and eta to planform

    pos_val_lst = np.array([x_pos_val_lst, y_pos_val_lst])

    # FIX extraction of span and halfspan
    b = y_pos_lst[-1] + abs(y_pos_lst[0])  # full span
    # semispan = b/2 = y_pos_lst[-1] (as root is origin)

    return mode_val_lst, pos_val_lst, np.asarray(x_pos_single_val), np.asarray(y_pos_single_val), y_pos_single_val[-1], mode_val_single_val


# --- B-spline surface ---
# Obtained from https://gist.github.com/agjaeger/2d13e32ecb5fad77706b743cbd07e36e
# Written by Alex Jaeger, derived from http://paulbourke.net/geometry/spline/

class BSplineSurface:
    """Tensor-product B-spline surface defined by a matrix of 3D control points.

    The surface is::

        S(u, v) = sum_{i=0}^{nI} sum_{j=0}^{nJ} N_{i,tI}(u) * N_{j,tJ}(v) * P_{ij}

    with ``P_{ij}`` the control points (here ``(x, y, wj)``), ``N_{i,t}`` the B-spline basis
    functions of *order* ``t`` (polynomial degree ``t - 1``) computed with the Cox-de Boor
    recursion, and a clamped (open uniform) knot vector, so that the surface passes through the
    corner control points.

    Attributes
    ----------
    cm : ndarray (nI + 1, nJ + 1) of 3-vectors
        Control point matrix.
    cmSize : tuple
        Shape of ``cm``.
    nI, nJ : int
        Index of the last control point in the first / second direction.
    """

    def __init__(self, controlMatrix):
        """Store the control point matrix.

        Parameters
        ----------
        controlMatrix : ndarray (n_u, n_v) with dtype (float, 3)
            Control points ``(x, y, z)``; first index spanwise, second index chordwise in this
            application.

        Returns
        -------
        None
        """
        self.cm = controlMatrix
        self.cmSize = controlMatrix.shape
        self.nI = self.cmSize[0]-1
        self.nJ = self.cmSize[1]-1

    def interpolate(self, omSize, orderI, orderJ):
        """Sample the B-spline surface on a regular parameter grid.

        The parameter ranges are ``u in [0, nI - orderI + 2]`` and ``v in [0, nJ - orderJ + 2]``
        (the range of the clamped knot vectors) and are sampled with ``omSize[0]`` and
        ``omSize[1]`` equidistant values. Because the order-1 basis functions use half-open
        intervals, the basis vanishes at the upper parameter bound; the last row/column are
        therefore evaluated separately as the boundary B-spline curves of the last control
        column/row, and the last corner is set to the last control point.

        Parameters
        ----------
        omSize : tuple (int, int)
            Size of the output matrix (samples in first and second direction).
        orderI : int
            B-spline order in the first direction.
        orderJ : int
            B-spline order in the second direction.

        Returns
        -------
        om : ndarray omSize with dtype (float, 3)
            Surface points ``(x, y, z)`` at the sampled parameter values.
        """
        i = 0
        j = 0

        om = np.zeros(shape=omSize, dtype=(float, 3))

        # Parameter increments
        incI = (self.nI - orderI + 2) / float(omSize[0] - 1)
        incJ = (self.nJ - orderJ + 2) / float(omSize[1] - 1)

        knotsI = self._calcSplineKnots(self.nI, orderI)
        knotsJ = self._calcSplineKnots(self.nJ, orderJ)

        # Interior points: S(u, v) = sum_ki sum_kj N_ki(u) N_kj(v) P_ki,kj
        intervalI = 0
        for i in range(omSize[0]-1):
            intervalJ = 0
            for j in range(omSize[1]-1):
                cP = [0, 0, 0]

                for ki in range(self.cmSize[0]):
                    for kj in range(self.cmSize[1]):
                        bi = self._calcSplineBlend(ki, orderI, knotsI, intervalI)
                        bj = self._calcSplineBlend(kj, orderJ, knotsJ, intervalJ)

                        cP[0] += bi * bj * (self.cm[ki, kj][0])
                        cP[1] += bi * bj * (self.cm[ki, kj][1])
                        cP[2] += bi * bj * (self.cm[ki, kj][2])

                om[i, j] = cP
                intervalJ += incJ
            intervalI += incI

        # Last column (v = v_max): B-spline curve through the last control column
        intervalI = 0
        for i in range(omSize[0]-1):
            cP = [0, 0, 0]

            for ki in range(self.cmSize[0]):
                bi = self._calcSplineBlend(ki, orderI, knotsI, intervalI)

                cP[0] += self.cm[ki, self.nJ][0] * bi
                cP[1] += self.cm[ki, self.nJ][1] * bi
                cP[2] += self.cm[ki, self.nJ][2] * bi

            om[i, omSize[1]-1] = cP
            intervalI += incI

        om[omSize[0]-1, omSize[1]-1] = self.cm[self.nI, self.nJ]

        # Last row (u = u_max): B-spline curve through the last control row
        intervalJ = 0
        for j in range(omSize[1]-1):
            cP = [0, 0, 0]

            for kj in range(self.cmSize[1]):
                bj = self._calcSplineBlend(kj, orderJ, knotsJ, intervalJ)

                cP[0] += self.cm[self.nI, kj][0] * bj
                cP[1] += self.cm[self.nI, kj][1] * bj
                cP[2] += self.cm[self.nI, kj][2] * bj

            om[omSize[0]-1, j] = cP
            intervalJ += incJ

        om[omSize[0]-1, omSize[1]-1] = self.cm[self.nI, self.nJ]

        return om

    def _calcSplineKnots(self, numControlPoints, order):
        """Compute the clamped (open uniform) knot vector of a B-spline.

        With ``n = numControlPoints`` (index of the last control point) and order ``t`` the knot
        vector has ``n + t + 1`` entries::

            u_i = 0              for i < t
            u_i = i - t + 1      for t <= i <= n
            u_i = n - t + 2      for i > n

        Parameters
        ----------
        numControlPoints : int
            Index of the last control point (number of control points - 1).
        order : int
            B-spline order t (degree + 1).

        Returns
        -------
        knots : list of int (numControlPoints + order + 1,)
            Knot vector.
        """
        totalKnots = numControlPoints + order + 1

        knots = [0 for i in range(totalKnots)]
        for i in range(totalKnots):
            if i < order:
                knots[i] = 0
            elif i <= numControlPoints:
                knots[i] = i - order + 1
            elif i > numControlPoints:
                knots[i] = numControlPoints - order + 2

        return knots

    def _calcSplineBlend(self, k, t, u, v):
        """Evaluate the B-spline basis function N_{k,t}(v) with the Cox-de Boor recursion.

        ::

            N_{k,1}(v) = 1 if u_k <= v < u_{k+1} else 0
            N_{k,t}(v) = (v - u_k) / (u_{k+t-1} - u_k) * N_{k,t-1}(v)
                       + (u_{k+t} - v) / (u_{k+t} - u_{k+1}) * N_{k+1,t-1}(v)

        Terms with a zero denominator (repeated knots) are omitted (0/0 := 0).

        Parameters
        ----------
        k : int
            Basis function (control point) index.
        t : int
            Order of the basis function.
        u : sequence of float
            Knot vector.
        v : float
            Parameter value.

        Returns
        -------
        value : float
            N_{k,t}(v).
        """
        value = 0

        if t == 1:
            if (u[k] <= v) and (v < u[k+1]):
                value = 1
            else:
                value = 0
        else:
            if (u[k+t-1] == u[k]) and (u[k+t] == u[k+1]):
                value = 0
            elif u[k+t-1] == u[k]:
                value = (u[k+t]-v) / (u[k+t]-u[k+1]) * self._calcSplineBlend(k+1, t-1, u, v)
            elif u[k+t] == u[k+1]:
                value = (v-u[k]) / (u[k+t-1]-u[k]) * self._calcSplineBlend(k, t-1, u, v)
            else:
                value = (v-u[k]) / (u[k+t-1]-u[k]) * self._calcSplineBlend(k, t-1, u, v) + \
                        (u[k+t]-v) / (u[k+t]-u[k+1]) * self._calcSplineBlend(k+1, t-1, u, v)
        return value


# Testing: post-process the roll rates of a Loads Kernel job
if __name__ == '__main__':
    job_name = 'ONERA_SBW_roll'
    path_output = 'C:/Users/stefanboer/OneDrive - Delft University of Technology/PhD/Loads Kernel/Models/U-Harward/Testing/output/'
    store_rates(job_name, path_output)
