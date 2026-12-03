"""
Written by Stefan de Boer
TU Delft Aerospace Engineering, ASM, Group De Breuker
Date: 1 May 2024

Old implementation of the B-spline downwash surface mapped to the DLM collocation points.

Superseded by ``Create_B_spline.py`` (geomdl-based, Piegl & Tiller algorithms) and
``Create_B_spline_V2.py``. Kept for reference. Differences with ``Create_B_spline.py``:

* ``Bspline_Surface_on_DLM_mesh`` takes an extra first argument ``outputMatrixSize`` (shape of
  the sampled surface grid) and prints timing information of each step.
* The B-spline surface is evaluated with the ``BSplineSurface`` class adapted from A. Jaeger's
  gist (derived from Paul Bourke's spline code, http://paulbourke.net/geometry/spline/):

  - ``calcSplineKnots2`` builds a clamped uniform *integer* knot vector for ``n + 1`` control
    points and order ``t`` (= degree + 1): ``t`` zeros, then ``1, 2, ..., n - t + 1``, then
    ``t`` times ``n - t + 2``.
  - ``calcSplineBlend2`` evaluates the basis (blending) function ``N_{k,t}(v)`` with the
    recursive Cox-de Boor formula (``N_{k,1} = 1`` on ``[u_k, u_{k+1})``, zero-length knot
    intervals are skipped).
  - ``interpolate_numba`` samples the surface ``S(vi, vj) = sum_k sum_l N_{k,tI}(vi)
    N_{l,tJ}(vj) P_{kl}`` on a regular parameter grid; because the basis functions are defined
    on half-open intervals, the last row/column of the output are filled separately with the
    edge control points.

* ``downwash_mapping`` takes the surface as a 3D grid ``(nI, nJ, 3)`` instead of a list of points.

The control-point grid (``control_point_matrix``) is identical: 4 chordwise control points
(LE, 1/3c, 2/3c, TE collocation points) per selected spanwise strip, z = downwash design
variable.
"""

import numpy as np

# For interpolation of continuous surface to map to DLM surface
from scipy.interpolate import griddata

from numba import jit, njit

import time


@jit(forceobj=True)
def Bspline_Surface_on_DLM_mesh(outputMatrixSize, control_points, index_wing, downwash_point_j_x, downwash_point_j_y, n_spanwise_panels, n_chordwise_panels, polyOrderX, polyOrderY):
    """Create a B-spline downwash surface and map it to the DLM collocation points.

    Steps: build the control-point grid, sample the B-spline surface on an
    ``outputMatrixSize`` grid with ``BSplineSurface.interpolate`` and map it to the collocation
    points by nearest-neighbour interpolation. Prints the wall time of each step.

    Parameters
    ----------
    outputMatrixSize : tuple of int (2,)
        Number of surface samples in the spanwise and chordwise parametric directions.
    control_points : array_like (n_cp_span, 4)
        Downwash values of the control points (LE, 1/3c, 2/3c, TE) per spanwise station.
    index_wing : numpy.ndarray of int (n_cp_span,)
        Spanwise strip indices of the control-point rows (left tip to right tip).
    downwash_point_j_x, downwash_point_j_y : numpy.ndarray (n_panels,)
        Collocation point coordinates, ``n_chordwise_panels`` consecutive entries per strip.
    n_spanwise_panels : int
        Number of spanwise strips.
    n_chordwise_panels : int
        Number of chordwise panels per strip.
    polyOrderX, polyOrderY : int
        B-spline order (``t`` in Bourke's notation) in the first (spanwise) and second
        (chordwise) grid direction.

    Returns
    -------
    grid_z1 : numpy.ndarray (n_panels,)
        Downwash ``wj`` at each collocation point.
    inputGrid : numpy.ndarray (n_cp_span, 4, 3)
        Control-point grid ``(x, y, wj)``.
    """
    start1 = time.time()
    # Generate control point grid
    inputGrid = control_point_matrix(control_points, index_wing, downwash_point_j_x, downwash_point_j_y, n_spanwise_panels, n_chordwise_panels)
    stop1 = time.time()
    print("Time to create control point matrix: ", stop1 - start1)

    start2 = time.time()
    # Generate B-spline surface for wing
    bss = BSplineSurface(inputGrid)
    downwash_surface = bss.interpolate(outputMatrixSize, polyOrderX, polyOrderY)
    stop2 = time.time()
    print("Time to create B-spline surface: ", stop2 - start2)

    start3 = time.time()
    # Map surface to DLM mesh
    grid_z1 = downwash_mapping(downwash_surface, downwash_point_j_x, downwash_point_j_y)
    stop3 = time.time()
    print("Time to map surface to DLM mesh: ", stop3 - start3)

    print("Total time to create B-spline surface and map to DLM mesh: ", stop3 - start1)
    # grid_z1: downwash level at each collocation point

    return grid_z1, inputGrid


# --- Functions from the B-spline surface class, moved out so numba can be applied ---

@njit
def calcSplineKnots2(numControlPoints, order):
    """Calculate the (clamped, uniform, integer) knot vector for the B-spline basis functions.

    For ``n = numControlPoints`` (index of the last control point) and order ``t`` the knot
    vector has ``n + t + 1`` entries: ``u_i = 0`` for ``i < t``, ``u_i = i - t + 1`` for
    ``t <= i <= n`` and ``u_i = n - t + 2`` for ``i > n``.

    Parameters
    ----------
    numControlPoints : int
        Number of control points minus one (``n``).
    order : int
        B-spline order ``t`` (degree + 1).

    Returns
    -------
    knots : numpy.ndarray (n + t + 1,)
        Knot vector.
    """
    totalKnots = numControlPoints + order + 1

    knots = np.zeros(totalKnots)

    for i in range(totalKnots):
        if i < order:
            knots[i] = 0
        elif i <= numControlPoints:
            knots[i] = i - order + 1
        elif i > numControlPoints:
            knots[i] = numControlPoints - order + 2

    return knots


@njit
def calcSplineBlend2(k, t, u, v):
    """Evaluate the B-spline basis (blending) function ``N_{k,t}(v)`` recursively.

    Cox-de Boor recursion:
    ``N_{k,1}(v) = 1`` if ``u_k <= v < u_{k+1}`` else 0, and
    ``N_{k,t}(v) = (v - u_k)/(u_{k+t-1} - u_k) N_{k,t-1}(v)
    + (u_{k+t} - v)/(u_{k+t} - u_{k+1}) N_{k+1,t-1}(v)``,
    where terms with a zero-length knot interval are dropped.

    Parameters
    ----------
    k : int
        Index of the basis function (control point).
    t : int
        Order of the basis function.
    u : numpy.ndarray
        Knot vector.
    v : float
        Parameter value.

    Returns
    -------
    value : float
        Basis function value.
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
            value = (u[k+t]-v) / (u[k+t]-u[k+1]) * calcSplineBlend2(k+1,t-1,u,v)
        elif u[k+t] == u[k+1]:
            value = (v-u[k]) / (u[k+t-1]-u[k]) * calcSplineBlend2(k,t-1,u,v)
        else:
            value = (v-u[k]) / (u[k+t-1]-u[k]) * calcSplineBlend2(k,t-1,u,v) + \
                    (u[k+t]-v) / (u[k+t]-u[k+1]) * calcSplineBlend2(k+1,t-1,u,v)
    return value


def interpolate_numba(self, omSize, orderI, orderJ):
    """Sample the B-spline surface defined by ``self.cm`` on a regular parameter grid.

    The parameter ranges ``[0, nI - orderI + 2]`` and ``[0, nJ - orderJ + 2]`` are divided into
    ``omSize - 1`` equal increments. Interior points are the double sum of the blending
    functions times the control points. Because ``N_{k,1}`` is defined on half-open intervals
    the basis vanishes at the end of the range, so the last column (``j = omSize[1]-1``) and
    last row (``i = omSize[0]-1``) are computed as 1D B-spline curves of the last column/row of
    control points, and the last corner point is set to the last control point.

    Parameters
    ----------
    self : BSplineSurface
        Surface object providing ``cm``, ``cmSize``, ``nI`` and ``nJ``.
    omSize : tuple of int (2,)
        Shape of the output grid.
    orderI, orderJ : int
        B-spline order in the first and second direction.

    Returns
    -------
    om : numpy.ndarray (omSize[0], omSize[1], 3)
        Sampled surface points ``(x, y, wj)``.
    """
    om = np.zeros(shape=omSize, dtype=(float, 3))

    incI = (self.nI - orderI + 2) / float(omSize[0] - 1)
    incJ = (self.nJ - orderJ + 2) / float(omSize[1] - 1)

    knotsI = calcSplineKnots2(self.nI, orderI)
    knotsJ = calcSplineKnots2(self.nJ, orderJ)

    # --- Interior points ---
    intervalI = 0
    for i in range(omSize[0]-1):
        intervalJ = 0
        for j in range(omSize[1]-1):
            cP = [0, 0, 0]

            for ki in range(self.cmSize[0]):
                for kj in range(self.cmSize[1]):
                    bi = calcSplineBlend2(ki, orderI, knotsI, intervalI)
                    bj = calcSplineBlend2(kj, orderJ, knotsJ, intervalJ)

                    cP[0] += bi * bj * (self.cm[ki, kj][0])
                    cP[1] += bi * bj * (self.cm[ki, kj][1])
                    cP[2] += bi * bj * (self.cm[ki, kj][2])

            om[i, j] = cP
            intervalJ += incJ
        intervalI += incI

    # --- Last column (j = end) ---
    intervalI = 0
    for i in range(omSize[0]-1):
        cP = [0, 0, 0]

        for ki in range(self.cmSize[0]):
            bi = calcSplineBlend2(ki, orderI, knotsI, intervalI)

            cP[0] += self.cm[ki, self.nJ][0] * bi
            cP[1] += self.cm[ki, self.nJ][1] * bi
            cP[2] += self.cm[ki, self.nJ][2] * bi

        om[i,omSize[1]-1] = cP
        intervalI += incI

    om[omSize[0]-1, omSize[1]-1] = self.cm[self.nI, self.nJ]

    # --- Last row (i = end) ---
    intervalJ = 0
    for j in range(omSize[1]-1):
        cP = [0, 0, 0]

        for kj in range(self.cmSize[1]):
            bj = calcSplineBlend2(kj, orderJ, knotsJ, intervalJ)

            cP[0] += self.cm[self.nI, kj][0] * bj
            cP[1] += self.cm[self.nI, kj][1] * bj
            cP[2] += self.cm[self.nI, kj][2] * bj

        om[omSize[0]-1, j] = cP
        intervalJ += incJ

    om[omSize[0]-1, omSize[1]-1] = self.cm[self.nI, self.nJ]

    return om


# B-Spline surface
#   Original function obtained from https://gist.github.com/agjaeger/2d13e32ecb5fad77706b743cbd07e36e
#   Written by Alex Jaeger, derived from http://paulbourke.net/geometry/spline/
#   Adapted to allow for numba implementation

class BSplineSurface:
    """B-spline surface defined by a grid of control points (adapted from A. Jaeger / P. Bourke).

    Attributes
    ----------
    cm : numpy.ndarray (nI + 1, nJ + 1, 3)
        Control-point matrix.
    cmSize : tuple of int
        Shape of ``cm``.
    nI, nJ : int
        Index of the last control point in the first and second direction.
    """

    def __init__(self, controlMatrix):
        """Store the control-point matrix and its dimensions.

        Parameters
        ----------
        controlMatrix : numpy.ndarray (nI + 1, nJ + 1, 3)
            Control points ``(x, y, z)``.

        Returns
        -------
        None
        """
        self.cm = controlMatrix
        self.cmSize = controlMatrix.shape
        self.nI = self.cmSize[0]-1
        self.nJ = self.cmSize[1]-1

    def interpolate(self, omSize, orderI, orderJ):
        """Return a matrix of size ``omSize`` sampling the B-spline surface of the control matrix.

        Parameters
        ----------
        omSize : tuple of int (2,)
            Shape of the output grid.
        orderI, orderJ : int
            B-spline order in the first and second direction.

        Returns
        -------
        om : numpy.ndarray (omSize[0], omSize[1], 3)
            Sampled surface points.
        """
        om = interpolate_numba(self, omSize, orderI, orderJ)

        return om


@jit(forceobj=True)
def control_point_matrix(control_points_array, index_wing, downwash_point_j_x, downwash_point_j_y, n_spanwise_panels, n_chordwise_panels):
    """Build the B-spline control-point grid on the wing planform.

    For each selected spanwise strip four chordwise control points are placed at the LE
    collocation point, 1/3 and 2/3 of the LE-TE distance and the TE collocation point (all at
    the y-coordinate of the LE collocation point); their z-coordinate is the downwash value.
    Identical to ``Create_B_spline.control_point_matrix``.

    Parameters
    ----------
    control_points_array : array_like (n_cp_span, 4)
        Downwash values of the control points.
    index_wing : numpy.ndarray of int (n_cp_span,)
        Spanwise strip indices of the control-point rows (left tip to right tip).
    downwash_point_j_x, downwash_point_j_y : numpy.ndarray (n_panels,)
        Collocation point coordinates, ``n_chordwise_panels`` consecutive entries per strip.
    n_spanwise_panels : int
        Number of spanwise strips (unused).
    n_chordwise_panels : int
        Number of chordwise panels per strip.

    Returns
    -------
    inputGrid : numpy.ndarray (n_cp_span, 4, 3)
        Control points ``(x, y, wj)``.
    """
    # Collocation points of the LE and TE panel of every spanwise strip
    LE_wj_x = downwash_point_j_x[::n_chordwise_panels]
    LE_wj_y = downwash_point_j_y[::n_chordwise_panels]

    TE_wj_x = downwash_point_j_x[n_chordwise_panels-1::n_chordwise_panels]
    TE_wj_y = downwash_point_j_y[n_chordwise_panels-1::n_chordwise_panels]

    # Single downwash surface for the whole wing.
    # TODO: Check which locations of control points I want to use and how many

    # Control-point grid: (number of spanwise positions, 4 chordwise positions), each entry (x, y, z)
    inputGrid = np.zeros((int(index_wing.shape[0]), 4), dtype=(np.float_, 3))
    i = 0
    for idx in index_wing:

        control_downwash = control_points_array[i]

        # Control point at LE
        inputGrid[i,0] = np.array([LE_wj_x[idx], LE_wj_y[idx], control_downwash[0]])

        # Control point at 1/3 of chord
        one_third_chord_loc_x = (TE_wj_x[idx] - LE_wj_x[idx])/3 + LE_wj_x[idx]
        one_third_chord_loc_y = LE_wj_y[idx]
        inputGrid[i,1] = np.array([one_third_chord_loc_x, one_third_chord_loc_y, control_downwash[1]])

        # Control point at 2/3 of chord
        two_third_chord_loc_x = (TE_wj_x[idx] - LE_wj_x[idx]) * 2/3 + LE_wj_x[idx]
        two_third_chord_loc_y = LE_wj_y[idx]
        inputGrid[i,2] = np.array([two_third_chord_loc_x, two_third_chord_loc_y, control_downwash[2]])

        # Control point at TE
        inputGrid[i,3] = np.array([TE_wj_x[idx], TE_wj_y[idx], control_downwash[3]])

        i += 1

    return inputGrid


@jit(forceobj=True)
def downwash_mapping(downwash_surface, downwash_point_j_x, downwash_point_j_y):
    """Map the sampled B-spline surface grid to the DLM collocation points.

    The surface grid is flattened into a point cloud ``(x, y)`` with values ``wj`` and the
    collocation points get the value of the nearest surface point
    (``scipy.interpolate.griddata``, ``method='nearest'``).

    Parameters
    ----------
    downwash_surface : numpy.ndarray (nI, nJ, 3)
        Sampled surface points ``(x, y, wj)``.
    downwash_point_j_x, downwash_point_j_y : numpy.ndarray (n_panels,)
        Collocation point coordinates.

    Returns
    -------
    grid_z1 : numpy.ndarray (n_panels,)
        Downwash at each collocation point.
    """
    size_of_downwash_surface = downwash_surface.shape
    total_size = size_of_downwash_surface[0]*size_of_downwash_surface[1]
    # Pre-assign arrays
    x_coord = np.array([])
    y_coord = np.array([])
    wj_coord = np.array([])
    points = np.empty((0, 2), float)

    # Create point cloud to be used as input for interpolation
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

    # Locations at which interpolation is to be performed
    grid_x = downwash_point_j_x
    grid_y = downwash_point_j_y

    # Perform interpolation
    # Alternative: method='linear' or method='cubic' (these produce NaN for the current output matrix size)
    grid_z1 = griddata(points, wj_coord, (grid_x, grid_y), method='nearest')

    # TODO: Determine which type of interpolation will be used --> the grid_z1 is the only interpolation which does not cause NaN to occur using the current output matrix size

    return grid_z1
