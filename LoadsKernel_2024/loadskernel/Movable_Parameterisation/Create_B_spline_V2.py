#
# Created on Wed Apr 10 2024
#
# Copyright (c) 2024 Aerospace Structures and Materials, TU Delft Aerospace Engineering
# Created by Stefan de Boer
# Group De Breuker
#

"""
In this python script the B-spline surface is generated and mapped to the DLM mesh.

Based on the input, a B-spline surface is generated in a specific (movable) region and mapped to
the DLM panels coinciding with the movable region. To speed up the generation, numba has been
applied to several of the subfunctions.

Mathematics
-----------
The downwash field of a movable region is a tensor-product B-spline surface

    S(u, v) = sum_i sum_j N_{i,p}(u) N_{j,q}(v) P_{ij},

with control points ``P_{ij} = (x_ij, y_ij, wj_ij)``: ``i`` runs over the spanwise stations
(parametric direction ``u``, degree ``p = polyOrderX``) and ``j`` over the chordwise positions
(direction ``v``, degree ``q = polyOrderY``). The z-components ``wj_ij`` are the design variables.
The basis functions ``N`` follow from the Cox-de Boor recursion on clamped uniform knot vectors
(``p + 1`` repeated end knots, ``m = n + p + 1``), so the surface edges coincide with the first and
last rows/columns of control points (the movable LE/TE and the side edges).

Workflow of ``Bspline_Surface_on_DLM_mesh``:

1. ``fill_inputGrid``: control points are placed on ``n_spanwise_positions`` stations along the
   given leading-edge (``LE``) and trailing-edge (``TE``) lines of the movable region, with
   ``n_chordwise_positions`` equally spaced points between LE and TE at each station.
2. A ``geomdl.BSpline.Surface`` is used as container (degrees, control points, knot vectors) and
   evaluated on a ``sample_size x sample_size`` parametric grid with the numba versions of
   Algorithms A2.1/A2.2/A3.5 of Piegl & Tiller (``evaluate``).
3. ``downwash_mapping``: nearest-neighbour mapping of the sampled surface onto the collocation
   points of the DLM panels inside the movable region (``movable_panel_idx_lst``).

Changes with respect to ``Create_B_spline.py``
---------------------------------------------
* Control points are defined on an arbitrary movable region (LE/TE lines) with an arbitrary number
  of chordwise control points (``fill_inputGrid`` replaces ``control_point_matrix``), instead of
  4 fixed chordwise points per selected strip over the whole wing.
* The sample size is an explicit argument.
* Only the panels inside the movable region are mapped, and the sampled surface is also returned.
* New helper ``extract_control_points`` for plotting.
The B-spline evaluation routines (``generate_knot_vector`` ... ``evaluate``) are identical.
"""

import numpy as np

# For interpolation of continuous surface to map to DLM surface
from scipy.interpolate import griddata

from numba import jit, njit

# B-spline surface container (from NURBS-Python package)
from geomdl import BSpline


@jit(forceobj=True)
def Bspline_Surface_on_DLM_mesh(control_points, LE, TE, downwash_point_j_x, downwash_point_j_y, n_spanwise_positions, n_chordwise_positions, movable_panel_idx_lst, polyOrderX, polyOrderY, sample_size):
    """Create a B-spline downwash surface on a movable region and map it to its DLM panels.

    Builds the control-point grid between the LE and TE lines (``fill_inputGrid``), sets up a
    clamped uniform ``geomdl`` B-spline surface, evaluates it over the valid parameter range on a
    ``sample_size x sample_size`` grid and maps the result to the collocation points of the
    movable panels.

    Parameters
    ----------
    control_points : array_like (n_spanwise_positions, n_chordwise_positions)
        Downwash value (design variable) at each control point.
    LE, TE : numpy.ndarray (n_spanwise_positions, >=2)
        Points (x, y, ...) on the leading and trailing edge of the movable region at each
        spanwise control-point station.
    downwash_point_j_x, downwash_point_j_y : numpy.ndarray (n_panels,)
        x and y coordinates of all DLM collocation points.
    n_spanwise_positions : int
        Number of spanwise control-point stations.
    n_chordwise_positions : int
        Number of chordwise control points per station.
    movable_panel_idx_lst : array_like of int (n_movable_panels,)
        Indices (into ``downwash_point_j_x/y``) of the panels inside the movable region.
    polyOrderX, polyOrderY : int
        B-spline degree in the spanwise (u) and chordwise (v) direction.
    sample_size : int
        Number of surface evaluation points in each parametric direction.

    Returns
    -------
    grid_z1 : numpy.ndarray (n_movable_panels,)
        Downwash ``wj`` at the collocation points of the movable panels.
    downwash_surface : numpy.ndarray (sample_size**2, 3)
        Sampled surface points ``(x, y, wj)``.
    inputGrid : numpy.ndarray (n_spanwise_positions, n_chordwise_positions, 3)
        Control-point grid.
    """
    inputGrid = fill_inputGrid(LE, TE, control_points, n_spanwise_positions, n_chordwise_positions)

    # Create a BSpline surface instance
    surf = BSpline.Surface();

    # Set degrees
    surf.degree_u = polyOrderX;
    surf.degree_v = polyOrderY;

    # Get the control points from the generated grid
    surf.ctrlpts2d = list(inputGrid);

    # Set (clamped, uniform) knot vectors
    clamped = True
    surf.knotvector_u = generate_knot_vector(surf.degree_u, surf.ctrlpts_size_u, clamped)
    surf.knotvector_v = generate_knot_vector(surf.degree_v, surf.ctrlpts_size_v, clamped)

    # Set sample size
    surf.sample_size = sample_size

    # Valid parametric range [u_p, u_{m-p}] in both directions
    start_u = surf.knotvector_u[surf.degree_u]
    stop_u = surf.knotvector_u[-(surf.degree_u + 1)]
    start_v = surf.knotvector_v[surf.degree_v]
    stop_v = surf.knotvector_v[-(surf.degree_v + 1)]

    start = (start_u, start_v)
    stop = (stop_u, stop_v)
    datadict = surf.data

    # Evaluate the surface (to extract the points of the surface)
    downwash_surface = evaluate(datadict, start, stop)

    # Map surface to DLM mesh
    grid_z1 = downwash_mapping(downwash_surface, downwash_point_j_x, downwash_point_j_y, movable_panel_idx_lst)

    return grid_z1, downwash_surface, inputGrid


@jit(forceobj=True)
def fill_inputGrid(LE, TE, cp_downwash_level, n_spanwise_positions, n_chordwise_positions):
    """Fill the control-point grid of the movable region.

    At each spanwise station ``idx`` the control points are equally spaced in x between
    ``LE[idx, 0]`` and ``TE[idx, 0]`` (``n_chordwise_positions`` points, LE and TE included), all at
    y = ``LE[idx, 1]``; the z-coordinate is the corresponding downwash level. As a baseline 4
    control points are used in chordwise direction.

    Parameters
    ----------
    LE, TE : numpy.ndarray (n_spanwise_positions, >=2)
        Leading and trailing edge points of the movable region influenced by the B-spline.
    cp_downwash_level : array_like (n_spanwise_positions, n_chordwise_positions)
        Downwash at each control point.
    n_spanwise_positions : int
        Number of spanwise stations.
    n_chordwise_positions : int
        Number of chordwise control points per station.

    Returns
    -------
    inputGrid : numpy.ndarray (n_spanwise_positions, n_chordwise_positions, 3)
        Control points ``(x, y, wj)``.
    """
    LE_x = LE[:, 0]
    LE_y = LE[:, 1]

    TE_x = TE[:, 0]
    TE_y = TE[:, 1]

    # Control-point grid: (number of spanwise positions, number of chordwise positions), each (x, y, z).
    # The first and last chordwise entries correspond to the LE and TE so that the surface follows the region.
    inputGrid = np.zeros((int(n_spanwise_positions), int(n_chordwise_positions)), dtype=(np.float64, 3))
    for idx in range(n_spanwise_positions):

        # Create equally spaced CP in chordwise direction
        chord_CP_pos = np.linspace(LE_x[idx], TE_x[idx], n_chordwise_positions)

        # Loop over all chordwise positions and assign the downwash level to the control points
        for jdx, chord_pos in enumerate(chord_CP_pos):
            # Get the downwash level at the control points at the same spanwise position (accessed by idx)
            control_downwash = cp_downwash_level[idx]

            inputGrid[idx, jdx] = np.array([chord_pos, LE_y[idx], control_downwash[jdx]])

    return inputGrid


def extract_control_points(inputGrid):
    """Split the control-point grid into x, y and wj arrays (for plotting).

    Parameters
    ----------
    inputGrid : numpy.ndarray (n_span, n_chord, 3)
        Control-point grid.

    Returns
    -------
    control_point_x, control_point_y, control_point_wj : numpy.ndarray (n_span, n_chord)
        x, y and downwash components of the control points.
    """
    control_point_x = []
    control_point_y = []
    control_point_wj = []

    for idx in range(inputGrid.shape[0]):
        control_point_x.append(inputGrid[idx, :, 0])
        control_point_y.append(inputGrid[idx, :, 1])
        control_point_wj.append(inputGrid[idx, :, 2])

    control_point_x = np.asarray(control_point_x)
    control_point_y = np.asarray(control_point_y)
    control_point_wj = np.asarray(control_point_wj)

    return control_point_x, control_point_y, control_point_wj


@jit(forceobj=True)
def downwash_mapping(downwash_surface, downwash_point_j_x, downwash_point_j_y, movable_panel_idx_lst):
    """Map the sampled B-spline surface to the collocation points of the movable panels.

    Each movable-panel collocation point gets the ``wj`` value of the nearest sampled surface
    point in the x-y plane (``scipy.interpolate.griddata``, ``method='nearest'``).

    Parameters
    ----------
    downwash_surface : numpy.ndarray (n_samples, 3)
        B-spline surface points ``(x, y, wj)``.
    downwash_point_j_x, downwash_point_j_y : numpy.ndarray (n_panels,)
        DLM collocation point x, y coordinates.
    movable_panel_idx_lst : array_like of int (n_movable_panels,)
        Indices of the DLM panels inside the movable region (same indexing as
        ``downwash_point_j_x/y``).

    Returns
    -------
    grid_z1 : numpy.ndarray (n_movable_panels,)
        Downwash at the movable-panel collocation points.
    """
    # Downwash (B-Spline) surface properties
    points = downwash_surface[:, :2]  # x and y coordinates
    wj_coord = downwash_surface[:, 2]

    # Points to which the downwash surface is splined
    grid_x = downwash_point_j_x[movable_panel_idx_lst]
    grid_y = downwash_point_j_y[movable_panel_idx_lst]

    # Perform interpolation
    grid_z1 = griddata(points, wj_coord, (grid_x, grid_y), method='nearest')

    return grid_z1


# --- B-spline functions (adapted from NURBS-Python / geomdl, sped up with numba) ---

@jit(forceobj=True)
def generate_knot_vector(degree, num_ctrlpts, clamped_cond):
    """Generate an equally spaced knot vector.

    Uses the relation ``m = n + p + 1`` with ``p`` the degree, ``n + 1`` the number of control
    points and ``m + 1`` the number of knots. For a clamped vector the end knots 0 and 1 are
    repeated ``p + 1`` times (``p`` extra repeats plus the end points of the linspace) and
    ``n - p`` interior knots are equally spaced; an unclamped vector is fully uniform on [0, 1].

    Parameters
    ----------
    degree : int
        B-spline degree ``p``.
    num_ctrlpts : int
        Number of control points ``n + 1``.
    clamped_cond : bool
        True for a clamped knot vector (default behaviour in geomdl), False for unclamped.

    Returns
    -------
    knot_vector : numpy.ndarray (num_ctrlpts + degree + 1,)
        Knot vector.
    """
    if degree == 0 or num_ctrlpts == 0:
        raise ValueError("Input values should be different than zero.")

    clamped = clamped_cond  # Default == True

    # Number of repetitions at the start and end of the array
    num_repeat = degree

    # Number of knots in the middle
    num_segments = num_ctrlpts - (degree + 1)

    if not clamped:
        # No repetitions at the start and end
        num_repeat = 0
        # Should conform the rule: m = n + p + 1
        num_segments = degree + num_ctrlpts - 1

    # First knots
    knot_vector = np.array([0.0 for _ in range(0, num_repeat)])

    knot_vector = np.concatenate((knot_vector, np.linspace(0.0, 1.0, num_segments + 2)))

    # Last knots
    knot_vector = np.concatenate((knot_vector, [1.0 for _ in range(0, num_repeat)]))

    return knot_vector


@njit
def find_span_linear(degree, knot_vector, num_ctrlpts, knots):
    """Find the knot span index of each parameter value (linear search).

    Algorithm A2.1 of Piegl & Tiller: for parameter ``u`` returns the index ``i`` with
    ``u_i <= u < u_{i+1}`` (clipped to ``num_ctrlpts - 1`` at the end of the range).

    Parameters
    ----------
    degree : int
        B-spline degree ``p``.
    knot_vector : array_like
        Knot vector ``U``.
    num_ctrlpts : int
        Number of control points in this direction.
    knots : numpy.ndarray
        Parameter values at which the surface is evaluated.

    Returns
    -------
    spans : list of int
        Knot span index for each parameter value.
    """
    spans = []
    for knot in knots:
        span = degree + 1  # Knot span index starts from zero
        while span < num_ctrlpts and knot_vector[span] <= knot:
            span += 1
        span = span - 1

        spans.append(span)

    return spans


@njit
def basis_functions(degree, knot_vector, spans, knots):
    """Compute the non-vanishing B-spline basis functions for a list of parameters.

    Implementation of Algorithm A2.2 of Piegl & Tiller (Cox-de Boor recursion in triangular
    form): for parameter ``u`` in span ``i`` it returns ``[N_{i-p,p}(u), ..., N_{i,p}(u)]``,
    using ``left[j] = u - u_{i+1-j}`` and ``right[j] = u_{i+j} - u``. Originally a geomdl
    wrapper around a single-parameter function, merged into one function for numba.

    Parameters
    ----------
    degree : int
        B-spline degree ``p``.
    knot_vector : array_like
        Knot vector ``U``.
    spans : list of int
        Knot span of each parameter value (from ``find_span_linear``).
    knots : numpy.ndarray
        Parameter values.

    Returns
    -------
    basis : list of list of float (n_params, degree + 1)
        Non-zero basis function values for each parameter.
    """
    basis = []
    for span, knot in zip(spans, knots):
        left = [0.0 for _ in range(degree + 1)]
        right = [0.0 for _ in range(degree + 1)]
        N = [1.0 for _ in range(degree + 1)]  # N[0] = 1.0 by definition

        for j in range(1, degree + 1):
            left[j] = knot - knot_vector[span + 1 - j]
            right[j] = knot_vector[span + j] - knot
            saved = 0.0
            for r in range(0, j):
                temp = N[r] / (right[r + 1] + left[j - r])
                N[r] = saved + right[r + 1] * temp
                saved = left[j - r] * temp
            N[j] = saved

        basis.append(N)
    return basis


def get_spans_and_basis_functions(pdimension, degree, knotvector, size, start, stop, sample_size):
    """Compute knot spans and basis functions on the evaluation grid in every parametric direction.

    First part of Algorithm A3.5 of Piegl & Tiller: in each parametric direction ``sample_size``
    equally spaced parameters between ``start`` and ``stop`` are generated, and their spans and
    non-zero basis functions are computed.

    Parameters
    ----------
    pdimension : int
        Number of parametric dimensions (2 for a surface).
    degree : sequence of int (pdimension,)
        Degree in each direction.
    knotvector : sequence of array_like (pdimension,)
        Knot vector in each direction.
    size : sequence of int (pdimension,)
        Number of control points in each direction.
    start, stop : sequence of float (pdimension,)
        Parametric evaluation range in each direction.
    sample_size : sequence of int (pdimension,)
        Number of evaluation points in each direction.

    Returns
    -------
    spans : numpy.ndarray (pdimension, sample_size)
        Knot spans.
    basis : numpy.ndarray (pdimension, sample_size, degree + 1)
        Basis function values (requires equal sample size / degree in all directions to form a
        regular array).
    """
    spans = [[] for _ in range(pdimension)]
    basis = [[] for _ in range(pdimension)]
    for idx in range(pdimension):
        knots = np.linspace(start[idx], stop[idx], sample_size[idx])
        spans[idx] = find_span_linear(degree[idx], knotvector[idx], size[idx], knots)
        basis[idx] = basis_functions(degree[idx], knotvector[idx], spans[idx], knots)

    # NOTE (cleanup): np.asanyarray(basis) is ragged (and raises in NumPy >= 1.24) if the degrees
    # or sample sizes differ between the u and v directions.
    return np.asanyarray(spans), np.asanyarray(basis)


@njit
def get_eval_points(spans, basis, degree, ctrlpts, size, dimension):
    """Evaluate the tensor-product surface on the parametric grid.

    Second part of Algorithm A3.5 of Piegl & Tiller:
    ``S(u_i, v_j) = sum_k sum_l N_k(u_i) N_l(v_j) P[span_u - p + k, span_v - q + l]``, with the
    control points stored in a flat list (v index running fastest).

    Parameters
    ----------
    spans : numpy.ndarray (2, n_samples)
        Knot spans in u and v.
    basis : numpy.ndarray (2, n_samples, degree + 1)
        Basis function values in u and v.
    degree : sequence of int (2,)
        Degrees in u and v.
    ctrlpts : list of list of float (n_ctrlpts, dimension)
        Flattened control points.
    size : sequence of int (2,)
        Number of control points in u and v.
    dimension : int
        Spatial dimension of the control points (3 here).

    Returns
    -------
    eval_points : list of list of float (n_samples_u * n_samples_v, dimension)
        Surface points, u index running slowest.
    """
    eval_points = []
    for i in range(len(spans[0])):
        idx_u = spans[0][i] - degree[0]
        for j in range(len(spans[1])):
            idx_v = spans[1][j] - degree[1]
            spt = [0.0 for _ in range(dimension)]
            for k in range(0, degree[0] + 1):
                temp = [0.0 for _ in range(dimension)]
                for l in range(0, degree[1] + 1):
                    temp[:] = [tmp + (basis[1][j][l] * cp) for tmp, cp in
                               zip(temp, ctrlpts[idx_v + l + (size[1] * (idx_u + k))])]
                spt[:] = [pt + (basis[0][i][k] * tmp) for pt, tmp in zip(spt, temp)]

            eval_points.append(spt)

    return eval_points


def evaluate(datadict, start, stop):
    """Evaluate the B-spline surface described by a geomdl data dictionary.

    Extracts degree, knot vectors, control points and sample size from ``datadict`` (the
    ``surf.data`` property of a ``geomdl.BSpline.Surface``) and evaluates the surface on the
    parametric grid between ``start`` and ``stop`` using the numba-accelerated helpers.

    Parameters
    ----------
    datadict : dict
        geomdl surface data dictionary (keys 'sample_size', 'degree', 'knotvector',
        'control_points', 'size', 'dimension', 'rational', 'pdimension', 'precision').
    start, stop : tuple of float (2,)
        Start and end parametric positions (u, v) of the evaluation.

    Returns
    -------
    eval_points : numpy.ndarray (n_samples_u * n_samples_v, 3)
        Evaluated surface points ``(x, y, wj)``.
    """
    # Geometry data from datadict
    sample_size = datadict['sample_size']
    degree = datadict['degree']
    knotvector = datadict['knotvector']
    ctrlpts = datadict['control_points']
    size = datadict['size']
    dimension = datadict['dimension'] + 1 if datadict['rational'] else datadict['dimension']
    pdimension = datadict['pdimension']
    precision = datadict['precision']

    # Algorithm A3.5
    spans, basis = get_spans_and_basis_functions(pdimension, degree, knotvector, size, start, stop, sample_size)

    eval_points = get_eval_points(spans, basis, degree, ctrlpts, size, dimension)

    return np.asanyarray(eval_points)
