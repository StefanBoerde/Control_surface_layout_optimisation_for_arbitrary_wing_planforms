"""
Written by Stefan de Boer
TU Delft Aerospace Engineering, ASM, Group De Breuker
Date: 11 March 2024

B-spline downwash surface over the whole wing, mapped to the DLM collocation points.

The movable (morphing) parameterisation describes the downwash ``wj`` that a deforming control
surface induces on the DLM (Doublet Lattice Method) panels by a tensor-product B-spline surface

    S(u, v) = sum_i sum_j N_{i,p}(u) N_{j,q}(v) P_{ij},

where ``P_{ij} = (x_ij, y_ij, wj_ij)`` are the control points (the design variables are the
``wj_ij`` components), ``N_{i,p}`` are the B-spline basis functions of degree ``p`` in the
spanwise parametric direction ``u`` and ``N_{j,q}`` of degree ``q`` in the chordwise parametric
direction ``v``. The basis functions are defined by the Cox-de Boor recursion on a knot vector
``U = [u_0, ..., u_m]`` with ``m = n + p + 1`` (``n + 1`` control points):

    N_{i,0}(u) = 1 if u_i <= u < u_{i+1} else 0
    N_{i,p}(u) = (u - u_i)/(u_{i+p} - u_i) N_{i,p-1}(u)
                 + (u_{i+p+1} - u)/(u_{i+p+1} - u_{i+1}) N_{i+1,p-1}(u).

A clamped, uniform knot vector is used (``p + 1`` repeated knots at 0 and at 1, equally spaced
interior knots) so that the surface interpolates the corner control points, i.e. the edges of the
surface coincide with the leading/trailing edge rows of control points.

Workflow (``Bspline_Surface_on_DLM_mesh``):

1. ``control_point_matrix`` builds the control-point grid: one row per selected spanwise strip of
   DLM panels (``index_wing``) and 4 chordwise control points located at the LE collocation point,
   1/3 chord, 2/3 chord and the TE collocation point of that strip.
2. A ``geomdl.BSpline.Surface`` (NURBS-Python) is used only as a container (degrees, control
   points, knot vectors); the evaluation itself is re-implemented here with numba
   (``get_spans_and_basis_functions`` -> ``find_span_linear`` / ``basis_functions`` and
   ``get_eval_points``, i.e. Algorithms A2.1, A2.2 and A3.5 of Piegl & Tiller, "The NURBS Book").
3. ``downwash_mapping`` maps the sampled surface points onto the DLM collocation points by
   nearest-neighbour interpolation (``scipy.interpolate.griddata``).

The resulting ``wj`` vector is used by the movable parameterisation modules
(``Movable_param_*.py`` / ``Movable_parameterisation_V*.py``) to add the movable-induced
downwash to the aerodynamic boundary condition.

Related versions:

* ``Create_B_spline_old.py``: earlier implementation based on Paul Bourke's / A. Jaeger's
  B-spline surface code (own knot/blend functions, recursive basis evaluation, timing prints).
* ``Create_B_spline_V2.py``: generalised version where the B-spline is defined only on a movable
  region (given LE/TE lines, arbitrary number of chordwise control points) and only the panels
  inside that region are mapped.
"""

import numpy as np

# For interpolation of continuous surface to map to DLM surface
from scipy.interpolate import griddata

from numba import jit, njit

# B-spline surface container (from NURBS-Python package)
from geomdl import BSpline


@jit(forceobj=True)
def Bspline_Surface_on_DLM_mesh(control_points, index_wing, downwash_point_j_x, downwash_point_j_y, n_spanwise_panels, n_chordwise_panels, polyOrderX, polyOrderY):
    """Create a B-spline downwash surface and map it to the DLM collocation points.

    Builds the control-point grid (``control_point_matrix``), sets up a clamped uniform
    ``geomdl`` B-spline surface with degrees ``polyOrderX`` (first grid index, spanwise) and
    ``polyOrderY`` (second grid index, chordwise), samples it on a
    ``(2*n_spanwise_panels) x (2*n_spanwise_panels)`` parametric grid over the valid parameter
    range and maps the sampled points to the collocation points with ``downwash_mapping``.

    Parameters
    ----------
    control_points : array_like (n_cp_span, 4)
        Downwash value (z-coordinate of the control point) at each spanwise control-point
        station and each of the 4 chordwise control points (LE, 1/3c, 2/3c, TE).
    index_wing : numpy.ndarray of int (n_cp_span,)
        Indices of the spanwise panel strips at which the control-point rows are placed
        (ordered from left tip to right tip).
    downwash_point_j_x, downwash_point_j_y : numpy.ndarray (n_panels,)
        x and y coordinates of the DLM collocation (downwash) points, ordered strip by strip
        with ``n_chordwise_panels`` consecutive panels per strip (LE to TE).
    n_spanwise_panels : int
        Number of spanwise panel strips (used to set the sample size).
    n_chordwise_panels : int
        Number of chordwise panels per strip.
    polyOrderX, polyOrderY : int
        B-spline degree in the first (spanwise) and second (chordwise) grid direction.

    Returns
    -------
    grid_z1 : numpy.ndarray (n_panels,)
        Downwash ``wj`` at each collocation point.
    inputGrid : numpy.ndarray (n_cp_span, 4, 3)
        Control-point grid ``(x, y, wj)`` used to build the surface.
    """
    inputGrid = control_point_matrix(control_points, index_wing, downwash_point_j_x, downwash_point_j_y, n_spanwise_panels, n_chordwise_panels)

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

    # Set sample size (number of evaluation points in each parametric direction)
    surf.sample_size = n_spanwise_panels*2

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
    grid_z1 = downwash_mapping(downwash_surface, downwash_point_j_x, downwash_point_j_y)

    return grid_z1, inputGrid


@jit(forceobj=True)
def control_point_matrix(control_points_array, index_wing, downwash_point_j_x, downwash_point_j_y, n_spanwise_panels, n_chordwise_panels):
    """Build the B-spline control-point grid on the wing planform.

    For each selected spanwise strip ``idx`` in ``index_wing`` four chordwise control points are
    created: at the collocation point of the LE panel, at 1/3 and 2/3 of the distance between
    the LE and TE collocation points, and at the collocation point of the TE panel. All four get
    the y-coordinate of the LE collocation point; their z-coordinate is the downwash design
    variable. Using the LE/TE collocation points as first/last control points makes the
    (clamped) B-spline surface follow the wing shape.

    Parameters
    ----------
    control_points_array : array_like (n_cp_span, 4)
        Downwash values of the control points (one row per spanwise station).
    index_wing : numpy.ndarray of int (n_cp_span,)
        Spanwise strip indices of the control-point rows (left tip to right tip).
    downwash_point_j_x, downwash_point_j_y : numpy.ndarray (n_panels,)
        Collocation point coordinates, ``n_chordwise_panels`` consecutive entries per strip.
    n_spanwise_panels : int
        Number of spanwise strips (unused, kept for interface compatibility).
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
    """Map the sampled B-spline surface to the DLM collocation points.

    Each collocation point gets the ``wj`` value of the nearest sampled surface point
    (``scipy.interpolate.griddata`` with ``method='nearest'``) in the x-y plane.

    Parameters
    ----------
    downwash_surface : numpy.ndarray (n_samples, 3)
        Sampled surface points ``(x, y, wj)``.
    downwash_point_j_x, downwash_point_j_y : numpy.ndarray (n_panels,)
        Collocation point coordinates.

    Returns
    -------
    grid_z1 : numpy.ndarray (n_panels,)
        Downwash at each collocation point.
    """
    points = downwash_surface[:, :2]  # x and y coordinates

    wj_coord = downwash_surface[:, 2]

    grid_x = downwash_point_j_x
    grid_y = downwash_point_j_y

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
