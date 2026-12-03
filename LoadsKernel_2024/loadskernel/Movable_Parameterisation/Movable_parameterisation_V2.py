"""
Movable (morphing control-surface) parameterisation, version 2.

Written by Stefan de Boer
TU Delft Aerospace Engineering, ASM, Group De Breuker

Purpose
-------
Maps design variables / B-spline control-point values to a downwash field ``wj`` on the
Doublet-Lattice-Method (DLM) panels of the main wing, so that arbitrary movable (morphing)
regions can be modelled without hinged control surfaces. ``wj`` is the non-dimensional
normal-wash at the downwash collocation point ``j`` (``aerogrid['offset_j']``) of every panel; the
panel forces follow from ``Common.calc_Pk``::

    f_l = q_dyn * N^T * A * (Qjj @ wj)

Downwash surface (all ``create_downwash_surface_*`` functions)
---------------------------------------------------------------
* 30 spanwise control stations ``index_wing`` (every second panel strip, left tip -> root ->
  right tip; the model has 29 strips per wing half and 10 chordwise panels per strip).
* 4 chordwise control points per station at the LE collocation point, 1/3 chord, 2/3 chord and
  the TE collocation point. Each control point is ``(x, y, wj)``.
* The control-point downwash values are labelled ``a .. o`` on the left wing (tip to root) and
  ``p .. ad`` on the right wing (root to tip). Every station uses the pattern ``[0, 0, v, v]``:
  zero downwash at LE and 1/3 chord and value ``v`` at 2/3 chord and TE, i.e. a
  trailing-edge-flap-like camber change.
* A tensor-product B-spline surface (order 3 x 3, clamped knots) is sampled on a
  ``(2 * 58, 10)`` grid and mapped to the wing collocation points with nearest-neighbour
  interpolation (``Bspline_Surface_on_DLM_mesh``). Tail panels keep ``wj = 0``.

Variants
--------
* ``create_downwash_surface_roll``: anti-symmetric (roll) downwash; the free control points
  selected by ``trimcase['avail_control_points']`` (e.g. ``'bcd'``) all take the value of the last
  entry of the trim solution vector ``X[-1]`` (solved by fsolve together with the trim), the right
  wing gets the negative values.
* ``create_downwash_surface_LA``: symmetric downwash for load alleviation; same selection logic,
  but the value is ``trimcase['downwash_level']`` from the JCL.
* ``create_downwash_surface_optimise_symmetric``: 15 left-wing values
  ``trimcase['downwash_level'] * q_dyn`` (array of length >= 15), mirrored to the right wing.
* ``create_downwash_surface_optimise_all_CP``: 30 independent values
  ``trimcase['downwash_level'] * q_dyn`` (array of length 30).
* ``extract_loads``: unfinished post-processing of aero coefficients and monitoring-station loads.

Workflow: these functions are called from the Loads Kernel equations (e.g.
``Movable_param_steady_LA.py`` imports ``create_downwash_surface_LA``) at every evaluation of the
equations of motion, returning ``Pk`` and ``wj``.

Differences with respect to ``Movable_parameterisation.py`` (version 1)
-----------------------------------------------------------------------
* V1 precomputed a fixed ``wj`` vector outside the Loads Kernel (``aerogrid['wj_roll']`` etc.,
  ``downwash_surface_generate_outside_LK``) that ``dynamic_downwash`` selected; V2 builds the
  surface *inside* the equations from the solution vector / JCL at every call.
* V1's ``dynamic_downwash``, ``downwash_surface*``, ``plot_panel_ID``, ``store_rates`` and the
  Chebyshev shape-function helpers are not present in V2.
* ``index_wing`` uses 30 stations ``[..., 26, 28, -29, -27, ...]`` (V1: 29 stations with a single
  root station 29).
* The B-spline pipeline is split into ``Bspline_Surface_on_DLM_mesh``, ``control_point_matrix``
  and ``downwash_mapping`` with numba decorators; knots and basis functions are module-level
  ``@njit`` functions (``calcSplineKnots2``, ``calcSplineBlend2``) used by ``BSplineSurface``.
* ``control_point_matrix`` indexes the control-point values with the running station counter
  ``i`` (V1 indexed with the strip index ``idx``).

Cleanup notes
-------------
Commented-out alternatives (``a = X[-15]`` ... mappings, test assignments, old interpolation
methods) were removed; unused imports ``ConvergenceError`` and ``data_handling`` were removed.
Numba decorators are unchanged.
"""

import numpy as np

from loadskernel.equations.common import Common

# For saving of data
from collections import OrderedDict

# For interpolation of continuous surface to map to DLM surface
from scipy.interpolate import griddata

from numba import jit, njit


# Functions for movable parameterisation
# When using the movable parameterisation, the max number of control points is currently 30 for
# the whole wing. Regions can be set to 'free', if they are allowed to change to solve F(X) = 0,
# or 'fix' if they are not allowed to change. In case of 'fix', the value of the control point is
# set to 0.
# --> Need to be able to extract the 'free' and 'fix' regions from the solution vector X

def create_downwash_surface_roll(self, X, q_dyn):
    """Build an anti-symmetric (roll) downwash surface from the solution vector and compute forces.

    The control points selected by ``self.trimcase['avail_control_points']`` (a string of
    consecutive letters ``a`` .. ``o``, ``a`` at the left tip, ``o`` near the root; at most four
    letters) all take the value ``X[-1]``, the last entry of the solution vector, which is solved
    by fsolve together with the trim (so that the downwash acts as the roll control). All other
    control points are 0. The right wing gets the mirrored, negated values (``-o`` .. ``-a``),
    giving a rolling moment. Each station uses the chordwise pattern ``[0, 0, v, v]``.

    Parameters
    ----------
    self : Loads Kernel equations object
        Provides ``aerogrid`` (``'n'``, ``'offset_j'``), ``trimcase`` and ``Qjj``.
    X : ndarray
        Solution / state vector; its last entry is the free control-point downwash.
    q_dyn : float
        Dynamic pressure [Pa].

    Returns
    -------
    Pk : ndarray (6 * n_panels,)
        Aerodynamic forces/moments due to the movable downwash.
    wj : ndarray (n_panels,)
        Downwash vector on all aerodynamic panels (only the wing part is non-zero).
    """
    # Global model properties
    number_of_panels = self.aerogrid['n']
    # pre-assign downwash array
    wj = np.zeros(number_of_panels)

    # TODO: move number of panels outside of function (e.g., to a JCL setting)
    n_spanwise_panels = 29 * 2  # 29 panels per wing half
    n_chordwise_panels = 10

    n_wing_panels = n_spanwise_panels*n_chordwise_panels  # total number of wing panels

    # Coordinates of point j (downwash collocation point) of each wing panel in the DLM mesh
    downwash_point_j = self.aerogrid['offset_j'][:n_wing_panels]

    downwash_point_j_x = downwash_point_j[:, 0]
    downwash_point_j_y = downwash_point_j[:, 1]

    # --- Global properties of the B-spline surface ---
    # Matrix of size MxN to which the B-spline surface is outputted (spanwise, chordwise)
    outputMatrixSize = (n_spanwise_panels*2, n_chordwise_panels)

    # Indices of control points (each control point is based on the spanwise position of the
    # collocation points), from left tip to right tip
    index_wing = np.array([0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, -29, -27,-25, -23, -21, -19, -17, -15, -13, -11, -9, -7, -5, -3, -1])

    # Order in X and Y direction
    polyOrderX = 3
    polyOrderY = 3

    # --- Control point values from X ---
    # Left-wing control points a (tip) .. o (root); the right wing is the negated mirror image.
    # Alternative (all 15 free): a = X[-15], b = X[-14], ..., o = X[-1]

    # Set all control points to zero, as the control points which are not influenced by fsolve
    # are set to zero
    a=b=c=d=e=f=g=h=i=j=k=l=m=n=o=0

    # TODO: implement the selection of the influenced control points more elegantly, such that a
    # change (e.g., inclusion of all control points) only requires changing the JCL

    # Determine which control points are influenced by fsolve to find a solution to F(X) = 0
    if self.trimcase['avail_control_points'] == 'a':
        # control point a is influenced by fsolve
        a = X[-1]
    elif self.trimcase['avail_control_points'] == 'ab':
        # control points a and b are influenced by fsolve, but will have the same value
        a = X[-1]
        b = a
    elif self.trimcase['avail_control_points'] == 'abc':
        # control points a, b and c are influenced by fsolve, but will have the same value
        a = X[-1]
        b = a
        c = a
    elif self.trimcase['avail_control_points'] == 'abcd':
        # control points a, b, c and d are influenced by fsolve, but will have the same value
        a = X[-1]
        b = a
        c = a
        d = a

    elif self.trimcase['avail_control_points'] == 'b':
        # control point b is influenced by fsolve
        b = X[-1]
    elif self.trimcase['avail_control_points'] == 'bc':
        # control points b and c is influenced by fsolve, but will have the same value
        b = X[-1]
        c = b
    elif self.trimcase['avail_control_points'] == 'bcd':
        # control points b, c and d is influenced by fsolve, but will have the same value
        b = X[-1]
        c = b
        d = b
    elif self.trimcase['avail_control_points'] == 'bcde':
        # control points b, c, d and e are influenced by fsolve, but will have the same value
        b = X[-1]
        c = b
        d = b
        e = b

    elif self.trimcase['avail_control_points'] == 'c':
        # control point c is influenced by fsolve
        c = X[-1]
    elif self.trimcase['avail_control_points'] == 'cd':
        # control points c and d is influenced by fsolve, but will have the same value
        c = X[-1]
        d = c
    elif self.trimcase['avail_control_points'] == 'cde':
        # control points c, d and e is influenced by fsolve, but will have the same value
        c = X[-1]
        d = c
        e = c
    elif self.trimcase['avail_control_points'] == 'cdef':
        # control points c, d, e and f are influenced by fsolve, but will have the same value
        c = X[-1]
        d = c
        e = c
        f = c

    elif self.trimcase['avail_control_points'] == 'd':
        d = X[-1]
    elif self.trimcase['avail_control_points'] == 'de':
        d = X[-1]
        # NOTE (cleanup): 'e = e' is a no-op; for case 'de' this was probably meant to be 'e = d'.
        e = e
    elif self.trimcase['avail_control_points'] == 'def':
        d = X[-1]
        e = d
        f = d
    elif self.trimcase['avail_control_points'] == 'defg':
        d = X[-1]
        e = d
        f = d
        g = d

    elif self.trimcase['avail_control_points'] == 'e':
        e = X[-1]
    elif self.trimcase['avail_control_points'] == 'ef':
        e = X[-1]
        f = e
    elif self.trimcase['avail_control_points'] == 'efg':
        e = X[-1]
        f = e
        g = e
    elif self.trimcase['avail_control_points'] == 'efgh':
        e = X[-1]
        f = e
        g = e
        h = e

    elif self.trimcase['avail_control_points'] == 'f':
        f = X[-1]
    elif self.trimcase['avail_control_points'] == 'fg':
        f = X[-1]
        g = f
    elif self.trimcase['avail_control_points'] == 'fgh':
        f = X[-1]
        g = f
        h = f
    elif self.trimcase['avail_control_points'] == 'fghi':
        f = X[-1]
        g = f
        h = f
        i = f

    elif self.trimcase['avail_control_points'] == 'g':
        g = X[-1]
    elif self.trimcase['avail_control_points'] == 'gh':
        g = X[-1]
        h = g
    elif self.trimcase['avail_control_points'] == 'ghi':
        g = X[-1]
        h = g
        i = g
    elif self.trimcase['avail_control_points'] == 'ghij':
        g = X[-1]
        h = g
        i = g
        j = g

    elif self.trimcase['avail_control_points'] == 'h':
        h = X[-1]
    elif self.trimcase['avail_control_points'] == 'hi':
        h = X[-1]
        i = h
    elif self.trimcase['avail_control_points'] == 'hij':
        h = X[-1]
        i = h
        j = h
    elif self.trimcase['avail_control_points'] == 'hijk':
        h = X[-1]
        i = h
        j = h
        k = h

    elif self.trimcase['avail_control_points'] == 'i':
        i = X[-1]
    elif self.trimcase['avail_control_points'] == 'ij':
        i = X[-1]
        j = i
    elif self.trimcase['avail_control_points'] == 'ijk':
        i = X[-1]
        j = i
        k = i
    elif self.trimcase['avail_control_points'] == 'ijkl':
        i = X[-1]
        j = i
        k = i
        l = i

    elif self.trimcase['avail_control_points'] == 'j':
        j = X[-1]
    elif self.trimcase['avail_control_points'] == 'jk':
        j = X[-1]
        k = j
    elif self.trimcase['avail_control_points'] == 'jkl':
        j = X[-1]
        k = j
        l = j
    elif self.trimcase['avail_control_points'] == 'jklm':
        j = X[-1]
        k = j
        l = j
        m = j

    elif self.trimcase['avail_control_points'] == 'k':
        k = X[-1]
    elif self.trimcase['avail_control_points'] == 'kl':
        k = X[-1]
        l = k
    elif self.trimcase['avail_control_points'] == 'klm':
        k = X[-1]
        l = k
        m = k
    elif self.trimcase['avail_control_points'] == 'klmn':
        k = X[-1]
        l = k
        m = k
        n = k

    elif self.trimcase['avail_control_points'] == 'l':
        l = X[-1]
    elif self.trimcase['avail_control_points'] == 'lm':
        l = X[-1]
        m = l
    elif self.trimcase['avail_control_points'] == 'lmn':
        l = X[-1]
        m = l
        n = l
    elif self.trimcase['avail_control_points'] == 'lmno':
        l = X[-1]
        m = l
        n = l
        o = l

    elif self.trimcase['avail_control_points'] == 'm':
        m = X[-1]
    elif self.trimcase['avail_control_points'] == 'mn':
        m = X[-1]
        n = m
    elif self.trimcase['avail_control_points'] == 'mno':
        m = X[-1]
        n = m
        o = m

    # Create control points array for roll (anti-symmetric)
    control_points = np.array([# Left Wing
                                  [0,0, a, a],
                                  [0,0, b, b],
                                  [0,0, c, c],
                                  [0,0, d, d],
                                  [0,0, e, e],
                                  [0,0, f, f],
                                  [0,0, g, g],
                                  [0,0, h, h],
                                  [0,0, i, i],
                                  [0,0, j, j],
                                  [0,0, k, k],
                                  [0,0, l, l],
                                  [0,0, m, m],
                                  [0,0, n, n],
                                  [0,0, o, o],
                                  # Right wing
                                  [0,0, -o, -o],
                                  [0,0, -n, -n],
                                  [0,0, -m, -m],
                                  [0,0, -l, -l],
                                  [0,0, -k, -k],
                                  [0,0, -j, -j],
                                  [0,0, -i, -i],
                                  [0,0, -h, -h],
                                  [0,0, -g, -g],
                                  [0,0, -f, -f],
                                  [0,0, -e, -e],
                                  [0,0, -d, -d],
                                  [0,0, -c, -c],
                                  [0,0, -b, -b],
                                  [0,0, -a, -a]])

    # Determine downwash at each collocation point
    wj_wing = Bspline_Surface_on_DLM_mesh(outputMatrixSize, control_points, index_wing, downwash_point_j_x, downwash_point_j_y, n_spanwise_panels, n_chordwise_panels, polyOrderX, polyOrderY)

    # Save wing downwash surface to the total downwash vector (which includes wing, HTP and VTP)
    wj[:wj_wing.shape[0]] = wj_wing

    # Calculate aerodynamic force
    Pk = Common.calc_Pk(self, q_dyn, wj)

    return Pk, wj


def create_downwash_surface_LA(self, X, q_dyn):
    """Build a symmetric load-alleviation downwash surface from the JCL and compute forces.

    Same control-point selection as ``create_downwash_surface_roll`` (letters in
    ``self.trimcase['avail_control_points']``), but the selected control points take the value
    ``self.trimcase['downwash_level']`` and the right wing is the (non-negated) mirror image
    (``p = o``, ..., ``ad = a``), i.e. a symmetric downwash used for load alleviation.

    Parameters
    ----------
    self : Loads Kernel equations object
        Provides ``aerogrid`` (``'n'``, ``'offset_j'``), ``trimcase`` and ``Qjj``.
    X : ndarray
        Solution / state vector (unused; kept for interface compatibility).
    q_dyn : float
        Dynamic pressure [Pa].

    Returns
    -------
    Pk : ndarray (6 * n_panels,)
        Aerodynamic forces/moments due to the movable downwash.
    wj : ndarray (n_panels,)
        Downwash vector on all aerodynamic panels.
    """
    # Global model properties
    number_of_panels = self.aerogrid['n']
    # pre-assign downwash array
    wj = np.zeros(number_of_panels)

    # TODO: move number of panels outside of function (e.g., to a JCL setting)
    n_spanwise_panels = 29 * 2  # 29 panels per wing half
    n_chordwise_panels = 10

    n_wing_panels = n_spanwise_panels*n_chordwise_panels  # total number of wing panels

    # Coordinates of point j (downwash collocation point) of each wing panel in the DLM mesh
    downwash_point_j = self.aerogrid['offset_j'][:n_wing_panels]

    downwash_point_j_x = downwash_point_j[:, 0]
    downwash_point_j_y = downwash_point_j[:, 1]

    # --- Global properties of the B-spline surface ---
    # Matrix of size MxN to which the B-spline surface is outputted (spanwise, chordwise)
    outputMatrixSize = (n_spanwise_panels*2, n_chordwise_panels)

    # Indices of control points (each control point is based on the spanwise position of the
    # collocation points), from left tip to right tip.
    # Effect of control point locations is to be investigated
    index_wing = np.array([0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, -29, -27,-25, -23, -21, -19, -17, -15, -13, -11, -9, -7, -5, -3, -1])

    # Effect of order is to be investigated
    # Order in X and Y direction
    polyOrderX = 3
    polyOrderY = 3

    # --- Control point values ---
    # 30 control points: a (left tip) .. o (left root), p (right root) .. ad (right tip)

    # Set all control points to zero (control points that are not selected stay zero)
    a=b=c=d=e=f=g=h=i=j=k=l=m=n=o=p=q=r=s=t=u=v=w=x=y=z=aa=ab=ac=ad=0

    # TODO: implement the selection of the influenced control points more elegantly, such that a
    # change (e.g., inclusion of all control points) only requires changing the JCL

    # Currently, the required downwash level is set in the JCL
    downwash_level = self.trimcase['downwash_level']

    # Determine which control points are active
    if self.trimcase['avail_control_points'] == 'a':
        a = downwash_level
    elif self.trimcase['avail_control_points'] == 'ab':
        # control points a and b will have the same value
        a = downwash_level
        b = a
    elif self.trimcase['avail_control_points'] == 'abc':
        # control points a, b and c will have the same value
        a = downwash_level
        b = a
        c = a
    elif self.trimcase['avail_control_points'] == 'abcd':
        # control points a, b, c and d will have the same value
        a = downwash_level
        b = a
        c = a
        d = a

    elif self.trimcase['avail_control_points'] == 'b':
        # control point b
        b = downwash_level
    elif self.trimcase['avail_control_points'] == 'bc':
        # control points b and c will have the same value
        b = downwash_level
        c = b
    elif self.trimcase['avail_control_points'] == 'bcd':
        # control points b, c and d will have the same value
        b = downwash_level
        c = b
        d = b
    elif self.trimcase['avail_control_points'] == 'bcde':
        # control points b, c, d and e will have the same value
        b = downwash_level
        c = b
        d = b
        e = b

    elif self.trimcase['avail_control_points'] == 'c':
        # control point c
        c = downwash_level
    elif self.trimcase['avail_control_points'] == 'cd':
        # control points c and d will have the same value
        c = downwash_level
        d = c
    elif self.trimcase['avail_control_points'] == 'cde':
        # control points c, d and e will have the same value
        c = downwash_level
        d = c
        e = c
    elif self.trimcase['avail_control_points'] == 'cdef':
        # control points c, d, e and f will have the same value
        c = downwash_level
        d = c
        e = c
        f = c

    elif self.trimcase['avail_control_points'] == 'd':
        d = downwash_level
    elif self.trimcase['avail_control_points'] == 'de':
        d = downwash_level
        # NOTE (cleanup): 'e = e' is a no-op; for case 'de' this was probably meant to be 'e = d'.
        e = e
    elif self.trimcase['avail_control_points'] == 'def':
        d = downwash_level
        e = d
        f = d
    elif self.trimcase['avail_control_points'] == 'defg':
        d = downwash_level
        e = d
        f = d
        g = d

    elif self.trimcase['avail_control_points'] == 'e':
        e = downwash_level
    elif self.trimcase['avail_control_points'] == 'ef':
        e = downwash_level
        f = e
    elif self.trimcase['avail_control_points'] == 'efg':
        e = downwash_level
        f = e
        g = e
    elif self.trimcase['avail_control_points'] == 'efgh':
        e = downwash_level
        f = e
        g = e
        h = e

    elif self.trimcase['avail_control_points'] == 'f':
        f = downwash_level
    elif self.trimcase['avail_control_points'] == 'fg':
        f = downwash_level
        g = f
    elif self.trimcase['avail_control_points'] == 'fgh':
        f = downwash_level
        g = f
        h = f
    elif self.trimcase['avail_control_points'] == 'fghi':
        f = downwash_level
        g = f
        h = f
        i = f

    elif self.trimcase['avail_control_points'] == 'g':
        g = downwash_level
    elif self.trimcase['avail_control_points'] == 'gh':
        g = downwash_level
        h = g
    elif self.trimcase['avail_control_points'] == 'ghi':
        g = downwash_level
        h = g
        i = g
    elif self.trimcase['avail_control_points'] == 'ghij':
        g = downwash_level
        h = g
        i = g
        j = g

    elif self.trimcase['avail_control_points'] == 'h':
        h = downwash_level
    elif self.trimcase['avail_control_points'] == 'hi':
        h = downwash_level
        i = h
    elif self.trimcase['avail_control_points'] == 'hij':
        h = downwash_level
        i = h
        j = h
    elif self.trimcase['avail_control_points'] == 'hijk':
        h = downwash_level
        i = h
        j = h
        k = h

    elif self.trimcase['avail_control_points'] == 'i':
        i = downwash_level
    elif self.trimcase['avail_control_points'] == 'ij':
        i = downwash_level
        j = i
    elif self.trimcase['avail_control_points'] == 'ijk':
        i = downwash_level
        j = i
        k = i
    elif self.trimcase['avail_control_points'] == 'ijkl':
        i = downwash_level
        j = i
        k = i
        l = i

    elif self.trimcase['avail_control_points'] == 'j':
        j = downwash_level
    elif self.trimcase['avail_control_points'] == 'jk':
        j = downwash_level
        k = j
    elif self.trimcase['avail_control_points'] == 'jkl':
        j = downwash_level
        k = j
        l = j
    elif self.trimcase['avail_control_points'] == 'jklm':
        j = downwash_level
        k = j
        l = j
        m = j

    elif self.trimcase['avail_control_points'] == 'k':
        k = downwash_level
    elif self.trimcase['avail_control_points'] == 'kl':
        k = downwash_level
        l = k
    elif self.trimcase['avail_control_points'] == 'klm':
        k = downwash_level
        l = k
        m = k
    elif self.trimcase['avail_control_points'] == 'klmn':
        k = downwash_level
        l = k
        m = k
        n = k

    elif self.trimcase['avail_control_points'] == 'l':
        l = downwash_level
    elif self.trimcase['avail_control_points'] == 'lm':
        l = downwash_level
        m = l
    elif self.trimcase['avail_control_points'] == 'lmn':
        l = downwash_level
        m = l
        n = l
    elif self.trimcase['avail_control_points'] == 'lmno':
        l = downwash_level
        m = l
        n = l
        o = l

    elif self.trimcase['avail_control_points'] == 'm':
        m = downwash_level
    elif self.trimcase['avail_control_points'] == 'mn':
        m = downwash_level
        n = m
    elif self.trimcase['avail_control_points'] == 'mno':
        m = downwash_level
        n = m
        o = m

    # For load alleviation, a symmetric downwash is applied (left and right wing have the same
    # downwash values at the control points): right wing control points
    p = o
    q = n
    r = m
    s = l
    t = k
    u = j
    v = i
    w = h
    x = g
    y = f
    z = e
    aa = d
    ab = c
    ac = b
    ad = a

    # Create control points array. All control points can have an arbitrary value
    # Such an array could be used for load alleviation combined with roll
    control_points = np.array([# Left Wing
                                  [0,0, a, a],
                                  [0,0, b, b],
                                  [0,0, c, c],
                                  [0,0, d, d],
                                  [0,0, e, e],
                                  [0,0, f, f],
                                  [0,0, g, g],
                                  [0,0, h, h],
                                  [0,0, i, i],
                                  [0,0, j, j],
                                  [0,0, k, k],
                                  [0,0, l, l],
                                  [0,0, m, m],
                                  [0,0, n, n],
                                  [0,0, o, o],
                                  # Right wing
                                  [0,0, p, p],
                                  [0,0, q, q],
                                  [0,0, r, r],
                                  [0,0, s, s],
                                  [0,0, t, t],
                                  [0,0, u, u],
                                  [0,0, v, v],
                                  [0,0, w, w],
                                  [0,0, x, x],
                                  [0,0, y, y],
                                  [0,0, z, z],
                                  [0,0, aa, aa],
                                  [0,0, ab, ab],
                                  [0,0, ac, ac],
                                  [0,0, ad, ad]])

    # Determine downwash at each collocation point
    wj_wing = Bspline_Surface_on_DLM_mesh(outputMatrixSize, control_points, index_wing, downwash_point_j_x, downwash_point_j_y, n_spanwise_panels, n_chordwise_panels, polyOrderX, polyOrderY)

    # Save wing downwash surface to the total downwash vector (which includes wing, HTP and VTP)
    wj[:wj_wing.shape[0]] = wj_wing

    # Calculate aerodynamic force
    Pk = Common.calc_Pk(self, q_dyn, wj)

    return Pk, wj


def create_downwash_surface_optimise_symmetric(self, X, q_dyn):
    """Build a symmetric downwash surface from 15 optimisation values and compute forces.

    The left-wing control-point values ``a`` .. ``o`` (tip to root) are
    ``self.trimcase['downwash_level'][0:15] * q_dyn``; the right wing is the mirror image
    (``p = o``, ..., ``ad = a``). Each station uses the chordwise pattern ``[0, 0, v, v]``.
    Used by symmetric optimisations (e.g. MLA) where the downwash levels are design variables
    written to the JCL.

    Parameters
    ----------
    self : Loads Kernel equations object
        Provides ``aerogrid``, ``trimcase`` (``'downwash_level'``: array-like, length >= 15) and
        ``Qjj``.
    X : ndarray
        Solution / state vector (unused; kept for interface compatibility).
    q_dyn : float
        Dynamic pressure [Pa].

    Returns
    -------
    Pk : ndarray (6 * n_panels,)
        Aerodynamic forces/moments due to the movable downwash.
    wj : ndarray (n_panels,)
        Downwash vector on all aerodynamic panels.
    """
    # Global model properties
    number_of_panels = self.aerogrid['n']
    # pre-assign downwash array
    wj = np.zeros(number_of_panels)

    # TODO: move number of panels outside of function (e.g., to a JCL setting)
    n_spanwise_panels = 29 * 2  # 29 panels per wing half
    n_chordwise_panels = 10

    n_wing_panels = n_spanwise_panels*n_chordwise_panels  # total number of wing panels

    # Coordinates of point j (downwash collocation point) of each wing panel in the DLM mesh
    downwash_point_j = self.aerogrid['offset_j'][:n_wing_panels]

    downwash_point_j_x = downwash_point_j[:, 0]
    downwash_point_j_y = downwash_point_j[:, 1]

    # --- Global properties of the B-spline surface ---
    # Matrix of size MxN to which the B-spline surface is outputted (spanwise, chordwise)
    outputMatrixSize = (n_spanwise_panels*2, n_chordwise_panels)

    # Indices of control points (each control point is based on the spanwise position of the
    # collocation points), from left tip to right tip.
    # Effect of control point locations is to be investigated
    index_wing = np.array([0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, -29, -27,-25, -23, -21, -19, -17, -15, -13, -11, -9, -7, -5, -3, -1])

    # Effect of order is to be investigated
    # Order in X and Y direction
    polyOrderX = 3
    polyOrderY = 3

    # --- Control point values ---
    # Set all control points to zero
    a=b=c=d=e=f=g=h=i=j=k=l=m=n=o=p=q=r=s=t=u=v=w=x=y=z=aa=ab=ac=ad=0

    # Downwash level at each control point (needs to be expanded to include all 4 control points
    # per spanwise position)
    # NOTE (cleanup): the original comment says this makes the downwash non-dimensional w.r.t.
    # q_dyn, but the level is multiplied (not divided) by q_dyn, and calc_Pk multiplies by q_dyn
    # again (forces scale with q_dyn**2 * downwash_level). Check that this is intended.
    wj_CP_levels = self.trimcase['downwash_level']*q_dyn
    a = wj_CP_levels[0]
    b = wj_CP_levels[1]
    c = wj_CP_levels[2]
    d = wj_CP_levels[3]
    e = wj_CP_levels[4]
    f = wj_CP_levels[5]
    g = wj_CP_levels[6]
    h = wj_CP_levels[7]
    i = wj_CP_levels[8]
    j = wj_CP_levels[9]
    k = wj_CP_levels[10]
    l = wj_CP_levels[11]
    m = wj_CP_levels[12]
    n = wj_CP_levels[13]
    o = wj_CP_levels[14]

    # Symmetric downwash (left and right wing have the same downwash values at the control
    # points): right wing control points
    p = o
    q = n
    r = m
    s = l
    t = k
    u = j
    v = i
    w = h
    x = g
    y = f
    z = e
    aa = d
    ab = c
    ac = b
    ad = a

    # Create control points array. All control points can have an arbitrary value
    # Such an array could be used for load alleviation combined with roll
    control_points = np.array([# Left Wing
                                  [0,0, a, a],
                                  [0,0, b, b],
                                  [0,0, c, c],
                                  [0,0, d, d],
                                  [0,0, e, e],
                                  [0,0, f, f],
                                  [0,0, g, g],
                                  [0,0, h, h],
                                  [0,0, i, i],
                                  [0,0, j, j],
                                  [0,0, k, k],
                                  [0,0, l, l],
                                  [0,0, m, m],
                                  [0,0, n, n],
                                  [0,0, o, o],
                                  # Right wing
                                  [0,0, p, p],
                                  [0,0, q, q],
                                  [0,0, r, r],
                                  [0,0, s, s],
                                  [0,0, t, t],
                                  [0,0, u, u],
                                  [0,0, v, v],
                                  [0,0, w, w],
                                  [0,0, x, x],
                                  [0,0, y, y],
                                  [0,0, z, z],
                                  [0,0, aa, aa],
                                  [0,0, ab, ab],
                                  [0,0, ac, ac],
                                  [0,0, ad, ad]])

    # Determine downwash at each collocation point
    wj_wing = Bspline_Surface_on_DLM_mesh(outputMatrixSize, control_points, index_wing, downwash_point_j_x, downwash_point_j_y, n_spanwise_panels, n_chordwise_panels, polyOrderX, polyOrderY)

    # Save wing downwash surface to the total downwash vector (which includes wing, HTP and VTP)
    wj[:wj_wing.shape[0]] = wj_wing

    # Calculate aerodynamic force
    Pk = Common.calc_Pk(self, q_dyn, wj)

    return Pk, wj


def create_downwash_surface_optimise_all_CP(self, X, q_dyn):
    """Build a downwash surface from 30 independent optimisation values and compute forces.

    All 30 control-point values ``a`` .. ``ad`` (left tip -> root -> right tip) are taken from
    ``self.trimcase['downwash_level'][0:30] * q_dyn``, so the left and right wing are
    independent (e.g. load alleviation combined with roll). Each station uses the chordwise
    pattern ``[0, 0, v, v]``.

    Parameters
    ----------
    self : Loads Kernel equations object
        Provides ``aerogrid``, ``trimcase`` (``'downwash_level'``: array-like, length 30) and
        ``Qjj``.
    X : ndarray
        Solution / state vector (unused; kept for interface compatibility).
    q_dyn : float
        Dynamic pressure [Pa].

    Returns
    -------
    Pk : ndarray (6 * n_panels,)
        Aerodynamic forces/moments due to the movable downwash.
    wj : ndarray (n_panels,)
        Downwash vector on all aerodynamic panels.
    """
    # Global model properties
    number_of_panels = self.aerogrid['n']
    # pre-assign downwash array
    wj = np.zeros(number_of_panels)

    # TODO: move number of panels outside of function (e.g., to a JCL setting)
    n_spanwise_panels = 29 * 2  # 29 panels per wing half
    n_chordwise_panels = 10

    n_wing_panels = n_spanwise_panels*n_chordwise_panels  # total number of wing panels

    # Coordinates of point j (downwash collocation point) of each wing panel in the DLM mesh
    downwash_point_j = self.aerogrid['offset_j'][:n_wing_panels]

    downwash_point_j_x = downwash_point_j[:, 0]
    downwash_point_j_y = downwash_point_j[:, 1]

    # --- Global properties of the B-spline surface ---
    # Matrix of size MxN to which the B-spline surface is outputted (spanwise, chordwise)
    outputMatrixSize = (n_spanwise_panels*2, n_chordwise_panels)

    # Indices of control points (each control point is based on the spanwise position of the
    # collocation points), from left tip to right tip.
    # Effect of control point locations is to be investigated
    index_wing = np.array([0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, -29, -27,-25, -23, -21, -19, -17, -15, -13, -11, -9, -7, -5, -3, -1])

    # Effect of order is to be investigated
    # Order in X and Y direction
    polyOrderX = 3
    polyOrderY = 3

    # --- Control point values ---
    # Set all control points to zero
    a=b=c=d=e=f=g=h=i=j=k=l=m=n=o=p=q=r=s=t=u=v=w=x=y=z=aa=ab=ac=ad=0

    # Downwash level at each control point (needs to be expanded to include all 4 control points
    # per spanwise position)
    # NOTE (cleanup): multiplied (not divided) by q_dyn although the original comment speaks of
    # non-dimensionalising w.r.t. q_dyn; see create_downwash_surface_optimise_symmetric.
    wj_CP_levels = self.trimcase['downwash_level']*q_dyn
    a = wj_CP_levels[0]
    b = wj_CP_levels[1]
    c = wj_CP_levels[2]
    d = wj_CP_levels[3]
    e = wj_CP_levels[4]
    f = wj_CP_levels[5]
    g = wj_CP_levels[6]
    h = wj_CP_levels[7]
    i = wj_CP_levels[8]
    j = wj_CP_levels[9]
    k = wj_CP_levels[10]
    l = wj_CP_levels[11]
    m = wj_CP_levels[12]
    n = wj_CP_levels[13]
    o = wj_CP_levels[14]
    p = wj_CP_levels[15]
    q = wj_CP_levels[16]
    r = wj_CP_levels[17]
    s = wj_CP_levels[18]
    t = wj_CP_levels[19]
    u = wj_CP_levels[20]
    v = wj_CP_levels[21]
    w = wj_CP_levels[22]
    x = wj_CP_levels[23]
    y = wj_CP_levels[24]
    z = wj_CP_levels[25]
    aa = wj_CP_levels[26]
    ab = wj_CP_levels[27]
    ac = wj_CP_levels[28]
    ad = wj_CP_levels[29]

    # Alternative (symmetric): p = o, q = n, ..., ad = a (see create_downwash_surface_optimise_symmetric)

    # Create control points array. All control points can have an arbitrary value
    # Such an array could be used for load alleviation combined with roll
    control_points = np.array([# Left Wing
                                  [0,0, a, a],
                                  [0,0, b, b],
                                  [0,0, c, c],
                                  [0,0, d, d],
                                  [0,0, e, e],
                                  [0,0, f, f],
                                  [0,0, g, g],
                                  [0,0, h, h],
                                  [0,0, i, i],
                                  [0,0, j, j],
                                  [0,0, k, k],
                                  [0,0, l, l],
                                  [0,0, m, m],
                                  [0,0, n, n],
                                  [0,0, o, o],
                                  # Right wing
                                  [0,0, p, p],
                                  [0,0, q, q],
                                  [0,0, r, r],
                                  [0,0, s, s],
                                  [0,0, t, t],
                                  [0,0, u, u],
                                  [0,0, v, v],
                                  [0,0, w, w],
                                  [0,0, x, x],
                                  [0,0, y, y],
                                  [0,0, z, z],
                                  [0,0, aa, aa],
                                  [0,0, ab, ab],
                                  [0,0, ac, ac],
                                  [0,0, ad, ad]])

    # Determine downwash at each collocation point
    wj_wing = Bspline_Surface_on_DLM_mesh(outputMatrixSize, control_points, index_wing, downwash_point_j_x, downwash_point_j_y, n_spanwise_panels, n_chordwise_panels, polyOrderX, polyOrderY)

    # Save wing downwash surface to the total downwash vector (which includes wing, HTP and VTP)
    wj[:wj_wing.shape[0]] = wj_wing

    # Calculate aerodynamic force
    Pk = Common.calc_Pk(self, q_dyn, wj)

    return Pk, wj


def extract_loads(self, i_case):
    """Compute aerodynamic coefficients and monitoring-station loads for one case (unfinished).

    Intended to be bound to a Loads Kernel post-processing object. Computes from
    ``self.responses[i_case]``:

    * the contributions of rigid body motion, camber, control surfaces and flexibility to the
      vertical force coefficient (``Pmac = Dkx1^T Pk``, ``Cz = Pz / (q_dyn * A_ref)``);
    * the global coefficients ``Pmac_c = Pmac / q_dyn / A_ref`` (moments divided by b_ref or
      c_ref), lift and drag via a rotation over the angle of attack alpha::

          Cl = Cz cos(alpha) + Cx sin(alpha)
          Cd = Cz sin(alpha) + Cx cos(alpha)

      the lift-to-drag ratio, the induced drag ``Cd_ind`` and the Oswald factor
      ``e = (Cl^2 / (pi AR)) / Cd_ind``;
    * the section loads ``(Fx, Fy, Fz, Mx, My, Mz)`` and offsets of the monitoring stations in
      ``self.cuttingforces_wing``.

    Parameters
    ----------
    self : Loads Kernel post-processing object
        Must provide ``responses``, ``jcl``, ``Dkx1``, ``macgrid``, ``monstations`` and
        ``cuttingforces_wing``.
    i_case : int
        Index of the trim case / response.

    Returns
    -------
    None
    """
    # NOTE (cleanup): the function is unfinished - trimresult, loads and offsets are computed but
    # neither returned nor stored, so calling it has no effect.

    # Get responses
    response = self.responses[i_case]

    # Create dictionary to store results
    trimresult = OrderedDict({'subcase':  self.jcl.trimcase[i_case]['subcase'],
                                      'desc':     self.jcl.trimcase[i_case]['desc'],
                                      })

    # calculate additional aero coefficients
    Pmac_rbm  = np.dot(self.Dkx1.T, response['Pk_rbm'][0,:])
    Pmac_cam  = np.dot(self.Dkx1.T, response['Pk_cam'][0,:])
    Pmac_cs   = np.dot(self.Dkx1.T, response['Pk_cs'][0,:])
    Pmac_f    = np.dot(self.Dkx1.T, response['Pk_f'][0,:])
    Pmac_idrag = np.dot(self.Dkx1.T, response['Pk_idrag'][0,:])
    A = self.jcl.general['A_ref']  # alternative: sum(self.model.aerogrid['A'][:])
    AR = self.jcl.general['b_ref']**2.0 / self.jcl.general['A_ref']
    Pmac_c = np.divide(response['Pmac'][0,:],response['q_dyn'][0])/A

    # To get Cl and Cd we need to rotate the Pmac_c vector around alpha (AoA)
    Cl = Pmac_c[2]*np.cos(response['alpha'][0,0])+Pmac_c[0]*np.sin(response['alpha'][0,0])
    Cd = Pmac_c[2]*np.sin(response['alpha'][0,0])+Pmac_c[0]*np.cos(response['alpha'][0,0])

    # Theoretical induced drag coefficient (used to get oswald efficiency factor e)
    Cd_ind_theo = Cl**2.0/np.pi/AR

    # Global aero coefficients (of whole aircraft)
    trimresult['Cz_rbm'] = Pmac_rbm[2]/response['q_dyn'][0,0]/A
    trimresult['Cz_cam'] = Pmac_cam[2]/response['q_dyn'][0,0]/A
    trimresult['Cz_cs'] = Pmac_cs[2]/response['q_dyn'][0,0]/A
    trimresult['Cz_f'] = Pmac_f[2]/response['q_dyn'][0,0]/A
    trimresult['Cx'] = Pmac_c[0]
    trimresult['Cy'] = Pmac_c[1]
    trimresult['Cz'] = Pmac_c[2]
    trimresult['Cmx'] = Pmac_c[3]/self.macgrid['b_ref']
    trimresult['Cmy'] = Pmac_c[4]/self.macgrid['c_ref']
    trimresult['Cmz'] = Pmac_c[5]/self.macgrid['b_ref']
    trimresult['Cl'] = Cl
    trimresult['Cd'] = Cd
    trimresult['E'] = Cl/Cd
    trimresult['Cd_ind'] = Pmac_idrag[0]/response['q_dyn'][0,0]/A
    trimresult['Cmz_ind'] = Pmac_idrag[5]/response['q_dyn'][0,0]/A/self.macgrid['b_ref']
    trimresult['e'] = Cd_ind_theo/(Pmac_idrag[0]/response['q_dyn'][0,0]/A)

    # Get loads at monitoring stations --> Need to read monitoring stations (i.e., change
    # self.cuttingforces_wing in JCL to include all monitoring stations, or create new list)
    cuttingforces = ['Fx [N]', 'Fy [N]', 'Fz [N]', 'Mx [Nm]', 'My [Nm]', 'Mz [Nm]']
    loads = []
    offsets = []
    for station in self.cuttingforces_wing:
        loads.append(list(self.monstations[station]['loads'][:]))  # Save loads to array using [:]
        offsets.append(list(self.monstations[station]['offset'][:]))

    loads = np.array(loads)  # Loads at each monitoring station (order of loads is same as cuttingforces)
    offsets = np.array(offsets)  # Position of each monitoring station; x, y, z


# --- Functions for generation of B-spline surface ---

@jit(forceobj=True)
def Bspline_Surface_on_DLM_mesh(outputMatrixSize, control_points, index_wing, downwash_point_j_x, downwash_point_j_y, n_spanwise_panels, n_chordwise_panels, polyOrderX, polyOrderY):
    """Evaluate the downwash at every wing collocation point from the control-point values.

    Couples the sub-steps of the parameterisation:

    1. ``control_point_matrix``: place the 4 chordwise control points ``(x, y, wj)`` of every
       spanwise station on the planform;
    2. ``BSplineSurface.interpolate``: sample the tensor-product B-spline surface
       ``S(u, v) = sum_i sum_j N_i(u) N_j(v) P_ij`` on an ``outputMatrixSize`` grid;
    3. ``downwash_mapping``: nearest-neighbour interpolation of the sampled ``wj`` values at the
       collocation points.

    Compiled with numba in object mode (``forceobj=True``) because it uses Python classes and
    scipy.

    Parameters
    ----------
    outputMatrixSize : tuple (int, int)
        Number of surface samples (spanwise, chordwise).
    control_points : ndarray (n_stations, 4)
        Downwash values of the 4 chordwise control points per spanwise station.
    index_wing : ndarray of int (n_stations,)
        Panel-strip index of every spanwise station.
    downwash_point_j_x, downwash_point_j_y : ndarray (n_wing_panels,)
        x and y coordinates of the wing collocation points.
    n_spanwise_panels : int
        Number of spanwise panel strips of the wing.
    n_chordwise_panels : int
        Number of chordwise panels per strip.
    polyOrderX, polyOrderY : int
        B-spline order in spanwise and chordwise direction.

    Returns
    -------
    grid_z1 : ndarray (n_wing_panels,)
        Downwash level at each wing collocation point.
    """
    # Generate control point grid
    inputGrid = control_point_matrix(control_points, index_wing, downwash_point_j_x, downwash_point_j_y, n_spanwise_panels, n_chordwise_panels)

    # Generate B-spline surface for wing
    bss = BSplineSurface(inputGrid)
    downwash_surface = bss.interpolate(outputMatrixSize, polyOrderX, polyOrderY)

    # Map surface to DLM mesh (grid_z1: downwash level at each collocation point)
    grid_z1 = downwash_mapping(downwash_surface, downwash_point_j_x, downwash_point_j_y)

    return grid_z1


# Functions from B-spline surface class to which numba is applied to speed up code

@njit
def calcSplineKnots2(numControlPoints, order):
    """Compute the clamped (open uniform) B-spline knot vector (numba version).

    With ``n = numControlPoints`` and order ``t`` (degree + 1)::

        u_i = 0              for i < t
        u_i = i - t + 1      for t <= i <= n
        u_i = n - t + 2      for i > n,     i = 0 .. n + t

    Parameters
    ----------
    numControlPoints : int
        Index of the last control point (number of control points - 1).
    order : int
        B-spline order.

    Returns
    -------
    knots : ndarray of float (numControlPoints + order + 1,)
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
    """Evaluate the B-spline basis function N_{k,t}(v) by Cox-de Boor recursion (numba version).

    ::

        N_{k,1}(v) = 1 if u_k <= v < u_{k+1} else 0
        N_{k,t}(v) = (v - u_k) / (u_{k+t-1} - u_k) * N_{k,t-1}(v)
                   + (u_{k+t} - v) / (u_{k+t} - u_{k+1}) * N_{k+1,t-1}(v)

    Terms with a zero denominator (repeated knots) are omitted.

    Parameters
    ----------
    k : int
        Basis function (control point) index.
    t : int
        Order.
    u : ndarray of float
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
            value = (u[k+t]-v) / (u[k+t]-u[k+1]) * calcSplineBlend2(k+1,t-1,u,v)
        elif u[k+t] == u[k+1]:
            value = (v-u[k]) / (u[k+t-1]-u[k]) * calcSplineBlend2(k,t-1,u,v)
        else:
            value = (v-u[k]) / (u[k+t-1]-u[k]) * calcSplineBlend2(k,t-1,u,v) + \
                    (u[k+t]-v) / (u[k+t]-u[k+1]) * calcSplineBlend2(k+1,t-1,u,v)
    return value


# --- B-spline surface ---
# Original class obtained from https://gist.github.com/agjaeger/2d13e32ecb5fad77706b743cbd07e36e
# Written by Alex Jaeger, derived from http://paulbourke.net/geometry/spline/
# Adapted to use the numba-compiled knot and basis functions above.

class BSplineSurface:
    """Tensor-product B-spline surface defined by a matrix of 3D control points.

    ``S(u, v) = sum_i sum_j N_{i,tI}(u) N_{j,tJ}(v) P_ij`` with clamped knot vectors
    (``calcSplineKnots2``) and Cox-de Boor basis functions (``calcSplineBlend2``). In this module
    the control points are ``(x, y, wj)``, so the surface blends both the planform coordinates
    and the downwash.

    Attributes
    ----------
    cm : ndarray (nI + 1, nJ + 1) of 3-vectors
        Control point matrix (spanwise stations x 4 chordwise points).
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
        """Sample the B-spline surface on a regular parameter grid.

        Parameters ``u in [0, nI - orderI + 2]`` and ``v in [0, nJ - orderJ + 2]`` are sampled
        equidistantly with ``omSize[0]`` and ``omSize[1]`` values. The basis functions vanish at
        the upper parameter bound (half-open intervals), so the last row/column are evaluated
        as the boundary B-spline curves of the last control column/row and the last corner is set
        to the last control point.

        Parameters
        ----------
        omSize : tuple (int, int)
            Size of the output matrix.
        orderI, orderJ : int
            B-spline order in the first / second direction.

        Returns
        -------
        om : ndarray omSize with dtype (float, 3)
            Surface points ``(x, y, z)``.
        """
        i = 0
        j = 0

        om = np.zeros(shape=omSize, dtype=(float, 3))

        # Parameter increments
        incI = (self.nI - orderI + 2) / float(omSize[0] - 1)
        incJ = (self.nJ - orderJ + 2) / float(omSize[1] - 1)

        knotsI = calcSplineKnots2(self.nI, orderI)
        knotsJ = calcSplineKnots2(self.nJ, orderJ)

        # Interior points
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

        # Last column (v = v_max)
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

        # Last row (u = u_max)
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


@jit(forceobj=True)
def control_point_matrix(control_points_array, index_wing, downwash_point_j_x, downwash_point_j_y, n_spanwise_panels, n_chordwise_panels):
    """Create the B-spline control point grid ``(x, y, wj)`` on the wing planform.

    For the ``i``-th spanwise station (panel strip ``idx = index_wing[i]``) the control points
    are::

        P_i0 = (x_LE,          y_LE, w_i0)
        P_i1 = (x_LE + c/3,    y_LE, w_i1)
        P_i2 = (x_LE + 2c/3,   y_LE, w_i2)
        P_i3 = (x_TE,          y_TE, w_i3)

    with ``x_LE``/``x_TE`` the collocation points of the first/last chordwise panel of the strip
    (panels are ordered strip by strip, chordwise index fastest), ``c = x_TE - x_LE`` and
    ``w_i = control_points_array[i]``. Using the LE and TE as outer control points makes the
    B-spline surface follow the wing shape.

    Parameters
    ----------
    control_points_array : ndarray (n_stations, 4)
        Downwash values of the chordwise control points of each station.
    index_wing : ndarray of int (n_stations,)
        Panel-strip index of every spanwise station (negative indices count from the right tip).
    downwash_point_j_x, downwash_point_j_y : ndarray (n_wing_panels,)
        Collocation point coordinates of the wing panels.
    n_spanwise_panels : int
        Number of spanwise strips (unused).
    n_chordwise_panels : int
        Number of chordwise panels per strip.

    Returns
    -------
    inputGrid : ndarray (n_stations, 4) with dtype (float, 3)
        Control point grid.
    """
    # Collocation points of the first (LE) and last (TE) chordwise panel of each strip
    LE_wj_x = downwash_point_j_x[::n_chordwise_panels]
    LE_wj_y = downwash_point_j_y[::n_chordwise_panels]

    TE_wj_x = downwash_point_j_x[n_chordwise_panels-1::n_chordwise_panels]
    TE_wj_y = downwash_point_j_y[n_chordwise_panels-1::n_chordwise_panels]

    # TODO: Check which locations of control points I want to use and how many

    # Control point grid: (number of spanwise positions, 4 chordwise positions), each entry (x, y, z)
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
    """Map the sampled downwash surface to the DLM collocation points.

    The sampled surface points ``(x, y)`` with values ``wj`` are flattened into a scattered data
    set and evaluated at the collocation points with
    ``scipy.interpolate.griddata(method='nearest')``.

    Parameters
    ----------
    downwash_surface : ndarray (M, N) with dtype (float, 3)
        Sampled B-spline surface ``(x, y, wj)``.
    downwash_point_j_x, downwash_point_j_y : ndarray (n_wing_panels,)
        Collocation point coordinates.

    Returns
    -------
    grid_z1 : ndarray (n_wing_panels,)
        Downwash at each collocation point.
    """
    size_of_downwash_surface = downwash_surface.shape
    total_size = size_of_downwash_surface[0]*size_of_downwash_surface[1]
    # Pre-assign arrays
    x_coord = np.array([])
    y_coord = np.array([])
    wj_coord = np.array([])
    points = np.empty((0, 2), float)

    # Create mesh to be used as input for interpolation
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

    # TODO: Determine which type of interpolation will be used --> 'nearest' is the only
    # interpolation which does not cause NaN to occur using the current output matrix size

    return grid_z1
