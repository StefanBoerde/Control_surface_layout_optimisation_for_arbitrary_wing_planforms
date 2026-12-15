"""
Written by Stefan de Boer
TU Delft Aerospace Engineering, ASM, Group De Breuker
Date: 1 May 2024

Movable parameterisation V3: whole-wing B-spline downwash surface for the optimisation.

The downwash on the wing DLM panels is described by one B-spline surface over the whole wing
(``Create_B_spline.Bspline_Surface_on_DLM_mesh``): 28 spanwise control-point stations (14 per wing
half, every second panel strip, the strip above the fuselage excluded) with 4 chordwise control
points each (LE, 1/3c, 2/3c, TE), cubic in both directions. The LE and 1/3c control points are fixed
at zero; the design variables (``self.trimcase['downwash_level']``) are applied either to the TE
control point only (``coupled == False``) or to both the 2/3c and TE control points
(``coupled == True``), i.e. a trailing-edge (flap/aileron-like) camber change.

Note on scaling: the downwash is currently still dimensional. Ideally the functions would return
wj/q_dyn, to be multiplied with q_dyn; the aerodynamic force follows from ``Common.calc_Pk(q_dyn, wj)``
in the equation classes.

Functions
---------
* ``create_downwash_surface_optimise_symmetric``: 14 design variables (left wing, tip to root),
  mirrored to the right wing (symmetric downwash, e.g. for load alleviation).
* ``create_downwash_surface_optimise_all_CP``: 28 independent design variables (left and right
  wing), e.g. for combined load alleviation and roll.

Used by ``Movable_param_steady_optimise_symmetric.py``. Superseded by
``Movable_parameterisation_V4.py`` (generic movable-region dictionaries).
Cleanup: removed the commented-out older layouts that included the control points above the
fuselage (30 stations), the overwritten hard-coded panel numbers and unused imports.
"""

import numpy as np

# For B-spline surface
from loadskernel.Movable_Parameterisation.Create_B_spline import Bspline_Surface_on_DLM_mesh


def create_downwash_surface_optimise_symmetric(self):
    """Compute the wing downwash for symmetric (left = right) trailing-edge control points.

    The 14 values ``downwash_level[0..13]`` are assigned to the left-wing stations a..n (tip to
    root) and mirrored to the right-wing stations q..ad (root to tip). The control-point grid is
    built as described in the module docstring and mapped to the wing panels.

    Parameters
    ----------
    self : Loads Kernel equation / model object
        Provides ``aerogrid`` (or ``model['aerogrid']``) and ``trimcase`` with
        'n_spanwise_panels', 'n_chordwise_panels', 'downwash_level' and 'coupled'.

    Returns
    -------
    wj : numpy.ndarray (n_aero_panels,)
        Downwash at every aerodynamic panel (wing panels first, zero on HTP/VTP).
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

    # Indices of the spanwise strips carrying a row of control points, from left tip to right tip.
    # The panels on top of the fuselage have been removed, so the CP above the fuselage (index 28 and
    # -29 of the original 30-station layout) is not used.
    # Alternative (with fuselage panels): index_wing = np.array([0, 2, ..., 26, 28, -29, -27, ..., -3, -1])
    # TODO: Effect of control point locations is to be investigated
    index_wing = np.array([0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, -27,-25, -23, -21, -19, -17, -15, -13, -11, -9, -7, -5, -3, -1])

    # B-spline degree in both directions (effect of order is to be investigated)
    polyOrderX = 3
    polyOrderY = 3

    # Set all control points to zero, as the control points which are not influenced by fsolve are set to zero
    a=b=c=d=e=f=g=h=i=j=k=l=m=n=o=p=q=r=s=t=u=v=w=x=y=z=aa=ab=ac=ad=0

    # Downwash level at each control point (dimensional, not multiplied by q_dyn for now)
    wj_CP_levels = self.trimcase['downwash_level']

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

    # Symmetric downwash for load alleviation: right wing equals left wing (mirrored).
    # The o and p control points (above the fuselage) are not used in the current model.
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

    # Determine coupling of the control points (i.e., are the 2/3c and TE control points coupled
    # together (assigned the same value) or is only the TE CP influenced)
    coupled = self.trimcase['coupled']

    # Control points array (n_cp_span, 4): columns = LE, 1/3c, 2/3c, TE; LE and 1/3c are fixed at 0.
    # Panels above the fuselage are not used (14 stations per wing half).
    if coupled:  # Check if the control points are coupled (in case of True)
        control_points = np.array([
                                    # Left Wing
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
                                    # Right wing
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
    else:  # Coupled is False, only TE CPs are influenced
        control_points = np.array([
                                    # Left Wing
                                    [0,0, 0, a],
                                    [0,0, 0, b],
                                    [0,0, 0, c],
                                    [0,0, 0, d],
                                    [0,0, 0, e],
                                    [0,0, 0, f],
                                    [0,0, 0, g],
                                    [0,0, 0, h],
                                    [0,0, 0, i],
                                    [0,0, 0, j],
                                    [0,0, 0, k],
                                    [0,0, 0, l],
                                    [0,0, 0, m],
                                    [0,0, 0, n],
                                    # Right wing
                                    [0,0, 0, q],
                                    [0,0, 0, r],
                                    [0,0, 0, s],
                                    [0,0, 0, t],
                                    [0,0, 0, u],
                                    [0,0, 0, v],
                                    [0,0, 0, w],
                                    [0,0, 0, x],
                                    [0,0, 0, y],
                                    [0,0, 0, z],
                                    [0,0, 0, aa],
                                    [0,0, 0, ab],
                                    [0,0, 0, ac],
                                    [0,0, 0, ad]])

    # Downwash at each collocation point (the returned control point array is discarded)
    wj_wing, _ = Bspline_Surface_on_DLM_mesh(control_points, index_wing, downwash_point_j_x, downwash_point_j_y, n_spanwise_panels, n_chordwise_panels, polyOrderX, polyOrderY)

    # Save wing downwash surface to the total downwash vector (which includes wing, HTP and VTP)
    wj[:wj_wing.shape[0]] = wj_wing

    return wj


def create_downwash_surface_optimise_all_CP(self):
    """Compute the wing downwash with independent trailing-edge control points on both wings.

    The 28 values ``downwash_level[0..27]`` are assigned to the stations a..n (left wing) and
    q..ad (right wing). The control-point grid is built as described in the module docstring and
    mapped to the wing panels.

    Parameters
    ----------
    self : Loads Kernel equation / model object
        Provides ``aerogrid`` (or ``model['aerogrid']``) and ``trimcase`` with
        'n_spanwise_panels', 'n_chordwise_panels', 'downwash_level' and 'coupled'.

    Returns
    -------
    wj : numpy.ndarray (n_aero_panels,)
        Downwash at every aerodynamic panel (wing panels first, zero on HTP/VTP).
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

    # Indices of the spanwise strips carrying a row of control points, from left tip to right tip.
    # The panels on top of the fuselage have been removed, so the CP above the fuselage (index 28 and
    # -29 of the original 30-station layout) is not used.
    # Alternative (with fuselage panels): index_wing = np.array([0, 2, ..., 26, 28, -29, -27, ..., -3, -1])
    # TODO: Effect of control point locations is to be investigated
    index_wing = np.array([0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, -27,-25, -23, -21, -19, -17, -15, -13, -11, -9, -7, -5, -3, -1])

    # B-spline degree in both directions (effect of order is to be investigated)
    polyOrderX = 3
    polyOrderY = 3

    # Set all control points to zero, as the control points which are not influenced by fsolve are set to zero
    a=b=c=d=e=f=g=h=i=j=k=l=m=n=o=p=q=r=s=t=u=v=w=x=y=z=aa=ab=ac=ad=0

    # Downwash level at each control point (dimensional, not multiplied by q_dyn for now)
    wj_CP_levels = self.trimcase['downwash_level']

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
    q = wj_CP_levels[14]
    r = wj_CP_levels[15]
    s = wj_CP_levels[16]
    t = wj_CP_levels[17]
    u = wj_CP_levels[18]
    v = wj_CP_levels[19]
    w = wj_CP_levels[20]
    x = wj_CP_levels[21]
    y = wj_CP_levels[22]
    z = wj_CP_levels[23]
    aa = wj_CP_levels[24]
    ab = wj_CP_levels[25]
    ac = wj_CP_levels[26]
    ad = wj_CP_levels[27]

    # Determine coupling of the control points (i.e., are the 2/3c and TE control points coupled
    # together (assigned the same value) or is only the TE CP influenced)
    coupled = self.trimcase['coupled']

    # Control points array (n_cp_span, 4): columns = LE, 1/3c, 2/3c, TE; LE and 1/3c are fixed at 0.
    # Panels above the fuselage are not used (14 stations per wing half).
    if coupled:  # Check if the control points are coupled (in case of True)
        control_points = np.array([
                                    # Left Wing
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
                                    # Right wing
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
    else:  # Coupled is False, only TE CPs are influenced
        control_points = np.array([
                                    # Left Wing
                                    [0,0, 0, a],
                                    [0,0, 0, b],
                                    [0,0, 0, c],
                                    [0,0, 0, d],
                                    [0,0, 0, e],
                                    [0,0, 0, f],
                                    [0,0, 0, g],
                                    [0,0, 0, h],
                                    [0,0, 0, i],
                                    [0,0, 0, j],
                                    [0,0, 0, k],
                                    [0,0, 0, l],
                                    [0,0, 0, m],
                                    [0,0, 0, n],
                                    # Right wing
                                    [0,0, 0, q],
                                    [0,0, 0, r],
                                    [0,0, 0, s],
                                    [0,0, 0, t],
                                    [0,0, 0, u],
                                    [0,0, 0, v],
                                    [0,0, 0, w],
                                    [0,0, 0, x],
                                    [0,0, 0, y],
                                    [0,0, 0, z],
                                    [0,0, 0, aa],
                                    [0,0, 0, ab],
                                    [0,0, 0, ac],
                                    [0,0, 0, ad]])

    # Downwash at each collocation point (the returned control point array is discarded)
    wj_wing, _ = Bspline_Surface_on_DLM_mesh(control_points, index_wing, downwash_point_j_x, downwash_point_j_y, n_spanwise_panels, n_chordwise_panels, polyOrderX, polyOrderY)

    # Save wing downwash surface to the total downwash vector (which includes wing, HTP and VTP)
    wj[:wj_wing.shape[0]] = wj_wing

    return wj
