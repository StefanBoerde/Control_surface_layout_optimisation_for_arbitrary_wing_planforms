import numpy as np
import matplotlib.pyplot as plt
import scipy as sp

import cvxpy as cp

import matplotlib as mpl

import matplotlib.animation as animation

import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.patches import Wedge, Polygon

from scipy.ndimage import label

# Global plotting properties
mpl.rcParams['lines.markersize'] = 1
mpl.rcParams['lines.linewidth'] = 1


mpl.rcParams['figure.dpi'] = 100

mpl.rcParams['font.size'] = 8
plt.rcParams["font.family"] = "Times New Roman"

hfont = {'fontname':'Times New Roman'}

# Set matplotlib style to colourblind friendly
plt.style.use('tableau-colorblind10')

plt.rcParams['text.usetex'] = True

# Functions

## For plotting of fuselage
def convex_hull_2d(px, py):
    """Andrew's monotone chain. Returns hull vertices (counter-clockwise, open)."""
    pts = np.unique(np.round(np.c_[px, py], 9), axis=0)   # drop duplicates, sorted by x then y
    if len(pts) < 3:
        return pts
 
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
 
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(tuple(p))
    for p in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(tuple(p))
    return np.array(lower[:-1] + upper[:-1])
 
 
def extract_outline(x, y):
    """Closed outline polygon (first point repeated at end) of the xy projection."""
    hull = convex_hull_2d(x, y)
    return np.vstack([hull, hull[:1]])

# def loss_fn(Y, beta):
#     return 1/2 * cp.norm2((Y - beta)**2)

## For Fused Lasso

def f(Y, beta, lambda1, lambda2):
    """
    Function which we are minimising.
    This is an implementation of the fused-lasso signal approximator (FLSA)
    
    Params:
    - beta: vector containing the estimated (design variables)
    - Y: Actual values 
    """

    MSE_component = 1/2 * cp.norm1((Y - beta)**2)

    L1_term = cp.norm1(beta)

    L2_term = cp.norm1(beta[1:] - beta[:-1])

    function = MSE_component + lambda1 * L1_term + lambda2 * L2_term

    return function

def f1(Y, beta, lambda1):
    """
    Function which we are minimising.
    This is an implementation of the fused-lasso signal approximator (FLSA)
    
    Params:
    - beta: vector containing the estimated (design variables)
    - Y: Actual values 
    """

    MSE_component = 1/2 * cp.norm1((Y - beta)**2)

    L1_term = cp.norm1(beta)

    L2_term = cp.norm1(beta[1:] - beta[:-1])

    function = MSE_component + lambda1 * L1_term #+ lambda2 * L2_term

    return function

def f2(Y, beta, lambda2):
    """
    Function which we are minimising.
    This is an implementation of the fused-lasso signal approximator (FLSA)
    
    Params:
    - beta: vector containing the estimated (design variables)
    - Y: Actual values 
    """

    MSE_component = 1/2 * cp.norm1((Y - beta)**2)

    L1_term = cp.norm1(beta)

    L2_term = cp.norm1(beta[1:] - beta[:-1])

    function = MSE_component + lambda2 * L2_term

    return function

## Merge movables
"""
merge_list.py

Merge a list of (value, position) pairs into k groups, ordered by
position, while GUARANTEEING that no two groups share/overlap in their
position range (i.e. if several elements share the same position value,
they are always kept together in the same group rather than being split
across a group boundary).

Because ties are never split, the actual number of groups produced may
be LESS than the requested k (this happens only if there aren't enough
distinct position values to make k non-overlapping groups). A warning
is printed if that happens.

Outputs two arrays, BOTH the same size as the input, aligned to the
ORIGINAL input order:

  1. merged_values - each entry is the merged (combined) value of the
                      group that input element belongs to
  2. out_positions - the original positions, echoed back unchanged

Example (duplicate positions):
    values    = [10, 20, 30, 40, 50, 60]
    positions = [ 1,  1,  2,  3,  3,  4]
    k = 3

    Naive split into 3 equal-ish chunks of 2 would cut the boundary
    right between the two elements at position 3 -> overlap.
    This script shifts that boundary so both position-3 elements stay
    together:

    Group 0: positions [1, 1] -> values [10, 20] -> merged 30
    Group 1: positions [2, 3, 3] -> values [30, 40, 50] -> merged 120
    Group 2: positions [4] -> values [60] -> merged 60

    No group's position range overlaps another's.
"""

from typing import List, Tuple, Union, Callable
import warnings

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False


def split_into_group_sizes(n: int, k: int) -> List[int]:
    """Compute k initial group sizes covering n elements, differing by at most 1."""
    if k <= 0:
        raise ValueError("k must be a positive integer")
    if k > n:
        raise ValueError(f"k ({k}) cannot be greater than the number of elements ({n})")
    base_size, remainder = divmod(n, k)
    return [base_size + (1 if i < remainder else 0) for i in range(k)]


def compute_non_overlapping_boundaries(sorted_positions: List, k: int) -> List[int]:
    """
    Given positions sorted ascending, compute cut points (cumulative
    sizes) for k groups, shifting any boundary that would split a tie
    (equal position values) forward until it lands on a real value
    change. If shifted boundaries collapse into each other, the
    resulting group count will be less than k.
    """
    n = len(sorted_positions)
    group_sizes = split_into_group_sizes(n, k)

    boundaries = []
    running = 0
    for size in group_sizes[:-1]:
        running += size
        boundaries.append(running)

    adjusted = []
    for b in boundaries:
        nb = b
        while nb < n and sorted_positions[nb - 1] == sorted_positions[nb]:
            nb += 1
        adjusted.append(nb)

    # Remove duplicate/degenerate boundaries (caused by shifting) and sort
    final_boundaries = sorted(set(b for b in adjusted if 0 < b < n))
    final_boundaries.append(n)

    if len(final_boundaries) < k:
        warnings.warn(
            f"Requested k={k} groups, but ties in position values only "
            f"allow {len(final_boundaries)} non-overlapping groups. "
            f"Returning {len(final_boundaries)} groups instead."
        )

    return final_boundaries


def merge_list(
    values: List[Union[int, float]],
    positions: List[Union[int, float]],
    k: int,
    method: str = "sum",
) -> Tuple[List[float], List[Union[int, float]]]:
    """
    Merge `values` into up to k non-overlapping groups (ordered and
    grouped by `positions`), then expand the merged values back to the
    original input size.

    Args:
        values: list of n numeric values
        positions: list of n position markers (same length as values)
        k: desired number of groups (actual count may be lower if ties
           in position values prevent k non-overlapping groups)
        method: "sum" or "average" - how to combine values per group

    Returns:
        (merged_values, out_positions) - both lists of length n,
        aligned to the ORIGINAL input order.
    """
    n = len(values)
    if len(positions) != n:
        raise ValueError("values and positions must be the same length")

    order = sorted(range(n), key=lambda i: positions[i])
    sorted_positions = [positions[i] for i in order]

    boundaries = compute_non_overlapping_boundaries(sorted_positions, k)

    if method == "sum":
        combine: Callable[[List], float] = sum
    elif method == "average":
        combine = lambda g: sum(g) / len(g)
    else:
        raise ValueError('method must be "sum" or "average"')

    merged_values = [None] * n  # aligned to original input order
    start = 0
    for end in boundaries:
        idx_slice = order[start:end]
        group_values = [values[i] for i in idx_slice]
        group_merged = combine(group_values)
        for i in idx_slice:
            merged_values[i] = group_merged
        start = end

    out_positions = list(positions)  # same size as input, unchanged
    return merged_values, out_positions


