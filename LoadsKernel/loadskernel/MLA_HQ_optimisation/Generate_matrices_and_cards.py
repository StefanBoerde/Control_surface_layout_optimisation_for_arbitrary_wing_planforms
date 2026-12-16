#
# Created on Tue Oct 22 2024
#
# Copyright (c) 2024 Aerospace Structures and Materials, TU Delft Aerospace Engineering
# Created by Stefan de Boer
# Group De Breuker
#

"""
Convert a NASTRAN model into the input files and matrices needed to build a Loads Kernel model.

The module provides :class:`GenerateMatricesAndCards`, which is used by the HQ/MLA/GLA
optimisation drivers (``Run_*_opt.py``) before the Loads Kernel model is generated. It

1. runs a NASTRAN SOL103 DMAP alter (``SOL103.nas``) in ``input_location`` to extract the
   structural matrices (MAA, MGG, KAA, KGG, USET, GM) unless they already exist, and
2. reads ``get_grid.nas`` with pyNastran and writes the aerodynamic / structural input cards
   (``grids_new.bdf``, ``splineGrid.bdf``, ``CAERO1_cards.bdf``, ``MONPNT1_cards.bdf``,
   ``MONPNT3_cards.bdf``, ``movables.AELIST``, ``movables.AESURF``) plus
   ``<analysis_id>_DLM_panels.npy``, ``monpnt_name_lst.npy`` and ``monpnt3_name_lst.npy``,
   unless these input files already exist.

Usage::

    gen = GenerateMatricesAndCards(analysis_id, input_location, nastran_exe_location,
                                   run_cluster, ignore_eids, wing_eids, vtp_eids, htp_eids,
                                   moving_htp_eids, num_monpoints_per_wing, DLM_panels,
                                   Vmin, f_max)
    gen.run_generate_components()

Notes
-----
- The "already exists" checks fire if ANY one of the listed files is present.
- The AESURF card (elevator, hinge coordinate system 30000000) is hard-coded for the current
  type of NASTRAN models and must be updated manually for other hinge axes/surfaces.

TODO: Implement logging into the functions.
Unused imports (matplotlib, CORD2R, psutil) were removed during cleanup.
"""

import numpy as np

from pyNastran.bdf.cards.aero.aero import CAERO1

from pyNastran.bdf.bdf import BDF
from pyNastran.bdf.cards.nodes import GRID

from pyNastran.bdf.cards.aero.aero import AELIST, AESURF

import subprocess
import os


class GenerateMatricesAndCards():
    """Generate NASTRAN matrices and Loads Kernel input cards from a NASTRAN model.

    Attributes
    ----------
    analysis_id : str
        Model / analysis identifier (used in output file names).
    input_location : str
        Directory (with trailing slash) holding the NASTRAN input files; outputs are written here.
    nastran_exe_location : str
        Path of the NASTRAN executable (overwritten with the cluster path if ``run_cluster``).
    run_cluster : bool
        Whether NASTRAN is run on the HPC cluster.
    ignore_eids, wing_eids, vtp_eids, htp_eids, moving_htp_eids : list of int
        CAERO1 element IDs of the different aerodynamic surfaces in the NASTRAN model.
    num_monpoints_per_wing : int
        Number of monitoring points per wing.
    n_span_wing, n_chord_wing, n_span_htp, n_chord_htp, n_span_vtp, n_chord_vtp : int
        Numbers of DLM panels; the wing values are recomputed in ``generate_model_components``.
    Vmin : float
        Minimum velocity [m/s] used for the chordwise panel size.
    f_max : float
        Maximum frequency [Hz] used for the chordwise panel size.
    """

    def __init__(self,
                 analysis_id,
                 input_location,
                 nastran_exe_location,
                 run_cluster,
                 # CAERO1 card eid lists of the different aerodynamic surfaces inside the NASTRAN model
                 ignore_eids,
                 wing_eids,
                 vtp_eids,
                 htp_eids,
                 moving_htp_eids,
                 # Number of monitoring points per wing
                 num_monpoints_per_wing,
                 # Number of Spanwise and Chordwise DLM panels
                 DLM_panels,
                 # Minimum velocity (Vmin) and maximum eigenfrequency considered (f_max) for the DLM panel determination
                 Vmin, f_max,
                 ):
        """Store the model settings on the instance.

        Parameters
        ----------
        analysis_id : str
            Model / analysis identifier.
        input_location : str
            Directory (with trailing slash) of the NASTRAN input files.
        nastran_exe_location : str
            Path of the local NASTRAN executable.
        run_cluster : bool
            True when running on the cluster.
        ignore_eids : list of int
            CAERO1 eids to be ignored aerodynamically (e.g. inboard wing above the fuselage);
            still used for the monitoring points.
        wing_eids : list of int
            CAERO1 eids of the (outboard) wing.
        vtp_eids : list of int
            CAERO1 eids of the VTP.
        htp_eids : list of int
            CAERO1 eids of the HTP.
        moving_htp_eids : list of int
            CAERO1 eids of the moving HTP (elevator).
        num_monpoints_per_wing : int
            Number of monitoring points per wing.
        DLM_panels : array_like (6,)
            [n_span_wing, n_chord_wing, n_span_htp, n_chord_htp, n_span_vtp, n_chord_vtp].
        Vmin : float
            Minimum velocity [m/s].
        f_max : float
            Maximum frequency considered [Hz].

        Returns
        -------
        None
        """
        self.analysis_id = analysis_id
        self.input_location = input_location
        self.nastran_exe_location = nastran_exe_location
        self.run_cluster = run_cluster
        # CAERO1 card eid lists of the different aerodynamic surfaces inside the NASTRAN model
        self.ignore_eids = ignore_eids
        self.wing_eids = wing_eids
        self.vtp_eids = vtp_eids
        self.htp_eids = htp_eids
        self.moving_htp_eids = moving_htp_eids
        # Number of monitoring points per wing
        self.num_monpoints_per_wing = num_monpoints_per_wing
        # Number of Spanwise and Chordwise DLM panels
        self.n_span_wing = DLM_panels[0]
        self.n_chord_wing = DLM_panels[1]
        self.n_span_htp = DLM_panels[2]
        self.n_chord_htp = DLM_panels[3]
        self.n_span_vtp = DLM_panels[4]
        self.n_chord_vtp = DLM_panels[5]
        # Minimum velocity (Vmin) and maximum eigenfrequency considered (f_max) for the DLM panel determination
        self.Vmin = Vmin
        self.f_max = f_max

    def run_generate_components(self):
        """Extract the matrices and generate the model input cards if not yet present.

        Calls :meth:`extract_matrices`, then :meth:`generate_model_components` unless one of
        the generated input files already exists in ``input_location``.

        Returns
        -------
        None
        """
        self.extract_matrices()

        # Determine if the input files (.bdf) have already been generated
        inputs_exist = False
        files = os.listdir(self.input_location)
        for file in files:
            if file in ['CAERO1_cards.bdf', 'grids_new.bdf', 'splineGrid.bdf', 'movables.AESURF', 'movables.AELIST', 'MONPNT1_cards.bdf']:
                inputs_exist = True

        # Only run when the input files have not been generated yet
        if not inputs_exist:
            self.generate_model_components()

        return

    def find_nearest(self, array, value):
        """Return the element of ``array`` closest to ``value``.

        Parameters
        ----------
        array : array_like
            Values to search.
        value : float
            Target value.

        Returns
        -------
        nearest : float
            Element of ``array`` with the smallest absolute difference to ``value``.
        """
        array = np.asarray(array)
        idx = (np.abs(array - value)).argmin()
        return array[idx]

    def extract_matrices(self):
        """Extract the structural matrices with a NASTRAN DMAP alter (SOL103).

        Runs ``<input_location>SOL103.nas`` with ``scr=yes`` (working directory
        ``input_location``) unless one of MAA.dat, MGG.dat, KAA.dat, KGG.dat, uset.op2 or
        GM.dat already exists. On the cluster the executable path is replaced by
        ``/opt/ud/nastran-2020/bin/nast20200`` (requires ``module load nastran/2020`` in the
        PBS script); locally ``nastran_exe_location`` is used with ``shell=True, check=True``.

        Files that must be present in the input folder:

        - model folder with the model files (incl. ``get_grid.bdf`` called by get_grid.nas);
        - ``SOL103.nas``: DMAP alter extracting the matrices;
        - ``model.bdf``: called by SOL103.nas, includes plane(_noextra).bdf (model without the
          extra mass cards);
        - ``EFCS_test.py``: behaviour of the pre-defined movables for Loads Kernel;
        - ``launch.py``: launches the Loads Kernel analysis;
        - ``get_grid.nas``: used by :meth:`generate_model_components`.

        Side effects: writes the matrix files into ``input_location``; may overwrite
        ``self.nastran_exe_location``.

        Returns
        -------
        None
        """
        # Determine if the matrices have already been extracted
        matrices_exist = False
        files = os.listdir(self.input_location)
        for file in files:
            if file in ['MAA.dat', 'MGG.dat', 'KAA.dat', 'KGG.dat', 'uset.op2', 'GM.dat']:
                matrices_exist = True

        # Only run nastran when matrices have not been extracted yet
        if not matrices_exist:

            run_dmap_file = self.input_location + 'SOL103.nas'
            arg = "scr=yes"  # Alternative: "old=no, scr=yes"

            if self.run_cluster:
                # Update exe location to the cluster location type
                self.nastran_exe_location = '/opt/ud/nastran-2020/bin/nast20200'
                # TODO: Work on implementing calling nast20200 inside cluster script.
                # Requires module load nastran/2020 inside the pbs script
                # Run the DMAP alter on the cluster
                subprocess.run([self.nastran_exe_location, run_dmap_file, arg], cwd=self.input_location)

            else:
                # Run the DMAP alter
                subprocess.run([self.nastran_exe_location, run_dmap_file, arg], shell=True, check=True, cwd=self.input_location)

        return

    def generate_model_components(self):
        """Generate all Loads Kernel input files from the NASTRAN BDF model.

        Main steps:

        1. Read ``<input_location>get_grid.nas`` with pyNastran.
        2. For every CAERO1 card: sort its corner points into P1..P4, find the structural
           nodes inside its bounding box (z bounds scaled by 1.8 / 0.92, positions rounded to
           2 decimals), collect them as spline grids, write all nodes once as GRID cards in the
           global system, and store the card properties tagged 'Ignore', 'Wing', 'VTP' or 'HTP'.
        3. Write ``grids_new.bdf`` (GRID + coordinate system cards) and ``splineGrid.bdf``.
        4. Sort the surfaces (wing, VTP, HTP by P1 y position) and create new CAERO1 cards with
           sids starting at 7000000 (step 10000). For wing surfaces the panel numbers are
           recomputed from Delta = 0.08*Vmin/f_max (chordwise count rounded up to a multiple of
           10) and a panel aspect ratio of at most 4. Save ``<analysis_id>_DLM_panels.npy``
           and write ``CAERO1_cards.bdf``.
        5. Merge the 'Ignore' and 'Wing' node sets per side (left: P1y < 0, right: P1y >= 0)
           and create ``num_monpoints_per_wing`` monitoring points per wing at the 50% chord
           line and the CAERO1 z-level. Each MONPNT1 (with AECOMP and SET1 of all nodes
           outboard of the station, sids from 9000000) and a matching MONPNT3 card are written
           to ``MONPNT1_cards.bdf`` / ``MONPNT3_cards.bdf``; names are saved to
           ``monpnt_name_lst.npy`` / ``monpnt3_name_lst.npy``.
        6. Write the elevator AELIST (sid 10, all panels of the moving HTP cards) to
           ``movables.AELIST`` and the AESURF card ('ELEV', id/cid 30000000) to
           ``movables.AESURF``.

        Side effects: writes the files above and updates ``self.n_span_*``/``self.n_chord_*``.

        Returns
        -------
        None
        """
        input_bdf = self.input_location + 'get_grid.nas'
        # Read BDF file
        model = BDF(debug=False)
        model.read_bdf(input_bdf)

        # Lists containing the positions of the nodes inside each CAERO1 eid region
        # (the _elem lists are of len(# of CAERO1 cards in the BDF file))
        xpos_elem = []
        ypos_elem = []
        zpos_elem = []

        # List containing the lists of node IDs inside each CAERO1 eid region
        nid_lst_inside_CAERO1_elem = []

        eid_lst = list(model.caero_ids)
        generate_grid_lst = True

        # List containing all the grid and cord cards needed for the model
        grids_new = []
        # List containing all the grid cards to which the DLM panels are splined
        splineGrid = []

        # List containing the properties of the CAERO1 cards which are to be created
        CAERO_props = []

        # --- Determine which nodes are covered by the aerodynamic mesh ---
        for eid in eid_lst:
            PIs = model.CAero(eid).get_points()

            # Sort the PIs to allow for extraction of the CAERO1 corner points (P1 ... P4)
            PIs = np.array(PIs)

            col1 = PIs[:, 0]
            col2 = PIs[:, 1]
            col3 = PIs[:, 2]

            ind = np.lexsort((col1, col2, col3))
            PIs = PIs[ind]

            P1 = PIs[0]
            P2 = PIs[1]
            P3 = PIs[3]
            P4 = PIs[2]

            # Find the nodes that are inside the CAERO1_region
            inside_CAERO1 = []

            # To which decimal to round the values
            n_round = 2

            # Determine boundaries of the CAERO1 (to be used for extraction of nodes)
            z_lim_val_max = np.max([P1[2], P2[2], P3[2], P4[2]])
            z_lim_val_min = np.min([P1[2], P2[2], P3[2], P4[2]])

            y_lim_val_max = np.max([P1[1], P2[1], P3[1], P4[1]])
            y_lim_val_min = np.min([P1[1], P2[1], P3[1], P4[1]])

            x_lim_val_max = np.max([P1[0], P2[0], P3[0], P4[0]])
            x_lim_val_min = np.min([P1[0], P2[0], P3[0], P4[0]])

            upper_bound_z = np.round(z_lim_val_max, n_round)*1.8
            lower_bound_z = np.round(z_lim_val_min, n_round)*0.92

            upper_bound_y = np.round(y_lim_val_max, n_round)
            lower_bound_y = np.round(y_lim_val_min, n_round)

            # List containing the coordinates of each node covered by a CAERO1 card
            x_pos = []
            y_pos = []
            z_pos = []

            # List containing the coordinate system IDs of each coordinate system in the model
            CP_lst = []

            # List containing all the node IDs of the nodes in the model
            nid_lst = []

            # List with the node IDs of the nodes covered by the CAERO1 card
            nid_lst_inside_CAERO1 = []

            # Map all the nodes to the global coordinate system
            plotting_index = 0
            for nid, nodes in sorted(model.nodes.items()):

                xyz = nodes.get_position_wrt(model, cid=0)

                CP = nodes.Cp()
                CP_lst.append(CP)

                x_pos.append(xyz[0])
                y_pos.append(xyz[1])
                z_pos.append(xyz[2])

                nid_lst.append(nid)

                # Grid point written in the global coordinate system
                new_node_pos = GRID(nid, xyz, cp=0)

                # Determine if the node is inside the CAERO1 region
                x = np.round(xyz[0], n_round)
                y = np.round(xyz[1], n_round)
                z = np.round(xyz[2], n_round)

                if z >= lower_bound_z and z <= upper_bound_z and y >= lower_bound_y and y <= upper_bound_y and not x > x_lim_val_max and not x < x_lim_val_min:
                    inside_CAERO1.append(plotting_index)
                    nid_lst_inside_CAERO1.append(nid)
                    # All the GRID points which are covered by the CAERO1 card are part of the splinegrids
                    splineGrid.append(new_node_pos.write_card())

                plotting_index += 1

                # Save the GRID cards to a list (only do once)
                if generate_grid_lst:
                    # Save the GRID point to a global file containing the GRID and CORD.. cards
                    grids_new.append(new_node_pos.write_card())

            # Convert the lists to numpy arrays
            x_pos = np.array(x_pos)
            y_pos = np.array(y_pos)
            z_pos = np.array(z_pos)

            # x, y, z positions of the nodes inside the CAERO1 regions (one entry per CAERO1 element)
            xpos_elem.append(x_pos[inside_CAERO1])
            ypos_elem.append(y_pos[inside_CAERO1])
            zpos_elem.append(z_pos[inside_CAERO1])

            # node ids of the nodes inside the CAERO1 regions (one entry per CAERO1 element)
            nid_lst_inside_CAERO1_elem.append(nid_lst_inside_CAERO1)

            # GRID list has been generated --> Switch to false to prevent over/rewriting
            generate_grid_lst = False

            # --- Collect CAERO1 card properties ---
            # Property ID of the CAERO1 card
            pid = model.CAero(eid).Pid()

            # Chord length of the CAERO1 card (left x12 and right x43 chord)
            x12 = P2[0] - P1[0]
            x43 = P3[0] - P4[0]

            # P1 is the left leading edge of the CAERO1 card, P4 is the right leading edge.
            # P2, P3 are at the trailing edge --> See nastran documentation for definition

            # Determine the type of surface (Wing, VTP, HTP, Ignore). The properties are saved
            # and used to create the CAERO1 cards after sorting from left to right (and front to back)
            if eid in self.ignore_eids:
                # Cards in the middle of the wing; we assume no lift is generated there. Only
                # saved to determine the indices of the associated CAERO1 cards (horizontal surface)
                igroup = 1
                props = np.array([pid, igroup, P1[0], P1[1], P1[2], x12, P4[0], P4[1], P4[2], x43, self.n_chord_wing, self.n_span_wing, 'Ignore', eid], dtype=object)
                CAERO_props.append(props)

            elif eid in self.wing_eids:
                # Horizontal surface
                igroup = 1
                props = np.array([pid, igroup, P1[0], P1[1], P1[2], x12, P4[0], P4[1], P4[2], x43, self.n_chord_wing, self.n_span_wing, 'Wing', eid], dtype=object)
                CAERO_props.append(props)

            if eid in self.vtp_eids:
                # Vertical surface
                igroup = 2
                props = np.array([pid, igroup, P1[0], P1[1], P1[2], x12, P4[0], P4[1], P4[2], x43, self.n_chord_vtp, self.n_span_vtp, 'VTP', eid], dtype=object)
                CAERO_props.append(props)

            elif eid in self.htp_eids:
                # Horizontal surface
                igroup = 1
                props = np.array([pid, igroup, P1[0], P1[1], P1[2], x12, P4[0], P4[1], P4[2], x43, self.n_chord_htp, self.n_span_htp, 'HTP', eid], dtype=object)
                CAERO_props.append(props)

        # Convert to array
        CAERO_props = np.array(CAERO_props)

        # Add empty line at the end of the grids
        # NOTE (cleanup): '/n' is written literally; probably '\n' was intended (as below).
        grids_new.append('/n')

        # Read coord systems and write to grids_new file
        for cid, coord in sorted(model.coords.items()):
            grids_new.append(coord.write_card())

        # Add empty line at the end of the grids
        grids_new.append('\n')

        # --- Write the grids (GRID + CORD, and SplineGrid) to files ---
        with open(self.input_location + 'grids_new.bdf', 'w') as f:
            for item in grids_new:
                f.write("%s" % item)
        f.close()

        with open(self.input_location + 'splineGrid.bdf', 'w') as f:
            for item in splineGrid:
                f.write("%s" % item)
        f.close()

        # --- Sort the CAERO1 cards ---
        # Sort from left to right (and front to back) (left wing, right wing, VTP, left HTP, right HTP)
        # How the data is stored in the CAERO_props list:
        #   props = [pid, igroup, P1[0], P1[1], P1[2], x12, P4[0], P4[1], P4[2], x43, n_chord_wing, n_span_wing, 'Wing', eid_old]
        # Determine indices of the different surface types
        wing_idx = np.where(CAERO_props[:, 12] == 'Wing')[0]
        vtp_idx = np.where(CAERO_props[:, 12] == 'VTP')[0]
        htp_idx = np.where(CAERO_props[:, 12] == 'HTP')[0]
        # CAERO1 cards on top of the fuselage (inboard region of the wing) --> ignored, but the
        # indices are needed to determine the monitoring points
        ignore_idx = np.where(CAERO_props[:, 12] == 'Ignore')[0]

        # Sort based on the spanwise position (y) of the P1 point of the CAERO1 card.
        # P1 runs from index 2 to 4, P4 runs from index 6 to 8; x12 is at index 5, x43 at index 9
        wing_idx = wing_idx[np.argsort(CAERO_props[wing_idx][:, 3])]
        vtp_idx = vtp_idx[np.argsort(CAERO_props[vtp_idx][:, 3])]
        htp_idx = htp_idx[np.argsort(CAERO_props[htp_idx][:, 3])]
        ignore_idx = ignore_idx[np.argsort(CAERO_props[ignore_idx][:, 3])]

        # Put the indices in the correct order
        sorted_caero_props_idx = np.hstack((np.hstack((wing_idx, vtp_idx)), htp_idx))

        # Create sorted indices for use in MONPNT1 cards
        sorted_pos_props_idx = np.hstack((ignore_idx, sorted_caero_props_idx))

        # --- Create the CAERO1 cards by looping over the sorted indices ---
        CAERO1_cards_lst = []  # All CAERO1 cards which are to be written to the bdf file
        moving_htp_eids_new = []  # New eids of the moving HTP CAERO1 cards (for the AELIST card)
        wing_eids_new = []  # New eids of the wing CAERO1 cards (for the MONPNT1 cards)
        # The following arrays have the size of the original eids and are filled in the sorted
        # order (sid_idx): new eids, z-location, left/right chord and P1/P4 x/y-locations of the
        # CAERO1 cards (used to position the monitoring points)
        sid_lst = np.array([np.nan]*len(eid_lst))
        z_loc_lst = np.array([np.nan]*len(eid_lst))
        left_chord = np.array([np.nan]*len(eid_lst))
        right_chord = np.array([np.nan]*len(eid_lst))

        P1x_lst = np.array([np.nan]*len(eid_lst))
        P1y_lst = np.array([np.nan]*len(eid_lst))
        P4x_lst = np.array([np.nan]*len(eid_lst))
        P4y_lst = np.array([np.nan]*len(eid_lst))

        sid = 7000000  # Starting sid for the CAERO1 cards which we are generating
        sid_idx = 0
        for sorted_props_idx in sorted_pos_props_idx:
            # Extract the properties of the CAERO1 card
            P1x = CAERO_props[sorted_props_idx][2]
            P1y = CAERO_props[sorted_props_idx][3]
            P1z = CAERO_props[sorted_props_idx][4]

            P1 = np.array([P1x, P1y, P1z])

            x12 = CAERO_props[sorted_props_idx][5]

            P4x = CAERO_props[sorted_props_idx][6]
            P4y = CAERO_props[sorted_props_idx][7]
            P4z = CAERO_props[sorted_props_idx][8]

            P4 = np.array([P4x, P4y, P4z])

            x43 = CAERO_props[sorted_props_idx][9]

            n_chord = CAERO_props[sorted_props_idx][10]
            n_span = CAERO_props[sorted_props_idx][11]

            igroup = CAERO_props[sorted_props_idx][1]
            pid = CAERO_props[sorted_props_idx][0]

            type = CAERO_props[sorted_props_idx][12]

            # Only create aerodynamic surfaces for the wing, VTP, and HTP
            if type != 'Ignore':

                if type == 'Wing':
                    # Determine the number of chordwise and spanwise DLM panels (equation from
                    # the Loads Kernel documentation:
                    # https://dlr-ae.github.io/LoadsKernel/tutorials/aeroelastic_modeling.html).
                    # The chordwise panel length adheres to delta = 0.08V/f (0.02V/f is needed for
                    # converged stability derivatives), where V is the lowest velocity and f is
                    # the highest eigenfrequency considered.
                    f_max = self.f_max  # Highest eigenfrequency considered
                    Vmin = self.Vmin  # Lowest velocity considered
                    delta = 0.08*Vmin/f_max

                    # Determine max chord length
                    chord_max = np.max([np.abs(x12), np.abs(x43)])

                    # Determine the number of chordwise panels
                    n_chord = int(np.ceil(chord_max/delta))
                    # Round up to nearest multiple of 10
                    base = 10
                    n_chord = int(np.abs(base*np.ceil(n_chord/base)))

                    panel_chord = chord_max/n_chord

                    # To ensure mesh quality make sure that AR < 4
                    AR_max = 4

                    panel_span = AR_max*panel_chord

                    # Determine the span of the aerodynamic surface
                    S = np.abs(np.abs(P1y) - np.abs(P4y))

                    # Number of panels
                    n_span = int(np.ceil(S/panel_span))

                # Create CAERO1 card
                new_caero_card = CAERO1(sid, pid, igroup, P1, x12, P4, x43, cp=0, nchord=n_chord, nspan=n_span)
                CAERO1_cards_lst.append('$%s \n' % type)
                CAERO1_cards_lst.append(new_caero_card.write_card())

                # Determine the moving HTP CAERO1 cards
                eid_old = CAERO_props[sorted_props_idx][13]

                if eid_old in self.moving_htp_eids:
                    moving_htp_eids_new.append(sid)

                if type == 'Wing':
                    # Determine the new eids of the wing CAERO1 cards
                    wing_eids_new.append(sid)

                    # Save the number of chordwise and spanwise panels
                    self.n_chord_wing = n_chord
                    self.n_span_wing = n_span

                elif type == 'HTP':
                    # Save the number of chordwise and spanwise panels
                    self.n_chord_htp = n_chord
                    self.n_span_htp = n_span

                elif type == 'VTP':
                    # Save the number of chordwise and spanwise panels
                    self.n_chord_vtp = n_chord
                    self.n_span_vtp = n_span

            # Specify the z-location of the CAERO1 card
            z_loc_lst[sid_idx] = np.average([P1z, P4z])
            # Specify the left and right chord of the CAERO1 card (x position of the monitoring points)
            left_chord[sid_idx] = x12
            right_chord[sid_idx] = x43
            # Specify the x and y-location of the P1 and P4 points of the CAERO1 card
            P1x_lst[sid_idx] = P1x
            P1y_lst[sid_idx] = P1y
            P4x_lst[sid_idx] = P4x
            P4y_lst[sid_idx] = P4y

            # Update the sid
            sid_lst[sid_idx] = sid
            sid_idx += 1
            sid += 10000

        # Save the number of chordwise and spanwise panels to DLM_panels
        DLM_panels = [self.n_span_wing, self.n_chord_wing, self.n_span_htp, self.n_chord_htp, self.n_span_vtp, self.n_chord_vtp]

        # Save DLM_panels to a file
        np.save(self.input_location + '%s_DLM_panels.npy' % self.analysis_id, DLM_panels)

        # Write the CAERO1 cards to a file
        with open(self.input_location + 'CAERO1_cards.bdf', 'w') as f:
            for item in CAERO1_cards_lst:
                f.write("%s" % item)
        f.close()

        # --- Merge the wing and ignore node sets per wing side ---
        # Indices of the CAERO1 cards used for the wing monitoring points (includes the
        # ignore_idx cards on top of the fuselage inboard region of the wing)
        full_wing_idx = np.hstack((ignore_idx, wing_idx))

        # Sort based on the spanwise position (y) of the P1 point of the CAERO1 card
        full_wing_idx = full_wing_idx[np.argsort(CAERO_props[full_wing_idx][:, 3])]
        # Left wing if P1y < 0, right wing if P1y >= 0 (P1 is the leading edge point)
        left_wing_idx = np.where(CAERO_props[full_wing_idx][:, 3] < 0)[0]
        right_wing_idx = np.where(CAERO_props[full_wing_idx][:, 3] >= 0)[0]

        # Now create the indices for the left and right wing
        left_wing_idx = full_wing_idx[left_wing_idx]
        right_wing_idx = full_wing_idx[right_wing_idx]

        print("left_wing_idx: ", left_wing_idx, "right_wing_idx: ", right_wing_idx)

        # NOTE (cleanup): P1x_lst/P1y_lst/P4x_lst/P4y_lst were filled in the sorted order
        # (sid_idx), but below they are indexed with the original CAERO_props indices (idx,
        # wing_id), while xpos_elem etc. use original indices. This only matches if the sorted
        # order equals the original order; possibly a bug.
        # Left wing
        xpos_left_wing_full = np.array([])
        ypos_left_wing_full = np.array([])
        zpos_left_wing_full = np.array([])
        nid_lst_inside_CAERO1_elem_left_wing_full = np.array([])
        P1x_left_wing_full = np.array([])
        P1y_left_wing_full = np.array([])
        P4x_left_wing_full = np.array([])
        P4y_left_wing_full = np.array([])

        for idx in left_wing_idx:
            print(idx)
            xpos_left_wing_full = np.hstack((xpos_left_wing_full, xpos_elem[idx]))
            ypos_left_wing_full = np.hstack((ypos_left_wing_full, ypos_elem[idx]))
            zpos_left_wing_full = np.hstack((zpos_left_wing_full, zpos_elem[idx]))
            nid_lst_inside_CAERO1_elem_left_wing_full = np.hstack((nid_lst_inside_CAERO1_elem_left_wing_full, nid_lst_inside_CAERO1_elem[idx]))
            P1x_left_wing_full = np.hstack((P1x_left_wing_full, P1x_lst[idx]))
            P1y_left_wing_full = np.hstack((P1y_left_wing_full, P1y_lst[idx]))
            P4x_left_wing_full = np.hstack((P4x_left_wing_full, P4x_lst[idx]))
            P4y_left_wing_full = np.hstack((P4y_left_wing_full, P4y_lst[idx]))

        # Right wing
        xpos_right_wing_full = np.array([])
        ypos_right_wing_full = np.array([])
        zpos_right_wing_full = np.array([])
        nid_lst_inside_CAERO1_elem_right_wing_full = np.array([])
        P1x_right_wing_full = np.array([])
        P1y_right_wing_full = np.array([])
        P4x_right_wing_full = np.array([])
        P4y_right_wing_full = np.array([])

        for idx in right_wing_idx:
            print(idx)
            xpos_right_wing_full = np.hstack((xpos_right_wing_full, xpos_elem[idx]))
            ypos_right_wing_full = np.hstack((ypos_right_wing_full, ypos_elem[idx]))
            zpos_right_wing_full = np.hstack((zpos_right_wing_full, zpos_elem[idx]))
            nid_lst_inside_CAERO1_elem_right_wing_full = np.hstack((nid_lst_inside_CAERO1_elem_right_wing_full, nid_lst_inside_CAERO1_elem[idx]))
            P1x_right_wing_full = np.hstack((P1x_right_wing_full, P1x_lst[idx]))
            P1y_right_wing_full = np.hstack((P1y_right_wing_full, P1y_lst[idx]))
            P4x_right_wing_full = np.hstack((P4x_right_wing_full, P4x_lst[idx]))
            P4y_right_wing_full = np.hstack((P4y_right_wing_full, P4y_lst[idx]))

        # Take minimum value for P1 and maximum value for P4 for the y-values. Use the indices of
        # these y-values to determine the x-values associated to the wing CAERO1 cards
        # Left wing
        P1y_left = np.min(P1y_left_wing_full)
        P4y_left = np.max(P4y_left_wing_full)

        P1x_idx = np.where(P1y_left_wing_full == P1y_left)[0]
        P4x_idx = np.where(P4y_left_wing_full == P4y_left)[0]

        P1x_left = P1x_left_wing_full[P1x_idx][0]
        P4x_left = P4x_left_wing_full[P4x_idx][0]

        # Right wing
        P1y_right = np.min(P1y_right_wing_full)
        P4y_right = np.max(P4y_right_wing_full)

        P1x_idx = np.where(P1y_right_wing_full == P1y_right)[0]
        P4x_idx = np.where(P4y_right_wing_full == P4y_right)[0]

        P1x_right = P1x_right_wing_full[P1x_idx][0]
        P4x_right = P4x_right_wing_full[P4x_idx][0]

        # Wing pos_elem
        xpos_wing_full = [xpos_left_wing_full, xpos_right_wing_full]
        ypos_wing_full = [ypos_left_wing_full, ypos_right_wing_full]
        zpos_wing_full = [zpos_left_wing_full, zpos_right_wing_full]
        nid_lst_inside_CAERO1_elem_wing_full = [nid_lst_inside_CAERO1_elem_left_wing_full, nid_lst_inside_CAERO1_elem_right_wing_full]
        P1x = [P1x_left, P1x_right]
        P1y = [P1y_left, P1y_right]
        P4x = [P4x_left, P4x_right]
        P4y = [P4y_left, P4y_right]

        # Replace the entries for wing_idx with the full wing lists (all nodes of the wing,
        # including the ignore_idx nodes on top of the fuselage inboard region of the wing).
        # Assumes exactly two wing CAERO1 cards (left, right) in wing_idx.
        print(xpos_wing_full)
        for wdx, wing_id in enumerate(wing_idx):
            xpos_elem[wing_id] = xpos_wing_full[wdx]
            ypos_elem[wing_id] = ypos_wing_full[wdx]
            zpos_elem[wing_id] = zpos_wing_full[wdx]
            nid_lst_inside_CAERO1_elem[wing_id] = nid_lst_inside_CAERO1_elem_wing_full[wdx]
            P1x_lst[wing_id] = P1x[wdx]
            P1y_lst[wing_id] = P1y[wdx]
            P4x_lst[wing_id] = P4x[wdx]
            P4y_lst[wing_id] = P4y[wdx]

        # Sort xpos_elem, ypos_elem, and zpos_elem based on the sorted_pos_props_idx (determined by the CAERO1 cards)
        xpos_elem_sorted = []
        ypos_elem_sorted = []
        zpos_elem_sorted = []
        nid_lst_inside_CAERO1_elem_sorted = []

        for idx in sorted_pos_props_idx:
            xpos_elem_sorted.append(xpos_elem[idx])
            ypos_elem_sorted.append(ypos_elem[idx])
            zpos_elem_sorted.append(zpos_elem[idx])
            nid_lst_inside_CAERO1_elem_sorted.append(nid_lst_inside_CAERO1_elem[idx])

        # --- Create the monitoring points (MONPNT1 / MONPNT3 cards) ---
        new_monpnt_cards = []  # lines of the file containing the MONPNT1 monitoring points
        new_monpnt3_cards = []  # lines of the file containing the MONPNT3 monitoring points

        monpnt_name_lst = []  # names of the MONPNT1 monitoring points
        monpnt3_name_lst = []  # names of the MONPNT3 monitoring points

        # ids for the name of the monitoring point and the SET ID
        monpnt1_idx = 0
        monpnt3_idx = 0
        sid = 9000000  # Starting sid for the MONPNT1 cards which we are generating
        sid3 = 9100000  # Starting sid for the MONPNT3 cards (currently unused; MONPNT3 reuses the SET1 sid)
        for idx in range(len(ypos_elem_sorted)):

            # Only create monitoring points for the wing CAERO1 cards
            eid = sid_lst[idx]
            if eid in wing_eids_new:
                spacing = np.linspace(np.min(ypos_elem_sorted[idx]), np.max(ypos_elem_sorted[idx]), self.num_monpoints_per_wing)
                spacing_new = spacing

                for y_val_monpnt in spacing_new:
                    # Indices of the nodes which are outboard of y_val_monpnt (absolute value of
                    # the y-position to always take the points outboard of the location of interest)
                    monpnt_pos_idx = np.where(np.abs(ypos_elem_sorted[idx]) >= np.abs(y_val_monpnt))[0]

                    # Set of node IDs which are to be used
                    MONPNT1_element_IDS = np.asarray(nid_lst_inside_CAERO1_elem_sorted[idx])[monpnt_pos_idx]

                    # Spanwise node position nearest to y_val_monpnt (currently not used further)
                    min_y_val = self.find_nearest(ypos_elem_sorted[idx], y_val_monpnt)
                    min_y_idx = np.where(ypos_elem_sorted[idx] == min_y_val)[0]

                    # y-position of the monitoring point
                    y_pos_monpnt = y_val_monpnt

                    # z-position: z-value of the CAERO1 card (average of the P1 and P4 z-values)
                    z_pos_monpnt = z_loc_lst[idx]

                    # x-position: 50% chord at the spanwise (y) location, interpolated linearly
                    # between the 50% chord points at P1 and P4
                    P1x = P1x_lst[idx]
                    P1y = P1y_lst[idx]
                    P4x = P4x_lst[idx]
                    P4y = P4y_lst[idx]

                    x12 = left_chord[idx]
                    x43 = right_chord[idx]

                    x50_P1 = P1x + 0.5*x12
                    x50_P4 = P4x + 0.5*x43

                    x = np.array([x50_P1, x50_P4])
                    y = np.array([P1y, P4y])

                    x_pos_monpnt = np.interp(y_pos_monpnt, y, x)

                    monpnt_name = 'MP_%i' % monpnt1_idx
                    monpnt3_name = 'MP3_%i' % monpnt3_idx
                    aecomp_name = 'MP_%i' % monpnt1_idx

                    # Create MONPNT1 card
                    monpnt1_card = BDF.add_monpnt1(model, monpnt_name, label='', axes='123456', aecomp_name=aecomp_name, xyz=[x_pos_monpnt, y_pos_monpnt, z_pos_monpnt]).write_card()
                    new_monpnt_cards.append(monpnt1_card)
                    # Create AECOMP card associated to MONPNT1 card
                    aecomp_card = BDF.add_aecomp(model, aecomp_name, 'SET1', sid).write_card()
                    new_monpnt_cards.append(aecomp_card)

                    # Create SET1 cards for MONPNT1 card
                    set1_card = BDF.add_set1(model, sid, MONPNT1_element_IDS).write_card()
                    new_monpnt_cards.append(set1_card)
                    # Add empty line between the different MONPNT1 entries
                    new_monpnt_cards.append('\n')

                    # Save monpnt name to list (saved in the input folder and used by the model
                    # generation in the optimisation script to extract the loads at the
                    # monitoring points and apply the constraints)
                    monpnt_name_lst.append(monpnt_name)

                    # Create MONPNT3 card for the same location as the MONPNT1 card
                    monpnt3_card = BDF.add_monpnt3(model, monpnt3_name, label='', axes='123456', grid_set=sid, elem_set='', xyz=[x_pos_monpnt, y_pos_monpnt, z_pos_monpnt]).write_card()
                    new_monpnt3_cards.append(monpnt3_card)
                    new_monpnt3_cards.append(set1_card)
                    # Add empty line between the different MONPNT3 entries
                    new_monpnt3_cards.append('\n')

                    # Increase index of SID and monpnt_idx with 1 to allow for the different monitoring points
                    sid += 1
                    monpnt1_idx += 1
                    monpnt3_idx += 1

        # NOTE (cleanup): monpnt3_name_lst is never filled, so an empty list is saved below.

        # Write the MONPNT1 cards to a file
        with open(self.input_location + 'MONPNT1_cards.bdf', 'w') as f:
            for item in new_monpnt_cards:
                f.write("%s" % item)
        f.close()

        # Write the names of the monitoring points to a file
        np.save(self.input_location + 'monpnt_name_lst.npy', monpnt_name_lst)

        # Write the MONPNT3 cards to a file
        with open(self.input_location + 'MONPNT3_cards.bdf', 'w') as f:
            for item in new_monpnt3_cards:
                f.write("%s" % item)
        f.close()

        # Write the names of the MONPNT3 monitoring points to a file
        np.save(self.input_location + 'monpnt3_name_lst.npy', monpnt3_name_lst)

        # --- Create elevator AELIST card ---
        sid = 10
        elev_id = []
        for moving_htp_eid in moving_htp_eids_new:
            start_id = moving_htp_eid
            stop_id = moving_htp_eid + self.n_span_htp*self.n_chord_htp
            left_elev = np.arange(start_id, stop_id)
            # Combine left and right elevator panels into one list
            elev_id = np.hstack((left_elev, elev_id))

        # Create the AELIST card
        aelist_vals = AELIST(sid, elev_id).write_card()

        # Write the AELIST card to a file
        with open(self.input_location + 'movables.AELIST', 'w') as f:
            f.write("%s" % aelist_vals)
        f.close()

        # --- Create elevator AESURF card ---
        # Specific to current type of NASTRAN models. Needs to be updated when hinge axis is
        # changed or if more moving surfaces are added
        aesurf_id = 30000000
        aesurf_label = 'ELEV'
        aesurf_cid1 = 30000000
        aelist_id = sid
        aesurf_vals = AESURF(aesurf_id, aesurf_label, aesurf_cid1, aelist_id).write_card()

        # Write the AESURF card to a file
        with open(self.input_location + 'movables.AESURF', 'w') as f:
            f.write('$-------+-------+-------+-------+-------+-------+-------+-------+-------+-----80\n')
            f.write('$   1   |   2   |   3   |   4   |   5   |   6   |   7   |   8   |   9   |   10  \n')
            f.write('$\n')
            f.write('$\n')
            f.write('$AESURF |  ID   | LABEL |  CID1 | ALID1 |  CID2 | ALID1 |  EFF  |  LDW  |  ---\n')
            f.write('$------------------------------------------------------------------------------+\n')
            f.write('$ Elevator                                                                     |\n')
            f.write('$-------+-------+-------+-------+-------+-------+-------+-------+-------+-----80\n')
            f.write("%s" % aesurf_vals)

        return
