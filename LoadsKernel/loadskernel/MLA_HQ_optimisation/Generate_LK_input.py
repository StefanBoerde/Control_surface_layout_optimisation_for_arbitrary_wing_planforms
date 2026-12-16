#
# Created on Fri Jan 31 2025
#
# Copyright (c) 2025 Aerospace Structures and Materials, TU Delft Aerospace Engineering
# Created by Stefan de Boer
# Group De Breuker
#


"""Script to generate the cards and matrices necessary for Loads Kernel.

Instantiates ``Generate_matrices_and_cards.GenerateMatricesAndCards`` and calls
``run_generate_components()``, which runs Nastran to create the matrices and writes the Loads Kernel
cards (and the DLM panels, updated based on minimum velocity, maximum frequency and the span/chord of
the CAERO1 cards). Runs on execution/import.

NOTE (cleanup): the input parameters (``analysis_id``, ``input_location``, ``nastran_exe_location``,
``run_cluster``, ``ignore_eids``, ``wing_eids``, ``vtp_eids``, ``htp_eids``, ``moving_htp_eids``,
``num_monpoints_per_wing``, ``DLM_panels``, ``Vmin``, ``f_max``) are never defined in this file, so
running it as is raises a NameError; they must be defined in the "Define the input parameters"
section first. The unused ``numpy`` import was removed.
"""

# Class to generate the matrices and cards necessary for the LoadsKernel model
from loadskernel.MLA_HQ_optimisation.Generate_matrices_and_cards import GenerateMatricesAndCards


# Define the input parameters
# NOTE (cleanup): no input parameters are defined here (see module docstring).

# Generate the matrices and cards necessary for the LoadsKernel model
matrices = GenerateMatricesAndCards(analysis_id, input_location, nastran_exe_location, run_cluster, ignore_eids, wing_eids, vtp_eids, htp_eids, moving_htp_eids, num_monpoints_per_wing, DLM_panels, Vmin, f_max)
# Create the matrices and cards and update the DLM panels (based on min. velocity and max. frequency and based on
# span and chord of the CAERO1 cards)
matrices.run_generate_components()
