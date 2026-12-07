# Control surface layout optimisation for arbitrary wing planforms
Python code supporting the PhD Thesis titled Control Surface Layout Optimisation for Arbitrary Wing Planforms.

The code necessary for the continuous movable parametrisation consists of two main components:
- [DLR LoadsKernel](https://github.com/DLR-AE/LoadsKernel). This is the aeroelastic solver used to model the free-flying aeroelastic behaviour.
- The continuous movable layout parametrisation methodology.

The continuous movable layout parametrisation methodology consists of multiple components.
- The parametrisation methodology itself. The developed methodology is described in more detail in *S. de Boer, R. De Breuker, and J. Sodja, Continuous parameterisation of wing movable layout for optimisation, [Aerospace Science and Technology 177, 112842](10.1016/j.ast.2026.112842)*

- The general optimisation framework, which utlises [OpenMDAO](https://openmdao.org/) to perform the optimisation.

- The extension to include GLA inside the optimisation framework. A detailed description of the GLA implementation is presented in *S. de Boer, J. Sodja, and R. De Breuker, Continuous Movable Layout Parameterisation for Gust Load Alleviation, [Engineering Proceedings 133, 6](https://doi.org/10.3390/engproc2026133006)*.

- The discretisation process to convert the continuous optimised downwash to a set of discrete movables.



## Continuous movable parametrisation

## Modifications to DLR LoadsKernel
The implementation of the continuous movable parametrisation framework required several changes to the existing LoadsKernel implementation. 

#### Additional files
in loadskernel/equations
- steady_continuous_movables.py -- file including the parametrisation methodology for steady simulations (such as trimming)
- steady_continuous_GLA.py -- Initialisation file for trim case before encountering gust
- steady_continuous_prandtl_plane.py -- PrandtlPlane implementation
- unsteady_continuous_movables.py -- Inclusion of parametrisation methodology in unsteady simulations, such as a gust encounter. Necessary for GLA.
- unsteady_discrete_movables.py -- Unsteady simulation using discretised movables

#### Modified files
in loadskernel/equations
- common.py



## Optimisation Framework

Required input



&copy; Stefan de Boer 2026
