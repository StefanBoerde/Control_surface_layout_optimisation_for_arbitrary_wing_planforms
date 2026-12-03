"""Equations of motion with pre-generated movable, HLD and aileron downwash fields (roll / GLA).

Two Loads Kernel equation classes derived from ``Common``:

* ``Movable_param_Unsteady_Optimise_roll``: unsteady (time-domain, with aerodynamic lag states)
  equations; speed/dynamic pressure taken from ``self.X0``.
* ``Movable_param_Steady_Optimise_roll``: steady/trim counterpart (no unsteady forces), with
  ``eval_equations`` and ``eval_equations_iteratively`` as in the standard steady equations.

Both use downwash surfaces generated beforehand (outside the solver loop) and stored on the model:
``self.wj_wj`` (main movables), ``self.wj_wj_HLD`` (high-lift devices) and ``self.wj_wj_ailerons``
(ailerons, only applied in the unsteady analysis). Missing attributes are replaced by zero downwash.
Compared to ``Movable_param_unsteady_optimise.py`` the downwash is not recomputed every step, and
the HLD/aileron load cases are added to the outputs.

Cleanup: a large commented-out older version of the steady ``equations`` was removed.
"""
import numpy as np
from loadskernel.equations.common import Common
from loadskernel.solution_tools import gravitation_on_earth

# Dynamic downwash assignment: To be implemented. The idea is to allow a changing downwash surface with every timestep.

class Movable_param_Unsteady_Optimise_roll(Common):
    """Unsteady equations with pre-generated movable, HLD and aileron downwash (time simulation)."""

    def equations(self, X, t, modus):
        """Evaluate the equations of motion for state vector ``X``.

        Three downwash cases are evaluated side by side: the main movable downwash ``self.wj_wj``,
        the high-lift-device downwash ``self.wj_wj_HLD`` and the aileron downwash
        ``self.wj_wj_ailerons`` (each replaced by zeros if the attribute does not exist). Their
        panel forces follow from ``Common.calc_Pk``. Only the main case (``wj_wj``) enters the
        induced drag, unsteady forces and equations of motion; for the HLD and aileron cases the
        aerodynamic, MAC and body forces are only computed and stored in the response.
        Increments ``self.counter``.

        Parameters
        ----------
        X : numpy.ndarray (n_states,)
            State vector.
        t : float
            Time [s].
        modus : str
            'trim', 'sim', 'trim_full_output' or 'sim_full_output'.

        Returns
        -------
        Y : numpy.ndarray
            Output vector for 'trim'/'sim'.
        response : dict
            Full results for the '*_full_output' modes, including the movable, HLD and aileron
            forces and downwash levels and ``wj_cs``.
        """
        self.counter += 1
        # recover states
        Tgeo2body, Tbody2geo = self.geo2body(X)
        dUcg_dt, Uf, dUf_dt = self.recover_states(X)

        # NOTE (cleanup): Vtas/q_dyn from self.X0 instead of X (constant speed assumed); check intent.
        Vtas, q_dyn = self.recover_Vtas(self.X0)
        onflow = self.recover_onflow(X)
        alpha, beta, gamma = self.windsensor(X, Vtas, Uf, dUf_dt)
        Ux2 = self.get_Ux2(X)

        # TO BE UPDATED (DYNAMIC DOWNWASH ASSIGNMENT NEEDS TO BE INCLUDED) --> Needed to initialise the self.wj_wj variable in the Common class

        # --- aerodynamics ---
        Pk_rbm, wj_rbm = self.rbm(onflow, alpha, q_dyn, Vtas)
        Pk_cam, wj_cam = self.camber_twist(q_dyn)
        Pk_cs, wj_cs = self.cs(X, Ux2, q_dyn)
        Pk_f, wj_f = self.flexible(Uf, dUf_dt, onflow, q_dyn, Vtas)
        Pk_gust, wj_gust = self.gust(X, q_dyn)

        ## Dynamic movable assignment
        # Add the downwash surface to the aerodynamic forces
        try:
            wj_wj = self.wj_wj # Use pre-generated downwash surface to speed up analysis --> For GLA analysis, the downwash surface needs to be generated internally

        except Exception as e:
            print('wj_wj not found in self, creating zero downwash surface')
            wj_wj = np.zeros(self.aerogrid['n'])

        # Extract HLD downwash surface
        try:
            wj_wj_HLD = self.wj_wj_HLD
        except Exception as e:
            print('wj_wj_HLD not found in self, creating zero downwash surface')
            wj_wj_HLD = np.zeros(self.aerogrid['n'])

        # Extract the aileron downwash surface. Ailerons are only applied during the unsteady analysis
        try:
            wj_wj_ailerons = self.wj_wj_ailerons
        except Exception as e:
            print('wj_wj_ailerons not found in self, creating zero downwash surface')
            wj_wj_ailerons = np.zeros(self.aerogrid['n'])

        Pk_wj = Common.calc_Pk(self, q_dyn, wj_wj)
        Pk_wj_HLD = Common.calc_Pk(self, q_dyn, wj_wj_HLD)
        Pk_wj_ailerons = Common.calc_Pk(self, q_dyn, wj_wj_ailerons)

        wj = wj_rbm + wj_cam + wj_cs + wj_f + wj_gust + wj_wj
        wj_HLD = wj_rbm + wj_cam + wj_cs + wj_f + wj_gust + wj_wj_HLD
        wj_ailerons = wj_rbm + wj_cam + wj_cs + wj_f + wj_gust + wj_wj_ailerons

        Pk_idrag = self.idrag(wj, q_dyn)
        Pk_unsteady, dlag_states_dt = self.unsteady(X, t, wj, Uf, dUf_dt, onflow, q_dyn, Vtas)

        Pextra, Pb_ext, Pf_ext = self.engine(X, Vtas, q_dyn, Uf, dUf_dt, t)

        # --- correction coefficients ---
        Pb_corr = self.correctioon_coefficients(alpha, beta, q_dyn)

        # --- summation of forces ---
        Pk_aero = Pk_rbm + Pk_cam + Pk_cs + Pk_f + Pk_gust + Pk_idrag + Pk_unsteady + Pk_wj
        Pk_aero_HLD = Pk_rbm + Pk_cam + Pk_cs + Pk_f + Pk_gust + Pk_idrag + Pk_unsteady + Pk_wj_HLD
        Pk_aero_ailerons = Pk_rbm + Pk_cam + Pk_cs + Pk_f + Pk_gust + Pk_idrag + Pk_unsteady + Pk_wj_ailerons
        Pmac = np.dot(self.Dkx1.T, Pk_aero)
        Pmac_HLD = np.dot(self.Dkx1.T, Pk_aero_HLD)
        Pmac_ailerons = np.dot(self.Dkx1.T, Pk_aero_ailerons)
        Pb = np.dot(self.PHImac_cg.T, Pmac) + Pb_corr + Pb_ext
        Pb_HLD = np.dot(self.PHImac_cg.T, Pmac_HLD) + Pb_corr + Pb_ext
        Pb_ailerons = np.dot(self.PHImac_cg.T, Pmac_ailerons) + Pb_corr + Pb_ext

        g_cg = gravitation_on_earth(self.PHInorm_cg, Tgeo2body)

        # --- EoM ---
        d2Ucg_dt2, Nxyz = self.rigid_EoM(dUcg_dt, Pb, g_cg, modus)
        Pf = np.dot(self.PHIkf.T, Pk_aero) + self.Mfcg.dot(np.hstack((d2Ucg_dt2[0:3] - g_cg, d2Ucg_dt2[3:6]))) + Pf_ext
        d2Uf_dt2 = self.flexible_EoM(dUf_dt, Uf, Pf)

        # --- CS derivatives ---
        dcommand = self.get_command_derivatives(t, X, Vtas, gamma, alpha, beta, Nxyz, np.dot(Tbody2geo, X[6:12])[0:3])

        # --- output ---
        Y = np.hstack((np.dot(Tbody2geo, X[6:12]),
                       np.dot(self.PHIcg_norm, d2Ucg_dt2),
                       dUf_dt,
                       d2Uf_dt2,
                       dcommand,
                       dlag_states_dt,
                       Nxyz[2],
                       Vtas,
                       beta,
                       ))

        if modus in ['trim', 'sim']:
            return Y

        elif modus in ['trim_full_output']:
            response = {'X': X,
                        'Y': Y,
                        't': np.array([t]),
                        'Pk_rbm': Pk_rbm,
                        'Pk_cam': Pk_cam,
                        'Pk_aero': Pk_aero,
                        'Pk_cs': Pk_cs,
                        'Pk_f': Pk_f,
                        'Pk_gust': Pk_gust,
                        'Pk_unsteady': Pk_unsteady,
                        'Pk_idrag': Pk_idrag,
                        'q_dyn': np.array([q_dyn]),
                        'Pb': Pb,
                        'Pmac': Pmac,
                        'Pf': Pf,
                        'alpha': np.array([alpha]),
                        'beta': np.array([beta]),
                        'Ux2': Ux2,
                        'dUcg_dt': dUcg_dt,
                        'd2Ucg_dt2': d2Ucg_dt2,
                        'Uf': Uf,
                        'dUf_dt': dUf_dt,
                        'd2Uf_dt2': d2Uf_dt2,
                        'Nxyz': Nxyz,
                        'g_cg': g_cg,
                        'Pextra': Pextra,
                        'Pk_wj': Pk_wj, # Aerodynamic force added using shape functions to describe movables
                        'downwash_level': wj_wj, # Downwash level added using shape functions to describe movables
                        # Loads and downwash level for the HLDs
                        'Pk_aero_HLD': Pk_aero_HLD,
                        'Pb_HLD': Pb_HLD,
                        'Pmac_HLD': Pmac_HLD,
                        'Pk_wj_HLD': Pk_wj_HLD,
                        'downwash_level_HLD': wj_wj_HLD,
                        # Loads and downwash level for the ailerons
                        'Pk_aero_ailerons': Pk_aero_ailerons,
                        'Pb_ailerons': Pb_ailerons,
                        'Pmac_ailerons': Pmac_ailerons,
                        'Pk_wj_ailerons': Pk_wj_ailerons,
                        'downwash_level_ailerons': wj_wj_ailerons,
                        'wj_cs': wj_cs, # Downwash level of discrete control surface
                        }
            return response

        elif modus in ['sim_full_output']:
            # For time domain simulations, typically not all results are required. To reduce the amount of data while
            # maintaining compatibility with the trim, empty arrays are used.
            response = {'X': X,
                        'Y': Y,
                        't': np.array([t]),
                        'Pk_aero': Pk_aero,
                        'Pk_gust': Pk_gust,
                        'Pk_unsteady': Pk_unsteady,
                        'q_dyn': np.array([q_dyn]),
                        'Pb': Pb,
                        'Pmac': Pmac,
                        'alpha': np.array([alpha]),
                        'beta': np.array([beta]),
                        'Ux2': Ux2,
                        'dUcg_dt': dUcg_dt,
                        'd2Ucg_dt2': d2Ucg_dt2,
                        'Uf': Uf,
                        'dUf_dt': dUf_dt,
                        'd2Uf_dt2': d2Uf_dt2,
                        'Nxyz': Nxyz,
                        'g_cg': g_cg,
                        'Pextra': Pextra,
                        'Pk_wj': Pk_wj, # Aerodynamic force added using shape functions to describe movables
                        'downwash_level': wj_wj, # Downwash level added using shape functions to describe movables
                        'Pk_idrag': Pk_idrag,
                        # Loads and downwash level for the HLDs
                        'Pk_aero_HLD': Pk_aero_HLD,
                        'Pb_HLD': Pb_HLD,
                        'Pmac_HLD': Pmac_HLD,
                        'Pk_wj_HLD': Pk_wj_HLD,
                        'downwash_level_HLD': wj_wj_HLD,
                        # Loads and downwash level for the ailerons
                        'Pk_aero_ailerons': Pk_aero_ailerons,
                        'Pb_ailerons': Pb_ailerons,
                        'Pmac_ailerons': Pmac_ailerons,
                        'Pk_wj_ailerons': Pk_wj_ailerons,
                        'downwash_level_ailerons': wj_wj_ailerons,
                        'wj_cs': wj_cs, # Downwash level of discrete control surface
                        }
            return response

    def eval_equations(self, X_free, time, modus='trim_full_output'):
        """Wrapper around ``equations`` for time simulation.

        Parameters
        ----------
        X_free : numpy.ndarray (n_states,)
            Full state vector.
        time : float
            Time [s].
        modus : str, optional
            'sim' or 'sim_full_output' (other modes are not supported).

        Returns
        -------
        Y : numpy.ndarray
            State, input and lag derivatives (modus 'sim').
        response : dict
            Full output (modus 'sim_full_output').
        """
        if modus in ['sim', 'sim_full_output']:
            X = X_free

        # evaluate model equations
        if modus == 'sim':
            Y = self.equations(X, time, 'sim')
            return Y[self.solution.idx_state_derivatives + self.solution.idx_input_derivatives
                     + self.solution.idx_lag_derivatives]

        elif modus == 'sim_full_output':
            response = self.equations(X, time, 'sim_full_output')
            return response


class Movable_param_Steady_Optimise_roll(Common):
    """Steady (trim) equations with pre-generated movable, HLD and aileron downwash."""

    def equations(self, X, t, modus):
        """Evaluate the equations of motion for state vector ``X``.

        Three downwash cases are evaluated side by side: the main movable downwash ``self.wj_wj``,
        the high-lift-device downwash ``self.wj_wj_HLD`` and the aileron downwash
        ``self.wj_wj_ailerons`` (each replaced by zeros if the attribute does not exist). Their
        panel forces follow from ``Common.calc_Pk``. Only the main case (``wj_wj``) enters the
        induced drag, unsteady forces and equations of motion; for the HLD and aileron cases the
        aerodynamic, MAC and body forces are only computed and stored in the response.
        Increments ``self.counter``.

        Parameters
        ----------
        X : numpy.ndarray (n_states,)
            State vector.
        t : float
            Time [s].
        modus : str
            'trim', 'sim', 'trim_full_output' or 'sim_full_output'.

        Returns
        -------
        Y : numpy.ndarray
            Output vector for 'trim'/'sim'.
        response : dict
            Full results for the '*_full_output' modes, including the movable, HLD and aileron
            forces and downwash levels and ``wj_cs``.
        """
        self.counter += 1
        # recover states
        Tgeo2body, Tbody2geo = self.geo2body(X)
        dUcg_dt, Uf, dUf_dt = self.recover_states(X)
        Vtas, q_dyn = self.recover_Vtas(X)
        onflow = self.recover_onflow(X)
        alpha, beta, gamma = self.windsensor(X, Vtas, Uf, dUf_dt)
        Ux2 = self.get_Ux2(X)

        # aerodynamics
        Pk_rbm, wj_rbm = self.rbm(onflow, alpha, q_dyn, Vtas)
        Pk_cam, wj_cam = self.camber_twist(q_dyn)
        Pk_cs, wj_cs = self.cs(X, Ux2, q_dyn)
        Pk_f, wj_f = self.flexible(Uf, dUf_dt, onflow, q_dyn, Vtas)
        Pk_gust, wj_gust = self.gust(X, q_dyn)

        ## Dynamic movable assignment
        # Add the downwash surface to the aerodynamic forces
        try:
            wj_wj = self.wj_wj # Use pre-generated downwash surface to speed up analysis --> For GLA analysis, the downwash surface needs to be generated internally

        except Exception as e:
            print('wj_wj not found in self, creating zero downwash surface')
            wj_wj = np.zeros(self.aerogrid['n'])

        # Extract HLD downwash surface
        try:
            wj_wj_HLD = self.wj_wj_HLD
        except Exception as e:
            print('wj_wj_HLD not found in self, creating zero downwash surface')
            wj_wj_HLD = np.zeros(self.aerogrid['n'])

        # Extract the aileron downwash surface. Ailerons are only applied during the unsteady analysis
        try:
            wj_wj_ailerons = self.wj_wj_ailerons
        except Exception as e:
            wj_wj_ailerons = np.zeros(self.aerogrid['n'])

        Pk_wj = Common.calc_Pk(self, q_dyn, wj_wj)
        Pk_wj_HLD = Common.calc_Pk(self, q_dyn, wj_wj_HLD)
        Pk_wj_ailerons = Common.calc_Pk(self, q_dyn, wj_wj_ailerons)

        wj = wj_rbm + wj_cam + wj_cs + wj_f + wj_gust + wj_wj
        wj_HLD = wj_rbm + wj_cam + wj_cs + wj_f + wj_gust + wj_wj_HLD
        wj_ailerons = wj_rbm + wj_cam + wj_cs + wj_f + wj_gust + wj_wj_ailerons

        Pk_idrag = self.idrag(wj, q_dyn)

        Pk_unsteady = Pk_rbm * 0.0

        Pextra, Pb_ext, Pf_ext = self.engine(X, Vtas, q_dyn, Uf, dUf_dt, t)

        # correction coefficients
        Pb_corr = self.correctioon_coefficients(alpha, beta, q_dyn)

        # summation of forces
        Pk_aero = Pk_rbm + Pk_cam + Pk_cs + Pk_f + Pk_gust + Pk_idrag + Pk_unsteady + Pk_wj
        Pk_aero_HLD = Pk_rbm + Pk_cam + Pk_cs + Pk_f + Pk_gust + Pk_idrag + Pk_unsteady + Pk_wj_HLD
        Pk_aero_ailerons = Pk_rbm + Pk_cam + Pk_cs + Pk_f + Pk_gust + Pk_idrag + Pk_unsteady + Pk_wj_ailerons
        Pmac = np.dot(self.Dkx1.T, Pk_aero)
        Pmac_HLD = np.dot(self.Dkx1.T, Pk_aero_HLD)
        Pmac_ailerons = np.dot(self.Dkx1.T, Pk_aero_ailerons)
        Pb = np.dot(self.PHImac_cg.T, Pmac) + Pb_corr + Pb_ext
        Pb_HLD = np.dot(self.PHImac_cg.T, Pmac_HLD) + Pb_corr + Pb_ext
        Pb_ailerons = np.dot(self.PHImac_cg.T, Pmac_ailerons) + Pb_corr + Pb_ext

        g_cg = gravitation_on_earth(self.PHInorm_cg, Tgeo2body)

        # EoM
        d2Ucg_dt2, Nxyz = self.rigid_EoM(dUcg_dt, Pb, g_cg, modus)
        Pf = np.dot(self.PHIkf.T, Pk_aero) + self.Mfcg.dot(np.hstack((d2Ucg_dt2[0:3] - g_cg, d2Ucg_dt2[3:6]))) + Pf_ext
        d2Uf_dt2 = self.flexible_EoM(dUf_dt, Uf, Pf)

        # CS derivatives
        dcommand = self.get_command_derivatives(t, X, Vtas, gamma, alpha, beta, Nxyz, np.dot(Tbody2geo, X[6:12])[0:3])

        # output
        Y = np.hstack((np.dot(Tbody2geo, X[6:12]),
                    np.dot(self.PHIcg_norm, d2Ucg_dt2),
                    dUf_dt,
                    d2Uf_dt2,
                    dcommand,
                    Nxyz[2],
                    Vtas,
                    beta,
                    ))

        if modus in ['trim', 'sim']:
            return Y
        elif modus in ['trim_full_output']:
            response = {'X': X,
                        'Y': Y,
                        't': np.array([t]),
                        'Pk_rbm': Pk_rbm,
                        'Pk_cam': Pk_cam,
                        'Pk_aero': Pk_aero,
                        'Pk_cs': Pk_cs,
                        'Pk_f': Pk_f,
                        'Pk_gust': Pk_gust,
                        'Pk_unsteady': Pk_unsteady,
                        'Pk_idrag': Pk_idrag,
                        'q_dyn': np.array([q_dyn]),
                        'Pb': Pb,
                        'Pmac': Pmac,
                        'Pf': Pf,
                        'alpha': np.array([alpha]),
                        'beta': np.array([beta]),
                        'Ux2': Ux2,
                        'dUcg_dt': dUcg_dt,
                        'd2Ucg_dt2': d2Ucg_dt2,
                        'Uf': Uf,
                        'dUf_dt': dUf_dt,
                        'd2Uf_dt2': d2Uf_dt2,
                        'Nxyz': Nxyz,
                        'g_cg': g_cg,
                        'Pextra': Pextra,
                        'Pk_wj': Pk_wj, # Aerodynamic force added using shape functions to describe movables
                        'downwash_level': wj_wj, # Downwash level added using shape functions to describe movables
                        # Loads and downwash level for the HLDs
                        'Pk_aero_HLD': Pk_aero_HLD,
                        'Pb_HLD': Pb_HLD,
                        'Pmac_HLD': Pmac_HLD,
                        'Pk_wj_HLD': Pk_wj_HLD,
                        'downwash_level_HLD': wj_wj_HLD,
                        # Loads and downwash level for the ailerons
                        'Pk_aero_ailerons': Pk_aero_ailerons,
                        'Pb_ailerons': Pb_ailerons,
                        'Pmac_ailerons': Pmac_ailerons,
                        'Pk_wj_ailerons': Pk_wj_ailerons,
                        'downwash_level_ailerons': wj_wj_ailerons,
                        'wj_cs': wj_cs, # Downwash level of discrete control surface
                        }
            return response
        elif modus in ['sim_full_output']:
            # For time domain simulations, typically not all results are required. To reduce the amount of data while
            # maintaining compatibility with the trim, empty arrays are used.
            response = {'X': X,
                        'Y': Y,
                        't': np.array([t]),
                        'Pk_aero': Pk_aero,
                        'Pk_idrag': Pk_idrag,
                        'q_dyn': np.array([q_dyn]),
                        'Pb': Pb,
                        'Pmac': Pmac,
                        'alpha': np.array([alpha]),
                        'beta': np.array([beta]),
                        'Ux2': Ux2,
                        'dUcg_dt': dUcg_dt,
                        'd2Ucg_dt2': d2Ucg_dt2,
                        'Uf': Uf,
                        'dUf_dt': dUf_dt,
                        'd2Uf_dt2': d2Uf_dt2,
                        'Nxyz': Nxyz,
                        'g_cg': g_cg,
                        'Pextra': Pextra,
                        'Pk_wj': Pk_wj, # Aerodynamic force added using shape functions to describe movables
                        'downwash_level': wj_wj, # Downwash level added using shape functions to describe movables
                        # Loads and downwash level for the HLDs
                        'Pk_aero_HLD': Pk_aero_HLD,
                        'Pb_HLD': Pb_HLD,
                        'Pmac_HLD': Pmac_HLD,
                        'Pk_wj_HLD': Pk_wj_HLD,
                        'downwash_level_HLD': wj_wj_HLD,
                        # Loads and downwash level for the ailerons
                        'Pk_aero_ailerons': Pk_aero_ailerons,
                        'Pb_ailerons': Pb_ailerons,
                        'Pmac_ailerons': Pmac_ailerons,
                        'Pk_wj_ailerons': Pk_wj_ailerons,
                        'downwash_level_ailerons': wj_wj_ailerons,
                        'wj_cs': wj_cs, # Downwash level of discrete control surface
                        }
        return response

    def eval_equations(self, X_free, time, modus='trim_full_output'):
        """Wrapper around ``equations`` for the trim solver and time simulation.

        In trim modes the state vector is assembled from ``trimcond_X`` with the free entries
        replaced by ``X_free``; for 'trim' the residuals of the target outputs are returned.

        Parameters
        ----------
        X_free : numpy.ndarray
            Free trim variables (trim) or full state vector (sim).
        time : float
            Time [s].
        modus : str, optional
            'trim', 'trim_full_output', 'sim' or 'sim_full_output'.

        Returns
        -------
        out : numpy.ndarray
            Trim residuals (modus 'trim').
        Y : numpy.ndarray
            State and input derivatives (modus 'sim').
        response : dict
            Full output (modi '*_full_output').
        """
        if modus in ['trim', 'trim_full_output']:
            # get inputs from trimcond and apply inputs from fsolve
            X = np.array(self.trimcond_X[:,2], dtype='float')
            X[np.where((self.trimcond_X[:,1] == 'free'))[0]] = X_free
        elif modus in[ 'sim', 'sim_full_output']:
            X = X_free

        X_free = X_free.reshape(X_free.shape[0], 1)

        # evaluate model equations
        if modus=='trim':
            Y = self.equations(X, time, 'trim')
            # get the current values from Y and subtract the target values
            # fsolve only finds the roots; Y = 0
            Y_target_ist = Y[np.where((self.trimcond_Y[:,1] == 'target'))[0]]
            Y_target_soll = np.array(self.trimcond_Y[:,2], dtype='float')[np.where((self.trimcond_Y[:,1] == 'target'))[0]]
            out = Y_target_ist - Y_target_soll



            return out

        elif modus=='sim':
            Y = self.equations(X, time, 'sim')
            return Y[self.solution.idx_state_derivatives+self.solution.idx_input_derivatives] # Nz is a computed quantity, not a simulation state!

        elif modus=='sim_full_output':
            response = self.equations(X, time, 'sim_full_output')
            return response

        elif modus=='trim_full_output':
            response = self.equations(X, time, 'trim_full_output')
            return response

    def eval_equations_iteratively(self, X_free, time, modus='trim_full_output'):
        """Evaluate the trim equations with an iterative (relaxed) structural deformation loop.

        Same algorithm as the standard Loads Kernel steady equations: solve ``Kff Uf = Pf``,
        relax (0.8, later 0.5), update ``trimcond_X`` until the max. deformation change is below
        ``epsilon``; raises ``ConvergenceError`` after 20 inner loops.

        Parameters
        ----------
        X_free : numpy.ndarray (n_free,)
            Free trim variables.
        time : float
            Time [s].
        modus : str, optional
            'trim' or 'trim_full_output'.

        Returns
        -------
        out : numpy.ndarray
            Trim residuals (modus 'trim').
        response : dict
            Full output (modus 'trim_full_output').
        """
        # NOTE (cleanup): linalg, logging and ConvergenceError are not imported in this module,
        # so this method raises NameError if it is ever called.

        # get inputs from trimcond and apply inputs from fsolve
        X = np.array(self.trimcond_X[:,2], dtype='float')
        X[np.where((self.trimcond_X[:,1] == 'free'))[0]] = X_free
        logging.debug('X_free: {}'.format(X_free))
        converged = False
        inner_loops = 0
        while not converged:
            inner_loops += 1
            response = self.equations(X, time, 'trim_full_output')
            logging.info('Inner iteration {}, calculate structural deformations.'.format(self.counter))
            Uf_new = linalg.solve(self.Kff, response['Pf'])

            # Add a relaxation factor between each loop to reduce overshoot and/or oscillations.
            # In case the solution hasn't converged in a reasonable time (say 8 loops), increase the relaxation.
            # A low relaxation factor is slower but more robust, f_relax = 1.0 implies no relaxation.
            # After 16 inner loops, decrease the convergence criterion epsilon.
            if inner_loops < 8:
                f_relax = 0.8
            else:
                f_relax = 0.5
            if inner_loops < 16:
                epsilon = self.jcl.general['b_ref']*1.0e-5
            else:
                epsilon = self.jcl.general['b_ref']*1.0e-4
            logging.info(' - Relaxation factor: {}'.format(f_relax))
            logging.info(' - Epsilon: {:0.6g}'.format(epsilon))

            # recover Uf_old from last step and blend with Uf_now
            Uf_old = [self.trimcond_X[np.where((self.trimcond_X[:,0] == 'Uf'+str(i_mode)))[0][0],2] for i_mode in range(1, self.n_modes+1)]
            Uf_old = np.array(Uf_old, dtype='float')
            Uf_new = Uf_new*f_relax + Uf_old*(1.0-f_relax)

            # set new values for Uf in trimcond for next loop and store in response
            for i_mode in range(self.n_modes):
                self.trimcond_X[np.where((self.trimcond_X[:,0] == 'Uf'+str(i_mode+1)))[0][0],2] = '{:g}'.format(Uf_new[i_mode])
                response['X'][12+i_mode] = Uf_new[i_mode]

            # convergence parameter for iterative evaluation
            Ug_f_body = np.dot(self.PHIf_strc.T, Uf_new.T).T
            defo_new = Ug_f_body[self.strcgrid['set'][:,:3]].max() # largest deformation, usually the wing tip
            ddefo = defo_new - self.defo_old
            self.defo_old = np.copy(defo_new)
            if np.abs(ddefo) < epsilon:
                converged = True
                logging.info(' - Max. deformation: {:0.6g}, delta: {:0.6g} smaller than epsilon, converged.'.format( defo_new, ddefo))
            else:
                logging.info(' - Max. deformation: {:0.6g}, delta: {:0.6g}'.format(defo_new, ddefo))
            if inner_loops > 20:
                raise ConvergenceError('No convergence of structural deformation achieved after {} inner loops. Check convergence of CFD solution and/or convergence criterion "delta".'.format(inner_loops))
        # get the current values from Y and subtract the target values
        # fsolve only finds the roots; Y = 0
        Y_target_ist = response['Y'][np.where((self.trimcond_Y[:,1] == 'target'))[0]]
        Y_target_soll = np.array(self.trimcond_Y[:,2], dtype='float')[np.where((self.trimcond_Y[:,1] == 'target'))[0]]
        out = Y_target_ist - Y_target_soll

        if modus in ['trim']:
            return out
        elif modus=='trim_full_output':
            return response
