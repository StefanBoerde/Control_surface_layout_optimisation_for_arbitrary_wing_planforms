"""Steady (trim) equations of motion with a downwash field from parameterised movable regions.

Loads Kernel equation class derived from ``loadskernel.equations.common.Common`` (same structure
as the standard ``loadskernel.equations.steady.Steady``). In addition to the usual aerodynamic
contributions (rigid body motion, camber/twist, discrete control surfaces, flexible deformation,
gust) it adds the downwash ``wj_wj`` of the parameterised (morphing) movable regions and the
corresponding aerodynamic panel forces ``Pk_wj``:

* ``fill_movable_regions(self, X)`` (``Movable_parameterisation_V4``) writes the control-point
  values contained in the state vector ``X`` into the movable-region dictionaries,
* ``create_downwash_surface(self)`` (``Movable_parameterisation_V4``) builds the B-spline
  downwash surfaces of all movable regions and returns the downwash at every DLM panel.

The intention was that the control points are free trim variables solved by ``fsolve``
(see the TODO in ``equations``). This is the development version of the movable equations; the
optimisation variants are ``Movable_param_steady_optimise.py`` (downwash precomputed outside the
trim loop), ``Movable_param_steady_optimise_symmetric.py`` and ``Movable_param_steady_LA.py``.

Selected via the equation/solution sequence of the (modified) Loads Kernel; the class is used like
any other Loads Kernel equation class (``equations``, ``eval_equations``,
``eval_equations_iteratively``).
"""
from scipy import linalg

from loadskernel.solution_tools import *
from loadskernel.equations.common import Common, ConvergenceError

# Create downwash surface within the solving process (so that it can be used for control)
from loadskernel.Movable_Parameterisation.Movable_parameterisation_V4 import create_downwash_surface, fill_movable_regions


class Movable_param_Steady(Common):
    """Steady trim equations including the downwash of parameterised movable regions.

    Uses the attributes set up by ``Common`` (aerodynamic matrices, mode shapes, ``trimcond_X``,
    ``trimcond_Y``, ...) and the movable-region data used by ``Movable_parameterisation_V4``.
    """

    def equations(self, X, t, modus):
        """Evaluate the steady equations of motion for state vector ``X``.

        Computes the aerodynamic panel forces of all contributions plus those of the movable
        downwash surface, induced drag, engine forces and correction coefficients, sums the
        forces, solves the rigid-body and flexible equations of motion and assembles the output
        vector ``Y``. Side effect: increments ``self.counter`` and updates the movable regions
        with the control-point values from ``X``.

        Parameters
        ----------
        X : numpy.ndarray (n_states,)
            State vector (rigid body states, modal states, commands, ...).
        t : float
            Time [s].
        modus : str
            'trim', 'sim', 'trim_full_output' or 'sim_full_output'.

        Returns
        -------
        Y : numpy.ndarray
            Output vector (for 'trim' and 'sim').
        response : dict
            Full set of results (for 'trim_full_output' / 'sim_full_output'); in trim mode it
            also contains 'Pk_wj', the panel forces due to the movable downwash surface.
        """
        self.counter += 1
        # recover states
        Tgeo2body, Tbody2geo    = self.geo2body(X)
        dUcg_dt, Uf, dUf_dt     = self.recover_states(X)
        Vtas, q_dyn             = self.recover_Vtas(X)
        onflow                  = self.recover_onflow(X)
        alpha, beta, gamma      = self.windsensor(X, Vtas, Uf, dUf_dt)
        Ux2                     = self.get_Ux2(X)

        # TODO: Find X entries associated with control points --> Extract control points from X and update downwash surface accordingly --> Fix why fsolve can't find a solution --> Update downwash surface equation
        # Look into setting of dp to free in trimcond_X

        # --------------------
        # --- aerodynamics ---
        # --------------------
        Pk_rbm,  wj_rbm  = self.rbm(onflow, alpha, q_dyn, Vtas)
        Pk_cam,  wj_cam  = self.camber_twist(q_dyn)
        Pk_cs,   wj_cs   = self.cs(X, Ux2, q_dyn)
        Pk_f,    wj_f    = self.flexible(Uf, dUf_dt, onflow, q_dyn, Vtas)
        Pk_gust, wj_gust = self.gust(X, q_dyn)

        # --- Dynamic movable assignment ---
        fill_movable_regions(self, X)
        wj_wj = create_downwash_surface(self)
        # NOTE (cleanup): 'wj' is used here before it is assigned (NameError at run time) and 'self'
        # is passed twice to the bound method calc_Pk(q_dyn, wj); probably intended
        # 'Pk_wj = self.calc_Pk(q_dyn, wj_wj)' (as in Movable_param_steady_optimise.py).
        Pk_wj = self.calc_Pk(self, q_dyn, wj)

        # --- Continuation of original code ---
        wj = wj_rbm + wj_cam + wj_cs + wj_f + wj_gust + wj_wj
        Pk_idrag         = self.idrag(wj, q_dyn)

        Pk_unsteady = Pk_rbm*0.0

        Pextra, Pb_ext, Pf_ext = self.engine(X, Vtas, q_dyn , Uf, dUf_dt, t)

        # -------------------------------
        # --- correction coefficients ---
        # -------------------------------
        Pb_corr = self.correctioon_coefficients(alpha, beta, q_dyn)

        # ---------------------------
        # --- summation of forces ---
        # ---------------------------
        Pk_aero = Pk_rbm + Pk_cam + Pk_cs + Pk_f + Pk_gust + Pk_idrag + Pk_unsteady + Pk_wj
        Pmac = np.dot(self.Dkx1.T, Pk_aero)
        Pb = np.dot(self.PHImac_cg.T, Pmac) + Pb_corr + Pb_ext

        g_cg = gravitation_on_earth(self.PHInorm_cg, Tgeo2body)

        # -----------
        # --- EoM ---
        # -----------
        d2Ucg_dt2, Nxyz = self.rigid_EoM(dUcg_dt, Pb, g_cg, modus)
        Pf = np.dot(self.PHIkf.T, Pk_aero) + self.Mfcg.dot( np.hstack((d2Ucg_dt2[0:3] - g_cg, d2Ucg_dt2[3:6])) ) + Pf_ext  # much faster!
        d2Uf_dt2 = self.flexible_EoM(dUf_dt, Uf, Pf)

        # ----------------------
        # --- CS derivatives ---
        # ----------------------
        dcommand = self.get_command_derivatives(t, X, Vtas, gamma, alpha, beta, Nxyz, np.dot(Tbody2geo,X[6:12])[0:3])

        # --------------
        # --- output ---
        # --------------
        Y = np.hstack((np.dot(Tbody2geo,X[6:12]),
                       np.dot(self.PHIcg_norm,  d2Ucg_dt2),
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
                        'Pk_wj': Pk_wj,  # Aerodynamic force added using shape functions to describe movables
                       }
            return response
        elif modus in ['sim_full_output']:
            # For time domain simulations, typically not all results are required. To reduce the amount of data while maintaining compatibility with the trim, empty arrays are used.
            response = {'X': X,
                        'Y': Y,
                        't': np.array([t]),
                        'Pk_aero': Pk_aero,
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
                       }
            return response

    def eval_equations(self, X_free, time, modus='trim_full_output'):
        """Wrapper around ``equations`` for the trim solver and time simulation.

        In trim modes the full state vector is assembled from ``trimcond_X`` with the free
        entries replaced by ``X_free`` (and ``trimcond_X`` is printed); in simulation modes
        ``X_free`` is the full state vector. For 'trim' the residual of the target outputs
        (``Y_target_ist - Y_target_soll``) is returned, which ``fsolve`` drives to zero.

        Parameters
        ----------
        X_free : numpy.ndarray (n_free,) or (n_states,)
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
            print(self.trimcond_X)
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
            return Y[self.solution.idx_state_derivatives+self.solution.idx_input_derivatives]  # Nz is a computed quantity, not a simulation state!

        elif modus=='sim_full_output':
            response = self.equations(X, time, 'sim_full_output')
            return response

        elif modus=='trim_full_output':
            response = self.equations(X, time, 'trim_full_output')
            return response

    def eval_equations_iteratively(self, X_free, time, modus='trim_full_output'):
        """Evaluate the trim equations with an iterative (relaxed) structural deformation loop.

        In an inner loop the equations are evaluated, the flexible deformations are solved
        from ``Kff Uf = Pf``, blended with the previous ones using a relaxation factor (0.8,
        or 0.5 after 8 loops) and written back to ``trimcond_X`` and ``response['X']``, until the
        change of the maximum structural deformation is below ``epsilon`` (``b_ref * 1e-5``,
        relaxed to ``1e-4`` after 16 loops). Raises ``ConvergenceError`` after more than 20 loops.
        Side effects: modifies ``self.trimcond_X`` and ``self.defo_old``.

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
            defo_new = Ug_f_body[self.strcgrid['set'][:,:3]].max()  # largest deformation, usually the wing tip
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
