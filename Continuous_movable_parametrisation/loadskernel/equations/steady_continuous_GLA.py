"""Steady (trim) model equations for the Gust Load Alleviation (GLA) workflow.

This class computes the steady trim state that serves as the initial condition for the unsteady GLA
time simulations (``unsteady_continuous_movables.Unsteady_continuous`` /
``unsteady_discrete_movables.Unsteady_discrete``). No continuous-movable downwash is applied in the
steady state: zero downwash fields (and the resulting zero forces) are created anyway and stored in
the response dictionary under ``'Pk_wj'`` / ``'wj_wj'`` / ``'control_points_lst'`` so that the result
has the same structure as the unsteady responses (which store the time-varying downwash).

Compared with ``steady_continuous_movables.Steady_continuous`` it additionally computes the
position, velocity and acceleration of the sensor points (``p1x`` ... ``ddp1z``) if sensors are
defined, and stores them in the response. The previously imported (unused)
``create_downwash_surface`` import was removed during cleanup.

Main class
----------
Steady_GLA
    Model equations; see ``equations``.
"""
import logging
import numpy as np
from scipy import linalg

from loadskernel.equations.common import Common, ConvergenceError
from loadskernel.solution_tools import gravitation_on_earth


class Steady_GLA(Common):
    """Steady model equations used as the starting point of the unsteady GLA model.

    Inherits the set-up and aerodynamic building blocks from
    :class:`loadskernel.equations.common.Common`. The continuous movables carry zero downwash in
    this class; the sensor responses are evaluated if a ``sensorgrid`` exists.

    Attributes (besides those of ``Common``)
    ----------------------------------------
    counter : int
        Number of evaluations of :meth:`equations`.
    """

    def equations(self, X, t, modus):
        """Evaluate the steady model equations (without continuous-movable downwash).

        Steps: recover states and flight condition; create zero continuous-movable downwash
        fields; compute the aerodynamic forces (rigid body, camber/twist, discrete control surfaces,
        flexibility, gust, induced drag); solve the rigid and flexible equations of motion; assemble
        the outputs; compute the sensor point kinematics; build the control point list (zeros, one
        entry per control point of ``trimcase['movable_regions']['Region_0']``).

        Parameters
        ----------
        X : ndarray (n_states + n_inputs,)
            Full state vector as defined by ``trimcond_X``.
        t : float
            Time [s].
        modus : str
            One of ``'trim'``, ``'sim'``, ``'trim_full_output'``, ``'sim_full_output'``.

        Returns
        -------
        Y : ndarray
            For ``modus`` in ``['trim', 'sim']``: output vector (geodetic velocities, accelerations,
            modal velocities/accelerations, command derivatives, Nz, Vtas, beta).
        response : dict
            For the ``*_full_output`` modes: all intermediate quantities including the sensor
            kinematics ``p1x``..``ddp1z`` (None if no sensors), ``Pk_wj``, ``wj_wj`` (zeros) and
            ``control_points_lst`` (zeros).
        """
        self.counter += 1
        # --- recover states ---
        Tgeo2body, Tbody2geo = self.geo2body(X)
        dUcg_dt, Uf, dUf_dt = self.recover_states(X)
        Vtas, q_dyn = self.recover_Vtas(X)
        onflow = self.recover_onflow(X)
        alpha, beta, gamma = self.windsensor(X, Vtas, Uf, dUf_dt)
        Ux2 = self.get_Ux2(X)

        # --- continuous movables (zero downwash in the steady state) ---
        # The downwash surface is still created and stored in the response dictionary so that the
        # result is compatible with the unsteady model (which stores the unsteady downwash).
        try:
            aerogrid = self.aerogrid
        except Exception:
            aerogrid = self.model['aerogrid']

        number_of_panels = np.prod(aerogrid['n'])
        # pre-assign downwash array
        wj_aileron = np.zeros(number_of_panels)
        wj_flap = np.zeros(number_of_panels)

        Pk_wj_HLD = self.calc_Pk(q_dyn, wj_flap)
        Pk_wj_ailerons = self.calc_Pk(q_dyn, wj_aileron)

        Pk_wj = Pk_wj_HLD + Pk_wj_ailerons
        wj_wj = wj_flap + wj_aileron

        # --- aerodynamics ---
        Pk_rbm, wj_rbm = self.rbm(onflow, alpha, q_dyn, Vtas)
        Pk_cam, wj_cam = self.camber_twist(q_dyn)
        Pk_cs, wj_cs = self.cs(X, Ux2, q_dyn)
        Pk_f, wj_f = self.flexible(Uf, dUf_dt, onflow, q_dyn, Vtas)
        Pk_gust, wj_gust = self.gust(X, q_dyn)

        wj = wj_rbm + wj_cam + wj_cs + wj_f + wj_gust
        Pk_idrag = self.idrag(wj, q_dyn)

        Pk_unsteady = Pk_rbm * 0.0

        Pextra, Pb_ext, Pf_ext = self.engine(X, Vtas, q_dyn, Uf, dUf_dt, t)

        # correction coefficients
        Pb_corr = self.correctioon_coefficients(alpha, beta, q_dyn)

        # --- summation of forces (the zero movable forces Pk_wj are not included) ---
        Pk_aero = Pk_rbm + Pk_cam + Pk_cs + Pk_f + Pk_gust + Pk_idrag + Pk_unsteady
        Pmac = np.dot(self.Dkx1.T, Pk_aero)
        Pb = np.dot(self.PHImac_cg.T, Pmac) + Pb_corr + Pb_ext

        g_cg = gravitation_on_earth(self.PHInorm_cg, Tgeo2body)

        # --- EoM ---
        d2Ucg_dt2, Nxyz = self.rigid_EoM(dUcg_dt, Pb, g_cg, modus)
        Pf = np.dot(self.PHIkf.T, Pk_aero) + self.Mfcg.dot(np.hstack((d2Ucg_dt2[0:3] - g_cg, d2Ucg_dt2[3:6]))) + Pf_ext
        d2Uf_dt2 = self.flexible_EoM(dUf_dt, Uf, Pf)

        # CS derivatives
        dcommand = self.get_command_derivatives(t, X, Vtas, gamma, alpha, beta, Nxyz, np.dot(Tbody2geo, X[6:12])[0:3])

        # --- output ---
        Y = np.hstack((np.dot(Tbody2geo, X[6:12]),
                       np.dot(self.PHIcg_norm, d2Ucg_dt2),
                       dUf_dt,
                       d2Uf_dt2,
                       dcommand,
                       Nxyz[2],
                       Vtas,
                       beta,
                       ))

        # --- sensor response ---
        if hasattr(self, 'sensorgrid'):
            # Translations, velocities and accelerations of the sensor points
            # (might also be used for sensors in a closed-loop system).
            # TODO: check calculation of the x and y components of the sensor response
            # position of additional point
            p1x = -self.cggrid['offset'][:, 0] + self.sensorgrid['offset'][:, 0] \
                + self.PHIsensor_cg.dot(np.dot(self.PHInorm_cg, X[0:6]))[self.sensorgrid['set'][:, 0]] \
                + self.PHIf_sensor.T.dot(X[12:12 + self.n_modes])[self.sensorgrid['set'][:, 0]]

            p1y = -self.cggrid['offset'][:, 1] + self.sensorgrid['offset'][:, 1] \
                + self.PHIsensor_cg.dot(np.dot(self.PHInorm_cg, X[0:6]))[self.sensorgrid['set'][:, 1]] \
                + self.PHIf_sensor.T.dot(X[12:12 + self.n_modes])[self.sensorgrid['set'][:, 1]]

            p1z = -self.cggrid['offset'][:, 2] + self.sensorgrid['offset'][:, 2] \
                + self.PHIsensor_cg.dot(np.dot(self.PHInorm_cg, X[0:6]))[self.sensorgrid['set'][:, 2]] \
                + self.PHIf_sensor.T.dot(X[12:12 + self.n_modes])[self.sensorgrid['set'][:, 2]]

            # velocity of additional point
            dp1x = self.PHIsensor_cg.dot(np.dot(self.PHInorm_cg, np.dot(Tbody2geo, X[6:12])))[self.sensorgrid['set'][:, 0]] \
                + self.PHIf_sensor.T.dot(X[12 + self.n_modes:12 + self.n_modes * 2])[self.sensorgrid['set'][:, 0]]

            dp1y = self.PHIsensor_cg.dot(np.dot(self.PHInorm_cg, np.dot(Tbody2geo, X[6:12])))[self.sensorgrid['set'][:, 1]] \
                + self.PHIf_sensor.T.dot(X[12 + self.n_modes:12 + self.n_modes * 2])[self.sensorgrid['set'][:, 1]]

            dp1z = self.PHIsensor_cg.dot(np.dot(self.PHInorm_cg, np.dot(Tbody2geo, X[6:12])))[self.sensorgrid['set'][:, 2]] \
                + self.PHIf_sensor.T.dot(X[12 + self.n_modes:12 + self.n_modes * 2])[self.sensorgrid['set'][:, 2]]

            # acceleration of additional point
            # NOTE (cleanup): ddp1x/ddp1y use the body-fixed d2Ucg_dt2 directly, whereas ddp1z uses
            # Tbody2geo applied to Y[6:12] (= PHIcg_norm * d2Ucg_dt2) - the x/y and z components are
            # therefore computed in different frames/conventions.
            ddp1x = self.PHIsensor_cg.dot(np.dot(self.PHInorm_cg, d2Ucg_dt2))[self.sensorgrid['set'][:, 0]] \
                + self.PHIf_sensor.T.dot(d2Uf_dt2)[self.sensorgrid['set'][:, 0]]

            ddp1y = self.PHIsensor_cg.dot(np.dot(self.PHInorm_cg, d2Ucg_dt2))[self.sensorgrid['set'][:, 1]] \
                + self.PHIf_sensor.T.dot(d2Uf_dt2)[self.sensorgrid['set'][:, 1]]

            ddp1z = self.PHIsensor_cg.dot(np.dot(self.PHInorm_cg, np.dot(Tbody2geo, Y[6:12])))[self.sensorgrid['set'][:, 2]] \
                + self.PHIf_sensor.T.dot(Y[12 + self.n_modes:12 + self.n_modes * 2])[self.sensorgrid['set'][:, 2]]

            sensor_response = {'p1': p1z, 'dp1': dp1z, 'ddp1': ddp1z}
        else:
            p1x = None
            p1y = None
            p1z = None
            dp1x = None
            dp1y = None
            dp1z = None
            ddp1x = None
            ddp1y = None
            ddp1z = None

        # Control point list of the downwash surface (zeros in the steady state)
        movable_regions = self.trimcase['movable_regions']
        control_points_region = movable_regions['Region_0']['control_points']
        control_points_lst = np.zeros(len(control_points_region))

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
                        'wj_cs': wj_cs,
                        'p1x': p1x,
                        'dp1x': dp1x,
                        'ddp1x': ddp1x,
                        'p1y': p1y,
                        'dp1y': dp1y,
                        'ddp1y': ddp1y,
                        'p1z': p1z,
                        'dp1z': dp1z,
                        'ddp1z': ddp1z,
                        'Pk_wj': Pk_wj,
                        'wj_wj': wj_wj,
                        'control_points_lst': control_points_lst,
                        }
            return response
        elif modus in ['sim_full_output']:
            # For time domain simulations, typically not all results are required. To reduce the amount of data while
            # maintaining compatibility with the trim, empty arrays are used.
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
                        'p1x': p1x,
                        'dp1x': dp1x,
                        'ddp1x': ddp1x,
                        'p1y': p1y,
                        'dp1y': dp1y,
                        'ddp1y': ddp1y,
                        'p1z': p1z,
                        'dp1z': dp1z,
                        'ddp1z': ddp1z,
                        'Pk_wj': Pk_wj,
                        'wj_wj': wj_wj,
                        'control_points_lst': control_points_lst,
                        'wj_cs': wj_cs,
                        }
            return response

    def eval_equations(self, X_free, time, modus='trim_full_output'):
        """Wrapper around :meth:`equations` for the trim solver and the time integrator.

        In trim modes the full state vector is assembled from ``trimcond_X`` with the free entries
        replaced by ``X_free``; in simulation modes ``X_free`` already is the full state vector.

        Parameters
        ----------
        X_free : ndarray
            Trim: values of the free trim variables. Sim: full state vector.
        time : float
            Time [s].
        modus : str, optional
            ``'trim'``, ``'trim_full_output'`` (default), ``'sim'`` or ``'sim_full_output'``.

        Returns
        -------
        out : ndarray
            ``'trim'``: residual of the target outputs (Y_target_ist - Y_target_soll), which the
            root finder drives to zero.
        Y : ndarray
            ``'sim'``: state, input and output derivatives selected by the solution indices.
        response : dict
            ``'*_full_output'``: full response dictionary of :meth:`equations`.
        """
        if modus in ['trim', 'trim_full_output']:
            # get inputs from trimcond and apply inputs from fsolve
            X = np.array(self.trimcond_X[:, 2], dtype='float')
            X[np.where((self.trimcond_X[:, 1] == 'free'))[0]] = X_free
        elif modus in ['sim', 'sim_full_output']:
            X = X_free

        # evaluate model equations
        if modus == 'trim':
            Y = self.equations(X, time, 'trim')
            # get the current values from Y and subtract the target values
            # fsolve only finds the roots; Y = 0
            Y_target_ist = Y[np.where((self.trimcond_Y[:, 1] == 'target'))[0]]
            Y_target_soll = np.array(self.trimcond_Y[:, 2], dtype='float')[np.where((self.trimcond_Y[:, 1] == 'target'))[0]]
            out = Y_target_ist - Y_target_soll
            return out

        elif modus == 'sim':
            Y = self.equations(X, time, 'sim')
            return Y[self.solution.idx_state_derivatives + self.solution.idx_input_derivatives]

        elif modus == 'sim_full_output':
            response = self.equations(X, time, 'sim_full_output')
            return response

        elif modus == 'trim_full_output':
            response = self.equations(X, time, 'trim_full_output')
            return response

    def eval_equations_iteratively(self, X_free, time, modus='trim_full_output'):
        """Trim evaluation with an inner fixed-point loop for the structural deformation.

        Used when the aerodynamics are not linear in the deformation (e.g. CFD). In every inner loop
        the model equations are evaluated, the flexible deformation ``Uf = Kff^-1 Pf`` is solved,
        blended with the previous value using a relaxation factor (0.8, or 0.5 after 8 loops) and
        written back into ``self.trimcond_X``. Convergence is reached when the change of the
        maximum structural deformation is below ``epsilon = b_ref * 1e-5`` (``1e-4`` after 16
        loops). Side effects: modifies ``self.trimcond_X`` and ``self.defo_old``.

        Parameters
        ----------
        X_free : ndarray
            Values of the free trim variables.
        time : float
            Time [s].
        modus : str, optional
            ``'trim'`` or ``'trim_full_output'`` (default).

        Returns
        -------
        out : ndarray
            ``'trim'``: residual of the target outputs.
        response : dict
            ``'trim_full_output'``: full response dictionary of the last inner iteration.

        Raises
        ------
        ConvergenceError
            If no convergence is achieved within 20 inner loops.
        """
        # get inputs from trimcond and apply inputs from fsolve
        X = np.array(self.trimcond_X[:, 2], dtype='float')
        X[np.where((self.trimcond_X[:, 1] == 'free'))[0]] = X_free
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
                epsilon = self.jcl.general['b_ref'] * 1.0e-5
            else:
                epsilon = self.jcl.general['b_ref'] * 1.0e-4
            logging.info(' - Relaxation factor: {}'.format(f_relax))
            logging.info(' - Epsilon: {:0.6g}'.format(epsilon))

            # recover Uf_old from last step and blend with Uf_now
            Uf_old = [self.trimcond_X[np.where((self.trimcond_X[:, 0] == 'Uf' + str(i_mode)))[0][0], 2] for i_mode in
                      range(1, self.n_modes + 1)]
            Uf_old = np.array(Uf_old, dtype='float')
            Uf_new = Uf_new * f_relax + Uf_old * (1.0 - f_relax)

            # set new values for Uf in trimcond for next loop and store in response
            for i_mode in range(self.n_modes):
                self.trimcond_X[np.where((self.trimcond_X[:, 0] == 'Uf' + str(i_mode + 1)))[0][0], 2] = '{:g}'.format(
                    Uf_new[i_mode])
                response['X'][12 + i_mode] = Uf_new[i_mode]

            # convergence parameter for iterative evaluation
            Ug_f_body = np.dot(self.PHIf_strc.T, Uf_new.T).T
            defo_new = Ug_f_body[self.strcgrid['set'][:, :3]].max()  # largest deformation, usually the wing tip
            ddefo = defo_new - self.defo_old
            self.defo_old = np.copy(defo_new)
            if np.abs(ddefo) < epsilon:
                converged = True
                logging.info(' - Max. deformation: {:0.6g}, delta: {:0.6g} smaller than epsilon, converged.'.format(
                    defo_new, ddefo))
            else:
                logging.info(' - Max. deformation: {:0.6g}, delta: {:0.6g}'.format(defo_new, ddefo))
            if inner_loops > 20:
                raise ConvergenceError('No convergence of structural deformation achieved after {} inner loops. \
                    Check convergence of CFD solution and/or convergence criterion "delta".'.format(inner_loops))
        # get the current values from Y and subtract the target values
        # fsolve only finds the roots; Y = 0
        Y_target_ist = response['Y'][np.where((self.trimcond_Y[:, 1] == 'target'))[0]]
        Y_target_soll = np.array(self.trimcond_Y[:, 2], dtype='float')[np.where((self.trimcond_Y[:, 1] == 'target'))[0]]
        out = Y_target_ist - Y_target_soll

        if modus in ['trim']:
            return out
        elif modus == 'trim_full_output':
            return response
