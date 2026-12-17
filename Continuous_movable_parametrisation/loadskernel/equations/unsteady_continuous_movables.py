"""Unsteady (time-domain) model equations with continuous movables driven by an FIR controller (GLA).

Variant of the Loads Kernel ``unsteady`` equations used for Gust Load Alleviation (GLA) simulations
with continuous (morphing) movable regions. When ``simcase['FIR_controller']`` is True, the EFCS
method ``efcs.FIR_controller`` is called at every evaluation: from the onflow-angle perturbations with
respect to the initial state ``X0`` it computes the new commands, the updated movable regions (control
point values of the B-spline downwash surface) and directly the downwash field ``wj_wj`` of the
movables. The resulting force ``Pk_wj`` is added to the aerodynamic forces, together with the
unsteady (RFA lag-state) aerodynamics from ``Common.unsteady``.

The class is started from a trimmed steady state (typically ``steady_continuous_GLA.Steady_GLA``)
and integrated in time by Loads Kernel (``eval_equations`` only supports the ``'sim'`` modes).

See also ``unsteady_discrete_movables.Unsteady_discrete``, a near-duplicate in which the control
point values are read from pre-computed time series in ``trimcase['movable_regions']`` instead of
being computed by the FIR controller.

The previously imported (unused) ``create_downwash_surface`` / ``create_downwash_surface_HLDs``
(from ``Movable_parameterisation_V4``) were removed during cleanup.

Main class
----------
Unsteady_continuous
    Model equations; see ``equations``.
"""
import numpy as np
from loadskernel.equations.common import Common
from loadskernel.solution_tools import gravitation_on_earth


class Unsteady_continuous(Common):
    """Unsteady model equations with an FIR-controller-driven continuous movable downwash field.

    Inherits set-up and aerodynamic building blocks (including the unsteady RFA aerodynamics) from
    :class:`loadskernel.equations.common.Common`.

    Side effects: in FIR-controller mode ``self.trimcase['movable_regions']`` is overwritten with the
    updated movable regions at every call of :meth:`equations`.

    Attributes (besides those of ``Common``)
    ----------------------------------------
    counter : int
        Number of evaluations of :meth:`equations`.
    """

    def equations(self, X, t, modus):
        """Evaluate the unsteady model equations at time ``t``.

        Steps: recover states (velocity and dynamic pressure are frozen at the initial state
        ``X0``); compute onflow angles and their initial values; if the FIR controller is active,
        call ``efcs.FIR_controller`` to update the commands in ``X``, the movable regions and the
        movable downwash ``wj_wj``; compute the aerodynamic forces (rigid body, camber/twist,
        discrete control surfaces, flexibility, gust, movables, induced drag, unsteady lag states);
        solve the rigid and flexible EoM; compute the sensor point kinematics; compute the command
        derivatives (passing the sensor response and the force coefficients ``Pmac / (q_dyn A_ref)``
        to the controller); assemble outputs.

        Parameters
        ----------
        X : ndarray
            Full state vector (rigid body, modal, inputs and lag states). The input entries
            ``X[self.solution.idx_inputs]`` are overwritten in place by the FIR controller.
        t : float
            Time [s].
        modus : str
            One of ``'trim'``, ``'sim'``, ``'trim_full_output'``, ``'sim_full_output'``.

        Returns
        -------
        Y : ndarray
            For ``modus`` in ``['trim', 'sim']``: geodetic velocities, accelerations, modal
            velocities/accelerations, command derivatives, lag-state derivatives, Nz, Vtas, beta.
        response : dict
            For the ``*_full_output`` modes: intermediate quantities, sensor kinematics
            ``p1x``..``ddp1z``, ``Pk_wj``, ``wj_wj`` and ``control_points_lst``.
        """
        self.counter += 1
        # --- recover states ---
        Tgeo2body, Tbody2geo = self.geo2body(X)
        dUcg_dt, Uf, dUf_dt = self.recover_states(X)
        # NOTE (cleanup): Vtas and q_dyn are evaluated at the initial state self.X0 (frozen), not at
        # the current state X as in the standard Loads Kernel unsteady equations; presumably intended.
        Vtas, q_dyn = self.recover_Vtas(self.X0)
        onflow = self.recover_onflow(X)
        alpha, beta, gamma = self.windsensor(X, Vtas, Uf, dUf_dt)

        # Get initial windsensor values
        alpha_0, beta_0, gamma_0 = self.windsensor(self.X0, Vtas, Uf, dUf_dt)

        # --- movable regions ---
        if self.simcase['FIR_controller']:

            try:
                # Use FIR controller to alleviate the gust loads

                # Extract the movable regions and FIR parameters from the trimcase and simcase
                movable_regions = self.trimcase['movable_regions']
                FIR_parameters = self.simcase['FIR_parameters']

                # Extract the baseline commands from the states
                commands = X[self.solution.idx_inputs]

                try:
                    aerogrid = self.aerogrid
                except Exception:
                    aerogrid = self.model['aerogrid']

                # Feed-forward controller: output applied to the movables/commands
                X[self.solution.idx_inputs], new_movable_regions, wj_wj = self.efcs.FIR_controller(
                    aerogrid, self.trimcase, commands, t, Vtas, alpha - alpha_0, beta - beta_0, gamma - gamma_0, q_dyn,
                    FIR_parameters, modus, movable_regions)

                # Update the movable regions with the new commands
                self.trimcase['movable_regions'] = new_movable_regions

                # Create list of the control point values used to generate the downwash surface.
                # Currently there is only one downwash surface, so the first region is used.
                control_points_region = movable_regions['Region_0']['control_points']
                control_points_lst = np.zeros(len(control_points_region))

                try:
                    for idx, cp in enumerate(control_points_region):
                        # Get the control point values for the current region
                        cp_value = new_movable_regions['Region_0'][cp]
                        control_points_lst[idx] = cp_value
                except Exception:
                    pass

            except Exception as e:
                print('Error in FIR controller: ', e)
                # NOTE (cleanup): 'stop' is an undefined name used to deliberately abort with a NameError.
                stop

        else:
            # NOTE (cleanup): in this branch wj_wj is never defined, so the Pk_wj computation below
            # raises a NameError when the FIR controller is switched off.
            movable_regions = self.trimcase['movable_regions']
            control_points_region = movable_regions['Region_0']['control_points']
            control_points_lst = np.zeros(len(control_points_region))

        # --- command ---
        Ux2 = self.get_Ux2(X)

        # --- aerodynamics ---
        Pk_rbm, wj_rbm = self.rbm(onflow, alpha, q_dyn, Vtas)
        Pk_cam, wj_cam = self.camber_twist(q_dyn)
        Pk_cs, wj_cs = self.cs(X, Ux2, q_dyn)
        Pk_f, wj_f = self.flexible(Uf, dUf_dt, onflow, q_dyn, Vtas)
        Pk_gust, wj_gust = self.gust(X, q_dyn)

        # --- forces due to continuous movables (downwash computed by the FIR controller) ---
        Pk_wj = Common.calc_Pk(self, q_dyn, wj_wj)

        # --- Summation of downwash and determination of induced drag ---
        wj = wj_rbm + wj_cam + wj_cs + wj_f + wj_gust + wj_wj
        Pk_idrag = self.idrag(wj, q_dyn)

        # --- Unsteady forces ---
        Pk_unsteady, dlag_states_dt = self.unsteady(X, t, wj, Uf, dUf_dt, onflow, q_dyn, Vtas)

        # --- Extra forces, e.g., added point loads or engine loads ---
        Pextra, Pb_ext, Pf_ext = self.engine(X, Vtas, q_dyn, Uf, dUf_dt, t)

        # --- correction coefficients ---
        Pb_corr = self.correctioon_coefficients(alpha, beta, q_dyn)

        # --- summation of forces ---
        Pk_aero = Pk_rbm + Pk_cam + Pk_cs + Pk_f + Pk_gust + Pk_idrag + Pk_unsteady + Pk_wj
        Pmac = np.dot(self.Dkx1.T, Pk_aero)
        Pb = np.dot(self.PHImac_cg.T, Pmac) + Pb_corr + Pb_ext

        g_cg = gravitation_on_earth(self.PHInorm_cg, Tgeo2body)

        # --- EoM ---
        d2Ucg_dt2, Nxyz = self.rigid_EoM(dUcg_dt, Pb, g_cg, modus)
        Pf = np.dot(self.PHIkf.T, Pk_aero) + self.Mfcg.dot(np.hstack((d2Ucg_dt2[0:3] - g_cg, d2Ucg_dt2[3:6]))) + Pf_ext
        d2Uf_dt2 = self.flexible_EoM(dUf_dt, Uf, Pf)

        # --- rigid body and flexible body states (needed for the sensor accelerations) ---
        Y = np.hstack((np.dot(Tbody2geo, X[6:12]),
                       np.dot(self.PHIcg_norm, d2Ucg_dt2),
                       dUf_dt,
                       d2Uf_dt2,))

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
            # NOTE (cleanup): sensor_response is not defined in this branch, so the call to
            # get_command_derivatives below raises a NameError if no sensors are defined.
            p1x = None
            p1y = None
            p1z = None
            dp1x = None
            dp1y = None
            dp1z = None
            ddp1x = None
            ddp1y = None
            ddp1z = None

        # Force coefficients at the MAC point, passed to the controller
        A = self.jcl.general['A_ref']
        Pmac_c = np.divide(Pmac, q_dyn) / A
        # --- CS derivatives ---
        dcommand = self.get_command_derivatives(t, X, Vtas, gamma, alpha, beta, Nxyz, np.dot(Tbody2geo, X[6:12])[0:3],
                                                sensor_response, Pmac_c)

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

        elif modus in ['sim_full_output']:
            # For time domain simulations, typically not all results are required. To reduce the amount of data while
            # maintaining compatibility with the trim, empty arrays are used.
            response = {'X': X,
                        'Y': Y,
                        't': np.array([t]),
                        'Pk_aero': Pk_aero,
                        'Pk_gust': Pk_gust,
                        'Pk_unsteady': Pk_unsteady,
                        'Pk_cs': Pk_cs,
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
        """Wrapper around :meth:`equations` for the time integrator.

        Only the simulation modes are supported; for any other ``modus`` the local ``X`` is
        undefined and nothing (or an error) results.

        Parameters
        ----------
        X_free : ndarray
            Full state vector (including lag states).
        time : float
            Time [s].
        modus : str, optional
            ``'sim'`` or ``'sim_full_output'`` (the default ``'trim_full_output'`` is not supported).

        Returns
        -------
        Y : ndarray
            ``'sim'``: state, input and lag-state derivatives selected by the solution indices.
        response : dict
            ``'sim_full_output'``: full response dictionary of :meth:`equations`.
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
