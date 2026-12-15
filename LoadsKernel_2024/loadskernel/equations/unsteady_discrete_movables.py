import numpy as np
from loadskernel.equations.common import Common
from loadskernel.solution_tools import gravitation_on_earth

# Continuous movables
from loadskernel.Movable_Parameterisation.Movable_parameterisation_V4 import create_downwash_surface, create_downwash_surface_HLDs


class Unsteady_discrete(Common):

    def equations(self, X, t, modus):
        self.counter += 1
        # recover states
        Tgeo2body, Tbody2geo = self.geo2body(X)
        dUcg_dt, Uf, dUf_dt = self.recover_states(X)
        Vtas, q_dyn = self.recover_Vtas(self.X0)
        onflow = self.recover_onflow(X)
        alpha, beta, gamma = self.windsensor(X, Vtas, Uf, dUf_dt)

        # Get initial windsensor values
        alpha_0, beta_0, gamma_0 = self.windsensor(self.X0, Vtas, Uf, dUf_dt)

        # print(alpha)
        # Extract movable regions
        if self.simcase['FIR_controller']:

            # try:
            # Use FIR controller to alleviate the gust loads

            # Extract the movable regions and FIR parameters from the trimcase and simcase
            movable_regions = self.trimcase['movable_regions']

            new_movable_regions = movable_regions.copy()  # Create a copy of the movable regions to update with new commands
            print("Time: ", t)
            keys = [*new_movable_regions.keys()][:-2]  # Exclude the last two keys which are not movable regions
            for idx, key in enumerate(keys):
                control_point = new_movable_regions[key]['control_points'][0]

                try:
                    # Try to find the control point
                    control_point_time = control_point + '_time_%.2f' %(t*1000)
                    new_movable_regions[key][control_point] = new_movable_regions[key][control_point_time]
                except:
                    # The control point needs to be at a time which fits within the timestep dt_integration = 0.0005 s. 
                    # If the control point is not found, round the current time to the nearest timestep and try again.
                    t_rounded = np.floor(np.round(t/0.0005)*0.0005)  # Round to nearest lower 0.0005 decimal places
                    control_point_time = control_point + '_time_%.2f' %(t_rounded*1000)
                    new_movable_regions[key][control_point] = new_movable_regions[key][control_point_time]


            # movable_regions = self.trimcase['movable_regions']
            # Update the movable regions with the new commands
            self.trimcase['movable_regions'] = new_movable_regions

            # Create list of the control point values used to generate the downwash surface
            # Currently we only have one downwash surface, so we can use the first region
            
            
            # print(movable_regions)
            keys = [*new_movable_regions.keys()][:-2]  # Exclude the last two keys which are not movable regions
            control_points_lst = np.zeros(len(keys))

            for idx, key in enumerate(keys):   
                cp = new_movable_regions[key]['control_points'][0]
                # print(new_movable_regions[key][cp])
                cp_value = new_movable_regions[key][cp]
                # print(idx, key, cp, cp_value)
                control_points_lst[idx] = cp_value
                

                # try:
                #     for idx, cp in enumerate(control_points_region):
                #         # Get the control point values for the current region
                #         cp_value = new_movable_regions['Region_0'][cp]
                #         control_points_lst[idx] = cp_value
                # except:
                #     pass

            # except Exception as e:
            #     print('Error in FIR controller: ', e)
            #     # print('Using previous movable regions')
            #     stop

        else:
            movable_regions = self.trimcase['movable_regions']
            keys = [*movable_regions.keys()][:-2]  # Exclude the last two keys which are not movable regions
            control_points_lst = np.zeros(len(keys))

            for idx, key in enumerate(keys):   
                cp = movable_regions[key]['control_points'][0]
                # print(new_movable_regions[key][cp])
                cp_value = movable_regions[key][cp]
                # print(idx, key, cp, cp_value)
                control_points_lst[idx] = cp_value



        # --- command ---
        Ux2 = self.get_Ux2(X)

        # --- aerodynamics ---
        Pk_rbm, wj_rbm = self.rbm(onflow, alpha, q_dyn, Vtas)
        Pk_cam, wj_cam = self.camber_twist(q_dyn)
        Pk_cs, wj_cs = self.cs(X, Ux2, q_dyn)
        Pk_f, wj_f = self.flexible(Uf, dUf_dt, onflow, q_dyn, Vtas)
        Pk_gust, wj_gust = self.gust(X, q_dyn)


        # Pk_wj = Common.calc_Pk(self, q_dyn, wj_wj)
        # try:
        # --- Forces due to continuous movables ---
        wj_wj = create_downwash_surface(self)
        # Calculate aerodynamic force using downwash surface
        Pk_wj = Common.calc_Pk(self, q_dyn, wj_wj)
        # except:
        #     wj_wj = np.zeros_like(wj_rbm)
        #     Pk_wj = Common.calc_Pk(self, q_dyn, wj_wj)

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
        # Pk_aero = Pk_rbm + Pk_cam + Pk_cs + Pk_f + Pk_gust + Pk_idrag + Pk_unsteady + Pk_test
        Pk_aero = Pk_rbm + Pk_cam + Pk_cs + Pk_f + Pk_gust + Pk_idrag + Pk_unsteady + Pk_wj
        Pmac = np.dot(self.Dkx1.T, Pk_aero)
        Pb = np.dot(self.PHImac_cg.T, Pmac) + Pb_corr + Pb_ext

        g_cg = gravitation_on_earth(self.PHInorm_cg, Tgeo2body)

        # --- EoM ---
        d2Ucg_dt2, Nxyz = self.rigid_EoM(dUcg_dt, Pb, g_cg, modus)
        Pf = np.dot(self.PHIkf.T, Pk_aero) + self.Mfcg.dot(np.hstack((d2Ucg_dt2[0:3] - g_cg, d2Ucg_dt2[3:6]))) + Pf_ext
        d2Uf_dt2 = self.flexible_EoM(dUf_dt, Uf, Pf)

        # --- rigid body and flexible body states ---
        Y = np.hstack((np.dot(Tbody2geo, X[6:12]),
                       np.dot(self.PHIcg_norm, d2Ucg_dt2),
                       dUf_dt,
                       d2Uf_dt2,))
        
        # --- sensor response ---
        # Check for sensors
        if hasattr(self, 'sensorgrid'):
            # calculate translations, velocities and accelerations of some additional points
            # (might also be used for sensors in a closed-loop system
            # position of additional point

            # Check calculation of the x and y components of the sensor response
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
            ddp1x = self.PHIsensor_cg.dot(np.dot(self.PHInorm_cg, d2Ucg_dt2))[self.sensorgrid['set'][:, 0]] \
                + self.PHIf_sensor.T.dot(d2Uf_dt2)[self.sensorgrid['set'][:, 0]]
            
            ddp1y = self.PHIsensor_cg.dot(np.dot(self.PHInorm_cg, d2Ucg_dt2))[self.sensorgrid['set'][:, 1]] \
                + self.PHIf_sensor.T.dot(d2Uf_dt2)[self.sensorgrid['set'][:, 1]]

            ddp1z = self.PHIsensor_cg.dot(np.dot(self.PHInorm_cg, np.dot(Tbody2geo, Y[6:12])))[self.sensorgrid['set'][:, 2]] \
                + self.PHIf_sensor.T.dot(Y[12 + self.n_modes:12 + self.n_modes * 2])[self.sensorgrid['set'][:, 2]]
            
            # print('p1: ', p1)
            # print('dp1: ', dp1)
            # print('ddp1: ', ddp1)
            # stop
            sensor_response = {'p1': p1z, 'dp1': dp1z, 'ddp1': ddp1z}
            # print(ddp1z[2])
            # stop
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

        # else:
        #     sensor_response = {'p1': np.zeros_like(p1), 'dp1': np.zeros_like(dp1), 'ddp1': np.zeros_like(ddp1)}


        A = self.jcl.general['A_ref']  # sum(self.model.aerogrid['A'][:])
        # AR = self.jcl.general['b_ref'] ** 2.0 / self.jcl.general['A_ref']
        Pmac_c = np.divide(Pmac, q_dyn) / A
        # --- CS derivatives ---
        dcommand = self.get_command_derivatives(t, X, Vtas, gamma, alpha, beta, Nxyz, np.dot(Tbody2geo, X[6:12])[0:3], sensor_response, Pmac_c)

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
                        # 'control_points_lst': control_points_lst,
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
                        # 'control_points_lst': control_points_lst,
                        'wj_cs': wj_cs,
                        }
            return response

    def eval_equations(self, X_free, time, modus='trim_full_output'):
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
        
