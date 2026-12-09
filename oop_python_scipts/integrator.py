import numpy as np
from rocket import Rocket
from data_classes import RocketProperties
from data_classes import CsvData

class Integrator:

    def __init__(self, initial_state: np.ndarray, rocket_data: RocketProperties, corrections: np.ndarray, mass_flow_rate: float, time_interval: float, v_wind: float, csv_data: CsvData):
        self.mfr = mass_flow_rate
        self.state = initial_state
        self.rkt_data = rocket_data
        self.angles = corrections
        self.dt = time_interval
        self.vwind = v_wind
        self.csv_data = csv_data
        self.rkt = Rocket(self.state, self.rkt_data, self.angles, self.mfr, self.csv_data, self.vwind)

    def derivatives(self, state_vector: np.ndarray, mfr: np.float64):
        """ computes the derivatives of all properties """

        state_dot = np.zeros(14)
        self.rkt.update_state(state_vector)
        state_dot[13] = mfr
        state_dot[0:3] = state_vector[3:6] # instantaneous derivative of position is current velocity
        state_dot[3:6], state_dot[10:13] = self.rkt.compute_dynamics()
        state_dot[6:10] = self.rkt.orientation_dot()
        
        return state_dot

    def RK4(self) -> np.ndarray:
        """ RK4 integrator runs to generate next step """

        mfr = - self.rkt.mfr_adjustment(self.dt)
        k1 = self.derivatives(self.state, mfr)
        k2 = self.derivatives(self.state + (self.dt * k1 / 2), mfr)
        k3 = self.derivatives(self.state + (self.dt * k2 / 2), mfr)
        k4 = self.derivatives(self.state + (self.dt * k3), mfr)

        self.state += (self.dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        self.state[6:10] /= np.linalg.norm(self.state[6:10]) # normalise quaternion
        self.rkt.update_state(self.state)

        return self.state

    def state_mass_info(self) -> np.ndarray:
        """ returns mass info for the mission control output """
        return np.array([self.rkt.fmass, self.rkt.tmass])
