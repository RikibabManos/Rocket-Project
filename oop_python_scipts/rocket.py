import numpy as np
from scipy.interpolate import RegularGridInterpolator as rgi
from environment import Environment
from data_classes import RocketProperties
from data_classes import CsvData

class Rocket:

    # specific impules (Example used: SpaceX Merlin 1D Engine)
    ISP_SL = 283.0 # at sea level
    ISP_VAC = 311.0 # in a vacuum

    def __init__(self, state: np.ndarray, constants :RocketProperties, gimble_angles: np.ndarray, mass_flow_rate: float, csv_data: CsvData, v_wind: np.ndarray):
        self.pos = state[0:3]
        self.vel = state[3:6]
        self.ori = state[6:10] # use scalar last convention
        self.angvel = state[10:13] 
        self.tmass = state[13] # total current mass

        self.prop = constants # bulk constants dataclasss for rocket properties
        self.fmass = self.tmass - self.prop.dmass # current mass of fuel in rocket
        self.pitch = gimble_angles[0]
        self.yaw = gimble_angles[1]
        self.mfr = mass_flow_rate
        self.vwind = v_wind

        self.dot = np.zeros(14) # initialise memory to hold derivative values
        self.envi = Environment(state, v_wind)
        self.csv_files = csv_data
        self.cop_interp = self.CoP_interpolator()
    
    def isp(self) -> float:
        """ current specific impulse of the rocket (seconds), attained via interpolation of ISP at sea level and in a vacuum, assuming a linear model """
        return self.ISP_VAC + (self.ISP_SL - self.ISP_VAC) * (self.envi.atm()["pressure"] / self.envi.P_ATM)

    def aoa(self) -> float:
        """ returns the angle of attack of the rocket in radians """

        ecif_long_axis = self.envi.body_to_ecif(self.ori, np.array([1, 0, 0])) # long axis of the rocket expressed in the ecif 
        if np.linalg.norm(self.envi.vrel()) == 0.0: # div by zero avoidance
            return 0.0
        
        cos_aoa = np.clip( np.dot(ecif_long_axis, self.envi.vrel() / np.linalg.norm(self.envi.vrel())), -1.0, 1.0 ) # dot product of rocket long axis and relative velocity unit vectors (dot prod of 2 unit vectors gives the cosine of the angle between them). np.clip used so that no floating point errors from python cause value to have a mag > 1.0
        aoa = np.arccos(cos_aoa)                                                        # note np.arccos gives unit in radians
        aoa = np.clip(aoa, 0.0, np.pi / 2) 

        return aoa   

    def aero_coeffs(self) -> np.ndarray:
        """ returns the current drag and lift coefficients in an array in that order """

        mach_values = self.csv_files.aero_csv[:, 0]
        cd_values = self.csv_files.aero_csv[:, 1]
        cl_values = self.csv_files.aero_csv[:, 2]

        drag_coeff = np.interp(self.envi.mach(), mach_values, cd_values)
        lift_coeff = np.interp(self.envi.mach(), mach_values, cl_values)

        return np.array([drag_coeff, lift_coeff])

    def CoP_interpolator(self):
        """ returns a billinear interpolator tailored to the CoP .csv file. Note that this function is for data holding CoP distance relative to thr rocket's tip """

        return rgi(
            (self.csv_files.CoP_mach, self.csv_files.CoP_aoa),
            self.csv_files.CoP_matrix,
            bounds_error = False,
            fill_value = None
        )


    def fuel_CoG(self) -> np.ndarray:
        """ current centre of gravity for the fuel in the rocket ONLY, in the body frame relative to the bottom of the rocket (m) """
        return np.array([float(self.prop.felv + (self.fmass * self.prop.htank / ( 2 * self.prop.fmax))), 0, 0])

    def MoI(self, t_CoG, f_CoG) -> np.ndarray:
        """ current principle moment of inertia tensor. Note that this assumes that both the rocket body and fuel tank can be approximated as cylinders """

        dry_constant = self.prop.dmass * ( 3 * (self.prop.radius ** 2) + (self.prop.hmax ** 2)) / 12
        fuel_constant = self.fmass * ( 3 * (self.prop.radius ** 2) + ((self.prop.htank * self.fmass / self.prop.fmax) ** 2)) / 12

        dry_MoI = np.diag([
            0.5 * self.prop.dmass * (self.prop.radius ** 2),
            dry_constant,
            dry_constant
        ])

        fuel_MoI = np.diag([
            0.5 * self.fmass * (self.prop.radius ** 2),
            fuel_constant,
            fuel_constant
        ])

        # sign of below quantities are irrelevant due to square being used
        total_to_dry = self.prop.dCoG - t_CoG # distance between dry and total CoGs
        total_to_fuel = f_CoG - t_CoG # distance between fuel and total CoGs

        # apply parallel axis theorem to get the MoI contributions of the dry mass and fuel about the total centre of gravity
        dry_MoI_tCoG = dry_MoI + (self.prop.dmass * (np.dot(total_to_dry, total_to_dry) * np.eye(3) - np.outer(total_to_dry, total_to_dry)))
        fuel_MoI_tCoG = fuel_MoI + (self.fmass * (np.dot(total_to_fuel, total_to_fuel) * np.eye(3) - np.outer(total_to_fuel, total_to_fuel)))

        return dry_MoI_tCoG + fuel_MoI_tCoG

    def thrust(self) -> np.ndarray:
        """ current thrust force of the thruster in the ecif """

        if self.fmass <= 0.0 or self.mfr <= 0.0:
            return np.zeros(3)
    
        thrust_direc_bf = np.array([ ( np.cos(self.pitch) * np.cos(self.yaw) ), ( np.sin(self.yaw) ), ( np.sin(self.pitch) * np.cos(self.yaw) ) ])
        thrust_direc_bf = thrust_direc_bf / np.linalg.norm(thrust_direc_bf) # normalise to remove effect float point errors
        thrust_direc_eci = self.envi.body_to_ecif(self.ori, thrust_direc_bf)
        thrust_mag = self.mfr * self.isp() * self.envi.G0
        
        return thrust_mag * thrust_direc_eci

    def weight(self) -> np.ndarray:
        """ current weight of the whole rocket in the ecif """
        return self.tmass * self.envi.grav_acc()

    def aero_forces(self) -> np.ndarray:
        """ current drag and lift forces on the rocket in the ecif"""

        vrel = self.envi.vrel()
        if np.linalg.norm(vrel) == 0.0:
            return np.zeros((2, 3))
        
        vrel_direc = vrel / np.linalg.norm(vrel)

        altitude_const = 0.5 * self.envi.atm()["density"] * self.prop.CSA
        lift_force_mag = altitude_const * np.dot(vrel, vrel) * self.aoa() * self.aero_coeffs()[1] # multiply by aoa as lift coeff is given as a gradient per radian
        lift_force_resolved = self.envi.body_to_ecif(self.ori, np.array([1, 0, 0])) - ( np.cos(self.aoa()) * vrel_direc)  # this is the vector that points in the direction of the lift force, but it is NOT normalised
        lift_force_ecif = lift_force_mag * lift_force_resolved / np.linalg.norm(lift_force_resolved) if np.linalg.norm(lift_force_resolved) > 0.0 else np.zeros(3)
        drag_force_ecif = - altitude_const * vrel * np.linalg.norm(vrel) * self.aero_coeffs()[0]

        return np.array([drag_force_ecif, lift_force_ecif])

    def orientation_dot(self) -> np.ndarray:
        """ instantaneous rate of change of orientation """

        wx, wy, wz = self.angvel
        omega_quaternion = np.array([
            [0.0, wz, -wy, wx],
            [-wz, 0.0, wx, wy],
            [wy, -wx, 0.0, wz],
            [-wx, -wy, -wz, 0.0]
        ])

        return 0.5 * (omega_quaternion @ self.ori)

    def mfr_adjustment(self, time_step: float) -> float:
        """ computes if there is sufficient fuel remaining to satisfy mfr for current step, if not adjust mfr """

        required_fuel = self.mfr * time_step

        if self.fmass <= 0.0:
            self.mfr = 0.0
            return 0.0
        
        elif self.fmass < required_fuel:
            self.mfr = self.fmass / time_step
            return self.mfr
        
        else:
            return self.mfr

    def update_state(self, new_state: np.ndarray) -> None:
        """ updates the state in the current rocket object """

        self.pos = new_state[0:3]
        self.vel = new_state[3:6]
        self.ori = new_state[6:10]
        self.angvel = new_state[10:13]
        self.tmass = new_state[13]
        self.fmass = self.tmass - self.prop.dmass
        self.envi.update_state(new_state, self.vwind)

    def compute_dynamics(self) -> tuple[np.ndarray, np.ndarray]:
        """ computes linear and angulare accelerations"""

        lin_acc = (np.sum(self.aero_forces(), axis = 0) + self.weight() + self.thrust()) / self.tmass

        fuel_CoG = self.fuel_CoG()
        total_CoG = (self.prop.dmass * self.prop.dCoG + self.fmass * fuel_CoG) / self.tmass
        MoI = self.MoI(total_CoG, fuel_CoG)

        # torques
        mach_clamped = np.clip(self.envi.mach(), self.csv_files.CoP_mach[0], self.csv_files.CoP_mach[-1]) # fixmach and aoa to the table without extrapolation
        aoa_clamped = np.clip(self.aoa(), self.csv_files.CoP_aoa[0], self.csv_files.CoP_aoa[-1])
        CoP_dist = float(self.cop_interp((mach_clamped, aoa_clamped)))
        aerodynamic_arm_bf = np.array([self.prop.hmax - CoP_dist, 0, 0]) - total_CoG # moment arm of aerodynamic forces in the body frame
        thruster_arm_bf = self.prop.hejt - total_CoG # moment arm of thrust force
        drag_force_bf = self.envi.ecif_to_body(self.ori, self.aero_forces()[0])
        lift_force_bf = self.envi.ecif_to_body(self.ori, self.aero_forces()[1])
        thrust_force_bf = self.envi.ecif_to_body(self.ori, self.thrust())

        net_torque = (
            self.envi.cross3d(aerodynamic_arm_bf, drag_force_bf)
            + self.envi.cross3d(aerodynamic_arm_bf, lift_force_bf)
            + self.envi.cross3d(thruster_arm_bf, thrust_force_bf)
        )

        gyro_term = self.envi.cross3d(self.angvel, MoI @ self.angvel)
        ang_acc = (net_torque - gyro_term) / np.diag(MoI)

        return lin_acc, ang_acc