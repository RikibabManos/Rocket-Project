import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass, field

def csv_to_numpy(csv_name) -> np.ndarray:
    """ converts a csv file into a numpy array. This works via relative file path, so play .csv file in the csv folder, and input the csv name as the argument """

    csv_data = pd.read_csv(r"./coeff_csv/" + str(csv_name))
    numpy_data = csv_data.to_numpy()

    return numpy_data

# --- .CSV FILES ---

csv_dir = Path(__file__).resolve().parent
coeff_path = csv_dir.parent / "coeff_csv" / "approx_saturn_v_coeff.csv"
CoP_path = csv_dir.parent / "coeff_csv" / "approx_saturn_v_CoP_lookup.csv"

# first .csv file is for Forebody (cd) and Normal (cn) axial coefficients at certain Mach numbers
# the .csv file must statisfy following conditions
# a header row (that will be ingnored)
# the columns must be arranged in the following order: mach number, cd values, cn values
# note that cn values must be per radian (based off angle of attack)

df_aero = pd.read_csv(coeff_path)
aero_table = df_aero.to_numpy()

# second .csv file containing Centre of Pressure (CoP) data for a given rocket
# must be arranged in following columns: Mach number, CoP @ alpha rad, CoP @ beta rad...
# very important that the headings for the different aoa are the aoa values in radians

df_cop = pd.read_csv(CoP_path, index_col = 0)
CoP_mach = df_cop.index.to_numpy(dtype = float)
CoP_aoa = df_cop.columns.to_numpy(dtype = float) 
CoP_matrix = df_cop.to_numpy(dtype = float) # CoP values 

@dataclass
class RocketProperties:
    diameter: float = 10.06 # maximum cone diameter (m)
    dmass: float = 150e3 # mass of rocket without fuel (kg)
    dCoG: np.ndarray = field(init = False) # centre of gravity of rocket without fuel taken from bottom (m) 
    hmax: float = 110.6 # total height of rocket (m)
    fmax: float = 2e6 # mass of fuel in rocket at launch (kg)
    htank: float = 32.6 # length of fuel tank (m)
    felv: float = 5.94 # height of the fuel tank above the ground (m)
    hejt: np.ndarray = field(init = False) # position of the point that fuel gets ejected taken from the bottom (m)

    def __post_init__(self):
        self.radius = self.diameter / 2
        self.CSA = np.pi * (self.radius ** 2) # maximum cross sectional area
        self.init_mass = self.dmass + self.fmax # total initial mass of rocket
        self.dCoG = np.array([41.0, 0.0, 0.0])
        self.hejt = np.array([5.92, 0, 0])

@dataclass
class GimbalProperties:
    gimbal_max: float = 0.2618 # maximum angle the thruster can pitch/yaw in the positive direction 
    gimbal_min: float = -0.2618 # maximum angle the thruster can pitch/yaw in the negative direction
    kp: float = 1.0 # proportional coefficient to PID controller
    ki: float = 0.0 # integral coefficient to PID controller
    kd: float = 0.05 # derivative coefficient to PID controller

@dataclass
class Wind:
    v_wind: np.ndarray = field(init = False)  # baseline wind velocity 
    gust_duration: float = 5.0 # duration of high wind event (s)
    v_gust: np.ndarray = field(init = False) # velocity strength of high wind event
    gust_trigger_time: float = 30.0 # high wind event will trigger after this amount of time has elapsed (s)

    def __post_init__(self):
        self.v_wind = np.array([0.0, 10.0, 0.0])
        self.v_gust = np.array([190.0, -80.0, 0.0]) 

@dataclass
class AnimationProperties:
    steps_per_frame: int = 40 # how many integrator steps to calculate before drawing 1 frame, increase for larger jumps in time
    time_interval: float = 0.01 # the RK4 physics step, smaller more higher accuracy, but may slow running time (in seconds)

@dataclass
class CsvData:
    aero_csv: np.ndarray = field(default_factory = lambda: aero_table) # .csv holding the drag and lift coefficients as a function of mach number. Note that the lift coefficient is given as a gradient over angle of attack, in radians
    CoP_mach: np.ndarray = field(default_factory = lambda: CoP_mach)
    CoP_aoa: np.ndarray = field(default_factory = lambda: CoP_aoa)
    CoP_matrix: np.ndarray = field(default_factory = lambda: CoP_matrix)

    def __post_init__(self):
        self.CoP_csv = CoP_matrix
        self.aero_csv = aero_table