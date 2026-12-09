import numpy as np 
from figure import Figure
from data_classes import RocketProperties, Wind, GimbalProperties, AnimationProperties, CsvData
import cProfile

rkt_constants = RocketProperties()
wind_values = Wind()
controller_properties = GimbalProperties()
sim_properties = AnimationProperties()
csv_data = CsvData()

lauch_pad_position = np.array([6378137.0, 0.0, 0.0]) # launch pad position relative to cente of the earth

initial_state = np.array([
    *(rkt_constants.dCoG + lauch_pad_position), # position of rocket's dry CoG in the ecif, in meters
    0.0, 0.0, 0.0,           # velocity in ecif, in m/s
    0.0, 0.0, 0.0, 1.0,      # quaternion orientation
    0.0, 0.0, 0.0,           # angular velocity in rocket's body frame, in rad/s
    rkt_constants.init_mass  # mass, in kg
])

sim = Figure(
    state = initial_state, 
    wind_properties = wind_values, 
    controller_settings = controller_properties, 
    rocket_properties = rkt_constants, 
    time_settings = sim_properties,
    csv_files = csv_data
)

sim.save_anim()
sim.animation()