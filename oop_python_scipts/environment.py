import numpy as np

class Environment:

    def __init__(self, state: np.ndarray, wind_velocity: np.ndarray):
        self.position = state[0:3] # require a position vector an earth centred frame, direction pointing radially outwards
        self.dist = np.linalg.norm(self.position) # distance from centre of earth 
        self.vel = state[3:6]
        self.vwind = wind_velocity

    P_ATM = 101.325
    G0 = 9.80665
    
    # specific impules (Example used: SpaceX Merlin 1D Engine)
    ISP_SL = 283.0 # at sea level
    ISP_VAC = 311.0 # in a vacuum

    @property
    def eq_rad(self):
        """ equitorial radius of earth (m) based off WGS84 ellipsoid model """
        return 6378137.0

    @property
    def pl_rad(self):
        """ polar radius of earth (m) based off WGS84 ellipsoid model """
        return 6356752.314245

    @property 
    def GM(self):
        """ geocentric gravitational constant (m^3 s^-2) """
        return 3.986004418e14

    def vrel(self) -> np.ndarray:
        """ returns the relative linear velocity of the rocket """
        return self.vel - self.vwind

    def mach(self) -> float:
        """ returns current speed in mach units """
        return np.linalg.norm(self.vrel()) / np.sqrt(1.4 * 287.05 * self.atm()["temperature"])
    
    def earth_radius(self):
        """ radius of the earth (m) in direction of the rocket  """

        if self.dist == 0.0:
            return self.eq_rad

        unit_pos = self.position / self.dist

        # calculate the radius using the oblate spheroid equation
        term1 = (unit_pos[0] ** 2 + unit_pos[1] ** 2) / (self.eq_rad ** 2)
        term2 = (unit_pos[2] ** 2) / (self.pl_rad ** 2)
        
        radius = 1.0 / np.sqrt(term1 + term2)
        
        return radius

    def altitude(self):
        """ current altitude (m) of rocket, accounts for spheroidal earth model """
        return self.dist - self.earth_radius() 

    def grav_acc(self):
        """ current acceleration due to gravity (m s^-2), given as a vector pointing radially inwards in an earth centred frame """
        return - (self.GM * self.position) / (self.dist ** 3) if self.dist != 0.0 else np.zeros(3)

    def atm(self):
        """ returns the atmospheric properties (denstiy (kg m^-3), pressure (kPa), temperature (Kelvin)) of current position as a dictionary. Data based off https://www.grc.nasa.gov/www/k-12/airplane/atmosmet.html """

        altitude = self.altitude()

        # add a vacuum baseline above Karman Line 
        if altitude >= 100000:
            pressure = 0.0
            temperature = 187.0
        
        elif altitude <= 11000:
            temperature = 288.19 - 0.00649 * altitude
            pressure = 101.29 * ( (temperature / 288.08) ** 5.256 )

        elif altitude > 11000 and altitude <= 25000:
            temperature = 216.69
            pressure = 22.65 * np.exp(1.73 - 0.000157 * altitude)

        elif altitude > 25000:
            temperature = 141.94 + 0.00299 * altitude
            pressure = 2.488 * ( (temperature / 216.6) ** -11.388 )

        density = pressure / (0.2869 * temperature)

        return {"density": density, "pressure": pressure, "temperature": temperature}

    def body_to_ecif(self, orientation, body_vector) -> np.ndarray:
        """ converts a vector in the rocket's body frame into the earth centred inertial frame """
        q_vector, q_norm = orientation[:3], orientation[3]
        return body_vector + 2.0 * self.cross3d(q_vector, self.cross3d(q_vector, body_vector) + q_norm * body_vector)

    def ecif_to_body(self, orientation, ecif_vector) -> np.ndarray:
        """ converts a vector in the ecif into the rocket's body frame """
        q_conjugate = np.array([-orientation[0], -orientation[1], -orientation[2], orientation[3]])
        return self.body_to_ecif(q_conjugate, ecif_vector)

    def ecif_to_eceff(self, ecif_vector, current_time):
        """ converts a vector in the ecif frame to the earth centred earth fixed frame """

        omega_earth = 7.2921159e-5 # angular velocity of the earth's rotation in rad/s
        theta = omega_earth * current_time
        R = np.array([
            [np.cos(theta), np.sin(theta), 0],
            [-np.sin(theta), np.cos(theta), 0],
            [0, 0, 1]
        ])

        return R @ ecif_vector

    def update_state(self, new_state: np.ndarray, vwind: float) -> None:
        """ updates the state in the current environment object """

        self.position = new_state[0:3]
        self.dist = np.linalg.norm(self.position) # distance from centre of earth 
        self.vel = new_state[3:6]
        self.vwind = vwind

    def cross3d(self, vector1: np.ndarray, vector2: np.ndarray) -> np.ndarray:
        """ cartesian vector cross product in 3D, vec1 x vec2 """
        return np.array([
            vector1[1] * vector2[2] - vector1[2] * vector2[1], 
            vector1[2] * vector2[0] - vector1[0] * vector2[2], 
            vector1[0] * vector2[1] - vector1[1] * vector2[0]
        ])