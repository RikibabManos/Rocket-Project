import numpy as np
from environment import Environment
from data_classes import GimbalProperties

class PID_controller:

    def __init__(self, gimbal :GimbalProperties, target_angle: float): # target is the target vector orientation, must be a list
        self.gimbal = gimbal # dataclass holding controller and thruster gimbal properties
        self.target = target_angle
        self.integral_history = 0.0 # define integral history for integral controller
        self.prev_error = None # hold previous error to use in derivative controller

    def correction(self, current_value: float, dt: float):
        """ function returning the correction required to get the current state to the target """

        current_error = self.target - current_value

        p_value = self.gimbal.kp * current_error # proportional contribution

        # integral contribution, based of accumulation of previous values
        temporary_integral = self.integral_history + current_error * dt
        i_value = self.gimbal.ki * temporary_integral

        if self.prev_error is None:
            self.prev_error = current_error
        # derivative contribution, predicting future error based off current gradient
        current_grad = ( current_error - self.prev_error ) / dt
        d_value = self.gimbal.kd * current_grad

        self.prev_error = current_error # save after use

        raw_correction = p_value + i_value + d_value

        if raw_correction > self.gimbal.gimbal_max:
            # the engine is maxed out in the positive direction
            total_correction = self.gimbal.gimbal_max
            
        elif raw_correction < self.gimbal.gimbal_min:
            # the engine is maxed out in the negative direction
            total_correction = self.gimbal.gimbal_min
            
        else:
            # the engine is operating within its normal limits
            total_correction = raw_correction
            self.integral_history = temporary_integral

        return total_correction

    def pitch(self, current_state: np.ndarray, time_interval: float):
        """ computes the required pitch angle of the thruster"""

        envi = Environment(current_state, np.zeros(3))
        # define variables for PID pre new state calculation
        current_position = current_state[0:3]
        ori = current_state[6:10] # quaternion orientation
                
        #  PID controller for pitch and yaw angles
        up_eci = current_position / np.linalg.norm(current_position) # unit radial vector, in rocket's perspective this always points straight 'up', hence is 'target'
        up_body = envi.ecif_to_body(ori, up_eci) #  convert target to rocket's body frame
        error = np.arctan2(up_body[2], up_body[0]) # deviation in the XZ plane (v_z, v_x)
        angle = self.correction(error, time_interval)

        return angle

    def yaw(self, current_state: np.ndarray, time_interval: float):
        """ computes the required yaw angle of the thruster """

        envi = Environment(current_state, np.zeros(3))
        # define variables for PID pre new state calculation
        current_position = current_state[0:3]
        ori = current_state[6:10] # quaternion orientation
                
        #  PID controller for pitch and yaw angles
        up_eci = current_position / np.linalg.norm(current_position) # unit radial vector, in rocket's perspective this always points straight 'up', hence is 'target'
        up_body = envi.ecif_to_body(ori, up_eci) #  convert target to rocket's body frame
        error = np.arctan2(up_body[1], up_body[0]) # deviation in the XZ plane (v_z, v_x)
        angle = self.correction(error, time_interval)

        return angle