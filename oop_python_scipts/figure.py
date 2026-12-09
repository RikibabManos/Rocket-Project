import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.animation as animation
from PID_controller import PID_controller as pidc
from integrator import Integrator
from environment import Environment
from data_classes import Wind, GimbalProperties, RocketProperties, AnimationProperties, CsvData

class Figure:

    def __init__(self, state: np.ndarray, wind_properties: Wind, controller_settings: GimbalProperties, rocket_properties: RocketProperties, time_settings: AnimationProperties, csv_files: CsvData):

        self.state = state
        self.tsettings = time_settings
        self.current_time = 0.0
        self.wind = wind_properties
        self.controller = controller_settings
        self.rkt_prop = rocket_properties
        self.csv = csv_files
        self.envi = Environment(self.state, self.wind.v_wind)
        self.mfr = 14e3

        # creating axes and respective labels 

        self.fig = plt.figure(figsize = (12, 6))
        self.gs = gridspec.GridSpec(2, 3, width_ratios = [1.5, 1, 1])

        self.ax_3D_vis = self.fig.add_subplot(self.gs[:, 0], projection = '3d') # 3D visulisation of rocket path and earth
        self.ax_3D_vis.set_title('3D ECIF Trajectory')

        self.ax_ori = self.fig.add_subplot(self.gs[0, 2], projection = '3d') # attitude indicator
        self.ax_ori.set_title('Attitude Indicator')
        
        self.ax_alt = self.fig.add_subplot(self.gs[0, 1]) # altitude vs time plot
        self.ax_alt.set_title('Altitude vs Time')

        self.ax_mach = self.fig.add_subplot(self.gs[1, 1]) # velocity vs time plot 
        self.ax_mach.set_title('Mach vs Time')

        self.ax_gim = self.fig.add_subplot(self.gs[1, 2]) # attitude indicator
        self.ax_gim.set_title('Gimbal angle vs Time')

        # axes details 

        self.ax_mach.set_xlabel('Time (s)')
        self.ax_mach.set_ylabel('Mach')

        # no xlabel as shares axis with mach plot
        self.ax_alt.set_ylabel('Altitude (m)')
        
        self.ax_gim.set_xlabel('Time (s)')
        self.ax_gim.set_ylabel('Angle (rad)')

        self.ax_3D_vis.set_xlim([-1e7, 1e7])
        self.ax_3D_vis.set_ylim([-1e7, 1e7])
        self.ax_3D_vis.set_zlim([-1e7, 1e7])

        self.ax_ori.set_xlim([-1, 1])
        self.ax_ori.set_ylim([-1, 1])
        self.ax_ori.set_zlim([-1, 1])
        self.ax_ori.set_box_aspect([1, 1, 1])
        self.ax_ori.set_axis_off()

        self.quiver_up = None
        self.quiver_nose = None

        self.integrator = Integrator(
            self.state,
            self.rkt_prop,
            np.array([0.0, 0.0]),
            self.mfr,
            self.tsettings.time_interval,
            self.wind.v_wind,
            self.csv
        )

        # flight history 

        self.rocket_x, self.rocket_y, self.rocket_z, self.altitude_history, self.mach_history, self.time_history, self.pitch_history, self.yaw_history = [], [], [], [], [], [], [], []

        # create line objects
        self.trajectory_line, = self.ax_3D_vis.plot([], [], [], color = 'red', label = 'Trajectory')
        self.trajectory_line.set_3d_properties([])
        self.current_pos_dot, = self.ax_3D_vis.plot([], [], [], 'o', color = 'orange', label = 'Current Pos')
        self.current_pos_dot.set_3d_properties([])
        self.mach_line, = self.ax_mach.plot([], [], color = 'green', label = 'Mach Number')
        self.alt_line, = self.ax_alt.plot([], [], color = 'blue', label = 'Altitude')
        self.pitch_line, = self.ax_gim.plot([], [], color = 'cyan', label = 'Pitch')
        self.yaw_line, = self.ax_gim.plot([], [], color = 'olive', label = 'Yaw')

        self.ax_3D_vis.legend()
        self.ax_gim.legend()


        # define controllers here (so memory can accumulate)
        self.pitch_pid = pidc(self.controller, 0.0) 
        self.yaw_pid = pidc(self.controller, 0.0)

        self.is_paused = False # needed for pausing animation if required
        self.fig.canvas.mpl_connect('key_press_event', self.on_key_press)

    def init_ani(self):
        """ initial animation state """

        self.current_pos_dot.set_data([], [])
        self.current_pos_dot.set_3d_properties([])
        self.trajectory_line.set_data([], [])
        self.trajectory_line.set_3d_properties([])
        self.alt_line.set_data([], [])
        self.mach_line.set_data([], [])
        self.pitch_line.set_data([], [])
        self.yaw_line.set_data([], [])

        return self.trajectory_line, self.current_pos_dot, self.alt_line,  self.mach_line, self.pitch_line, self.yaw_line, self.ax_ori, self.ax_gim

    def update(self, frame):

        if self.is_paused:
            return self.trajectory_line, self.current_pos_dot, self.alt_line, self.mach_line, self.ax_ori, self.pitch_line, self.yaw_line  # keep current frame frozen

        for _ in range(self.tsettings.steps_per_frame):

            self.current_time += self.tsettings.time_interval

            if self.wind.gust_trigger_time <= self.current_time <= (self.wind.gust_trigger_time + self.wind.gust_duration) and self.current_time != 0:
                vwind = self.wind.v_wind + self.wind.v_gust

            else:
                # standard baseline wind 
                vwind = self.wind.v_wind
        
            self.pitch_angle = self.pitch_pid.pitch(self.state, self.tsettings.time_interval)
            self.yaw_angle = self.yaw_pid.yaw(self.state, self.tsettings.time_interval)

            self.integrator.rkt.pitch = self.pitch_angle
            self.integrator.rkt.yaw = self.yaw_angle
            self.integrator.rkt.vwind = vwind
            self.integrator.rkt.envi.vwind = vwind
            self.state = self.integrator.RK4()
            
            self.state = self.integrator.RK4()

            if self.ground_collision(self.integrator.rkt.envi.altitude()):
                break

        self.envi = Environment(self.state, vwind)

        alt = self.integrator.rkt.envi.altitude()
        mass_info = self.integrator.state_mass_info()

        print(f" ------------------------------------------------------------------------------ \n Time = {self.current_time:.1f}s, Fuel mass = {mass_info[0]}kg, Total mass = {mass_info[1]}kg, Altitude = {alt:.1f}m") # mission control display

        up_local, nose_local = self.attitude_indicator()
        if self.quiver_up:
            self.quiver_up.remove()
        if self.quiver_nose:
            self.quiver_nose.remove()

        self.quiver_up = self.ax_ori.quiver(
            0, 0, 0,
            *up_local,
            color = 'green',
            linewidth = 3
        )

        self.quiver_nose = self.ax_ori.quiver(
            0, 0, 0,
            *nose_local,
            color = 'red',
            linewidth = 3
        )

        ecef_position = self.integrator.rkt.envi.ecif_to_eceff(self.state[0:3], self.current_time)

        self.rocket_x.append(ecef_position[0])
        self.rocket_y.append(ecef_position[1])
        self.rocket_z.append(ecef_position[2])
        self.altitude_history.append(self.envi.altitude())
        self.mach_history.append(self.envi.mach())
        self.time_history.append(self.current_time)
        self.pitch_history.append(self.pitch_angle)
        self.yaw_history.append(self.yaw_angle)

        self.trajectory_line.set_data(self.rocket_x, self.rocket_y)
        self.trajectory_line.set_3d_properties(self.rocket_z)
        self.current_pos_dot.set_data([ecef_position[0]], [ecef_position[1]])
        self.current_pos_dot.set_3d_properties([ecef_position[2]])
        self.alt_line.set_data(self.time_history, self.altitude_history)
        self.mach_line.set_data(self.time_history, self.mach_history)
        self.pitch_line.set_data(self.time_history, self.pitch_history)
        self.yaw_line.set_data(self.time_history, self.yaw_history)

        # set travelling axes for altitude and speed time plots

        t_max = max(5.0, self.time_history[-1] * 1.1)
        self.ax_alt.set_xlim(0, t_max)
        self.ax_alt.set_ylim(0, max(1000, max(self.altitude_history) * 1.1)) # y from 0 to maximum altitude plus some leeway, with least being 1000m

        self.ax_mach.set_xlim(0, t_max)
        self.ax_mach.set_ylim(0, max(2, max(self.mach_history) * 1.1))

        self.ax_gim.set_xlim(max(0, max(self.time_history) * 0.1), t_max)
        self.ax_gim.set_ylim(self.pitch_pid.gimbal.gimbal_min * 1.1, self.pitch_pid.gimbal.gimbal_max * 1.1)

        return self.trajectory_line, self.current_pos_dot, self.alt_line, self.mach_line, self.ax_ori, self.pitch_line, self.yaw_line, self.ax_gim

    def on_key_press(self, event): 
        """ listens for keyboard input on the Matplotlib figure, pressing 'enter' or spacebar toggles the pause state """

        # check if the user pressed the Enter key or the Spacebar
        if event.key in ['enter', ' ']:
            self.is_paused = not self.is_paused

            if self.is_paused:
                print("\n[SIMULATION PAUSED] Press Enter or Space to resume...")
                self.ani.event_source.stop()  # freezes the animation loop

            else:
                print("\n[SIMULATION RESUMED]")
                self.ani.event_source.start() # unfreezes and continues the loop

    def ground_collision(self, altitude: float) -> bool:
        """ stops simulation if rocket collides with earth's surface """

        if altitude <= 0.0 and self.current_time > 0:
            
            print(f"\nIMPACT DETECTED at t = {self.current_time:.1f}s. Stopping simulation.")
            self.ani.event_source.stop() # Freezes the animation loop
                
            return True
        return False

    def attitude_indicator(self) -> np.ndarray:
        """ calculates the 'up' and 'nose' vectors for the attitude indicator display, and outputs in that order as an array """

        up_eci = self.state[0:3] / np.linalg.norm(self.state[0:3]) # radial vector, in rocket's perspective this always points straight 'up'
        nose_ori_bf = np.array([1.0, 0.0, 0.0]) # vector aligned with nose cone in rocket body frame
        nose_ori_eci = self.envi.body_to_ecif(self.state[6:10], nose_ori_bf) # vector aligned with nose cone in ecif
        north_pole_eci = np.array([0.0, 0.0, 1.0]) # north vector defined along z axis in ecif

        # if at north or south pole, nose cone vector is parallel to north vector in ecif, so cross product is 0, we check if this is the case and assign the y direction as east
        east_eci = self.envi.cross3d(north_pole_eci, up_eci)
        if np.linalg.norm(east_eci) == 0.0:
            east_eci = np.array([0.0, 1.0, 0.0])
        else:
            east_eci = east_eci / np.linalg.norm(east_eci)

        north_local = self.envi.cross3d(up_eci, east_eci)
        R_eci_to_local = np.vstack([east_eci, north_local, up_eci]) # stacked the three vectors, north, east and 'up', into a matrix which represents a basis
        up_local = R_eci_to_local @ up_eci # convert 'up' vector from eci to new basis
        nose_local = R_eci_to_local @ nose_ori_eci # convert nose vector from eci to new basis

        return np.array([up_local, nose_local])

    def earth(self) -> None:
        """ representation of the earth on figure """

        phi = np.linspace(0, 2 * np.pi, 50)
        theta = np.linspace(0, np.pi, 50)

        x = self.envi.eq_rad * np.outer(np.cos(phi), np.sin(theta))
        y = self.envi.eq_rad * np.outer(np.sin(phi), np.sin(theta))
        z = self.envi.pl_rad * np.outer(np.ones(np.size(phi)), np.cos(theta))

        self.ax_3D_vis.plot_surface(x, y, z, color = 'blue', alpha = 0.3)
        self.ax_3D_vis.set_box_aspect([1, 1, 1])

    def _build_animation(self, frames: int = 150) -> animation.FuncAnimation:
        """ initialises Earth surface and builds the FuncAnimation object """
        
        self.earth()
        self.ani = animation.FuncAnimation(
            fig = self.fig,
            func = self.update,
            init_func = self.init_ani,
            frames = frames,
            interval = 50,
            blit = False,
        )

        plt.tight_layout()
        return self.ani

    def animation(self) -> None:
        """ displays animation """
        
        self._build_animation()
        plt.show()

    def save_anim(self, filename: str = "windshear_stabilisation.gif", frames: int = 150, fps: int = 20, dpi: int = 120) -> None:
        """ saves the animation as GIF """
        
        ani = self._build_animation(frames = frames)
        ani.save(
            filename,
            writer = "pillow",
            fps = fps, 
            dpi = dpi
        )

        plt.close(self.fig)
    