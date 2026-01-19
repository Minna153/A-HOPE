from math import cos, sin, tan, pi
from enum import Enum
import numpy as np
from shapely.geometry import Point, LinearRing
from shapely.affinity import affine_transform
import matplotlib.pyplot as plt
from typing import Callable, List
import copy

from utils.angle import rot_mat_2d
from configs import WHEEL_BASE, WIDTH, FRONT_HANG, REAR_HANG, MAX_STEER, BUBBLE_DIST, BUBBLE_R, VRX, VRY, VehicleBox, NUM_STEP, STEP_LENGTH, VALID_SPEED, VALID_STEER, COLOR_POOL

# 统一参数
WB = WHEEL_BASE  # rear to front wheel
W = WIDTH  # width of car
LF = FRONT_HANG + WHEEL_BASE  # distance from rear to vehicle front end
LB = REAR_HANG  # distance from rear to vehicle back end

class Status(Enum):
    CONTINUE = 1
    ARRIVED = 2
    COLLIDED = 3
    OUTBOUND = 4
    OUTTIME = 5

class State:
    def __init__(self, raw_state: list):
        self.loc: Point = Point(raw_state[:2])
        self.heading: float = raw_state[2]
        if len(raw_state) == 3:
            self.speed: float = 0
            self.steering: float = 0
        else:
            self.speed: float = raw_state[3]
            self.steering: float = raw_state[4]

    def create_box(self) -> LinearRing:
        cos_theta = np.cos(self.heading)
        sin_theta = np.sin(self.heading)
        mat = [cos_theta, -sin_theta, sin_theta, cos_theta, self.loc.x, self.loc.y]
        return affine_transform(VehicleBox, mat)

    def get_pos(self):
        return (self.loc.x, self.loc.y, self.heading)

class Car:
    """Car model class for simulation and projection, extended to match State interface."""
    def __init__(self, x=0.0, y=0.0, yaw=0.0, L=WB):
        self.x = x
        self.y = y
        self.yaw = yaw
        self.L = L
        self.speed = 0.0
        self.steering = 0.0

    def set_state(self, x, y, yaw):
        self.x = x
        self.y = y
        self.yaw = yaw

    def step(self, distance, steer):
        self.x, self.y, self.yaw = move(self.x, self.y, self.yaw, distance, steer, self.L)
        self.speed = distance  # approximate
        self.steering = steer
        return self.x, self.y, self.yaw

    def get_state(self):
        return self.x, self.y, self.yaw

    def create_box(self) -> LinearRing:
        cos_theta = np.cos(self.yaw)
        sin_theta = np.sin(self.yaw)
        mat = [cos_theta, -sin_theta, sin_theta, cos_theta, self.x, self.y]
        return affine_transform(VehicleBox, mat)

    def get_pos(self):
        return (self.x, self.y, self.yaw)

# Alias for compatibility
Vehicle = Car


def check_car_collision(x_list, y_list, yaw_list, ox, oy, kd_tree):
    for i_x, i_y, i_yaw in zip(x_list, y_list, yaw_list):
        cx = i_x + BUBBLE_DIST * cos(i_yaw)
        cy = i_y + BUBBLE_DIST * sin(i_yaw)

        ids = kd_tree.query_ball_point([cx, cy], BUBBLE_R)

        if not ids:
            continue

        if not rectangle_check(i_x, i_y, i_yaw,
                               [ox[i] for i in ids], [oy[i] for i in ids]):
            return False  # collision

    return True  # no collision


def rectangle_check(x, y, yaw, ox, oy):
    # transform obstacles to base link frame
    rot = rot_mat_2d(yaw)
    for iox, ioy in zip(ox, oy):
        tx = iox - x
        ty = ioy - y
        converted_xy = np.stack([tx, ty]).T @ rot
        rx, ry = converted_xy[0], converted_xy[1]

        if not (rx > LF or rx < -LB or ry > W / 2.0 or ry < -W / 2.0):
            return False  # collision

    return True  # no collision


def plot_arrow(x, y, yaw, length=1.0, width=0.5, fc="r", ec="k"):
    """Plot arrow."""
    if not isinstance(x, float):
        for (i_x, i_y, i_yaw) in zip(x, y, yaw):
            plot_arrow(i_x, i_y, i_yaw)
    else:
        plt.arrow(x, y, length * cos(yaw), length * sin(yaw),
                  fc=fc, ec=ec, head_width=width, head_length=width, alpha=0.4)


def plot_car(x, y, yaw):
    car_color = '-k'
    c, s = cos(yaw), sin(yaw)
    rot = rot_mat_2d(-yaw)
    car_outline_x, car_outline_y = [], []
    for rx, ry in zip(VRX, VRY):
        converted_xy = np.stack([rx, ry]).T @ rot
        car_outline_x.append(converted_xy[0]+x)
        car_outline_y.append(converted_xy[1]+y)

    arrow_x, arrow_y, arrow_yaw = c * 1.5 + x, s * 1.5 + y, yaw
    plot_arrow(arrow_x, arrow_y, arrow_yaw)

    plt.plot(car_outline_x, car_outline_y, car_color)


def pi_2_pi(angle):
    return (angle + pi) % (2 * pi) - pi


def move(x, y, yaw, distance, steer, L=WB):
    x += distance * cos(yaw)
    y += distance * sin(yaw)
    yaw = pi_2_pi(yaw + distance * tan(steer) / L)  # distance/2

    return x, y, yaw


def main():
    x, y, yaw = 0., 0., 1.
    plt.axis('equal')
    plot_car(x, y, yaw)
    plt.show()


class KSModel(object):
    """Update the state of a vehicle by the Kinematic Single-Track Model.

    Kinematic Single-Track Model use the vehicle's current speed, heading, location, 
    acceleration, and velocity of steering angle as input. Then it returns the estimation of 
    speed, heading, steering angle and location after a small time step.

    Use the center of vehicle's rear wheels as the origin of local coordinate system.

    Assume the vehicle is front-wheel-only drive.
    """
    def __init__(
        self, 
        wheel_base: float,
        step_len: float,
        n_step: int,
        speed_range: list,
        angle_range: list
    ):
        self.wheel_base = wheel_base
        self.step_len = step_len
        self.n_step = n_step
        self.speed_range = speed_range
        self.angle_range = angle_range
        self.mini_iter = 20


    def step(self, state: State, action: list, step_time: int = NUM_STEP) -> State:
        """Update the state of a vehicle with the motion model from car.py.
        Ensures physical consistency with Hybrid A* planner.

        Args:
            state (State): current vehicle state.
            action (list): [steer, speed].
            step_time (int): number of simulation steps.
        """
        new_state = copy.deepcopy(state)
        x, y = new_state.loc.x, new_state.loc.y
        heading = new_state.heading
        steer, speed = action
        
        # Clip control inputs
        steer = np.clip(steer, *self.angle_range)
        speed = np.clip(speed, *self.speed_range)
        
        distance = speed * self.step_len
        
        for _ in range(step_time):
            x += distance * np.cos(heading)
            y += distance * np.sin(heading)
            heading += distance * np.tan(steer) / self.wheel_base
            
        # Normalize heading to [-pi, pi]
        heading = (heading + np.pi) % (2 * np.pi) - np.pi
            
        new_state.loc = Point(x, y)
        new_state.heading = heading
        new_state.speed = speed
        new_state.steering = steer
        return new_state



class Vehicle:
    """_summary_
    """
    def __init__(
        self,
        wheel_base: float = WHEEL_BASE,
        step_len: float = STEP_LENGTH,
        n_step: int = NUM_STEP,
        speed_range: list = VALID_SPEED, 
        angle_range: list = VALID_STEER
    ) -> None:

        self.initial_state: list = None
        self.state: State = None
        self.box: LinearRing = None
        self.trajectory: List[State] = []
        self.kinetic_model: Callable = \
            KSModel(wheel_base, step_len, n_step, speed_range, angle_range)
        self.color = COLOR_POOL[0]
        self.v_max = None
        self.v_min = None

    def reset(self, initial_state: State):
        """
        Args:
            init_pos (list): [x0, y0, theta0]
        """
        self.initial_state = initial_state
        self.state = self.initial_state
        # self.color = random.sample(COLOR_POOL, 1)[0]
        self.v_max = self.initial_state.speed
        self.v_min = self.initial_state.speed
        self.box = self.state.create_box()
        self.trajectory.clear()
        self.trajectory.append(self.state)
        self.tmp_trajectory = self.trajectory.copy()

    def step(self, action: np.ndarray, step_time: int=NUM_STEP):
        """
        Args:
            action (list): [steer, speed]
        """
        prev_info = copy.deepcopy((self.state, self.box, self.v_max, self.v_min))
        self.state = self.kinetic_model.step(self.state, action, step_time)
        self.box = self.state.create_box()
        self.trajectory.append(self.state)
        self.tmp_trajectory.append(self.state)
        self.v_max = self.state.speed if self.state.speed > self.v_max else self.v_max
        self.v_min = self.state.speed if self.state.speed < self.v_min else self.v_min
        return prev_info

    def retreat(self, prev_info):
        '''
        Retreat the vehicle state from previous one.

        Args:
            prev_info (tuple): (state, box, v_max, v_min)
        '''
        self.state, self.box, self.v_max, self.v_min = prev_info
        self.trajectory.pop(-1)


if __name__ == '__main__':
    main()
