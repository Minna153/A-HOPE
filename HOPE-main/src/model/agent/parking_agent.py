
import numpy as np
from env.astar_github.hybrid_a_star import hybrid_a_star_planning
from env.astar_github.car import Car, move, pi_2_pi, WB
from configs import STEP_LENGTH, NUM_STEP, VALID_STEER, VALID_SPEED

class HybridAStarPlanner(object):
    """
    Planner using Hybrid A* algorithm to generate guidance paths.
    """
    def __init__(self, xy_resolution=2.0, yaw_resolution=np.deg2rad(15.0)):
        self.route = None
        self.actions = []
        self.xy_resolution = xy_resolution
        self.yaw_resolution = yaw_resolution
        self.car = Car() # Base physics car

    def reset(self):
        self.route = None
        self.actions.clear()

    def plan(self, start, goal, ox, oy):
        """
        Executes Hybrid A* planning.
        Args:
            start: [x, y, yaw]
            goal: [x, y, yaw]
            ox, oy: obstacle coordinates
        """
        self.reset()
        path = hybrid_a_star_planning(start, goal, ox, oy, self.xy_resolution, self.yaw_resolution)
        if path:
            self.route = path
            self._generate_actions()
        return path

    def _generate_actions(self):
        """Converts the planned path into a sequence of [steer, speed] actions using car.py logic."""
        if hasattr(self.route, 'steer_list') and self.route.steer_list:
            # If steer list is available directly from planner (more accurate)
             for i in range(len(self.route.x_list) - 1):
                dx = self.route.x_list[i+1] - self.route.x_list[i]
                dy = self.route.y_list[i+1] - self.route.y_list[i]
                dist = np.hypot(dx, dy)
                
                if dist < 1e-4:
                    # Skip extremely short segments to avoid division by zero or jitter
                    continue
                    
                direction = 1 if self.route.direction_list[i] else -1
                
                # The steer that reached point i+1 from i is steer_list[i+1]
                # Because in calc_next_node, x_list points are added AFTER move(steer)
                steer_physical = self.route.steer_list[i+1]
                
                # Scale parameters
                speed_normalized = (direction * dist) / (VALID_SPEED[1] * STEP_LENGTH * NUM_STEP)
                steer_normalized = steer_physical / VALID_STEER[1]
                
                # Double check clipping for safety
                steer_normalized = np.clip(steer_normalized, -1.0, 1.0)
                speed_normalized = np.clip(speed_normalized, -1.0, 1.0)
                
                self.actions.append([steer_normalized, speed_normalized])
        else:
             # Fallback to geometric calculation
            for i in range(len(self.route.x_list) - 1):
                dx = self.route.x_list[i+1] - self.route.x_list[i]
                dy = self.route.y_list[i+1] - self.route.y_list[i]
                dist = np.hypot(dx, dy)
                
                if dist < 1e-4:
                    continue
                    
                direction = 1 if self.route.direction_list[i] else -1  # Convert bool to 1 or -1
                
                # Use geometric relation consistent with car.move
                dyaw = self.route.yaw_list[i+1] - self.route.yaw_list[i]
                dyaw = pi_2_pi(dyaw)
                
                # tan(steer) = dyaw * WB / distance
                # distance = direction * dist
                steer_physical = np.arctan2(dyaw * WB, direction * dist)
                
                # Scale speed and Normalize for Wrapper
                speed_normalized = (direction * dist) / (VALID_SPEED[1] * STEP_LENGTH * NUM_STEP)
                steer_normalized = steer_physical / VALID_STEER[1]
                
                steer_normalized = np.clip(steer_normalized, -1.0, 1.0)
                speed_normalized = np.clip(speed_normalized, -1.0, 1.0)
                
                self.actions.append([steer_normalized, speed_normalized])

    def get_action(self):
        if not self.actions:
            return None
        action = self.actions.pop(0)
        return action

class RsPlanner(object):
    def __init__(self, step_ratio:float) -> None:
        self.route = None
        self.actions = []
        self.step_ratio = step_ratio

    def reset(self,):
        self.route = None
        self.actions.clear()
    
    def set_rs_path(self, rs_path):
        from configs import MAX_STEER
        action_type = {'L': MAX_STEER, 'S': 0, 'R': -MAX_STEER}
        self.route = rs_path
        step_ratio = self.step_ratio
        action_list = []
        for i in range(len(rs_path.ctypes)):
            steer = action_type[rs_path.ctypes[i]]
            step_len = rs_path.lengths[i]/step_ratio
            action_list.append([steer, step_len])

        # divide the action
        filtered_actions = []
        for action in action_list:
            action[0] *= 1
            if abs(action[1])<1 and abs(action[1])>1e-3:
                filtered_actions.append(action)
            elif action[1]>1:
                while action[1]>1:
                    filtered_actions.append([action[0], 1])
                    action[1] -= 1
                if abs(action[1])>1e-3:
                    filtered_actions.append(action)
            elif action[1]<-1:
                while action[1]<-1:
                    filtered_actions.append([action[0], -1])
                    action[1] += 1
                if abs(action[1])>1e-3:
                    filtered_actions.append(action)
        
        self.actions = filtered_actions

    def get_action(self, ):
        action = self.actions.pop(0)
        if len(self.actions) == 0 and self.route is not None:
            self.reset()
        return action

class ParkingAgent(object):
    def __init__(
        self, rl_agent, planner=None,
    ) -> None:
        self.agent = rl_agent
        self.planner = planner
        self.car = Car() # Baseline vehicle model

    def __getattr__(self, name: str):
        if name.startswith('_'):
            raise AttributeError("attempted to get missing private attribute '{}'".format(name))
        return getattr(self.agent, name)
    
    def reset(self,):
        if self.planner is not None:
            self.planner.reset()

    def set_planner_path(self, path=None, forced=False):
        if self.planner is None:
            return
        if path is not None and (forced or self.planner.route is None):
            if isinstance(self.planner, HybridAStarPlanner):
                self.planner.route = path
                self.planner._generate_actions()
            else:
                self.planner.set_rs_path(path)


    @property
    def executing_rs(self,):
        return not (self.planner is None or self.planner.route is None)
    
    def get_log_prob(self, obs, action):
        return self.agent.get_log_prob(obs, action)

    def choose_action(self, obs):
        '''
        Get the fused decision from the planner and the agent.
        The action is clipped to the range of the safe action space using action mask.

        Params:
            obs(dict): the observation of the environment

        Return:
            action(np.array): the fused decision
            (log_prob, expert_action): metadata for training
        '''
        expert_action = None
        if self.executing_rs:
            expert_action = self.planner.get_action()
            
        if expert_action is not None:
            # If planner has an action, we follow it (Expert Guidance)
            # We still need the log_prob of this action under the CURRENT policy for PPO
            log_prob = self.agent.get_log_prob(obs, expert_action)
            return expert_action, (log_prob, expert_action)
        else:
            # Regular RL exploration
            action, log_prob = self.agent.choose_action(obs)
            # Use NaN as placeholder for no expert guidance to keep tensor shapes consistent
            return action, (log_prob, np.full(self.agent.configs.action_dim, np.nan))
        
    def get_action(self, obs):
        '''
        Get the fused decision from the planner and the agent.
        '''
        expert_action = None
        if self.executing_rs:
            expert_action = self.planner.get_action()

        if expert_action is not None:
            return expert_action, (0.0, expert_action)
        else:
            return self.agent.get_action(obs), (0.0, np.full(self.agent.configs.action_dim, np.nan))
            
    def push_memory(self, experience):
        self.agent.push_memory(experience)

    def update(self,):
        return self.agent.update()
    
    def step(self, distance, steer):
        """Physical step based on car.py baseline."""
        return self.car.step(distance, steer)

    def save(self, *args, **kwargs ):
        self.agent.save(*args, **kwargs )

    def load(self, *args, **kwargs ):
        self.agent.load(*args, **kwargs)