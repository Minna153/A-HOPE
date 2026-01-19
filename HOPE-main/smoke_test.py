import sys
sys.path.append("src")
import numpy as np
import torch
import matplotlib.pyplot as plt
from env.car_parking_base import CarParking
from env.env_wrapper import CarParkingWrapper
from model.agent.ppo_agent import PPOAgent as PPO
from model.agent.parking_agent import ParkingAgent, HybridAStarPlanner
from env.astar_github.car import Status

def get_obstacles_coords(env):
    ox, oy = [], []
    for obst in env.map.obstacles:
        # obst is an Area object, obst.shape is the shapely geometry
        x_pts, y_pts = obst.shape.xy
        for i in range(len(x_pts) - 1):
            dist = np.hypot(x_pts[i+1] - x_pts[i], y_pts[i+1] - y_pts[i])
            num_pts = int(dist / 0.2) + 1
            for t in np.linspace(0, 1, num_pts):
                ox.append(x_pts[i] + t * (x_pts[i+1] - x_pts[i]))
                oy.append(y_pts[i] + t * (y_pts[i+1] - y_pts[i]))
    return ox, oy

def plot_comparison(path, vehicle_trajectory, ox, oy):
    plt.figure(figsize=(12, 8))
    
    # Plot obstacles
    plt.plot(ox, oy, ".k", markersize=0.5, label="Obstacles", alpha=0.3)

    # Plot Hybrid A* Planned Path
    plt.plot(path.x_list, path.y_list, "r--", label="Hybrid A* Planned Path", alpha=0.8)
    
    # Plot Actual Vehicle Trajectory
    traj_x = [pos[0] for pos in vehicle_trajectory]
    traj_y = [pos[1] for pos in vehicle_trajectory]
    plt.plot(traj_x, traj_y, "b-", label="ParkingAgent actual Trajectory", linewidth=2)
    
    # Plot Start and Goal
    plt.plot(path.x_list[0], path.y_list[0], "go", label="Start")
    plt.plot(path.x_list[-1], path.y_list[-1], "ro", label="Goal Node")
    
    plt.legend()
    plt.grid(True)
    plt.title("Comparison: Hybrid A* vs ParkingAgent Execution")
    plt.axis("equal")
    
    output_path = "smoke_test_comparison.png"
    plt.savefig(output_path)
    print(f"Visualization saved to {output_path}")

def run_smoke_test():
    from configs import ACTOR_CONFIGS, CRITIC_CONFIGS
    print("Initializing environment...")
    raw_env = CarParking(fps=100, verbose=True, render_mode='rgb_array')
    env = CarParkingWrapper(raw_env)
    
    print("Initializing agent and planner...")
    configs = {
        "discrete": False,
        "observation_shape": env.observation_shape,
        "action_dim": env.action_space.shape[0],
        "actor_layers": ACTOR_CONFIGS,
        "critic_layers": CRITIC_CONFIGS,
    }
    rl_agent = PPO(configs)
    planner = HybridAStarPlanner(xy_resolution=0.5, yaw_resolution=np.deg2rad(10.0))
    parking_agent = ParkingAgent(rl_agent, planner)
    
    print("Resetting environment (Normal scene)...")
    obs = env.reset(None, None, 'Normal')
    
    print("Planning with Hybrid A*...")
    start_pos = [env.vehicle.state.loc.x, env.vehicle.state.loc.y, env.vehicle.state.heading]
    goal_pos = [env.map.dest.loc.x, env.map.dest.loc.y, env.map.dest.heading]
    print(f"Start: {start_pos}, Goal: {goal_pos}")
    ox, oy = get_obstacles_coords(env)
    
    path = planner.plan(start_pos, goal_pos, ox, oy)
    if path:
        print(f"Path found with {len(path.x_list)} nodes.")
        print("Hybrid A* Planned Path:")
        for i in range(len(path.x_list)):
            print(f"  Node {i}: x={path.x_list[i]:.2f}, y={path.y_list[i]:.2f}, yaw={path.yaw_list[i]:.2f}, direction={path.direction_list[i]}")
        parking_agent.set_planner_path(path)
        print(f"Generated {len(parking_agent.planner.actions)} actions from path.")
    else:
        print("Path planning failed!")
        return False

    print("Executing actions...")
    done = False
    steps = 0
    vehicle_trajectory = []  # To record actual vehicle positions
    while not done and steps < 1000:
        action, _ = parking_agent.choose_action(obs)
        vehicle_trajectory.append((env.vehicle.state.loc.x, env.vehicle.state.loc.y, env.vehicle.state.heading))
        obs, reward, done, info = env.step(action)
        steps += 1
        
        dx = env.vehicle.state.loc.x - env.map.dest.loc.x
        dy = env.vehicle.state.loc.y - env.map.dest.loc.y
        dist_to_goal = np.hypot(dx, dy)
        
        if steps % 10 == 0:  # Print more frequently
            print(f"Step {steps}, Action: steer={action[0]:.3f}, speed={action[1]:.3f}")
            print(f"  Pos: ({env.vehicle.state.loc.x:.2f}, {env.vehicle.state.loc.y:.2f}, yaw={env.vehicle.state.heading:.2f}), Dist: {dist_to_goal:.2f}, Status: {info['status']}")
            if parking_agent.executing_rs:
                remaining_actions = len(parking_agent.planner.actions)
                print(f"  Remaining planner actions: {remaining_actions}")
            else:
                print("  No planner actions remaining, using RL.")

    print(f"Smoke test finished in {steps} steps. Final status: {info['status']}")
    
    # Add visualization call
    if path:
        plot_comparison(path, vehicle_trajectory, ox, oy)

    print("Actual Vehicle Trajectory:")
    for i, (x, y, yaw) in enumerate(vehicle_trajectory):
        if i % 10 == 0:  # Print every 10 steps
            print(f"  Step {i}: x={x:.2f}, y={y:.2f}, yaw={yaw:.2f}")
    if info['status'] == Status.ARRIVED:
        print("SUCCESS: Vehicle arrived at destination!")
        return True
    else:
        print(f"FAILURE: Vehicle did not arrive. Status: {info['status']}")
        return False

if __name__ == "__main__":
    run_smoke_test()
