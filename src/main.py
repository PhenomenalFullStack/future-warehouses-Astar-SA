import sys
from map import Map
from agent import Agent
from simulation import Simulation

def main():
    if len(sys.argv) < 2:
        print("Usage: python main.py <map_file>")
        sys.exit(1)
    map_file = sys.argv[1]
    warehouse = Map(map_file)

    agents = []
    for robot_id, start_pos in warehouse.robot_starts.items():
        # Get the goal for this robot from the map
        goal_pos = warehouse.goals.get(robot_id)
        if goal_pos is None:
            print(f"Error: No goal found for robot {robot_id}. Map must contain '{robot_id.lower()}'.")
            sys.exit(1)
        agents.append(Agent(robot_id, start_pos, goal_pos, warehouse))

    sim = Simulation(warehouse, agents)
    sim.run_multiple_trials(num_trials=3)

if __name__ == "__main__":
    main()