# simulation.py
from collision_detector import CollisionDetector

# This module defines the Simulation class that runs the main loop of the simulation, 
# managing the agents, their movements, and interactions with the map and learning module.
class Simulation:
    def __init__(self, map_obj, agents):
        self.map = map_obj
        self.agents = agents
        self.step_count = 0

    # run a single trip of the simulation, with optional recording of the history of agent positions at each step.
    def run_single_trip(self, trial_number, max_steps=1000, record_history=False):
        use_sa = (trial_number > 1)
        if use_sa:
            if trial_number == 2:
                temp = 200.0
            else:
                temp = max(10.0, 100.0 / (trial_number - 1))
            for agent in self.agents:
                agent.use_sa = True
                agent.sa_solver.cooling_rate = 0.98
                agent.sa_solver.reset_temperature(new_initial_temp=temp)
                print(f"Agent {agent.agent_id}: SA temperature set to {temp:.1f} for trial {trial_number}")
        else:
            for agent in self.agents:
                agent.use_sa = False
                print(f"Agent {agent.agent_id}: SA disabled for trial 1 (pure A*)")

        active_agents = self.agents.copy()
        for agent in active_agents:
            if not agent.find_path():
                print(f"Agent {agent.agent_id} cannot find path. Exiting.")
                return (False, None) if record_history else False

        agent_delays = {agent: {} for agent in active_agents}
        history = [] if record_history else None
        if record_history:
            init_pos = {agent.agent_id: (agent.current_pos.x, agent.current_pos.y) for agent in active_agents}
            history.append(init_pos)

        while self.step_count < max_steps and active_agents:
            self.step_count += 1
            print(f"\n========== Step {self.step_count} ==========")
            self.map.display(active_agents)

            # Keep track of agents that have moved in this step
            moved_agents = set()
            current_occupied = {agent.current_pos for agent in active_agents}
            some_moved = True
            step_delays = {}  
            while some_moved: # loop until no more agents can move (to resolve conflicts in order of who has the longest remaining path)
                some_moved = False
                candidates = []
                for agent in active_agents:
                    if agent in moved_agents:
                        continue
                    nxt = agent.get_next_position()
                    if nxt is None:
                        continue
                    candidates.append((agent, nxt))
                candidates.sort(key=lambda x: len(x[0].path.waypoints) - x[0]._path_index)
                for agent, target in candidates: # try to move the agent with the longest remaining path first
                    if target not in current_occupied:
                        # Move this agent
                        agent.move_to(target)
                        moved_agents.add(agent)
                        current_occupied.discard(agent.current_pos) 
                        old_pos = agent.current_pos 
                        some_moved = True
                        break 
                if not some_moved:
                    break
                current_occupied = {agent.current_pos for agent in active_agents if agent not in moved_agents}
                current_occupied = {agent.current_pos for agent in active_agents}
            for agent in active_agents: # if an agent couldn't move, we consider it a delay and add to the cost model
                if agent not in moved_agents:
                    nxt = agent.get_next_position()
                    if nxt is not None:  
                        delay = 2.0
                        pos = agent.current_pos
                        agent_delays[agent][pos] = agent_delays[agent].get(pos, 0) + delay
                        print(f"Agent {agent.agent_id} waits at ({pos.y},{pos.x}) because blocked (+{delay})")

            agents_to_remove = []
            for agent in active_agents:
                if agent.current_pos == agent.goal_pos:
                    delays_list = [(pos, d) for pos, d in agent_delays[agent].items()]
                    congestion_obs = dict(agent_delays[agent])
                    agent.record_trip(self.step_count * 0.1, delays_list, congestion_obs)
                    print(f"Agent {agent.agent_id} recorded trip with delays at {list(congestion_obs.keys())}")
                    agents_to_remove.append(agent)

            for agent in agents_to_remove: # remove agents that reached the goal
                active_agents.remove(agent)

            positions_after = [agent.current_pos for agent in active_agents]
            if len(positions_after) != len(set(positions_after)):
                print("ERROR: Collision detected after moves! Stopping simulation.")
                return (False, history) if record_history else False

            # Record history
            if record_history:
                step_pos = {agent.agent_id: (agent.current_pos.x, agent.current_pos.y) for agent in active_agents}
                history.append(step_pos)

            if not active_agents:
                print("\n*** All agents reached the goal. ***")
                return (True, history) if record_history else True

            if not moved_agents:
                print("Deadlock - no agent could move.")
                break

        return (False, history) if record_history else False

    # run multiple trials of the simulation, resetting agents and optionally using simulated annealing for path refinement in later trials.
    def run_multiple_trials(self, num_trials=4):
        for trial in range(1, num_trials+1):
            print(f"\n{'='*40}\nTRIAL {trial}\n{'='*40}")
            self.step_count = 0
            for agent in self.agents:
                agent.reset_position()
            success = self.run_single_trip(trial)
            if not success:
                print(f"Trial {trial} failed.")
                break
            print(f"Trial {trial} completed in {self.step_count} steps.\n")