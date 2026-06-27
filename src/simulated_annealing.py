import math
import random
import heapq # used for the priority queue in A* 
from path import Path
from utils import Position

# this module helps the agent to refine its path using simulation annealing.
# takes an existing path (likely found by a basic pathfinder) and tries to find a shorter or cheaper version of it
class SimulatedAnnealingSolver:
    
    # Set up the "temperature"
    def __init__(self, initial_temp=100.0, cooling_rate=0.95, min_temp=0.1):
        self.initial_temp = initial_temp
        self.cooling_rate = cooling_rate
        self.min_temp = min_temp
        self.temp = initial_temp
        self.current_path = None # the path being optimised
        self.agent_id = None   

    # allows multiple rounds of SA refinement across multiple trials
    def reset_temperature(self, new_initial_temp=None):
        if new_initial_temp is not None:
            self.initial_temp = new_initial_temp # update the saved starting temp
            self.temp = new_initial_temp         # reset current temp to new value
        else:
            self.temp = self.initial_temp # reset to the original starting temp

    # SA starting path and remember which agent it belongs to
    def set_initial_path(self, path: Path, agent_id: str = None):
        self.current_path = path
        self.agent_id = agent_id    # remember agent ID for goal blocking

    # A* search with random noise into the heuristic to get different paths each time
    def _randomized_astar(self, map_obj, start_pos: Position, goal_pos: Position, noise=10.0) -> Path | None:
        if self.agent_id is None:
            # Fallback: if no agent_id, use the map's default neighbour function (no blocking)
            neighbor_func = lambda pos: map_obj.get_neighbors(pos)
        else:
            neighbor_func = lambda pos: map_obj.get_neighbors(pos, self.agent_id)

        open_set = []
        counter = 0
        heapq.heappush(open_set, (0, counter, start_pos))
        came_from = {}
        g_score = {start_pos: 0}
        
        # straight-line distance to goal + random noise
        def h(pos):
            return pos.distance_to(goal_pos) + random.uniform(0, noise)
        f_score = {start_pos: h(start_pos)} # estimated total cost (g + h) for each node

        # keep exploring while there are nodes left to check
        while open_set:
            current = heapq.heappop(open_set)[2]
            if current == goal_pos:
                path = []
                while current in came_from:
                    path.append(current)
                    current = came_from[current]
                path.append(start_pos) # add the start position at the end
                path.reverse() # flip it so it goes start to goal
                
                # make sure every step is exactly 1 cell apart
                for i in range(len(path)-1):
                    if path[i].distance_to(path[i+1]) != 1:
                        return None # invalid path
                return Path(path) # valid path
            
            # check all walkable neighbours
            for neighbor in neighbor_func(current):
                tentative_g = g_score[current] + 1 # cost to reach this neighbour +1 per step
                
                # Only update if this is a cheaper way to reach the neighbour
                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f = tentative_g + h(neighbor) # f = actual cost + estimated remaining
                    counter += 1
                    heapq.heappush(open_set, (f, counter, neighbor))
        return None
    
    # generate a new "neighbour" path by running randomised A* from the same start/goal
    def generate_neighbor(self, map_obj):
        if self.current_path is None:
            return None
        start = self.current_path.waypoints[0]
        goal = self.current_path.waypoints[-1]
        
        # try up to 5 times to find a different valid path
        for _ in range(5): 
            noise = max(1.0, self.temp / 10.0) # more noise when hot = more exploration
            new_path = self._randomized_astar(map_obj, start, goal, noise=noise)
            if new_path is not None and len(new_path.waypoints) >= 2:
                
                # Accept only if the path is valid, has at least 2 waypoints, and is actually different
                if new_path.waypoints != self.current_path.waypoints:
                    return new_path
        return None

    # balance exploration vs exploitation probability
    def acceptance_probability(self, delta_cost):
        if self.temp <= 0:
            return 0.0
        return math.exp(-delta_cost / self.temp) # standard SA formula: e^(-delta_cost / T)

    # optimisation loop which runs the full Simulated Annealing process
    def run(self, map_obj, cost_function, max_iterations=500):
        if self.current_path is None:
            return None
        best_path = self.current_path  # track the best path seen so far
        best_cost = cost_function(best_path) # and its cost

        # finsing the best path by iteratively exploring neighbors and deciding whether 
        # to accept them based on cost and temperature
        for iteration in range(max_iterations):
            if self.temp < self.min_temp:
                break  # temperature too low, stop the search
            neighbor = self.generate_neighbor(map_obj) # generate a new path
            
            if neighbor is None:
                self.temp *= self.cooling_rate  # no path found, still cool down
                continue
            neighbor_cost = cost_function(neighbor) # cost of the new path based
            current_cost = cost_function(self.current_path) # cost of the current path
            
            if neighbor_cost < current_cost:
                self.current_path = neighbor  # new path is better
                if neighbor_cost < best_cost:
                    best_path = neighbor      # update best path if this is the best we've seen
                    best_cost = neighbor_cost
                    print(f"  SA iter {iteration}: BETTER path found, cost {best_cost:.2f}")
            else:
                delta = neighbor_cost - current_cost # how much worse the new path is
                prob = self.acceptance_probability(delta) # chance of accepting it anyway
                if random.random() < prob:
                    self.current_path = neighbor # accepted a worse path
                    print(f"  SA iter {iteration}: accepted worse path (delta={delta:.2f}, prob={prob:.3f})")
            self.temp *= self.cooling_rate # cool down the temperature after every iteration
        return best_path # return the best path