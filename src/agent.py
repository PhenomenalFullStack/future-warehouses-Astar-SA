import heapq
from utils import Position
from path import Path
from simulated_annealing import SimulatedAnnealingSolver
from learning_module import LearningModule, TripData

# 
class Agent:
    def __init__(self, agent_id: str, start_pos: Position, goal_pos: Position, map_obj):
        self.agent_id = agent_id
        self.start_pos = start_pos
        self.current_pos = start_pos
        self.goal_pos = goal_pos
        self.map = map_obj
        self.path = None
        self._path_index = 0
        self.sa_solver = SimulatedAnnealingSolver(initial_temp=100.0, cooling_rate=0.95, min_temp=0.1)
        self.learning = LearningModule(map_obj)
        self.use_sa = True

    # heuristic function for A* (Manhattan distance)
    def heuristic(self, a: Position, b: Position) -> int:
        return a.distance_to(b) # how far the goal is from the current position, ignoring obstacles

    # A* pathfinding to find an initial path from start to goal, ignoring congestion
    def a_star(self) -> Path | None:
        open_set = [] # priority queue of nodes waiting to be explored, sorted by lowest cost
        counter = 0 # two nodes have the same f-score
        heapq.heappush(open_set, (0, counter, self.start_pos)) # start with the initial position in the open set
        came_from = {} # to reconstruct the path after reaching the goal
        g_score = {self.start_pos: 0} # cost from start to this node
        f_score = {self.start_pos: self.heuristic(self.start_pos, self.goal_pos)} # estimated total cost from start to goal through this node

        # always pick the node with the lowest f-score to explore next
        while open_set:
            current = heapq.heappop(open_set)[2]
            
            # goal check and path reconstruction
            if current == self.goal_pos:
                path = []
                while current in came_from: # walk backwards
                    path.append(current)
                    current = came_from[current]
                path.append(self.start_pos)
                path.reverse()  # flip to get start
                
                # each step must be exactly 1
                for i in range(len(path)-1):
                    if path[i].distance_to(path[i+1]) != 1:
                        print(f"ERROR: A* produced invalid step {path[i]} -> {path[i+1]}")
                        return None # reject the path if there's
                return Path(path)

            # we get neighbors of the current position, taking into account any blocking by other agents
            for neighbor in self.map.get_neighbors(current, self.agent_id):
                tentative_g = g_score[current] + 1
                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g # save its cheapest known cost
                    f = tentative_g + self.heuristic(neighbor, self.goal_pos) # f = real cost + estimated remainder
                    counter += 1
                    heapq.heappush(open_set, (f, counter, neighbor))
        return None

    # refine the initial path using simulated annealing, guided by the cost model from the learning module
    def refine_with_sa(self, initial_path: Path) -> Path:
        print(f"Agent {self.agent_id}: refining path (SA temp={self.sa_solver.temp:.2f}), initial cost = {self.learning.get_cost(initial_path):.2f}")
        self.sa_solver.set_initial_path(initial_path, self.agent_id)   # add agent_id
        def cost_func(p):
            return self.learning.get_cost(p)
        refined = self.sa_solver.run(self.map, cost_func, max_iterations=500)
        if refined:
            print(f"Agent {self.agent_id}: refined cost = {self.learning.get_cost(refined):.2f}")
        else:
            print(f"Agent {self.agent_id}: SA did not improve path, keeping original")
            refined = initial_path
        return refined

    # find a path from start to goal, using A* 
    def find_path(self) -> bool:
        initial = self.a_star()
        if initial is None:
            print(f"Agent {self.agent_id}: No A* path found")
            return False
        if self.use_sa:
            self.path = self.refine_with_sa(initial)
        else:
            self.path = initial
            print(f"Agent {self.agent_id}: using pure A* path (no SA)")
        self._path_index = 1
        waypoints_str = [f"({p.y},{p.x})" for p in self.path.waypoints]
        print(f"Agent {self.agent_id} final path: {' → '.join(waypoints_str)}")
        return True

    # get the next position in the path that the agent should move to
    def get_next_position(self):
        if self.path is None or self._path_index >= len(self.path.waypoints):
            return None
        return self.path.waypoints[self._path_index]

    # move the agent to the next position in the path, and update the path index.
    def move_to(self, new_pos: Position):
        old = self.current_pos
        self.current_pos = new_pos
        self._path_index += 1
        print(f"Agent {self.agent_id} moved from ({old.y},{old.x}) to ({new_pos.y},{new_pos.x})")
        if self.current_pos == self.goal_pos:
            print(f"Agent {self.agent_id} reached goal at ({new_pos.y},{new_pos.x})")

    # record the trip data (time taken, delays, congestion observed) to the learning module for future path refinement.
    def record_trip(self, time_taken: float, delays: list, congestion_obs: dict):
        trip = TripData(self.path, time_taken, delays, congestion_obs)
        self.learning.record_trip(trip)

    # reset the agent's position and path to start a new trip.
    def reset_position(self):
        self.current_pos = self.start_pos
        self._path_index = 0
        self.path = None

    # if the agent experiences a collision, it can trigger a replan with simulated annealing 
    # to find an alternative path that may avoid the congestion.
    def replan_due_to_collision(self):
        print(f"Agent {self.agent_id}: replanning due to collision")
        self.sa_solver.temp = max(self.sa_solver.temp, 80.0)
        self.find_path()