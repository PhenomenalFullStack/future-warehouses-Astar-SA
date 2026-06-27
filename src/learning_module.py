from utils import Position
from path import Path

# This module defines a LearningModule that agents can use 
# to learn from their experiences and update a cost model of the environment.
class TripData:
    def __init__(self, path: Path, time_taken: float, delays: list, congestion_obs: dict):
        self.path = path
        self.time_taken = time_taken
        self.delays = delays
        self.congestion_observed = congestion_obs

# This module observes the congestion and delays experienced by agents during their trips, 
# and updates a cost model that the agents can use to refine their paths.
class LearningModule:
    def __init__(self, map_obj):
        self.map = map_obj
        self.trip_history = []
        self.cost_model = {}
        for y in range(map_obj.height):
            for x in range(map_obj.width):
                pos = Position(x, y)
                if map_obj.is_free(pos):
                    self.cost_model[pos] = 0.0

    # record the trip data (time taken, delays, congestion observed).
    def record_trip(self, trip: TripData):
        self.trip_history.append(trip)
        self._update_cost_model(trip)

    # update the cost model based on the congestion observed during the trip.
    def _update_cost_model(self, trip: TripData):
        # Add full delay as penalty (no decay, because waiting is costly)
        for pos, delay in trip.congestion_observed.items():
            self.cost_model[pos] = self.cost_model.get(pos, 0.0) + delay
        self.map.update_congestion(trip.congestion_observed.items())

    # get the estimated cost of a path based on the current cost model.
    def get_cost(self, path: Path) -> float:
        total = 0.0
        waypoints = path.waypoints
        for i in range(len(waypoints)-1):
            step_cost = 1.0
            penalty = self.cost_model.get(waypoints[i+1], 0.0)
            total += step_cost + penalty
        path.set_cost(total)
        return total