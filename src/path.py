# path.py
# Represents a sequence of positions (waypoints) and its total cost.

from utils import Position

class Path:
    def __init__(self, waypoints=None):
        # waypoints: list of Position objects in order from start to goal.
        self.waypoints = waypoints if waypoints is not None else []
        self.cost = 0.0

    def add_waypoint(self, pos: Position):
        self.waypoints.append(pos)

    def get_length(self):
        return len(self.waypoints)

    def to_list(self):
        return self.waypoints.copy()

    def set_cost(self, cost):
        self.cost = cost

    def get_cost(self):
        return self.cost

    def __repr__(self):
        return f"Path({self.waypoints}, cost={self.cost})"