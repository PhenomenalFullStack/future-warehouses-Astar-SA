# Simple 2D position class with equality and distance.
class Position:
    def __init__(self, x: int, y: int):
        # x: column index (horizontal)
        # y: row index (vertical)
        self.x = x
        self.y = y

    def __eq__(self, other):
        # Two positions are equal if both coordinates match.
        if not isinstance(other, Position):
            return False
        return self.x == other.x and self.y == other.y

    def __hash__(self):
        # Make Position hashable so it can be used in sets/dicts.
        return hash((self.x, self.y))

    def __repr__(self):
        # String representation for debugging.
        return f"({self.x},{self.y})"

    def distance_to(self, other):
        # Manhattan distance (used for heuristic).
        return abs(self.x - other.x) + abs(self.y - other.y)