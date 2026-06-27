from utils import Position

class Map:
    def __init__(self, filepath: str):
        self.grid = []
        self.width = 0
        self.height = 0
        self.robot_starts = {}
        self.goals = {}
        self.congestion_map = {}
        self._load(filepath)

    def _load(self, filepath):
        with open(filepath, 'r') as f:
            lines = [line.rstrip('\n') for line in f if line.strip()]
        self.height = len(lines)
        self.width = len(lines[0]) if self.height > 0 else 0

        for y, line in enumerate(lines):
            row = []
            for x, ch in enumerate(line):
                if ch.isupper() and ch != 'G':
                    self.robot_starts[ch] = Position(x, y)
                    row.append('.')
                elif ch.islower():
                    robot_id = ch.upper()
                    self.goals[robot_id] = Position(x, y)
                    row.append(ch)
                elif ch == 'G':
                    row.append('G')
                else:
                    row.append(ch)
            self.grid.append(row)

        for y in range(self.height):
            for x in range(self.width):
                pos = Position(x, y)
                if self.is_free(pos):
                    self.congestion_map[pos] = 0.0

        for robot_id in self.robot_starts:
            if robot_id not in self.goals:
                raise ValueError(f"Robot {robot_id} has no goal marker (lowercase '{robot_id.lower()}')")

    def is_free(self, pos: Position) -> bool:
        if not (0 <= pos.x < self.width and 0 <= pos.y < self.height):
            return False
        cell = self.grid[pos.y][pos.x]
        return cell != '#'

    def get_neighbors(self, pos: Position, agent_id: str = None):
        neighbors = []
        for dx, dy in [(0,1), (1,0), (0,-1), (-1,0)]:
            new_x = pos.x + dx
            new_y = pos.y + dy
            new_pos = Position(new_x, new_y)
            if not self.is_free(new_pos):
                continue
            # Check if this cell is a goal for a different robot
            cell = self.grid[new_y][new_x]
            if agent_id is not None and cell.islower():
                goal_robot = cell.upper()
                if goal_robot != agent_id:
                    # This is another robot's goal – block it
                    continue
            neighbors.append(new_pos)
        return neighbors

    def get_congestion(self, pos: Position) -> float:
        return self.congestion_map.get(pos, 0.0)

    def update_congestion(self, segment_data):
        for pos, delay in segment_data:
            old = self.congestion_map.get(pos, 0.0)
            self.congestion_map[pos] = 0.7 * old + 0.3 * delay

    def display(self, agents):
        disp = [list(row) for row in self.grid]
        for agent in agents:
            pos = agent.current_pos
            if self.is_free(pos):
                disp[pos.y][pos.x] = agent.agent_id
        for robot_id, goal_pos in self.goals.items():
            if not any(a.current_pos == goal_pos for a in agents):
                disp[goal_pos.y][goal_pos.x] = robot_id.lower()
        for row in disp:
            print(''.join(row))