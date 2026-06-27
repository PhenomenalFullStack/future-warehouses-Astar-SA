import tkinter as tk
from tkinter import ttk, messagebox
from tkinter import font as tkfont
import os
from map import Map
from agent import Agent
from simulation import Simulation
import matplotlib.pyplot as plt
import numpy as np
from io import StringIO
import contextlib

class WarehouseVisualiser:
    def __init__(self, root):
        self.root = root
        self.root.title("Warehouse Robot Simulation: A* vs A*+Simulated Annealing")
        self.root.geometry("1300x800")
        self.root.configure(bg='#f0f0f0')
        self.trial1_waiting_times = []   # total waiting time per agent (trial 1)
        self.trial2_waiting_times = []   # total waiting time per agent (trial 2)

        # Colour scheme
        self.colors = {
            'primary': '#FF8C00',      # orange
            'primary_dark': '#CC7000',
            'bg': '#f5f5f5',
            'frame_bg': '#ffffff',
            'text_bg': '#2c3e50',
            'text_fg': '#ecf0f1',
            'canvas_bg': '#fdfaf6'
        }

        self.title_font = tkfont.Font(family='Helvetica', size=16, weight='bold')
        self.button_font = tkfont.Font(family='Helvetica', size=10, weight='bold')
        self.status_font = tkfont.Font(family='Consolas', size=9)

        self.warehouse = None
        self.agents = []
        self.simulation = None
        self.trial1_steps = None
        self.trial2_steps = None
        self.trial1_path_lengths = []   # list of path lengths per agent
        self.trial2_path_lengths = []   # list of path lengths per agent
        self.trial1_history = None
        self.trial2_history = None
        self.current_history = None
        self.step_index = 0
        self.agent_colours = {}   # agent_id -> hex colour string
        self.cost_model = None    # learned congestion after trial 2

        self.create_widgets()

    def create_widgets(self):
        main_frame = tk.Frame(self.root, bg=self.colors['bg'])
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        header = tk.Label(main_frame, text="Warehouse Robot Simulation", font=self.title_font,
                          bg=self.colors['primary'], fg='white', pady=10)
        header.pack(fill=tk.X, pady=(0,10))

        selection_frame = tk.Frame(main_frame, bg=self.colors['frame_bg'], relief=tk.RIDGE, bd=2)
        selection_frame.pack(fill=tk.X, pady=5)

        tk.Label(selection_frame, text="Select Map File:", font=('Helvetica', 10), bg=self.colors['frame_bg']).pack(side=tk.LEFT, padx=10, pady=5)
        self.map_var = tk.StringVar()
        map_files = self.get_map_files()
        if map_files:
            self.map_var.set(map_files[0])
        self.map_menu = ttk.Combobox(selection_frame, textvariable=self.map_var, values=map_files, state='readonly', width=30)
        self.map_menu.pack(side=tk.LEFT, padx=5)
        self.load_btn = tk.Button(selection_frame, text="Load Map", command=self.load_map,
                                  bg=self.colors['primary'], fg='white', font=self.button_font,
                                  activebackground=self.colors['primary_dark'], activeforeground='white',
                                  relief=tk.RAISED, bd=2, padx=10, pady=2)
        self.load_btn.pack(side=tk.LEFT, padx=10)

        control_frame = tk.Frame(main_frame, bg=self.colors['frame_bg'], relief=tk.RIDGE, bd=2)
        control_frame.pack(fill=tk.X, pady=5)

        self.run_trial1_btn = tk.Button(control_frame, text="Run Trial 1 (A* only)", command=self.run_trial1,
                                        bg=self.colors['primary'], fg='white', font=self.button_font,
                                        state=tk.DISABLED, padx=10, pady=2)
        self.run_trial1_btn.pack(side=tk.LEFT, padx=5, pady=5)

        self.run_trial2_btn = tk.Button(control_frame, text="Run Trial 2 (A*+SA)", command=self.run_trial2,
                                        bg=self.colors['primary'], fg='white', font=self.button_font,
                                        state=tk.DISABLED, padx=10, pady=2)
        self.run_trial2_btn.pack(side=tk.LEFT, padx=5, pady=5)

        self.next_step_btn = tk.Button(control_frame, text="Next Step (Y)", command=self.next_step,
                                       bg=self.colors['primary'], fg='white', font=self.button_font,
                                       state=tk.DISABLED, padx=10, pady=2)
        self.next_step_btn.pack(side=tk.LEFT, padx=5, pady=5)

        self.root.bind('y', lambda e: self.next_step())
        self.root.bind('Y', lambda e: self.next_step())

        canvas_container = tk.Frame(main_frame, bg=self.colors['canvas_bg'], relief=tk.SUNKEN, bd=2)
        canvas_container.pack(fill=tk.BOTH, expand=True, pady=5)
        self.canvas = tk.Canvas(canvas_container, bg=self.colors['canvas_bg'], highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=2, pady=2)

        status_frame = tk.Frame(main_frame, bg=self.colors['frame_bg'])
        status_frame.pack(fill=tk.X, pady=5)
        tk.Label(status_frame, text="Simulation Output:", font=('Helvetica', 10), bg=self.colors['frame_bg']).pack(anchor='w')
        text_frame = tk.Frame(status_frame, bg=self.colors['text_bg'])
        text_frame.pack(fill=tk.X)
        scrollbar = tk.Scrollbar(text_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.status_text = tk.Text(text_frame, height=12, state=tk.DISABLED, wrap=tk.WORD,
                                   bg=self.colors['text_bg'], fg=self.colors['text_fg'],
                                   font=self.status_font, yscrollcommand=scrollbar.set)
        self.status_text.pack(side=tk.LEFT, fill=tk.X, expand=True)
        scrollbar.config(command=self.status_text.yview)

        # Buttons for additional plots
        plot_frame = tk.Frame(main_frame, bg=self.colors['bg'])
        plot_frame.pack(pady=5)

        self.plot_btn = tk.Button(plot_frame, text="Show Performance Plot", command=self.show_plot,
                                  bg=self.colors['primary'], fg='white', font=self.button_font,
                                  padx=15, pady=3)
        self.plot_btn.pack(side=tk.LEFT, padx=5)

        self.agent_perf_btn = tk.Button(plot_frame, text="Show Agent Performance", command=self.show_agent_performance,
                                        bg=self.colors['primary'], fg='white', font=self.button_font,
                                        padx=15, pady=3, state=tk.DISABLED)
        self.agent_perf_btn.pack(side=tk.LEFT, padx=5)

    def get_map_files(self):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(script_dir)
        maps_dir = os.path.join(project_root, "maps")
        if not os.path.exists(maps_dir):
            maps_dir = os.path.join(script_dir, "maps")
        if not os.path.exists(maps_dir):
            os.makedirs(maps_dir)
            sample = """##################################
#...A...B........................#
#..###.#######...................#
#..###....C......................#
#..###.######.###................#
#..##a...c.......................#
#....#b#.........................#
#....#...........................#
#................................#
#................................#
#................................#
##################################"""
            with open(os.path.join(maps_dir, "sample.txt"), 'w') as f:
                f.write(sample)
        return [f for f in os.listdir(maps_dir) if f.endswith('.txt')]

    def load_map(self):
        map_name = self.map_var.get()
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(script_dir)
        maps_dir = os.path.join(project_root, "maps")
        if not os.path.exists(maps_dir):
            maps_dir = os.path.join(script_dir, "maps")
        filepath = os.path.join(maps_dir, map_name)
        self.warehouse = Map(filepath)
        self.agents = []
        for robot_id, start_pos in self.warehouse.robot_starts.items():
            goal_pos = self.warehouse.goals.get(robot_id)
            if goal_pos is None:
                messagebox.showerror("Error", f"No goal for robot {robot_id} (missing '{robot_id.lower()}')")
                return
            self.agents.append(Agent(robot_id, start_pos, goal_pos, self.warehouse))
        self.simulation = Simulation(self.warehouse, self.agents)

        agent_colour_list = [
            '#e6194b', '#3cb44b', '#4363d8', '#f58231', '#911eb4',
            '#46f0f0', '#f032e6', '#bcf60c', '#fabebe', '#008080',
            '#e6beff', '#9a6324', '#fffac8', '#800000', '#aaffc3'
        ]
        self.agent_colours = {}
        for idx, agent in enumerate(self.agents):
            self.agent_colours[agent.agent_id] = agent_colour_list[idx % len(agent_colour_list)]

        # Reset stored data
        self.trial1_steps = None
        self.trial2_steps = None
        self.trial1_path_lengths = []
        self.trial2_path_lengths = []
        self.cost_model = None
        self.agent_perf_btn.config(state=tk.DISABLED)

        self.run_trial1_btn.config(state=tk.NORMAL)
        self.run_trial2_btn.config(state=tk.NORMAL)
        self.update_status("Map loaded. Click 'Run Trial 1' to start.\n")

    def run_trial1(self):
        self.run_trial(trial=1, use_sa=False)

    def run_trial2(self):
        self.run_trial(trial=2, use_sa=True)

    def run_trial(self, trial, use_sa):
        for agent in self.agents:
            agent.reset_position()
            agent.use_sa = use_sa

        f = StringIO()
        with contextlib.redirect_stdout(f):
            self.simulation.step_count = 0
            success, history = self.simulation.run_single_trip(trial_number=trial, record_history=True)
        output = f.getvalue()
        self.update_status(output)

        if not success:
            self.update_status(f"Trial {trial} failed.\n")
            return

        # Compute path lengths and waiting times for each agent
        path_lengths = []
        waiting_times = []
        for agent in self.agents:
            # Path length = number of moves (steps) = len(waypoints) - 1
            path_len = len(agent.path.waypoints) - 1
            path_lengths.append(path_len)
            # Waiting time: sum of delays from the last trip
            if agent.learning.trip_history:
                last_trip = agent.learning.trip_history[-1]
                total_delay = sum(delay for _, delay in last_trip.delays)
            else:
                total_delay = 0.0
            waiting_times.append(total_delay)

        if trial == 1:
            self.trial1_history = history
            self.trial1_steps = self.simulation.step_count
            self.trial1_path_lengths = path_lengths
            self.trial1_waiting_times = waiting_times
            self.update_status(f"Trial 1 (A* only) completed in {self.trial1_steps} steps.\n")
            if self.trial2_steps is not None:
                self.agent_perf_btn.config(state=tk.NORMAL)
        else:
            self.trial2_history = history
            self.trial2_steps = self.simulation.step_count
            self.trial2_path_lengths = path_lengths
            self.trial2_waiting_times = waiting_times
            # Store cost model from first agent's learning module (for possible later use)
            if self.agents:
                self.cost_model = self.agents[0].learning.cost_model.copy()
            self.update_status(f"Trial 2 (A*+SA) completed in {self.trial2_steps} steps.\n")
            if self.trial1_steps is not None:
                self.agent_perf_btn.config(state=tk.NORMAL)

        self.current_history = history
        self.start_replay()

    def start_replay(self):
        if self.current_history is None or len(self.current_history) == 0:
            return
        init_pos = self.current_history[0]
        for agent in self.agents:
            if agent.agent_id in init_pos:
                x, y = init_pos[agent.agent_id]
                agent.current_pos.x = x
                agent.current_pos.y = y
        self.step_index = 0
        self.draw_map()
        self.update_status("Replay ready. Press Y for next step.\n")
        self.next_step_btn.config(state=tk.NORMAL)

    def draw_map(self):
        self.canvas.delete("all")
        if self.warehouse is None:
            return
        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()
        if canvas_width <= 1 or canvas_height <= 1:
            cell_w = 30
            cell_h = 30
        else:
            cell_w = max(20, canvas_width // self.warehouse.width)
            cell_h = max(20, canvas_height // self.warehouse.height)

        colours = {
            '#': '#555555',
            '.': '#f0f0f0',
            'lower': '#aaccff',
        }
        for y in range(self.warehouse.height):
            for x in range(self.warehouse.width):
                ch = self.warehouse.grid[y][x]
                if ch == '#':
                    fill = colours['#']
                elif ch == '.':
                    fill = colours['.']
                elif ch.islower():
                    fill = colours['lower']
                else:
                    fill = '#dddddd'
                x1 = x * cell_w
                y1 = y * cell_h
                x2 = x1 + cell_w
                y2 = y1 + cell_h
                self.canvas.create_rectangle(x1, y1, x2, y2, fill=fill, outline="#888888", width=1)
                if ch != '.' and ch != '#':
                    self.canvas.create_text((x1+x2)//2, (y1+y2)//2, text=ch, font=("Arial", max(8, cell_w//3)))

        if self.current_history is not None and self.step_index < len(self.current_history):
            step_agents = self.current_history[self.step_index]
            coord_to_agents = {}
            for agent_id, (x, y) in step_agents.items():
                coord = (x, y)
                if coord not in coord_to_agents:
                    coord_to_agents[coord] = []
                coord_to_agents[coord].append(agent_id)

            for (x, y), agent_ids in coord_to_agents.items():
                colour = self.agent_colours.get(agent_ids[0], '#ff0000')
                x1 = x * cell_w
                y1 = y * cell_h
                x2 = x1 + cell_w
                y2 = y1 + cell_h
                self.canvas.create_oval(x1+3, y1+3, x2-3, y2-3, fill=colour, outline='#555555', width=2)
                if len(agent_ids) == 1:
                    self.canvas.create_text((x1+x2)//2, (y1+y2)//2, text=agent_ids[0],
                                            font=("Arial", max(10, cell_w//2), "bold"), fill='white')
                else:
                    text = ",".join(agent_ids)
                    self.canvas.create_text((x1+x2)//2, (y1+y2)//2, text=text,
                                            font=("Arial", max(8, cell_w//3), "bold"), fill='white')
                    if not hasattr(self, '_collision_warning_shown'):
                        self.update_status(f"WARNING: Agents {','.join(agent_ids)} occupy same cell at step {self.step_index}\n")
                        self._collision_warning_shown = True
        self.canvas.update()

    def next_step(self):
        if self.current_history is None:
            return
        if self.step_index + 1 >= len(self.current_history):
            self.update_status("Replay finished.\n")
            self.next_step_btn.config(state=tk.DISABLED)
            return
        self.step_index += 1
        self.draw_map()
        self.update_status(f"Step {self.step_index} of replay.\n")

    def update_status(self, msg):
        self.status_text.config(state=tk.NORMAL)
        self.status_text.insert(tk.END, msg)
        self.status_text.see(tk.END)
        self.status_text.config(state=tk.DISABLED)

    def show_plot(self):
        if self.trial1_steps is None or self.trial2_steps is None:
            messagebox.showinfo("Info", "Run both trials first.")
            return
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(["A* (Trial 1)", "A*+SA (Trial 2)"],
               [self.trial1_steps, self.trial2_steps],
               color=[self.colors['primary'], '#2c3e50'],
               edgecolor='black')
        ax.set_ylabel("Total Steps", fontsize=12)
        ax.set_title("Performance Comparison: A* vs A*+Simulated Annealing", fontsize=14, pad=20)
        for i, v in enumerate([self.trial1_steps, self.trial2_steps]):
            ax.text(i, v + 0.5, str(v), ha='center', fontsize=12)
        ax.set_facecolor('#f9f9f9')
        fig.patch.set_facecolor(self.colors['bg'])
        plt.tight_layout(pad=2.0)
        plt.show()

    def show_agent_performance(self):
        if not self.trial1_path_lengths or not self.trial2_path_lengths:
            messagebox.showinfo("Info", "Run both trials first.")
            return

        agent_ids = [agent.agent_id for agent in self.agents]
        x = np.arange(len(agent_ids))
        width = 0.35

        # Calculate total time (path steps + waiting penalties)
        total_time1 = [self.trial1_path_lengths[i] + self.trial1_waiting_times[i] for i in range(len(agent_ids))]
        total_time2 = [self.trial2_path_lengths[i] + self.trial2_waiting_times[i] for i in range(len(agent_ids))]

        fig, ax = plt.subplots(figsize=(10, 6))

        # Single subplot: Total time (steps + waiting)
        bars1 = ax.bar(x - width/2, total_time1, width, label='A* only', color=self.colors['primary'])
        bars2 = ax.bar(x + width/2, total_time2, width, label='A*+SA', color='#2c3e50')
        ax.set_ylabel('Total Time (steps + waiting penalties)', fontsize=12)
        ax.set_title('Agent Performance: Total Time Comparison (lower is better)', fontsize=14)
        ax.set_xticks(x)
        ax.set_xticklabels(agent_ids, fontsize=12)
        ax.legend(fontsize=12)

        # Add value labels on top of bars
        for bar in bars1:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.5, f'{height:.1f}', ha='center', va='bottom', fontsize=9)
        for bar in bars2:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.5, f'{height:.1f}', ha='center', va='bottom', fontsize=9)

        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    root = tk.Tk()
    app = WarehouseVisualiser(root)
    root.mainloop()