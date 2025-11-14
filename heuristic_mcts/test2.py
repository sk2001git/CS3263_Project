# Usage: ChatGPT 5, Prompt: Can u generate us a file to evaluate a trained version of our MCTS agent versus random and alphabeta
# Output: This code file, edited for iterations and number of games 

import os
import random
import time
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from itertools import combinations

# Import all our agents and environment
from OthelloEnv2 import OthelloEnv, OthelloState
from MCTStwo import MonteCarloTree
from agent2 import AlphaBetaAgent
from heuristics import aggregate_heuristic

# --- BENCHMARK CONFIGURATION ---

# Directory to save results and plots
RESULTS_DIR = "benchmark_results"
if not os.path.exists(RESULTS_DIR):
    os.makedirs(RESULTS_DIR)

# Number of games to play for each head-to-head matchup
NUM_GAMES_PER_MATCHUP = 30

# Directory where trained MCTS models are stored
CHECKPOINT_FOLDER = "mcts_heuristic_final"

# --- AGENT DEFINITIONS ---
# This section will now be handled inside the main execution block
# to allow for pre-loading of the shared MCTS model.

class HeuristicWrapper:
    def __init__(self, environment, heuristic_func):
        self.env = environment
        self.heuristic = heuristic_func
    
    def __call__(self, state, player):
        return self.heuristic(state, player, self.env)

# Helper function MCTS_loader is no longer needed, as we will load the model directly.

# --- HELPER FUNCTIONS ---

def play_game(environment: OthelloEnv, p1_func: callable, p2_func: callable):
    """Plays a single game between two agents and returns the winner."""
    state = environment.new_state()
    while not environment.is_terminal(state):
        move_func = p1_func if state.next_player == '1' else p2_func
        action = move_func(state)
        if action is None:
            # If a player has no moves, their turn is skipped
            state.next_player = '2' if state.next_player == '1' else '1'
            # Check if the other player also has no moves (end of game)
            if not environment.get_actions(state):
                break
            continue
        state, _ = environment.step(state, action)
    return environment.decide_win(state)

def run_matchup(env, agent1_name, agent1_func, agent2_name, agent2_func):
    """Runs a full matchup (NUM_GAMES) between two agents, alternating sides."""
    print(f"\n--- Matchup: {agent1_name} vs {agent2_name} ---")
    results = {'p1_wins': 0, 'p2_wins': 0, 'draws': 0}
    
    for i in range(NUM_GAMES_PER_MATCHUP):
        print(f"  Game {i + 1}/{NUM_GAMES_PER_MATCHUP}...", end='\r')
        
        # Alternate who plays first
        if i % 2 == 0:
            winner = play_game(env, agent1_func, agent2_func)
            if winner == '1': results['p1_wins'] += 1
            elif winner == '2': results['p2_wins'] += 1
            else: results['draws'] += 1
        else:
            winner = play_game(env, agent2_func, agent1_func)
            if winner == '2': results['p1_wins'] += 1
            elif winner == '1': results['p2_wins'] += 1
            else: results['draws'] += 1
    
    print(f"  Result: {agent1_name} {results['p1_wins']} - {results['p2_wins']} {agent2_name} (Draws: {results['draws']})")
    return {
        'agent1': agent1_name, 'agent2': agent2_name,
        'agent1_wins': results['p1_wins'], 'agent2_wins': results['p2_wins'],
        'draws': results['draws']
    }

# --- PLOTTING FUNCTIONS ---
# (No changes needed in plotting functions, keeping them as they were)
def plot_win_rate_heatmap(df, filename):
    """Generates a heatmap of head-to-head win rates."""
    agents = sorted(list(pd.concat([df['agent1'], df['agent2']]).unique()))
    win_matrix = pd.DataFrame(index=agents, columns=agents, dtype=float)

    for index, row in df.iterrows():
        total_games = row['agent1_wins'] + row['agent2_wins'] + row['draws']
        if total_games == 0: continue
        
        win_rate1 = (row['agent1_wins'] + 0.5 * row['draws']) / total_games * 100
        win_rate2 = (row['agent2_wins'] + 0.5 * row['draws']) / total_games * 100
        
        win_matrix.loc[row['agent1'], row['agent2']] = win_rate1
        win_matrix.loc[row['agent2'], row['agent1']] = win_rate2
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(win_matrix, annot=True, fmt=".1f", cmap="coolwarm", linewidths=.5, cbar_kws={'label': 'Win Rate (%)'})
    plt.title(f'Head-to-Head Win Rates ({NUM_GAMES_PER_MATCHUP} games per matchup)')
    plt.xlabel('Opponent')
    plt.ylabel('Player')
    plt.savefig(filename, bbox_inches='tight')
    print(f"Heatmap saved to {filename}")
    plt.close()

def plot_training_progress(env, filename):
    """Evaluates checkpoints to plot a 'learning curve'."""
    print("\n--- Evaluating Checkpoints for Training Progress ---")
    checkpoints = sorted([f for f in os.listdir(CHECKPOINT_FOLDER) if f.startswith('mcts_agent_ep') and f.endswith('.pkl')])
    
    if not checkpoints:
        print("No checkpoints found. Skipping training progress plot.")
        return

    progress_data = []
    # Note: "AlphaBeta-D3" was not defined. Using D2, or you can add a D3 agent.
    opponent_agent = AlphaBetaAgent(env, aggregate_heuristic, max_depth=2)
    opponent_func = opponent_agent.move

    for cp_file in checkpoints:
        episode = int(cp_file.replace('mcts_agent_ep', '').replace('.pkl', ''))
        print(f"  Evaluating checkpoint from episode {episode}...")
        
        cp_path = os.path.join(CHECKPOINT_FOLDER, cp_file)
        heuristic = HeuristicWrapper(env, aggregate_heuristic)
        agent = MonteCarloTree.load(cp_path, env, heuristic)
        mcts_func = lambda state: agent.move(state, n_iters=150, depth=0)
        
        wins = 0
        num_eval_games = 10
        for i in range(num_eval_games):
            winner = play_game(env, mcts_func, opponent_func) if i % 2 == 0 else play_game(env, opponent_func, mcts_func)
            mcts_won = (winner == '1' and i % 2 == 0) or (winner == '2' and i % 2 != 0)
            if mcts_won: wins += 1
        
        win_rate = (wins / num_eval_games) * 100
        progress_data.append({'episode': episode, 'win_rate': win_rate})

    df = pd.DataFrame(progress_data)
    plt.figure(figsize=(10, 6))
    plt.plot(df['episode'], df['win_rate'], marker='o', linestyle='-', color='b')
    plt.title('MCTS Training Progress vs. AlphaBeta-D2')
    plt.xlabel('Training Episode')
    plt.ylabel('Win Rate (%)')
    plt.grid(True)
    plt.ylim(0, 100)
    plt.savefig(filename, bbox_inches='tight')
    print(f"Training progress plot saved to {filename}")
    plt.close()

# --- MAIN EXECUTION BLOCK ---
if __name__ == "__main__":
    main_start_time = time.time()
    
    # 1. Setup Environment and Agents (Eager Loading)
    env = OthelloEnv()
    
    print("--- Initializing Agents ---")
    
    # Load the shared MCTS model from disk ONCE
    model_name = "mcts_agent_ep450.pkl"
    model_path = os.path.join(CHECKPOINT_FOLDER, model_name)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"MCTS model not found at {model_path}. Please train the agent first.")
    
    print(f"Loading shared MCTS model from {model_path}...")
    heuristic = HeuristicWrapper(env, aggregate_heuristic)
    shared_mcts_agent = MonteCarloTree.load(model_path, env, heuristic)
    print("MCTS model loaded successfully.")

    # Create a dictionary of the actual, ready-to-use move functions
    agent_move_functions = {
        "Random": lambda s: random.choice(env.get_actions(s) or [None]),
        "AlphaBeta-D3": AlphaBetaAgent(env, aggregate_heuristic, max_depth=3).move,
        "MCTS-i25d3": lambda state: shared_mcts_agent.move(state, n_iters=25, depth=3),
        "MCTS-i25d5": lambda state: shared_mcts_agent.move(state, n_iters=25, depth=5),
        "MCTS-i25d10": lambda state: shared_mcts_agent.move(state, n_iters=25, depth=10),
        "MCTS-i50d3": lambda state: shared_mcts_agent.move(state, n_iters=50, depth=3),
        "MCTS-i50d5": lambda state: shared_mcts_agent.move(state, n_iters=50, depth=5),
        "MCTS-i50d10": lambda state: shared_mcts_agent.move(state, n_iters=50, depth=10),
    }

    agent_names = list(agent_move_functions.keys())
    matchups = list(combinations(agent_names, 2))
    all_results = []

    # 2. Run Round-Robin Tournament
    print("\n--- Starting Agent Benchmark Tournament ---")
    for agent1_name, agent2_name in matchups:
        agent1_func = agent_move_functions[agent1_name]
        agent2_func = agent_move_functions[agent2_name]
        
        result = run_matchup(env, agent1_name, agent1_func, agent2_name, agent2_func)
        all_results.append(result)

    # 3. Process and Save Results
    results_df = pd.DataFrame(all_results)
    csv_path = os.path.join(RESULTS_DIR, "benchmark_results.csv")
    results_df.to_csv(csv_path, index=False)
    print(f"\nBenchmark results saved to {csv_path}")

    # 4. Generate and Save Plots
    plot_win_rate_heatmap(results_df, os.path.join(RESULTS_DIR, "win_rate_heatmap.png"))
    plot_training_progress(env, os.path.join(RESULTS_DIR, "training_progress.png"))

    print(f"\n--- Benchmark Complete. Total time: {time.time() - main_start_time:.2f} seconds ---")