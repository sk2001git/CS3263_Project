# Usage: ChatGPT 5, Prompt: Can u generate us a file to evaluate a trained version of our MCTS agent versus random and alphabeta
# Output: This code file, edited for iterations and number of games 
import os
import random
import time
import numpy as np
import matplotlib.pyplot as plt
from OthelloEnv import OthelloEnv, OthelloState 
from MCTSLAST import MonteCarloTree
from alpha_beta_agent import AlphaBetaAgent
from heuristics import aggregate_heuristic

# --- CONFIGURATION ---
NUM_GAMES = 30                  
MCTS_ITERS_EVAL = 100           # Search depth for the Alpha-Beta agent

# Path to the trained model from your training script
TRAINED_MODEL_FOLDER = "mcts_pure_rollout_analysis"
TRAINED_MODEL_FILENAME = "mcts_agent_pure_rollout_final.pkl"
TRAINED_MODEL_PATH = os.path.join(TRAINED_MODEL_FOLDER, TRAINED_MODEL_FILENAME)


def play_game(player1, player2, env, p1_name="P1", p2_name="P2"):
    """
    Plays a single game of Othello between two agents.
    Agents can be MCTS, AlphaBeta, or the string "random".
    Returns the winner ('1', '2', or 'draw').
    """
    state = env.new_state()
    agents = {'1': player1, '2': player2}

    while not env.is_terminal(state):
        current_player_id = state.next_player
        current_agent = agents[current_player_id]
        
        action = None
        if isinstance(current_agent, MonteCarloTree):
            action = current_agent.move(state, n_iters=MCTS_ITERS_EVAL)
        elif isinstance(current_agent, AlphaBetaAgent):
            action = current_agent.move(state)
        elif current_agent == "random":
            legal_actions = env.get_actions(state)
            action = random.choice(legal_actions) if legal_actions else None
        
        if action is None:
            # If no legal moves, the turn is passed to the other player
            env._change_player(state)
        else:
            state, _ = env.step(state, action)
            
    return env.decide_win(state)


def run_evaluation(main_agent, opponent, env, num_games, main_agent_name, opponent_name):
    """
    Runs a series of games between two agents, alternating who goes first.
    Returns a dictionary with win/loss/draw statistics for the main_agent.
    """
    print(f"\n--- Evaluating {main_agent_name} vs. {opponent_name} ({num_games} games) ---")
    
    stats = {'wins': 0, 'losses': 0, 'draws': 0}
    start_time = time.time()

    for i in range(num_games):
        # Alternate who starts the game for a fair evaluation
        if i % 2 == 0:
            # Main agent is Player 1 (Black)
            winner = play_game(main_agent, opponent, env)
            if winner == '1':
                stats['wins'] += 1
            elif winner == '2':
                stats['losses'] += 1
            else:
                stats['draws'] += 1
        else:
            # Main agent is Player 2 (White)
            winner = play_game(opponent, main_agent, env)
            if winner == '2':
                stats['wins'] += 1
            elif winner == '1':
                stats['losses'] += 1
            else:
                stats['draws'] += 1
        
        print(f"  Game {i + 1}/{num_games} complete. Current Score: {stats['wins']}W - {stats['losses']}L - {stats['draws']}D", end='\r')

    elapsed_time = time.time() - start_time
    print(f"\nEvaluation finished in {elapsed_time:.2f} seconds.")
    print(f"Final Score: {stats['wins']} Wins, {stats['losses']} Losses, {stats['draws']} Draws")
    return stats


# --- MODIFICATION 1: Add a 'save_path' argument to the function ---
def plot_results(results_dict, agent_name_title, save_path=None):
    """
    Generates, displays, and optionally saves a bar chart of the evaluation results.
    """
    opponents = list(results_dict.keys())
    wins = [res['wins'] for res in results_dict.values()]
    losses = [res['losses'] for res in results_dict.values()]
    draws = [res['draws'] for res in results_dict.values()]

    x = np.arange(len(opponents))  # the label locations
    width = 0.25  # the width of the bars

    fig, ax = plt.subplots(figsize=(10, 6))
    rects1 = ax.bar(x - width, wins, width, label='Wins', color='green')
    rects2 = ax.bar(x, losses, width, label='Losses', color='red')
    rects3 = ax.bar(x + width, draws, width, label='Draws', color='gray')

    # Add some text for labels, title and custom x-axis tick labels, etc.
    ax.set_ylabel('Number of Games')
    ax.set_title(f'Performance of {agent_name_title} over {NUM_GAMES} Games')
    ax.set_xticks(x)
    ax.set_xticklabels(opponents)
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.7)

    def autolabel(rects):
        """Attach a text label above each bar in *rects*, displaying its height."""
        for rect in rects:
            height = rect.get_height()
            if height > 0: # Only label non-zero bars
                ax.annotate('{}'.format(height),
                            xy=(rect.get_x() + rect.get_width() / 2, height),
                            xytext=(0, 3),  # 3 points vertical offset
                            textcoords="offset points",
                            ha='center', va='bottom')

    autolabel(rects1)
    autolabel(rects2)
    autolabel(rects3)

    fig.tight_layout()

    # --- MODIFICATION 2: Add this block to save the figure if a path is provided ---
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
        print(f"Plot saved successfully to {save_path}")

    plt.show()


if __name__ == "__main__":
    # 1. Initialize Environment
    env = OthelloEnv()

    # 2. Load / Create Agents
    print("--- Initializing Agents ---")
    
    # Untrained MCTS Agent
    untrained_mcts_agent = MonteCarloTree(environment=env)
    print("-> Untrained MCTS agent created.")

    # Trained MCTS Agent
    try:
        trained_mcts_agent = MonteCarloTree.load(TRAINED_MODEL_PATH, env)
        print(f"-> Trained MCTS agent loaded successfully from {TRAINED_MODEL_PATH}")
        print(f"   (Tree size: {len(trained_mcts_agent.nodes)} nodes)")
    except FileNotFoundError:
        print(f"ERROR: Trained model not found at {TRAINED_MODEL_PATH}")
        print("Please ensure the training script has been run and the final model exists.")
        exit()

    # Alpha-Beta Agent
    # IMPORTANT: Ensure AlphaBetaAgent uses the same OthelloEnv class.
    alpha_beta_agent = AlphaBetaAgent(
        environment=env, 
        heuristic_func=aggregate_heuristic, 
        max_depth=ALPHA_BETA_DEPTH
    )
    print(f"-> Alpha-Beta agent created (Depth: {ALPHA_BETA_DEPTH}).")

    # Random Agent (represented by the string "random")
    random_agent = "random"
    print("-> Random agent is ready.")
    
    # 3. Run Evaluations
    
    # --- Trained Agent Evaluation ---
    trained_results = {}
    trained_results["Random Agent"] = run_evaluation(
        trained_mcts_agent, random_agent, env, NUM_GAMES, "Trained MCTS", "Random"
    )
    trained_results["Alpha-Beta Agent"] = run_evaluation(
        trained_mcts_agent, alpha_beta_agent, env, NUM_GAMES, "Trained MCTS", "Alpha-Beta"
    )

    # --- Untrained Agent Evaluation ---
    untrained_results = {}
    untrained_results["Random Agent"] = run_evaluation(
        untrained_mcts_agent, random_agent, env, NUM_GAMES, "Untrained MCTS", "Random"
    )
    untrained_results["Alpha-Beta Agent"] = run_evaluation(
        untrained_mcts_agent, alpha_beta_agent, env, NUM_GAMES, "Untrained MCTS", "Alpha-Beta"
    )

    # 4. Plot the results
    print("\n--- Generating and Saving Plots ---")
    
    # --- MODIFICATION 3: Pass the desired filenames when calling the function ---
    plot_results(
        trained_results, 
        f"Trained MCTS Agent ({MCTS_ITERS_EVAL} iters/move)",
        save_path="trained_mcts_performance.png"  # Filename for the first plot
    )
    plot_results(
        untrained_results, 
        f"Untrained MCTS Agent ({MCTS_ITERS_EVAL} iters/move)",
        save_path="untrained_mcts_performance.png" # Filename for the second plot
    )