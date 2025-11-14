# AI Usage: We ask AI based on our code for OthelloEnv.py and MCTS to generate a self-play file 
# Usage: Gemini 2.5 Pro, Prompt: Based on our code for othelloEnv2.py and MCTStwo.py, generate a self-play training loop that can be stored 
# Output: This code file
# Modification: Modified the hyper parameters like iterations, episodes etc 

import time
import random
import os
from OthelloEnv2 import OthelloEnv, OthelloState, OthelloBoardAction
from MCTStwo import MonteCarloTree
# --- STEP 1: Import your new heuristic function ---
from heuristics import aggregate_heuristic

# --- CONFIGURATION ---
NUM_EPISODES = 10000
MAX_TRAINING_TIME_SECONDS = 7200
ITERS_PER_MOVE_TRAINING = 100
# The 'depth' parameter now controls how deep the simulation goes before using the heuristic.
# A depth of 0 means the heuristic is applied immediately to the expanded node.
# A larger depth means a short simulation is run first. Let's keep it high for now.
SIMULATION_DEPTH = 0
# --- CHECKPOINT CONFIGURATION ---
CHECKPOINT_FOLDER = "mcts_heuristic_final"  # Use a new folder for the new agent
CHECKPOINT_INTERVAL = 25
FINAL_MODEL_FILENAME = "mcts_agent_final_heuristic.pkl"

# --- EVALUATION CONFIG ---
NUM_EVAL_GAMES = 30
ITERS_PER_MOVE_EVAL = 500


class HeuristicWrapper:
    def __init__(self, environment, heuristic_func):
        self.env = environment
        self.heuristic = heuristic_func

    def __call__(self, state, player):
        return self.heuristic(state, player, self.env)


def self_play_episode(mcts_agent: MonteCarloTree, environment: OthelloEnv):
    """Plays one full game of self-play, updating the MCTS tree."""
    state = environment.new_state()
    game_move_count = 0
    
    while not environment.is_terminal(state):
        # Pass the simulation depth to the move selection
        action = mcts_agent.move(state, n_iters=ITERS_PER_MOVE_TRAINING, depth=SIMULATION_DEPTH)
        
        if action is None:
            environment._change_player(state)
            continue
            
        state, _ = environment.step(state, action)
        game_move_count += 1
        
    winner = environment.decide_win(state)
    return winner, game_move_count

def run_training():
    """
    Main training loop for the MCTS agent.

    This function initializes an MCTS agent with a heuristic, runs self-play
    episodes for a specified duration or number of games, saves periodic
    checkpoints to avoid data loss, and saves the final trained agent.
    
    It specifically uses the MCTS agent's custom `.save()` method to prevent
    the RecursionError that occurs when pickling objects with circular references.

    Returns:
        MonteCarloTree: The fully trained MCTS agent object.
    """
    print("--- Starting MCTS Self-Play Training (with Aggregate Heuristic) ---")

    os.makedirs(CHECKPOINT_FOLDER, exist_ok=True)
    print(f"Checkpoints will be saved in the '{CHECKPOINT_FOLDER}/' directory.")

    environment = OthelloEnv()
    
    heuristic_for_mcts = HeuristicWrapper(environment, aggregate_heuristic)
    mcts_agent = MonteCarloTree(environment=environment, heuristic=heuristic_for_mcts)
    start_time = time.time()
    
    for episode in range(NUM_EPISODES):
        elapsed_time = time.time() - start_time
        if elapsed_time > MAX_TRAINING_TIME_SECONDS:
            print(f"\nTraining time limit of {MAX_TRAINING_TIME_SECONDS}s reached. Stopping training.")
            break

        print(f"Episode {episode + 1}/{NUM_EPISODES}... ", end="", flush=True)
        
        winner, moves = self_play_episode(mcts_agent, environment)
        
        print(f"Winner: {winner}, Moves: {moves}, Tree size: {len(mcts_agent.nodes)} nodes, Time: {elapsed_time:.1f}s")

        if (episode + 1) % CHECKPOINT_INTERVAL == 0:
            checkpoint_filename = f"mcts_agent_ep{episode + 1}.pkl"
            checkpoint_path = os.path.join(CHECKPOINT_FOLDER, checkpoint_filename)
            print(f"  -> Saving checkpoint...")

            mcts_agent.save(checkpoint_path)

    print("\n--- Training Complete ---")
    final_tree_size = len(mcts_agent.nodes)
    print(f"Final MCTS tree size: {final_tree_size} nodes.")
    
    final_model_path = os.path.join(CHECKPOINT_FOLDER, FINAL_MODEL_FILENAME)
    print(f"Saving final trained agent to {final_model_path}...")

    mcts_agent.save(final_model_path)
    
    return mcts_agent

def random_player_move(state: OthelloState, environment: OthelloEnv):
    """A player that chooses a random valid move."""
    legal_actions = environment.get_actions(state)
    return random.choice(legal_actions) if legal_actions else None

def evaluate_agent(trained_agent: MonteCarloTree, environment: OthelloEnv):
    """Evaluates the trained agent against a random player."""
    print("\n--- Evaluating Trained Agent vs. Random Player ---")
    
    results = {'wins': 0, 'losses': 0, 'draws': 0}
    mcts_move_func = lambda s: trained_agent.move(s, n_iters=ITERS_PER_MOVE_EVAL, depth=SIMULATION_DEPTH)
    random_move_func = lambda s: random_player_move(s, environment)
    
    for i in range(NUM_EVAL_GAMES):
        if i % 2 == 0:
            print(f"Game {i + 1}/{NUM_EVAL_GAMES}: MCTS as Player 1 (Black)")
            winner = play_game(environment, mcts_move_func, random_move_func)
            if winner == '1': results['wins'] += 1
            elif winner == '2': results['losses'] += 1
            else: results['draws'] += 1
        else:
            print(f"Game {i + 1}/{NUM_EVAL_GAMES}: MCTS as Player 2 (White)")
            winner = play_game(environment, random_move_func, mcts_move_func)
            if winner == '2': results['wins'] += 1
            elif winner == '1': results['losses'] += 1
            else: results['draws'] += 1
            
    win_rate = (results['wins'] / NUM_EVAL_GAMES) * 100
    print("\n--- Evaluation Complete ---")
    print(f"Results for MCTS agent ({ITERS_PER_MOVE_EVAL} iters/move):")
    print(f"  Wins:   {results['wins']}")
    print(f"  Losses: {results['losses']}")
    print(f"  Draws:  {results['draws']}")
    print(f"  Win Rate vs Random: {win_rate:.2f}%")
    
def play_game(environment, player1_func, player2_func):
    """Helper function to play a single game between two functions."""
    state = environment.new_state()
    while not environment.is_terminal(state):
        action = player1_func(state) if state.next_player == '1' else player2_func(state)
        if action is None:
            environment._change_player(state)
            continue
        state, _ = environment.step(state, action)
    return environment.decide_win(state)

if __name__ == "__main__":
    trained_mcts_agent = run_training()
    evaluate_agent(trained_mcts_agent, trained_mcts_agent.environment)