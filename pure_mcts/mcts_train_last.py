# AI Usage: We ask AI based on our code for OthelloEnv.py and MCTS to generate a self-play file 
# Usage: Gemini 2.5 Pro, Prompt: Based on our code for othelloEnv.py and MCTS, generate a self-play training loop that can be stored 
# Output: This code file
# Modification: Modified the hyper parameters like iterations, episodes etc 

import time
import random
import os
import pickle
import math
import pandas as pd 
import re 
from MCTSLAST import MonteCarloTree
from OthelloEnv import OthelloEnv, OthelloState, OthelloBoardAction

# --- CONFIGURATION ---
NUM_EPISODES = 3000             
MAX_TRAINING_TIME_SECONDS = 14000  
ITERS_PER_MOVE_TRAINING = 40     

# --- CHECKPOINT & LOGGING CONFIGURATION ---
CHECKPOINT_FOLDER = "mcts_pure_rollout_analysis"
CHECKPOINT_INTERVAL = 50          
FINAL_MODEL_FILENAME = "mcts_agent_pure_rollout_final.pkl"

# --- EVALUATION & ANALYSIS CONFIG ---
NUM_EVAL_GAMES = 10               # Games per evaluation (lower for faster periodic checks)
ITERS_PER_MOVE_EVAL = 50        # "Thinking time" during evaluation
EVALUATION_INTERVAL = 50          # Run an evaluation every 25 episodes
EVAL_LOG_FILE = os.path.join(CHECKPOINT_FOLDER, "evaluation_log.csv")


def save_tree_statistics_to_csv(agent: MonteCarloTree, filepath: str):
    """
    Extracts statistics from the MCTS tree and saves them to a CSV file.
    The DataFrame includes the state, player to move, wins, visits, and win rate.
    """
    print(f"  -> Saving tree statistics to {filepath}...")
    records = []
    for state, node in agent.nodes.items():
        if node.n_visited > 0:
            records.append({
                # Using the hash makes the state identifiable in a CSV
                'state_hash': hash(state),
                'player_to_move': state.next_player,
                'wins': node.wins,
                'visits': node.n_visited,
                'win_rate': node.wins / node.n_visited
            })
    
    if not records:
        print("     (No statistics to save yet)")
        return

    df = pd.DataFrame(records)
    # Sort by the most visited states for easier analysis
    df_sorted = df.sort_values(by='visits', ascending=False)
    df_sorted.to_csv(filepath, index=False)
    print(f"     ... saved {len(df_sorted)} states.")


def self_play_episode(mcts_agent: MonteCarloTree, environment: OthelloEnv):
    """Plays one full game of self-play, updating the MCTS tree."""
    state = environment.new_state()
    game_move_count = 0
    
    while not environment.is_terminal(state):
        action = mcts_agent.move(state, n_iters=ITERS_PER_MOVE_TRAINING)
        
        if action is None:
            environment._change_player(state)
            continue
            
        state, _ = environment.step(state, action)
        game_move_count += 1
        
    winner = environment.decide_win(state)
    return winner, game_move_count
def get_episode_from_filename(filename: str) -> int:
    """Extracts the episode number from a checkpoint filename (e.g., 'mcts_agent_ep50.pkl' -> 50)."""
    if not filename: return 0
    # Use regular expression to find numbers after 'ep'
    match = re.search(r'ep(\d+)', filename)
    if match:
        return int(match.group(1))
    return 0

def run_training(resume_from_checkpoint: str = None):
    """Main training loop that can resume from a checkpoint."""
    
    # 1. SETUP
    os.makedirs(CHECKPOINT_FOLDER, exist_ok=True)
    print(f"Checkpoints and analysis will be saved in '{CHECKPOINT_FOLDER}/'")
    environment = OthelloEnv()
    start_episode = 0

    # 2. INITIALIZATION OR RESUMING
    if resume_from_checkpoint and os.path.exists(resume_from_checkpoint):
        print(f"--- Resuming training from checkpoint: {resume_from_checkpoint} ---")
        mcts_agent = MonteCarloTree.load(resume_from_checkpoint, environment)
        # Extract the last completed episode number to start from the next one
        start_episode = get_episode_from_filename(os.path.basename(resume_from_checkpoint))
        print(f"Agent loaded. Tree size: {len(mcts_agent.nodes)} nodes. Resuming from episode {start_episode + 1}.")
    else:
        print("--- Starting new training session ---")
        mcts_agent = MonteCarloTree(environment=environment)
        print("Initialized a fresh MCTS agent.")
    
    start_time = time.time()
    
    # 3. MODIFIED TRAINING LOOP
    # The loop now starts from 'start_episode' instead of 0.
    for episode in range(start_episode, NUM_EPISODES):
        elapsed_time = time.time() - start_time
        if elapsed_time > MAX_TRAINING_TIME_SECONDS:
            print(f"\nTraining time limit of {MAX_TRAINING_TIME_SECONDS}s reached. Stopping.")
            break

        print(f"Episode {episode + 1}/{NUM_EPISODES}... ", end="", flush=True)
        
        winner, moves = self_play_episode(mcts_agent, environment)
        
        print(f"Winner: {winner}, Moves: {moves}, Tree size: {len(mcts_agent.nodes)} nodes, Time: {elapsed_time:.1f}s")

        # 4. PERIODIC SAVING (logic remains the same)
        if (episode + 1) % EVALUATION_INTERVAL == 0:
            print("\n--- Running Periodic Evaluation and Saving ---")
            eval_stats = evaluate_agent(mcts_agent, environment, is_periodic=True)
            log_header = not os.path.exists(EVAL_LOG_FILE)
            with open(EVAL_LOG_FILE, 'a') as f:
                if log_header: f.write("Episode,ElapsedTime,TreeSize,TotalWins,TotalLosses,TotalDraws,WinRate,WinsAsBlack,LossesAsBlack,DrawsAsBlack,WinsAsWhite,LossesAsWhite,DrawsAsWhite\n")
                win_rate = (eval_stats['total_wins'] / NUM_EVAL_GAMES) * 100
                f.write(f"{episode + 1},{elapsed_time:.1f},{len(mcts_agent.nodes)},{eval_stats['total_wins']},{eval_stats['total_losses']},{eval_stats['total_draws']},{win_rate:.2f},{eval_stats['p1_wins']},{eval_stats['p1_losses']},{eval_stats['p1_draws']},{eval_stats['p2_wins']},{eval_stats['p2_losses']},{eval_stats['p2_draws']}\n")
            print(f"  -> Evaluation results logged to {EVAL_LOG_FILE}")
            stats_filepath = os.path.join(CHECKPOINT_FOLDER, f"tree_stats_ep{episode + 1}.csv")
            save_tree_statistics_to_csv(mcts_agent, stats_filepath)
            if (episode + 1) % CHECKPOINT_INTERVAL == 0:
                checkpoint_path = os.path.join(CHECKPOINT_FOLDER, f"mcts_agent_ep{episode + 1}.pkl")
                print(f"  -> Saving agent checkpoint...")
                mcts_agent.save(checkpoint_path)
            print("-" * 20)

    # 5. FINAL SAVE
    print("\n--- Training Complete ---")
    final_model_path = os.path.join(CHECKPOINT_FOLDER, FINAL_MODEL_FILENAME)
    print(f"Saving final trained agent to {final_model_path}...")
    mcts_agent.save(final_model_path)
    
    return mcts_agent


def evaluate_agent(agent: MonteCarloTree, environment: OthelloEnv, is_periodic: bool = False):
    """Evaluates the agent against a random player with detailed statistics."""
    header = f"Evaluating Agent vs. Random Player ({NUM_EVAL_GAMES} games)"
    if not is_periodic:
        print(f"\n--- {header} ---")
    
    stats = {
        'p1_wins': 0, 'p1_losses': 0, 'p1_draws': 0,
        'p2_wins': 0, 'p2_losses': 0, 'p2_draws': 0
    }
    
    for i in range(NUM_EVAL_GAMES):
        state = environment.new_state()
        agent_player = '1' if i % 2 == 0 else '2' # Alternate starting player

        while not environment.is_terminal(state):
            if state.next_player == agent_player:
                action = agent.move(state, n_iters=ITERS_PER_MOVE_EVAL)
            else:
                legal_actions = environment.get_actions(state)
                action = random.choice(legal_actions) if legal_actions else None

            if action is None:
                environment._change_player(state)
            else:
                state, _ = environment.step(state, action)
        
        winner = environment.decide_win(state)
        
        if agent_player == '1':
            if winner == '1': stats['p1_wins'] += 1
            elif winner == '2': stats['p1_losses'] += 1
            else: stats['p1_draws'] += 1
        else: # Agent was player 2
            if winner == '2': stats['p2_wins'] += 1
            elif winner == '1': stats['p2_losses'] += 1
            else: stats['p2_draws'] += 1

    stats['total_wins'] = stats['p1_wins'] + stats['p2_wins']
    stats['total_losses'] = stats['p1_losses'] + stats['p2_losses']
    stats['total_draws'] = stats['p1_draws'] + stats['p2_draws']
    
    win_rate = (stats['total_wins'] / NUM_EVAL_GAMES) * 100
    
    # Only print detailed results for final evaluations to keep logs clean
    if not is_periodic:
        print("\n--- Evaluation Complete ---")
        print(f"Results for MCTS agent ({ITERS_PER_MOVE_EVAL} iters/move):")
        print(f"  Overall Win Rate: {win_rate:.2f}%")
        print(f"  Total Wins: {stats['total_wins']}, Losses: {stats['total_losses']}, Draws: {stats['total_draws']}")
        print(f"  As Black (P1): {stats['p1_wins']}W - {stats['p1_losses']}L - {stats['p1_draws']}D")
        print(f"  As White (P2): {stats['p2_wins']}W - {stats['p2_losses']}L - {stats['p2_draws']}D")
    
    return stats
if __name__ == "__main__":
    env = OthelloEnv()
    
    # --- DEFINE CHECKPOINT TO RESUME FROM ---
    # Set this to the specific file you want to load.
    # Set to None to start a fresh training run from episode 1.
    resume_checkpoint_path = os.path.join(CHECKPOINT_FOLDER, "mcts_agent_ep500.pkl")

    # Only evaluate the 'untrained' agent if we are not resuming a checkpoint
    if not resume_checkpoint_path or not os.path.exists(resume_checkpoint_path):
        print("=" * 50)
        print("No valid checkpoint found. Evaluating UNTRAINED agent to establish a baseline...")
        untrained_agent = MonteCarloTree(environment=env)
        evaluate_agent(untrained_agent, env)
        print("=" * 50)
        # Set path to None to ensure a fresh start
        resume_checkpoint_path = None

    # --- Step 2: Run the training process ---
    # Pass the checkpoint path to the training function.
    # It will either load the agent or create a new one.
    trained_agent = run_training(resume_from_checkpoint=resume_checkpoint_path)
    
    # --- Step 3: Evaluate the newly trained agent ---
    print("=" * 50)
    print("Evaluating the FINAL TRAINED agent...")
    evaluate_agent(trained_agent, env)
    print("=" * 50)