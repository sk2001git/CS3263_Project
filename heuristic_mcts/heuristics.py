# Disclaimer: The factors for the heuristics was referenced from 5. A. Barber, W. Pretorius, U. Qureshi, D. Kumar, 2019/2020. An Analysis of Othello AI Strategies. https://barberalec.github.io/pdf/An_Analysis_of_Othello_AI_Strategies.pdf 
# AI Usage: Gemini 2.5 Pro, We did give the AI and ask it to write us code for the heuristic based on the result 
# Usage: ChatGPT 5, Prompt: Using the relationship shown for the results for alpha-beta pruning, can you generate us a good heuristic 
# Same as pure_mcts_heuristic.py
"""
Improved Othello Heuristic Function
Based on the aggregate heuristic approach from the paper.
"""

def aggregate_heuristic(state, player, env):
    """
    Aggregate heuristic combining multiple Othello evaluation factors.
    Returns a value between -1 and 1 indicating advantage for the player.
    
    Based on weights from the paper:
    - Weight Matrix: 0.82
    - Coin Parity: 0.81
    - Mobility: 0.56
    - Stability: 0.56
    - Frontier Discs: 0.55
    - Corner Closeness: 0.39
    """
    
    # Get opponent
    opponent = '2' if player == '1' else '1'
    
    # 1. Coin Parity (weight: 0.81)
    coin_parity = calculate_coin_parity(state, player, opponent)
    
    # 2. Corner Occupancy (weight: 0.64)
    corner_occupancy = calculate_corner_occupancy(state, player, opponent)
    
    # 3. Corner Closeness (weight: 0.39) - NEGATIVE is good
    corner_closeness = calculate_corner_closeness(state, player, opponent)
    
    # 4. Mobility (weight: 0.56)
    mobility = calculate_mobility(state, player, opponent, env)
    
    # 5. Stability (weight: 0.56)
    stability = calculate_stability(state, player, opponent)
    
    # 6. Frontier Discs (weight: 0.55) - NEGATIVE is good
    frontier_discs = calculate_frontier_discs(state, player, opponent)
    
    # 7. Weight Matrix (weight: 0.82)
    weight_matrix = calculate_weight_matrix(state, player, opponent)
    
    # Aggregate with weights (normalized)
    total_weight = 0.82 + 0.81 + 0.64 + 0.56 + 0.56 + 0.55 + 0.39
    
    score = (
        0.82 * weight_matrix +
        0.81 * coin_parity +
        0.64 * corner_occupancy +
        0.56 * mobility +
        0.56 * stability +
        0.55 * (-frontier_discs) +  # Negative because fewer frontier discs is better
        0.39 * (-corner_closeness)   # Negative because avoiding corners is good
    ) / total_weight
    
    # Clamp to [-1, 1]
    return max(-1.0, min(1.0, score))


def calculate_coin_parity(state, player, opponent):
    """Calculate difference in piece count."""
    player_coins = sum(row.count(player) for row in state.board)
    opponent_coins = sum(row.count(opponent) for row in state.board)
    
    if player_coins + opponent_coins == 0:
        return 0
    
    return (player_coins - opponent_coins) / (player_coins + opponent_coins)


def calculate_corner_occupancy(state, player, opponent):
    """Corners are most valuable - calculate corner control."""
    corners = [(0, 0), (0, 7), (7, 0), (7, 7)]
    player_corners = sum(1 for r, c in corners if state.board[r][c] == player)
    opponent_corners = sum(1 for r, c in corners if state.board[r][c] == opponent)
    
    if player_corners + opponent_corners == 0:
        return 0
    
    return (player_corners - opponent_corners) / (player_corners + opponent_corners)


def calculate_corner_closeness(state, player, opponent):
    """
    Squares adjacent to corners are dangerous (give opponent corner opportunities).
    Lower is better for this metric.
    """
    # X-squares (adjacent to corners diagonally)
    x_squares = [(1, 1), (1, 6), (6, 1), (6, 6)]
    # C-squares (adjacent to corners orthogonally)
    c_squares = [(0, 1), (1, 0), (0, 6), (1, 7), 
                 (6, 0), (7, 1), (6, 7), (7, 6)]
    
    dangerous_squares = x_squares + c_squares
    
    player_dangerous = 0
    opponent_dangerous = 0
    
    for r, c in dangerous_squares:
        # Only count if adjacent corner is empty
        corner = get_adjacent_corner(r, c)
        if corner and state.board[corner[0]][corner[1]] == ' ':
            if state.board[r][c] == player:
                player_dangerous += 1
            elif state.board[r][c] == opponent:
                opponent_dangerous += 1
    
    if player_dangerous + opponent_dangerous == 0:
        return 0
    
    return (player_dangerous - opponent_dangerous) / (player_dangerous + opponent_dangerous)


def get_adjacent_corner(r, c):
    """Get the corner adjacent to position (r, c)."""
    corner_map = {
        (1, 1): (0, 0), (0, 1): (0, 0), (1, 0): (0, 0),
        (1, 6): (0, 7), (0, 6): (0, 7), (1, 7): (0, 7),
        (6, 1): (7, 0), (6, 0): (7, 0), (7, 1): (7, 0),
        (6, 6): (7, 7), (6, 7): (7, 7), (7, 6): (7, 7)
    }
    return corner_map.get((r, c))


def calculate_mobility(state, player, opponent, env):
    """
    Number of legal moves available.
    More mobility = more options = better position.
    """
    # Count moves for player
    player_state = env.copy_state(state)
    player_state.next_player = player
    player_moves = len(env.get_actions(player_state))
    
    # Count moves for opponent
    opponent_state = env.copy_state(state)
    opponent_state.next_player = opponent
    opponent_moves = len(env.get_actions(opponent_state))
    
    if player_moves + opponent_moves == 0:
        return 0
    
    return (player_moves - opponent_moves) / (player_moves + opponent_moves)


def calculate_stability(state, player, opponent):
    """
    Measure how many pieces are stable (cannot be flipped).
    Corners are always stable, edges can be stable, etc.
    """
    player_stable = 0
    opponent_stable = 0
    
    for r in range(8):
        for c in range(8):
            if state.board[r][c] == player:
                if is_stable(state, r, c, player):
                    player_stable += 1
            elif state.board[r][c] == opponent:
                if is_stable(state, r, c, opponent):
                    opponent_stable += 1
    
    if player_stable + opponent_stable == 0:
        return 0
    
    return (player_stable - opponent_stable) / (player_stable + opponent_stable)


def is_stable(state, r, c, player):
    """
    Check if a piece is stable (cannot be flipped).
    Simplified version: corners and pieces in filled rows/columns/diagonals.
    """
    # Corners are always stable
    if (r, c) in [(0, 0), (0, 7), (7, 0), (7, 7)]:
        return True
    
    # Check if on edge and all pieces to corner are same color
    if r == 0 or r == 7 or c == 0 or c == 7:
        return is_edge_stable(state, r, c, player)
    
    return False


def is_edge_stable(state, r, c, player):
    """Check if edge piece is stable by verifying connection to corner."""
    # Top edge
    if r == 0:
        # Check left to corner
        if all(state.board[0][i] == player for i in range(c + 1)):
            return True
        # Check right to corner
        if all(state.board[0][i] == player for i in range(c, 8)):
            return True
    
    # Bottom edge
    if r == 7:
        if all(state.board[7][i] == player for i in range(c + 1)):
            return True
        if all(state.board[7][i] == player for i in range(c, 8)):
            return True
    
    # Left edge
    if c == 0:
        if all(state.board[i][0] == player for i in range(r + 1)):
            return True
        if all(state.board[i][0] == player for i in range(r, 8)):
            return True
    
    # Right edge
    if c == 7:
        if all(state.board[i][7] == player for i in range(r + 1)):
            return True
        if all(state.board[i][7] == player for i in range(r, 8)):
            return True
    
    return False


def calculate_frontier_discs(state, player, opponent):
    """
    Frontier discs are pieces adjacent to empty squares.
    Fewer frontier discs = more secure position.
    """
    player_frontier = 0
    opponent_frontier = 0
    
    directions = [(-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)]
    
    for r in range(8):
        for c in range(8):
            if state.board[r][c] in [player, opponent]:
                # Check if adjacent to empty square
                is_frontier = False
                for dr, dc in directions:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < 8 and 0 <= nc < 8 and state.board[nr][nc] == ' ':
                        is_frontier = True
                        break
                
                if is_frontier:
                    if state.board[r][c] == player:
                        player_frontier += 1
                    else:
                        opponent_frontier += 1
    
    if player_frontier + opponent_frontier == 0:
        return 0
    
    return (player_frontier - opponent_frontier) / (player_frontier + opponent_frontier)


def calculate_weight_matrix(state, player, opponent):
    """
    Positional weights based on strategic value of squares.
    Corners and edges are valuable, X-squares near corners are bad.
    """
    # Classic Othello position weights
    weights = [
        [100, -20,  10,   5,   5,  10, -20, 100],
        [-20, -40,  -5,  -5,  -5,  -5, -40, -20],
        [ 10,  -5,   5,   2,   2,   5,  -5,  10],
        [  5,  -5,   2,   1,   1,   2,  -5,   5],
        [  5,  -5,   2,   1,   1,   2,  -5,   5],
        [ 10,  -5,   5,   2,   2,   5,  -5,  10],
        [-20, -40,  -5,  -5,  -5,  -5, -40, -20],
        [100, -20,  10,   5,   5,  10, -20, 100]
    ]
    
    player_score = 0
    opponent_score = 0
    
    for r in range(8):
        for c in range(8):
            if state.board[r][c] == player:
                player_score += weights[r][c]
            elif state.board[r][c] == opponent:
                opponent_score += weights[r][c]
    
    max_score = sum(abs(w) for row in weights for w in row)
    
    if max_score == 0:
        return 0
    
    return (player_score - opponent_score) / max_score


# Simple heuristic for backward compatibility
def simple_heuristic(state, player, env):
    """
    Simple heuristic based just on piece count.
    Returns value between -1 and 1.
    """
    score = env.eval_state(state, player)
    
    # Normalize to [-1, 1]
    # Assuming eval_state returns difference in pieces (roughly -64 to 64)
    return max(-1.0, min(1.0, score / 64.0))

def rollout_heuristic(state, player, env):
    """
    A lightweight heuristic for the MCTS simulation (rollout) phase.
    This prioritizes speed over accuracy. It uses a greedy approach based on
    the static positional weights of the board.
    """
    # Classic Othello position weights
    weights = [
        [100, -20,  10,   5,   5,  10, -20, 100],
        [-20, -40,  -5,  -5,  -5,  -5, -40, -20],
        [ 10,  -5,   5,   2,   2,   5,  -5,  10],
        [  5,  -5,   2,   1,   1,   2,  -5,   5],
        [  5,  -5,   2,   1,   1,   2,  -5,   5],
        [ 10,  -5,   5,   2,   2,   5,  -5,  10],
        [-20, -40,  -5,  -5,  -5,  -5, -40, -20],
        [100, -20,  10,   5,   5,  10, -20, 100]
    ]
    
    player_score = 0
    opponent = '2' if player == '1' else '1'
    
    for r in range(8):
        for c in range(8):
            if state.board[r][c] == player:
                player_score += weights[r][c]
            elif state.board[r][c] == opponent:
                player_score -= weights[r][c]
                
    return player_score

def dynamic_aggregate_heuristic(state, player, env):
    """
    A heuristic that changes its weights based on the game stage.
    """
    num_discs = sum(row.count('1') + row.count('2') for row in state.board)
    opponent = '2' if player == '1' else '1'

    # --- Calculate all components once ---
    w_matrix = calculate_weight_matrix(state, player, opponent)
    mobility = calculate_mobility(state, player, opponent, env)
    stability = calculate_stability(state, player, opponent)
    coin_parity = calculate_coin_parity(state, player, opponent)

    # --- Define weights based on game stage ---
    if num_discs < 20:  # Opening Game
        weights = {'matrix': 0.6, 'mobility': 0.3, 'stability': 0.1, 'parity': 0.0}
    elif num_discs < 50: # Mid-Game
        weights = {'matrix': 0.5, 'mobility': 0.1, 'stability': 0.3, 'parity': 0.1}
    else: # End-Game
        # In the very late game, coin parity is all that matters.
        # A full search (like Alpha-Beta) is even better here.
        weights = {'matrix': 0.1, 'mobility': 0.0, 'stability': 0.2, 'parity': 0.7}
    
    score = (
        weights['matrix'] * w_matrix +
        weights['mobility'] * mobility +
        weights['stability'] * stability +
        weights['parity'] * coin_parity
    )
    
    total_weight = sum(weights.values())
    return score / total_weight