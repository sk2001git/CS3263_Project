# http://code.activestate.com/recipes/580698-reversi-othello/
# Usage: Gemini 2.5 Pro, Prompt:  Based on our MCTStwo.py, how can we correct the othello environment  OthelloEnv.py
# Output: This code file
import copy

BOARD_SIZE = 8
DIRX = [-1, 0, 1, -1, 1, -1, 0, 1]
DIRY = [-1, -1, -1, 0, 0, 1, 1, 1]

## Just a data class
class OthelloBoardAction:
    # Tile = (x, y)
    def __init__(self, player, tile):
        self.player = player
        self.tile = tile


## Just a data class
class OthelloState:
    def __init__(self):
        self.board = [['0' for x in range(BOARD_SIZE)] for y in range(BOARD_SIZE)]
        if BOARD_SIZE % 2 == 0: # if board size is even
            z = (BOARD_SIZE - 2) // 2
            self.board[z][z] = '2'
            self.board[BOARD_SIZE - 1 - z][z] = '1'        
            self.board[z][BOARD_SIZE - 1 - z] = '1'
            self.board[BOARD_SIZE - 1 - z][BOARD_SIZE - 1 - z] = '2'
        self.next_player = '1' # Black 1 White 2

    def from_array(next_player, state):
        rtn = OthelloState()
        rtn.next_player = next_player
        rtn.board = state
        return rtn 
    
    def __str__(self):
        s = ""
        m = len(str(BOARD_SIZE - 1))
        for y in range(BOARD_SIZE):
            row = ''
            for x in range(BOARD_SIZE):
                row += self.board[y][x]
                row += ' ' * m
            s += f"{row} {str(y)}\n"
        s +=  "\n"
        row = ''
        for x in range(BOARD_SIZE):
            row += str(x).zfill(m) + ' '
        s+=f"{row}\n"
        s+=f"Next to play: {self.next_player}"
        return s
    
    def __hash__(self):
        return hash(tuple((tuple(tuple(row) for row in self.board), self.next_player)))
    
    def __eq__(self, other):
        if not isinstance(other, OthelloState):
            return False
        return self.board == other.board and self.next_player == other.next_player

class Environment:
    def new_state(self):
        raise NotImplementedError
    def step(self):
        raise NotImplementedError
    def get_actions(self):
        raise NotImplementedError
    def is_legal(self):
        raise NotImplementedError
    def is_terminal(self):
        raise NotImplementedError
    def print_state(self):
        raise NotImplementedError
    def copy_state(self):
        raise NotImplementedError


class OthelloEnv(Environment):

    def _is_on_board(self, x, y):
        return 0 <= x < BOARD_SIZE and 0 <= y < BOARD_SIZE

    def new_state(self):
        return OthelloState()

    def _get_tiles_to_flip(self, state: OthelloState, action: OthelloBoardAction):
        """
        A helper function that returns a list of tiles to be flipped for a given move.
        If the move is illegal, it returns an empty list.
        This is a read-only function.
        """
        x_start, y_start = action.tile
        player = action.player
        opponent = '2' if player == '1' else '1'
        
        # A move is only legal if the starting tile is empty
        if not self._is_on_board(x_start, y_start) or state.board[y_start][x_start] != '0':
            return []

        tiles_to_flip = []
        for dx, dy in [(-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)]:
            x, y = x_start + dx, y_start + dy
            line = []
            
            # Trace a line of opponent pieces
            while self._is_on_board(x, y) and state.board[y][x] == opponent:
                line.append((x, y))
                x += dx
                y += dy
            
            # If the line ends with the player's own piece, the move is valid
            if self._is_on_board(x, y) and state.board[y][x] == player:
                tiles_to_flip.extend(line)
        
        return tiles_to_flip

    def is_legal(self, state: OthelloState, action: OthelloBoardAction):
        """
        Checks if a move is legal. Now much faster and safer.
        A move is legal if it results in at least one flipped tile.
        """
        return bool(self._get_tiles_to_flip(state, action))

    def step(self, state: OthelloState, action: OthelloBoardAction):
        """
        NON-DESTRUCTIVE step function.
        It takes a state, performs an action, and returns a NEW state object.
        Assumes the move is legal.
        """
        tiles_to_flip = self._get_tiles_to_flip(state, action)
        
        # Create a new state to modify, leaving the original untouched
        new_state = self.copy_state(state)
        
        player = action.player
        x_start, y_start = action.tile
        
        # Place the player's piece
        new_state.board[y_start][x_start] = player
        
        # Flip the opponent's pieces
        for x, y in tiles_to_flip:
            new_state.board[y][x] = player
            
        # Set the next player
        self._change_player(new_state)
        
        return new_state, len(tiles_to_flip)
    
    def get_actions(self, board:OthelloState):
        legal_actions = []
        for y in range(BOARD_SIZE):
            for x in range(BOARD_SIZE):
                action = OthelloBoardAction(board.next_player, (x, y))
                if self.is_legal(board, action):
                    legal_actions.append(action)
        return legal_actions
    
    def _change_player(self, state:OthelloState):
        state.next_player = '2' if state.next_player == '1' else '1'

    def is_terminal(self, state:OthelloState):
        if self.get_actions(state): 
            return False
        
        # Create a temporary state to check opponent moves without modifying original
        temp_state = self.copy_state(state)
        self._change_player(temp_state)
        
        return not self.get_actions(temp_state)

    # All other functions below are fine and do not need changes
    def copy_state(self, state:OthelloState):
        new_state = OthelloState()
        new_state.next_player = state.next_player
        new_state.board = copy.deepcopy(state.board)
        return new_state
    
    def eval_state(self, state: OthelloState, player):
        player_count = 0
        opponent_count = 0
        for y in range(BOARD_SIZE):
            for x in range(BOARD_SIZE):
                if state.board[y][x] == player:
                    player_count += 1
                elif state.board[y][x] != "0":
                    opponent_count += 1
        return player_count - opponent_count
    
    def decide_win(self, state):
        player1_score = 0
        player2_score = 0
        for row in state.board:
            for cell in row:
                if cell == '1':
                    player1_score += 1
                elif cell == '2':
                    player2_score += 1
        
        if player1_score > player2_score:
            return '1'
        elif player2_score > player1_score:
            return '2'
        else:
            return 'Draw'
            
    def get_transition_action(self, s:OthelloState, s_prime:OthelloState):
        for y in range(BOARD_SIZE):
            for x in range(BOARD_SIZE):
                if s.board[y][x] == "0" and s_prime.board[y][x] == s.next_player:
                    return OthelloBoardAction(s.next_player, (x, y))
        return None # Should not happen in a valid transition