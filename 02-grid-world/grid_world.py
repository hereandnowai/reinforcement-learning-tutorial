# grid_world.py: Pip on an 8 x 8 grid, a coin and a big prize
# Two robots, two rules (policies): their paths and rewards

SIZE = 8  # 8 tiles wide, 8 tiles tall, like a chessboard
START = (0, 0)  # top-left corner; a tile is (row, column)
REWARDS = {(0, 1): 1, (7, 7): 10}  # coin +1, prize +10
MOVES = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}  # how each move changes (row, column)


def step(tile, move):  # the rule of the world
    row, col = tile[0] + MOVES[move][0], tile[1] + MOVES[move][1]  # try one tile in that direction
    if not (0 <= row < SIZE and 0 <= col < SIZE):  # off grid?
        row, col = tile  # then stay where it was
    reward = REWARDS.get((row, col), 0)  # +1, +10, else 0
    done = reward > 0  # coin or prize: the trip ends
    return (row, col), reward, done  # tell Pip what happened


def coin_grabber(tile):  # policy 1: head for the coin
    if tile[0] > 0:  # not on the top row yet?
        return "up"  # then go up
    return "left" if tile[1] > 1 else "right"  # toward the coin


def long_route(tile):  # policy 2: head for the prize
    return "down" if tile[0] < SIZE - 1 else "right"  # down to the bottom row, then right


def symbol(tile, path):  # which character to print
    if tile == START:  # the start tile
        return "P"  # P for Pip
    if tile in REWARDS:  # the coin or the prize
        return "$" if REWARDS[tile] == 10 else "c"  # $ = prize, c = coin
    return "*" if tile in path else "."  # * walked, . empty


def run(name, policy):  # one robot follows its policy
    tile, path, rewards = START, [START], []  # start fresh
    for _ in range(20):  # at most 20 moves, never forever
        tile, reward, done = step(tile, policy(tile))  # the policy picks, the world answers
        path.append(tile)  # remember where Pip went
        rewards.append(reward)  # remember the reward
        if done:  # coin or prize picked up?
            break  # the episode is over
    print(f"{name}: rewards {rewards}, moves {len(rewards)}, total {sum(rewards)}")  # the plain sum of rewards
    for row in range(SIZE):  # draw the grid, row by row
        print(" ".join(symbol((row, col), path) for col in range(SIZE)))  # the eight tiles of this row
    print()  # an empty line


run("Coin grabber", coin_grabber)  # robot 1: the nearby coin
run("Long-route robot", long_route)  # robot 2: the big prize
