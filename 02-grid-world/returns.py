# returns.py: the discounted return, G = r0 + gamma*r1 + ...
# Two robots, two reward lists: who wins depends on gamma.

coin_grabber = [1]  # one move: the coin, +1, trip over
long_route = [0] * 13 + [10]  # thirteen zeros, then +10


def discounted_return(rewards, gamma):  # each reward, shrunk
    total = 0.0  # the return so far
    for t, reward in enumerate(rewards):  # t = 0, 1, 2, ...
        total += gamma ** t * reward  # gamma^t times reward
    return total  # this is G, the return


print("Coin grabber rewards:", coin_grabber)  # first robot
print("Long-route rewards:  ", long_route)  # second robot
print()  # an empty line

for gamma in [1.0, 0.9, 0.8]:  # three gammas to try
    g_coin = discounted_return(coin_grabber, gamma)  # the coin grabber's return
    g_long = discounted_return(long_route, gamma)  # the long-route robot's return
    if g_coin > g_long:  # the coin is worth more?
        winner = "the coin grabber wins"  # small reward now
    elif g_long > g_coin:  # the far prize is worth more?
        winner = "the long-route robot wins"  # big prize later
    else:  # exactly equal
        winner = "a tie"  # neither is better
    print(f"gamma {gamma}: coin grabber {g_coin:.2f}, long route {g_long:.2f}  ->  {winner}")  # one line per gamma
