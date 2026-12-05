# watch_cart.py: open a window and watch the cart balance the pole with the knobs that learn_cart.py found.
# Run learn_cart.py first. Then: uv run watch_cart.py   (or: uv run watch_cart.py random   to watch coin-flip pushes)
import json  # to read the learned knobs
import sys  # to read the word "random" from the command line
import gymnasium as gym  # the pole on a cart; render_mode="human" opens a window (drawn with Pygame)

env = gym.make("CartPole-v1", render_mode="human")  # this time we WANT the window
state, info = env.reset(seed=0)  # start position 0, the first of the ten that learning used

if len(sys.argv) > 1 and sys.argv[1] == "random":  # coin flips, to compare
    choose = lambda state: env.action_space.sample()  # a random push every step
else:  # the learned policy
    knobs = json.load(open("knobs.json"))  # the two knobs saved by learn_cart.py
    choose = lambda state: 1 if knobs[0] * state[2] + knobs[1] * state[3] > 0 else 0  # same rule as in learn_cart.py

steps, done = 0, False  # count the steps; done becomes True when the episode ends
while not done:  # play one episode, drawn in the window
    state, reward, terminated, truncated, info = env.step(choose(state))  # push and look
    steps += 1  # one more step
    done = terminated or truncated  # fell, or reached 500
env.close()  # close the window
print(f"The pole stayed up for {steps} steps.")  # the result
