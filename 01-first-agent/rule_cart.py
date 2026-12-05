# rule_cart.py: a hand-written rule balances the pole. No learning, no training: just one "if".
import gymnasium as gym  # the CartPole game
import numpy as np  # NumPy for the averages

def rule(observation):  # our whole "agent": look at the numbers, return 0 (left) or 1 (right)
    angle = observation[2]  # how far the pole leans: positive = leaning right
    angular_velocity = observation[3]  # how fast it is tipping: positive = tipping to the right
    lean = angle + 0.3 * angular_velocity  # where the pole is heading: lean now plus a share of its speed
    return 1 if lean > 0 else 0  # heading right, push right (under the pole); heading left, push left

env = gym.make("CartPole-v1")  # create the game (no window, fast)

lengths = []  # one number per episode: how many steps the pole stayed up
for episode in range(100):  # play 100 episodes
    observation, info = env.reset(seed=42 if episode == 0 else None)  # seed once, at the very start
    steps = 0  # steps in this episode
    done = False  # becomes True when the episode ends
    while not done:  # play until the pole falls or we reach 500 steps
        action = rule(observation)  # the rule decides; nothing is learned
        observation, reward, terminated, truncated, info = env.step(action)  # push and look
        steps += 1  # one more step survived
        done = terminated or truncated  # did the episode end?
    lengths.append(steps)  # remember this episode's length

env.close()  # tidy up
reached_500 = sum(1 for n in lengths if n == 500)  # how many episodes hit the maximum
print(f"Episodes played: {len(lengths)}")  # how many we ran
print(f"Average length:  {np.mean(lengths):.1f} steps")  # typical result
print(f"Reached 500 steps: {reached_500} of {len(lengths)}")  # the headline number
