# random_average.py: the same random agent, but over 1,000 episodes, so we see what "typical" looks like.
import gymnasium as gym  # the CartPole game
import numpy as np  # NumPy makes averages easy

env = gym.make("CartPole-v1")  # create the game (no window, fast)
env.action_space.seed(42)  # seed the random pushes too, so everyone gets the same numbers

lengths = []  # one number per episode: how many steps the pole stayed up
for episode in range(1000):  # play 1,000 episodes
    observation, info = env.reset(seed=42 if episode == 0 else None)  # seed once, at the very start
    steps = 0  # steps in this episode
    done = False  # becomes True when the episode ends
    while not done:  # play until the pole falls
        action = env.action_space.sample()  # random push: 0 = left, 1 = right
        observation, reward, terminated, truncated, info = env.step(action)  # push and look
        steps += 1  # one more step survived
        done = terminated or truncated  # did the episode end?
    lengths.append(steps)  # remember this episode's length

env.close()  # tidy up
print(f"Episodes played: {len(lengths)}")  # how many we ran
print(f"Average length:  {np.mean(lengths):.1f} steps")  # typical result
print(f"Longest episode: {max(lengths)} steps")  # luckiest episode
print(f"Shortest episode: {min(lengths)} steps")  # unluckiest episode
