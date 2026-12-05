# rule_tests.py: try the rule with different "tipping-speed weights" and see which ones work.
import gymnasium as gym  # the CartPole game
import numpy as np  # NumPy for the averages

def play(weight, episodes=100):  # play many episodes with one weight; return how long each one lasted
    env = gym.make("CartPole-v1")  # create the game (no window, fast)
    lengths = []  # one number per episode: how many steps the pole stayed up
    for episode in range(episodes):  # play 100 episodes
        observation, info = env.reset(seed=42 if episode == 0 else None)  # seed once, at the very start
        steps = 0  # steps in this episode
        done = False  # becomes True when the episode ends
        while not done:  # play until the pole falls or we reach 500 steps
            lean = observation[2] + weight * observation[3]  # angle plus a share (the weight) of the tipping speed
            action = 1 if lean > 0 else 0  # heading right, push right; heading left, push left
            observation, reward, terminated, truncated, info = env.step(action)  # push and look
            steps += 1  # one more step survived
            done = terminated or truncated  # did the episode end?
        lengths.append(steps)  # remember this episode's length
    env.close()  # tidy up
    return lengths  # all 100 lengths

for weight in [0, 0.2, 0.3, 0.4, 0.5, 1.0, 5]:  # weight 0 means the rule looks at the angle only
    lengths = play(weight)  # run 100 episodes with this weight
    reached_500 = sum(1 for n in lengths if n == 500)  # how many hit the maximum
    print(f"weight {weight}: average {np.mean(lengths):.1f} steps, {reached_500} of 100 reached 500")  # one line per setting
