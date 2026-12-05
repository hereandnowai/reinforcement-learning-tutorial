# random_cart.py: one episode of CartPole where the agent pushes left or right at random.
import gymnasium as gym  # Gymnasium gives us CartPole, a cart with a pole balanced on top

env = gym.make("CartPole-v1")  # create the game; no window opens, so it runs fast
env.action_space.seed(42)  # seed the random pushes, so everyone gets the same result
observation, info = env.reset(seed=42)  # start a new episode; the seed makes the start repeatable

steps = 0  # count how many steps the pole stays up
done = False  # becomes True when the pole falls (or the cart leaves the track)
while not done:  # keep playing until the episode ends
    action = env.action_space.sample()  # pick a random action: 0 = push left, 1 = push right
    observation, reward, terminated, truncated, info = env.step(action)  # push, then see what happened
    steps += 1  # the pole survived one more step (we get +1 reward for each)
    done = terminated or truncated  # terminated = pole fell; truncated = reached the 500-step limit

env.close()  # tidy up
print(f"The random agent kept the pole up for {steps} steps.")  # the result
