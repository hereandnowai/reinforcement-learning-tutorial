# learn_cart.py: the computer teaches itself to balance the pole, from rewards alone.
# Nobody tells it the rule. It only has two knobs, plays, gets a score, and keeps the knob changes that score better.
import gymnasium as gym  # Gymnasium gives us CartPole: a cart with a pole balanced on top
import numpy as np  # NumPy: fast math and random numbers
import json  # to save the learned knobs in a small file

env = gym.make("CartPole-v1")  # create the game; no window opens, so it runs fast
rng = np.random.default_rng(3)  # our random numbers; the seed 3 makes every run come out the same

def choose(knobs, state):  # the agent's policy: look at the state, pick an action
    angle, tipping_speed = state[2], state[3]  # how far the pole leans, and how fast it is tipping
    lean_score = knobs[0] * angle + knobs[1] * tipping_speed  # mix the two with the knobs
    return 1 if lean_score > 0 else 0  # 1 = push right, 0 = push left

def play(knobs):  # play 10 tries (episodes) with these knobs, return the average total reward
    totals = []  # one total reward per episode
    for start in range(10):  # the same 10 starting positions every time, so the comparison is fair
        state, info = env.reset(seed=start)  # put the cart back in the middle, pole almost upright
        total, done = 0, False  # total reward so far; done becomes True when the episode ends
        while not done:  # keep playing until the pole falls or 500 steps pass
            state, reward, terminated, truncated, info = env.step(choose(knobs, state))  # push and look
            total += reward  # add this step's reward: +1 for every step the pole stays up
            done = terminated or truncated  # terminated = it fell; truncated = it reached 500
        totals.append(total)  # remember this episode's total reward
    return float(np.mean(totals))  # the score of these knobs: average total reward over 10 episodes

knobs = rng.uniform(-1, 1, size=2)  # start with two random knob settings: it knows nothing yet
best = play(knobs)  # how good is that random start?
print(f"Start: knobs {knobs[0]:+.2f} {knobs[1]:+.2f}, score {best:.1f}")  # print where we begin

for attempt in range(1, 51):  # up to 50 rounds of learning
    new_knobs = knobs + rng.normal(0, 0.3, size=2)  # nudge both knobs a little, at random
    score = play(new_knobs)  # try the nudged knobs and get their score
    if score > best:  # better than before?
        knobs, best = new_knobs, score  # keep the change: this is the learning step
        print(f"Round {attempt:2d}: knobs {knobs[0]:+.2f} {knobs[1]:+.2f}, score {best:.1f}  (kept)")  # report it
    else:  # not better
        print(f"Round {attempt:2d}: tried score {score:.1f}, not better, so we keep the old knobs")  # throw it away
    if best == 500:  # perfect score: the pole stayed up for all 500 steps, every time
        print(f"Learned! It balances the pole for 500 steps after {attempt} rounds.")  # we are done
        break  # stop learning

env.close()  # tidy up
with open("knobs.json", "w") as f:  # save the knobs it learned, so watch_cart.py can show them
    json.dump([float(knobs[0]), float(knobs[1])], f)  # two numbers: the lean knob and the tipping knob
