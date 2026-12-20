# one_run.py: one diner, 15 lunches, every guess printed.
# Greedy (never explores) against epsilon 0.1 (explores 1 lunch in 10), with the same luck.
import numpy as np  # NumPy: fast math and random numbers

QUALITY = np.array([5.0, 3.0, 6.0, 8.0, 4.0])  # hidden quality of stalls 1 to 5
SEED = 172  # we chose this seed: it shows both lessons (README)


def one_run(epsilon):  # one diner, 15 lunches
    rng = np.random.default_rng(SEED)  # same random numbers for both diners
    estimates = np.zeros(5)  # the diner's guesses: all 0 at first
    counts = np.zeros(5)  # visits per stall: all 0 at first
    print(f"--- epsilon {epsilon} ---  guesses for stalls 1 to 5")  # the header
    for n in range(1, 16):  # lunches 1 to 15
        explore = rng.random() < epsilon  # roll the die: explore this time?
        random_stall = rng.integers(5)  # any stall, at random
        top = estimates == estimates.max()  # the stalls with the highest guess
        greedy_stall = np.argmax(top * rng.random(5))  # best-looking stall, ties at random
        stall = random_stall if explore else greedy_stall  # explore, or exploit
        reward = rng.normal(QUALITY[stall], 1.0)  # lunch: quality plus luck
        counts[stall] += 1  # one more visit
        estimates[stall] += (reward - estimates[stall]) / counts[stall]  # the update
        how = "explore" if explore else "greedy "  # why it went there
        guesses = "  ".join(f"{g:4.1f}" for g in estimates)  # the five guesses
        line = f"lunch {n:2d}: stall {stall + 1} ({how}), reward {reward:4.1f}"  # the lunch
        print(line, "|", guesses)  # one line per lunch
    print(f"after 15 lunches: visits per stall {counts.astype(int).tolist()}\n")  # summary


one_run(0.0)  # the greedy diner
one_run(0.1)  # the curious diner: explores 1 lunch in 10
