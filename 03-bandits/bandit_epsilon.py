# bandit_epsilon.py: 2000 diners, 1000 lunches each, five stalls, no map.
# Greedy (never explore) against epsilon-greedy (explore now and then), on average.
import json  # to save the curves in a small file
import numpy as np  # NumPy: fast math and random numbers

QUALITY = np.array([5.0, 3.0, 6.0, 8.0, 4.0])  # hidden quality of stalls 1 to 5
BEST = int(np.argmax(QUALITY))  # the best stall: number 3 inside, stall 4 to us
DINERS, LUNCHES = 2000, 1000  # 2000 diners, 1000 lunches each
EPSILONS = [0.0, 0.01, 0.1]  # explore never, 1 lunch in 100, 1 in 10
SEED = 172  # same seed, same luck, same results as ours


def play(epsilon):  # every diner eats every lunch with this epsilon
    rng = np.random.default_rng(SEED)  # fresh luck: each epsilon gets the same
    estimates = np.zeros((DINERS, 5))  # the guesses: one row per diner
    counts = np.zeros((DINERS, 5))  # visits: one row per diner
    rows = np.arange(DINERS)  # 0 to 1999, one number per diner
    avg_score = np.zeros(LUNCHES)  # average lunch score, per lunch
    best_share = np.zeros(LUNCHES)  # share of diners at the best stall
    for t in range(LUNCHES):  # one lunch at a time, all diners at once
        explore = rng.random(DINERS) < epsilon  # every diner rolls the die
        random_stall = rng.integers(5, size=DINERS)  # explorers: any stall
        top = estimates == estimates.max(axis=1, keepdims=True)  # highest guesses
        greedy_stall = np.argmax(top * rng.random((DINERS, 5)), axis=1)  # ties at random
        stall = np.where(explore, random_stall, greedy_stall)  # explore or exploit
        reward = rng.normal(QUALITY[stall], 1.0)  # lunch: quality plus luck
        counts[rows, stall] += 1  # one more visit
        old = estimates[rows, stall]  # the old guesses
        estimates[rows, stall] = old + (reward - old) / counts[rows, stall]  # the update
        avg_score[t] = reward.mean()  # scoreboard 1: average lunch score
        best_share[t] = (stall == BEST).mean()  # scoreboard 2: share at the best
    return avg_score, best_share  # the two curves


print("Hidden quality of stalls 1 to 5:", QUALITY.tolist())  # the answer key
print(f"{DINERS} diners, {LUNCHES} lunches each, seed {SEED}\n")  # the setup
curves = {}  # every epsilon's two curves
for epsilon in EPSILONS:  # try each strategy
    avg_score, best_share = play(epsilon)  # all diners, all lunches
    curves[epsilon] = (avg_score, best_share)  # keep both curves
    whole, last = avg_score.mean(), avg_score[-100:].mean()  # all lunches, last 100
    best = 100 * best_share.mean()  # % of lunches at the best stall
    line = f"epsilon {epsilon:<4}: all {whole:.2f}, last 100 {last:.2f}"  # the scores
    print(f"{line}, best stall {best:.1f}%")  # one summary line

print("\nAfter this many lunches: average score (% at the best stall)")  # the table
print("lunch " + "".join(f"  epsilon {e:<4}    " for e in EPSILONS))  # the header
for n in [1, 10, 50, 100, 500, 1000]:  # a few points along the way
    row = f"{n:5d} "  # the lunch number
    for e in EPSILONS:  # one cell per epsilon
        score, share = curves[e][0][n - 1], 100 * curves[e][1][n - 1]  # at lunch n
        row += f"  {score:5.2f} ({share:4.1f}%)    "  # one cell
    print(row)  # one row of the table

points = [1] + list(range(10, LUNCHES + 1, 10))  # lunch 1, then every 10th: 101 points
data = {"quality": QUALITY.tolist(), "best_stall": BEST + 1, "seed": SEED}  # the setup
data.update(diners=DINERS, lunches=LUNCHES, points=points)  # sizes and lunch numbers
data.update(average_reward={}, percent_best={})  # the curves come next
for e in EPSILONS:  # one pair of curves per epsilon
    score, share = curves[e][0], 100 * curves[e][1]  # the two curves, share in %
    k = str(e)  # the name: "0.0", "0.01" or "0.1"
    data["average_reward"][k] = [round(float(score[p - 1]), 3) for p in points]  # scores
    data["percent_best"][k] = [round(float(share[p - 1]), 1) for p in points]  # % best
with open("curves.json", "w") as f:  # create or replace curves.json
    json.dump(data, f, indent=1)  # the video draws its charts from this file
print("\nSaved the curves in curves.json")  # done
