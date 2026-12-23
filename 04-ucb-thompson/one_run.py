# one_run.py: ONE diner using Thompson sampling. Each stall gets a belief hill: its center is the diner's best guess,
# its width says how unsure the diner is. Each lunch: draw one random guess from every hill, go where the draw is highest.
import numpy as np  # NumPy: fast math and random numbers

QUALITY = np.array([5.0, 3.0, 6.0, 8.0, 4.0])  # the same hidden qualities as bandit_ucb_thompson.py (stall 4 is best)
PRIOR_MEAN, PRIOR_SD = 5.0, 5.0  # before any lunch, every hill is wide: center 5, width 5 (no idea yet)
SEED = 172  # the same seed as the other programs; one example run (see README.md for how typical it is)

rng = np.random.default_rng(SEED)  # the random numbers: the same every time you run it
counts, totals = np.zeros(5), np.zeros(5)  # visits to each stall, and the sum of all its rewards
center = np.full(5, PRIOR_MEAN)  # each hill's center (the guess), 5 at first
width = np.full(5, PRIOR_SD)  # each hill's width (how unsure), 5 at first
last_away = 0  # the last lunch NOT at stall 4, to see when the diner settled
print("Beliefs before lunch 1 (center +- width):", "  ".join(f"{m:.1f}+-{w:.1f}" for m, w in zip(center, width)))
for lunch in range(1, 101):  # 100 lunches
    draws = rng.normal(center, width)  # one random guess from each of the five hills
    stall = int(np.argmax(draws))  # go to the stall whose draw is highest
    reward = rng.normal(QUALITY[stall], 1.0)  # the lunch: the hidden quality plus some luck
    counts[stall] += 1  # one more visit
    totals[stall] += reward  # add this lunch to the stall's total
    precision = 1 / PRIOR_SD**2 + counts  # how sure each belief is: it grows by 1 with every visit
    center = (PRIOR_MEAN / PRIOR_SD**2 + totals) / precision  # the new centers: almost the plain average
    width = 1 / np.sqrt(precision)  # the new widths: about 1 / square root of the visits
    if stall != 3:  # not at stall 4 (Python counts from 0, so stall 4 is position 3)
        last_away = lunch  # remember the lunch
    if lunch <= 20:  # print the first 20 lunches in full
        print(f"lunch {lunch:2d}: draws " + " ".join(f"{d:5.1f}" for d in draws)  # the five random draws
              + f" -> stall {stall + 1}, reward {reward:4.1f}")  # where the diner went, and how lunch was
        print("          beliefs " + " ".join(f"{m:4.1f}+-{w:.1f}" for m, w in zip(center, width)))  # the hills now
    if lunch in (1, 5, 20, 100):  # a few checkpoints for the hills
        print(f"== after {lunch:3d} lunches: visits {counts.astype(int).tolist()}, beliefs "  # the visits so far
              + "  ".join(f"{m:.2f}+-{w:.2f}" for m, w in zip(center, width)))  # center and width of each hill
print(f"Last lunch away from stall 4: lunch {last_away}")  # after this lunch, the diner ate only at stall 4
