# bandit_ucb_thompson.py: the same street as episode 3, five lunch stalls. Is there a smarter way to explore?
# 2000 diners each eat 1000 lunches. We race four strategies and count the lunches each one wastes (the regret).
import json  # to save the curves in a small file, so the video can draw the real numbers
import numpy as np  # NumPy: fast math and random numbers

QUALITY = np.array([5.0, 3.0, 6.0, 8.0, 4.0])  # the hidden average quality of stalls 1 to 5 (the same as episode 3)
BEST = int(np.argmax(QUALITY))  # the position of the best stall (stall 4, quality 8)
RUNS, VISITS = 2000, 1000  # 2000 separate diners (runs), 1000 lunches (visits) each
SEED = 172  # the same seed as episode 3, so the epsilon 0.1 diners eat exactly the same lunches as there
STRATEGIES = ["epsilon 0.1", "optimistic", "UCB", "Thompson"]  # the four ways to choose a stall
EPSILON = 0.1  # epsilon-greedy explores 1 lunch in 10 at random (episode 3's best)
START, STEP = 10.0, 0.1  # optimistic: every guess starts at 10, above any real stall; a fixed step of 0.1
C = 2.0  # UCB: how big the bonus for uncertainty is (we use c = 2)
PRIOR_MEAN, PRIOR_SD = 5.0, 5.0  # Thompson: before any lunch, every belief is a wide hill: center 5, width 5


def play(name):  # all 2000 diners eat their 1000 lunches with one strategy
    rng = np.random.default_rng(SEED)  # a fresh generator with the same seed: every strategy gets the same luck
    dice = np.random.default_rng(SEED + 1)  # Thompson's own dice, so the lunches' luck stays the same for everyone
    estimates = np.full((RUNS, 5), START if name == "optimistic" else 0.0)  # each diner's guess of each stall
    counts = np.zeros((RUNS, 5))  # how many times each diner has eaten at each stall
    diners = np.arange(RUNS)  # the numbers 0 to 1999, one per diner
    regret, best_share, rewards = np.zeros(VISITS), np.zeros(VISITS), np.zeros(VISITS)  # three curves, per visit
    for t in range(1, VISITS + 1):  # one lunch at a time, for all diners together (t = 1, 2, ... 1000)
        explore = rng.random(RUNS) < EPSILON  # each diner flips a coin (only epsilon-greedy listens to it)
        random_stall = rng.integers(5, size=RUNS)  # the stall an explorer would pick at random
        tiebreak = rng.random((RUNS, 5))  # small random numbers to break ties between equal scores
        if name == "UCB":  # score = guess + bonus; the bonus is big for stalls we rarely tried
            bonus = C * np.sqrt(np.log(t) / np.maximum(counts, 1))  # c x square root of (ln t / visits)
            score = np.where(counts == 0, np.inf, estimates + bonus)  # an untried stall wins first: try each once
        elif name == "Thompson":  # draw one random guess from each belief hill, go where the draw is highest
            precision = 1 / PRIOR_SD**2 + counts  # how sure the belief is: it grows by 1 with every visit
            mean = (PRIOR_MEAN / PRIOR_SD**2 + counts * estimates) / precision  # the hill's center: almost the average
            score = mean + dice.standard_normal((RUNS, 5)) / np.sqrt(precision)  # one draw; width = 1 / sqrt(precision)
        else:  # epsilon-greedy and optimistic both go to the stall with the best guess
            score = estimates  # the guesses themselves
        top = score == score.max(axis=1, keepdims=True)  # which stalls have the highest score (ties possible)
        stall = np.argmax(top * tiebreak, axis=1)  # the highest-scoring stall; a tie is broken at random
        if name == "epsilon 0.1":  # only epsilon-greedy explores at random
            stall = np.where(explore, random_stall, stall)  # explore, or exploit the best-looking stall
        reward = rng.normal(QUALITY[stall], 1.0)  # the lunch: the stall's hidden quality plus some luck (noise)
        counts[diners, stall] += 1  # one more visit to that stall
        step = STEP if name == "optimistic" else 1 / counts[diners, stall]  # 1/n would erase the high start at once
        estimates[diners, stall] += step * (reward - estimates[diners, stall])  # new = old + step x (reward - old)
        regret[t - 1] = (QUALITY[BEST] - QUALITY[stall]).mean()  # lunch lost vs stall 4: hidden quality, not luck
        best_share[t - 1] = (stall == BEST).mean()  # what share of diners ate at the best stall this visit
        rewards[t - 1] = reward.mean()  # how good lunch was this visit, averaged over all diners
    return regret.cumsum(), best_share, rewards, counts[:, 1].mean()  # the curves, and visits to stall 2 per diner


print("Hidden quality of stalls 1 to 5:", QUALITY.tolist(), f"-> the best is stall {BEST + 1}")  # the answer key
print(f"{RUNS} diners, {VISITS} visits each, seed {SEED}\n")  # the experiment size
results = {name: play(name) for name in STRATEGIES}  # run all four strategies (a few seconds)
for name, (cum_regret, best_share, rewards, _) in results.items():  # one summary line per strategy
    print(f"{name:<11}: total regret {cum_regret[-1]:5.1f}, average reward {rewards.mean():.2f}, "  # lunch lost, reward
          f"best stall on {100 * best_share.mean():4.1f}% of visits")  # and how often it ate at stall 4

print("\nTotal regret (lunch lost compared with always eating at stall 4) after this many visits:")  # the race
print("visit " + "".join(f"{name:>13}" for name in STRATEGIES))  # the table header
for visit in [10, 50, 100, 500, 1000]:  # a few points along the curves
    print(f"{visit:5d} " + "".join(f"{results[n][0][visit - 1]:13.1f}" for n in STRATEGIES))  # one row

print("\nVisits to stall 2 (quality 3, the worst) per diner, out of 1000 lunches:")  # episode 3's cliffhanger
for name in STRATEGIES:  # one line per strategy
    print(f"{name:<11}: {results[name][3]:4.1f}")  # the average number of lunches at stall 2

points = [1] + list(range(10, VISITS + 1, 10))  # visit 1, then every 10th visit: 101 points, enough for a smooth curve
data = {"quality": QUALITY.tolist(), "best_stall": BEST + 1, "runs": RUNS, "visits": VISITS, "seed": SEED,  # setup
        "epsilon": EPSILON, "optimistic_start": START, "optimistic_step": STEP, "ucb_c": C,  # each strategy's setting
        "thompson_prior": [PRIOR_MEAN, PRIOR_SD], "points": points, "cumulative_regret": {}, "percent_best": {}}
for name in STRATEGIES:  # one curve per strategy
    data["cumulative_regret"][name] = [round(float(results[name][0][p - 1]), 2) for p in points]  # regret so far
    data["percent_best"][name] = [round(float(100 * results[name][1][p - 1]), 1) for p in points]  # % at stall 4
with open("curves.json", "w") as f:  # create (or replace) curves.json in this folder
    json.dump(data, f, indent=1)  # write the curves, so the video draws exactly these numbers
print("\nSaved the curves in curves.json")  # tell the user
