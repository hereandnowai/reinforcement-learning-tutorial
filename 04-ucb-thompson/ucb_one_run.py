# ucb_one_run.py: ONE diner using UCB. Score = guess + bonus. The bonus is big for a stall we rarely tried,
# shrinks with every visit there, and grows slowly as the lunches go by. Go to the stall with the highest score.
import numpy as np  # NumPy: fast math and random numbers

QUALITY = np.array([5.0, 3.0, 6.0, 8.0, 4.0])  # the same hidden qualities as bandit_ucb_thompson.py (stall 4 is best)
C = 2.0  # how big the bonus is (we use c = 2)
SEED = 172  # the same seed as the other programs; one example run

rng = np.random.default_rng(SEED)  # the random numbers: the same every time you run it
guesses, counts = np.zeros(5), np.zeros(5)  # the diner's guess of each stall, and its visits there
print("score = guess + bonus, for stalls 1 to 5 (lunches 1 to 5: each stall is tried once first)")  # the header
for lunch in range(1, 101):  # 100 lunches
    bonus = C * np.sqrt(np.log(lunch) / np.maximum(counts, 1))  # c x square root of (ln lunch / visits)
    score = np.where(counts == 0, np.inf, guesses + bonus)  # an untried stall gets an endless score: try it first
    top = score == score.max()  # which stalls have the highest score (ties possible)
    stall = int(np.argmax(top * rng.random(5)))  # the highest-scoring stall; a tie is broken at random
    reward = rng.normal(QUALITY[stall], 1.0)  # the lunch: the hidden quality plus some luck
    if lunch > 5 and (lunch <= 12 or lunch in (50, 100)):  # print a few lunches (after each stall was tried once)
        cells = " ".join(f"{g:4.1f}+{b:3.1f}={g + b:4.1f}" for g, b in zip(guesses, bonus))  # guess + bonus = score
        print(f"lunch {lunch:3d}: {cells} -> stall {stall + 1}, reward {reward:4.1f}")  # the choice and the lunch
    counts[stall] += 1  # one more visit to that stall
    guesses[stall] += (reward - guesses[stall]) / counts[stall]  # new = old + (1/n) x (reward - old)
    if lunch == 5:  # after the five first tries
        print("after lunch 5, guesses:", " ".join(f"{g:.1f}" for g in guesses))  # one lunch at each stall
print(f"after 100 lunches: visits per stall {counts.astype(int).tolist()}")  # where this diner ate
