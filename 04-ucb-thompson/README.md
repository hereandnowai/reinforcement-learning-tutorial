# Episode 4: Smarter exploring. UCB and Thompson sampling

Code for the video "UCB and Thompson Sampling Explained Simply", Reinforcement Learning Full Course, Episode 4 of 33,
by HERE AND NOW AI.

The same street as episode 3: five lunch stalls, each with a hidden average quality (5, 3, 6, 8 and 4; stall 4 is the
best), and every lunch is a little better or worse than that, by luck. In episode 3, the diner who explored 1 lunch in
10 at random (epsilon 0.1) found the best stall, but kept going back to stall 2, a stall it already knew was bad,
about one lunch in fifty. A random pick doesn't care what you already know. Is there a smarter way to explore?

- **Epsilon-greedy 0.1** (episode 3): usually go to the best guess; 1 lunch in 10, pick any stall at random.
- **Optimistic start**: every guess starts at 10, higher than any real stall. Each visit brings that guess down toward
  the truth, so disappointment pushes the diner to try the others.
- **UCB** (upper confidence bound): **score = guess + bonus**, with **bonus = c × √(ln t / n)**: t is the lunch number,
  n is how many times you ate at that stall, c = 2. A stall you rarely tried gets a big bonus; each visit shrinks it.
- **Thompson sampling**: for each stall the diner keeps a belief, a hill. Its center is the best guess; its width says
  how unsure it is (about 1 / √n after n visits). Each lunch: draw one random guess from every hill, go where the draw
  is highest.

**Regret** is how we compare them: each lunch's regret = 8 − the hidden quality of the stall you chose (the lunch you
lost compared with always eating at stall 4). We use the hidden quality, not the lucky or unlucky reward, so luck
doesn't blur the score. Total regret = the sum over all lunches. Lower is better.

It needs one library, NumPy, and runs in a few seconds on any normal laptop (no graphics card), on Mac, Windows and
Linux. The random numbers use a fixed seed (172, the same as episode 3), so you get exactly the same numbers as we did.

## Step 1: Install uv

uv is a free tool that sets up Python and the libraries your code needs.
Official instructions: https://docs.astral.sh/uv/getting-started/installation/

Mac or Linux (Terminal):

```
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Windows (PowerShell):

```
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

When it's done, close the terminal and open a new one, so it finds `uv`.

## Step 2: Get the code

On this repository's GitHub page, click **Code**, then **Download ZIP**, and unzip it. Or, if you use git:

```
git clone https://github.com/hereandnowai/reinforcement-learning-tutorial.git
```

Open the folder `04-ucb-thompson` in your editor (for example Visual Studio Code), and open the terminal inside the
editor so it starts in that folder.

## Step 3: Watch one Thompson diner's belief hills

The same command on Mac, Linux and Windows:

```
uv run one_run.py
```

The first time, uv downloads a recent Python if you don't have one, and installs **NumPy** (https://numpy.org/, free,
BSD license). Then one diner eats 100 lunches with Thompson sampling. For the first 20 lunches you see the five random
draws, the stall it chose, the reward, and every belief after the lunch (center +- width). A few lines:

```
Beliefs before lunch 1 (center +- width): 5.0+-5.0  5.0+-5.0  5.0+-5.0  5.0+-5.0  5.0+-5.0
lunch  1: draws   2.5   1.3  10.4   1.4  13.3 -> stall 5, reward  3.0
          beliefs  5.0+-5.0  5.0+-5.0  5.0+-5.0  5.0+-5.0  3.0+-1.0
...
lunch  4: draws   4.3   1.2   6.9   8.6   3.1 -> stall 4, reward  8.9
          beliefs  4.3+-1.0  2.8+-1.0  5.0+-5.0  8.8+-1.0  3.0+-1.0
...
lunch  8: draws   4.5   2.6  14.7   9.3   2.7 -> stall 3, reward  6.3
          beliefs  4.3+-1.0  2.8+-1.0  6.3+-1.0  9.1+-0.5  3.0+-1.0
...
== after   1 lunches: visits [0, 0, 0, 0, 1], beliefs 5.00+-5.00  5.00+-5.00  5.00+-5.00  5.00+-5.00  3.04+-0.98
== after   5 lunches: visits [1, 1, 0, 2, 1], beliefs 4.28+-0.98  2.84+-0.98  5.00+-5.00  9.63+-0.70  3.04+-0.98
== after  20 lunches: visits [1, 1, 1, 16, 1], beliefs 4.28+-0.98  2.84+-0.98  6.30+-0.98  8.19+-0.25  3.04+-0.98
== after 100 lunches: visits [1, 1, 3, 94, 1], beliefs 4.28+-0.98  2.84+-0.98  5.81+-0.57  8.11+-0.10  3.04+-0.98
Last lunch away from stall 4: lunch 59
```

Before any lunch, all five hills are the same: wide and flat (center 5, width 5). After one visit, a hill is already
much narrower (width about 1). Stall 4's hill gets narrower with every visit (0.7 after 2 visits, 0.25 after 16, 0.10
after 94) and sits highest. Stall 3 was untried and still wide after 7 lunches, so at lunch 8 its draw (14.7) won: one
visit, and its hill shrank to width 1 around 6.3. Stall 2 (quality 3) got one visit, at lunch 2, and never again: its
narrow hill around 2.8 almost never draws higher than stall 4's.

Honest note: this is one example run with seed 172, the same seed as the other programs (we did not pick it). Over
seeds 0 to 999, the median diner ate 94 of 100 lunches at stall 4 (this one: 94) and stopped leaving stall 4 after
lunch 19 (this one later: lunch 59). See `output.txt`.

## Step 4: One UCB diner: guess + bonus

```
uv run ucb_one_run.py
```

The diner first tries each stall once (an untried stall gets an endless score). Then, every lunch, it adds the bonus to
each guess and goes to the highest score:

```
after lunch 5, guesses: 7.5 2.0 6.9 7.8 3.3
lunch   6:  7.5+2.7=10.2  2.0+2.7= 4.6  6.9+2.7= 9.6  7.8+2.7=10.4  3.3+2.7= 5.9 -> stall 4, reward 10.0
lunch   7:  7.5+2.8=10.3  2.0+2.8= 4.8  6.9+2.8= 9.7  8.9+2.0=10.8  3.3+2.8= 6.0 -> stall 4, reward  7.1
lunch   8:  7.5+2.9=10.4  2.0+2.9= 4.8  6.9+2.9= 9.8  8.3+1.7=10.0  3.3+2.9= 6.1 -> stall 1, reward  5.3
...
lunch 100:  5.8+2.5= 8.3  2.0+4.3= 6.3  5.8+2.5= 8.2  8.0+0.4= 8.5  3.3+4.3= 7.5 -> stall 4, reward  7.8
after 100 lunches: visits per stall [3, 1, 3, 92, 1]
```

Stall 1 was lucky on its first lunch (7.5), so at lunch 8 its bonus pushed it just above stall 4: one more visit
(reward 5.3) and its guess fell to 6.4. Stall 4's bonus shrinks as the diner keeps eating there (2.7, then 2.0, 1.7,
... 0.4 at lunch 100). Stall 2's bonus grows slowly (4.3 by lunch 100), but 2.0 + 4.3 is still far below stall 4's
8.5, so the diner never wastes another lunch there. (The scores are rounded to one decimal, so two of them can look
equal, as at lunch 10.)

## Step 5: The race. 2000 diners, 1000 lunches each

```
uv run bandit_ucb_thompson.py
```

```
Hidden quality of stalls 1 to 5: [5.0, 3.0, 6.0, 8.0, 4.0] -> the best is stall 4
2000 diners, 1000 visits each, seed 172

epsilon 0.1: total regret 372.6, average reward 7.63, best stall on 88.5% of visits
optimistic : total regret  96.1, average reward 7.90, best stall on 97.0% of visits
UCB        : total regret  39.6, average reward 7.96, best stall on 98.6% of visits
Thompson   : total regret  22.7, average reward 7.98, best stall on 99.2% of visits

Total regret (lunch lost compared with always eating at stall 4) after this many visits:
visit   epsilon 0.1   optimistic          UCB     Thompson
   10          24.9         20.5         15.5         16.2
   50          79.1         67.8         21.7         18.9
  100         111.3         81.0         25.5         19.6
  500         232.3         92.9         35.2         21.6
 1000         372.6         96.1         39.6         22.7

Visits to stall 2 (quality 3, the worst) per diner, out of 1000 lunches:
epsilon 0.1: 22.4
optimistic :  5.1
UCB        :  1.5
Thompson   :  1.1

Saved the curves in curves.json
```

What it means:

- **Every strategy gets the same luck**: each one starts from the same seed and draws its random numbers in the same
  order (Thompson's draws come from a second generator, so they don't change the lunches). The epsilon 0.1 line is
  exactly episode 3's result: average reward 7.63, best stall on 88.5% of visits.
- **Epsilon 0.1 never stops paying**: its regret keeps growing in a straight line (about 0.28 per lunch at the end),
  because 1 lunch in 10 is still a random pick, also at stalls it knows are bad: 22.4 lunches at stall 2 per diner.
- **Optimistic** wastes lunches early (it must be disappointed by every stall first), then almost stops: 92.9 by lunch
  500, 96.1 by lunch 1000. It uses a fixed step of 0.1, so the high start fades slowly.
- **UCB** tries each stall once (regret 14 in the first 5 lunches), then explores only where it is unsure. Its regret
  still grows, but slowly (4.4 from lunch 500 to 1000).
- **Thompson** has the lowest total regret on this street, 22.7, and it nearly stops growing (1.1 from lunch 500 to
  1000). UCB was slightly ahead at lunch 10 (15.5 against 16.2).
- **Episode 3's question, answered**: stall 2, the known-bad stall, got 22.4 lunches per diner with epsilon 0.1, but
  about 1 with UCB (1.5) and Thompson (1.1): basically only the first try.

This is one street with one setting per strategy, not a verdict on which strategy is best everywhere. Try the changes
below to see how much the settings matter.

It also writes `curves.json`: the cumulative regret and the % at the best stall for each strategy, at visit 1 and
every 10th visit (101 points), plus the setup. The video draws its charts from this file.

## Step 6: Try it yourself

1. **A bigger bonus.** In `bandit_ucb_thompson.py`, change line 13 to `C = 5.0` and run it again. UCB now explores
   too much: total regret 175.6 (was 39.6), best stall on 93.9% of visits (was 98.6%), and 6.4 lunches at stall 2.
   Still much better than epsilon 0.1 (372.6), because it explores where it is unsure, not at random.
2. **A smaller bonus.** Change line 13 to `C = 0.5`. On this street UCB now does better than Thompson: total regret
   17.5 against 22.7, best stall on 99.4% of visits, exactly 1.0 lunch at stall 2 (only the first try). The stalls
   here are far apart compared with the luck of one lunch, so a little exploring is enough. On a harder street the
   small bonus is riskier: with stall 3 at 7.5 instead of 6, UCB with c = 0.5 ate at the best stall on 91.0% of
   visits, against 93.1% with c = 2 (see `output.txt`).

Each change also rewrites `curves.json`; change the line back (or download the file again) to get the original. The
full output, including these tests, is in `output.txt`.

## How the code works (every line commented)

**`one_run.py`** (33 lines): one Thompson diner, its belief hills printed

1. **The setup:** the same five hidden qualities, the starting hill (center 5, width 5) and the seed.
2. **Each lunch:** draw one random number from each hill (`rng.normal(center, width)`), go to the highest draw, get a
   reward = quality + luck, then update that stall's hill: center ≈ the average of its rewards, width = 1 / √(visits +
   0.04). (The 0.04 is the starting hill, 1 / 5²: it counts as a tiny fraction of one lunch.)
3. **The printout:** the first 20 lunches in full, the hills after 1, 5, 20 and 100 lunches, and the last lunch the
   diner ate somewhere other than stall 4.

**`ucb_one_run.py`** (25 lines): one UCB diner, its scores printed

1. **The setup:** the same qualities, c = 2 and the seed.
2. **Each lunch:** bonus = c × √(ln t / n) for every stall, score = guess + bonus (an untried stall gets an endless
   score), go to the highest score, get a reward, update the guess with the plain average (new = old + (1/n) × (reward
   − old)).
3. **The printout:** the guesses after the five first tries, then guess + bonus = score for lunches 6 to 12, 50 and 100.

**`bandit_ucb_thompson.py`** (76 lines): 2000 diners at once, four strategies

1. **The setup:** qualities, 2000 diners, 1000 lunches, seed, and one setting per strategy (epsilon 0.1; start 10 with
   step 0.1; c = 2; starting hill center 5, width 5).
2. **`play(name)`:** all 2000 diners eat together; each row of the `estimates` table is one diner's five guesses. Each
   lunch, the strategy turns the guesses into scores (the guesses themselves, guess + bonus, or one draw from each
   hill), the highest score wins (epsilon-greedy sometimes picks at random instead), and the guess of the chosen stall
   is updated. It records the regret, the share at the best stall and the average reward of every lunch.
3. **The summary:** total regret, average reward and % at the best stall for each strategy.
4. **The table:** total regret after 10, 50, 100, 500 and 1000 lunches.
5. **Stall 2:** the average number of lunches each diner spent at the worst stall.
6. **`curves.json`:** the cumulative regret and % best at 101 points, saved for the video's charts.

## Files

| File | What it does |
|---|---|
| `one_run.py` | One Thompson diner, 100 lunches: every draw, choice and belief hill (center and width) printed |
| `ucb_one_run.py` | One UCB diner, 100 lunches: guess + bonus = score for every stall at a few lunches |
| `bandit_ucb_thompson.py` | 2000 diners, 1000 lunches each, four strategies: total regret, average reward, % best, visits to stall 2 |
| `curves.json` | The curves written by `bandit_ucb_thompson.py` (cumulative regret and % best at 101 points per strategy) |
| `pyproject.toml`, `uv.lock` | The exact Python and NumPy versions we tested (used by uv) |
| `requirements.txt` | The same NumPy version, for pip users |
| `output.txt` | The real output of each program and of both "Try it yourself" changes |

If you prefer pip: `pip install -r requirements.txt`, then `python bandit_ucb_thompson.py` (or `python3` on Mac and
Linux). We checked it with Python 3.14: the same results.

License: MIT (see `LICENSE` in the main folder of this repository). NumPy is BSD licensed and is installed from its
official package, not included here.
