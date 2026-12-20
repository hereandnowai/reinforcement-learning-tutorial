# Episode 3: Explore or exploit? Multi-armed bandits

Code for the video "Explore or Exploit? Multi-Armed Bandits", Reinforcement Learning Full Course, Episode 3 of 33,
by HERE AND NOW AI.

One street, five lunch stalls, no map. Each stall has a hidden average quality, and every lunch is a little better or
worse than that, by luck. Should you keep going back to the stall you already like, or try something new now and then?

- **Greedy** (epsilon 0): always go to the stall with the best guess so far. Never explore.
- **Epsilon-greedy** (epsilon 0.1 or 0.01): most of the time do the same, but with probability epsilon (1 lunch in 10,
  or 1 in 100) pick a stall at random, to explore.

After every lunch, the diner updates its guess for that stall with the incremental average:
**new guess = old guess + (1 / n) × (reward − old guess)**, where n is how many times it has eaten there.

It needs one library, NumPy, and runs in about a second on any normal laptop (no graphics card), on Mac, Windows and
Linux. The random numbers use a fixed seed (172), so you get exactly the same numbers as we did.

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

Open the folder `03-bandits` in your editor (for example Visual Studio Code), and open the terminal inside the editor
so it starts in that folder.

## Step 3: Watch one diner, lunch by lunch

The same command on Mac, Linux and Windows:

```
uv run one_run.py
```

The first time, uv downloads a recent Python if you don't have one, and installs **NumPy** (https://numpy.org/, free,
BSD license). Then two diners eat 15 lunches each, with the same luck. After every lunch you see the stall, the reward
and the five guesses (stalls 1 to 5). The start and the end:

```
--- epsilon 0.0 ---  guesses for stalls 1 to 5
lunch  1: stall 1 (greedy ), reward  5.8 |  5.8   0.0   0.0   0.0   0.0
...
lunch 15: stall 1 (greedy ), reward  6.7 |  5.4   0.0   0.0   0.0   0.0
after 15 lunches: visits per stall [15, 0, 0, 0, 0]

--- epsilon 0.1 ---  guesses for stalls 1 to 5
...
lunch  3: stall 5 (explore), reward  4.0 |  5.3   0.0   0.0   0.0   4.0
...
lunch  8: stall 4 (explore), reward  8.5 |  5.4   0.0   0.0   8.5   4.0
lunch  9: stall 4 (greedy ), reward  7.7 |  5.4   0.0   0.0   8.1   4.0
...
after 15 lunches: visits per stall [6, 0, 0, 8, 1]
```

The greedy diner tries stall 1 first, likes it well enough (its guess is above 0, the guess of every untried stall), and
never leaves: 15 lunches out of 15 at a stall of quality 5. The 0.1 diner wastes one lunch exploring stall 5, but at
lunch 8 it explores stall 4, the best one, and eats there from then on.

Honest note: we picked seed 172 for this file because it shows both lessons within 15 lunches. Over seeds 0 to 999,
the greedy diner got stuck on a stall that is not the best in 802 runs (about 4 in 5); in about 1 in 4 of those, the
0.1 diner found the best stall within the first 15 lunches. The next program does not depend on any lucky seed: it
averages 2000 diners.

## Step 4: 2000 diners, 1000 lunches each

```
uv run bandit_epsilon.py
```

```
Hidden quality of stalls 1 to 5: [5.0, 3.0, 6.0, 8.0, 4.0]
2000 diners, 1000 lunches each, seed 172

epsilon 0.0 : all 5.20, last 100 5.20, best stall 20.1%
epsilon 0.01: all 7.04, last 100 7.73, best stall 65.2%
epsilon 0.1 : all 7.63, last 100 7.72, best stall 88.5%

After this many lunches: average score (% at the best stall)
lunch   epsilon 0.0       epsilon 0.01      epsilon 0.1     
    1    5.21 (20.1%)       5.21 (20.2%)       5.21 (20.1%)    
   10    5.21 (20.1%)       5.31 (21.6%)       5.86 (32.9%)    
   50    5.22 (20.1%)       5.68 (28.8%)       7.15 (67.2%)    
  100    5.21 (20.1%)       5.98 (34.9%)       7.51 (81.7%)    
  500    5.20 (20.1%)       7.27 (70.6%)       7.72 (92.0%)    
 1000    5.24 (20.1%)       7.78 (88.4%)       7.75 (91.4%)    

Saved the curves in curves.json
```

What it means:

- **Greedy stays flat at about 5.2**, the average of the five stalls: each diner sticks with whichever stall it tried
  first, so only 1 diner in 5 (20%) ever eats at the best stall.
- **Epsilon 0.1 learns fast**: most diners find stall 4 within the first 100 lunches. But it keeps exploring 1 lunch in
  10 forever, so it can never reach more than about 92% at the best stall.
- **Epsilon 0.01 is slow but careful**: it needs hundreds of lunches to find stall 4, but it wastes fewer lunches
  later. By lunch 1000 it has caught up (7.73 against 7.72 over the last 100 lunches), and with more lunches it pulls
  ahead (we tried 3000 lunches: 7.97 against 7.72 over the last 100; see `output.txt`). Over the whole 1000 lunches,
  0.1 still ate better (7.63 against 7.04).

It also writes `curves.json`: the average reward and the % at the best stall for each epsilon, at lunch 1 and every
10th lunch (101 points). The video draws its charts from this file.

## Step 5: Try it yourself

1. **Explore more.** In `bandit_epsilon.py`, change line 9 to `EPSILONS = [0.0, 0.01, 0.1, 0.3]` and run it again.
   Epsilon 0.3 finds the best stall fastest (44.2% at the best stall after 10 lunches, against 32.9% for 0.1), but it
   keeps wasting 3 lunches in 10, so it ends lower: 7.16 over the last 100 lunches, against 7.72 for 0.1.
2. **Make two stalls close.** Change line 6 to `QUALITY = np.array([5.0, 3.0, 7.5, 8.0, 4.0])`, so stall 3 is almost as
   good as stall 4. Now it is harder to tell them apart: epsilon 0.1 picks the best stall on 85.1% of visits (was
   88.5%), and epsilon 0.01 on 57.8% (was 65.2%).

Each change also rewrites `curves.json`; change the line back (or download the file again) to get the original. The
full output, including these two tests, is in `output.txt`.

## How the code works (every line commented)

**`one_run.py`** (31 lines): one diner, step by step

1. **The stalls:** the same five hidden qualities as `bandit_epsilon.py`, and the seed.
2. **`one_run(epsilon)`:** start with five guesses of 0. For each of 15 lunches: roll the die to explore (with
   probability epsilon); otherwise take the stall with the highest guess (a tie is broken at random); get a reward =
   quality + luck; update that stall's guess with the incremental average; print the line.
3. **Two calls:** greedy (epsilon 0), then epsilon 0.1, with the same random numbers.

**`bandit_epsilon.py`** (66 lines): 2000 diners at once

1. **The setup:** five hidden qualities (stall 4 is the best, quality 8), 2000 diners, 1000 lunches, three epsilons, seed.
2. **`play(epsilon)`:** the same steps as `one_run.py`, but for all 2000 diners at the same time: each row of the
   `estimates` table is one diner's five guesses. After every lunch it records the average reward of all diners and the
   share who ate at the best stall.
3. **The summary:** for each epsilon, the average score over all lunches and over the last 100, and the % at the best
   stall.
4. **The table:** the average score and the % at the best stall after 1, 10, 50, 100, 500 and 1000 lunches.
5. **`curves.json`:** the same curves at 101 points, saved for the video's charts.

## Files

| File | What it does |
|---|---|
| `one_run.py` | One greedy diner and one epsilon 0.1 diner, 15 lunches each, every guess printed |
| `bandit_epsilon.py` | 2000 diners, 1000 lunches each, for epsilon 0, 0.01 and 0.1: average reward and % at the best stall |
| `curves.json` | The curves written by `bandit_epsilon.py` (average reward and % best at 101 points per epsilon) |
| `pyproject.toml`, `uv.lock` | The exact Python and NumPy versions we tested (used by uv) |
| `requirements.txt` | The same NumPy version, for pip users |
| `output.txt` | The real output of each program and of both "Try it yourself" changes |

If you prefer pip: `pip install -r requirements.txt`, then `python bandit_epsilon.py` (or `python3` on Mac and Linux).
We checked it with Python 3.14: the same results.

License: MIT (see `LICENSE` in the main folder of this repository). NumPy is BSD licensed and is installed from its
official package, not included here.
