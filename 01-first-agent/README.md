# Episode 1: Your first learning agent

Code for the video "How AI Learns From Rewards, Explained Simply", Reinforcement Learning Full Course, Episode 1 of 33,
by HERE AND NOW AI.

A cart with a pole balanced on top. Each step, the agent pushes the cart left or right, and it gets +1 for every step the
pole stays up (500 steps is a perfect score). Nobody tells the computer the rule. It learns two "knobs" from the score
alone, by trying small changes and keeping the ones that score better.

It runs on a normal laptop, with no graphics card, on Mac, Windows and Linux.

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

Open the folder `01-first-agent` in your editor (for example Visual Studio Code), and open the terminal inside the editor
so it starts in that folder.

## Step 3: Run it

```
uv run learn_cart.py
```

The first time, uv downloads a recent Python if you don't have one, and installs the two libraries the code needs:

- **Gymnasium** (https://gymnasium.farama.org/): practice worlds for reinforcement learning, including CartPole. Free, MIT license.
- **NumPy** (https://numpy.org/): fast math and random numbers. Free, BSD license.

Then it prints its learning, round by round. You should see exactly this start and end (the seed is 3, so everyone gets
the same numbers):

```
Start: knobs -0.83 -0.53, score 8.9
...
Round 36: knobs +1.22 +0.40, score 500.0  (kept)
Learned! It balances the pole for 500 steps after 36 rounds.
```

The full output is in `output.txt`. It saves the two learned knobs in `knobs.json`.

## Step 4: Watch it

```
uv run watch_cart.py
```

A window opens and your cart balances the pole with the knobs it just learned (500 steps). To compare, watch coin-flip
pushes, which fall in about 20 steps:

```
uv run watch_cart.py random
```

## Step 5: Try it yourself

In `learn_cart.py`, change the seed from `3` to `7` (`np.random.default_rng(7)`) and run it again. The random start is
luckier: it begins at a score of about 267 and learns in 16 rounds. A different path, but it still reaches 500.

## How the code works (learn_cart.py, under 50 lines, every line commented)

1. **Imports:** Gymnasium and NumPy.
2. **Setup:** create CartPole and the random numbers (seed 3).
3. **`choose()`, the policy:** lean score = lean knob × angle + tipping knob × tipping speed; push right if it's more than
   zero, else push left.
4. **`play()`:** plays 10 episodes from the same 10 starting positions and returns the average total reward.
5. **The learning loop (hill climbing):** nudge both knobs a little at random, play, keep the new knobs only if the score
   is better; stop at 500 or after 50 rounds; save the knobs.

## Extra programs

| File | What it does |
|---|---|
| `random_cart.py` | One episode with random pushes |
| `random_average.py` | 1,000 random episodes: average, longest, shortest |
| `rule_cart.py` | A hand-written rule (no learning) over 100 episodes |
| `rule_tests.py` | The hand-written rule with seven different weights |

Run any of them with `uv run <file>`. If you prefer pip: `pip install -r requirements.txt`, then `python <file>`.

## Files

| File | What it does |
|---|---|
| `learn_cart.py` | Learns the two knobs from the score alone |
| `watch_cart.py` | Opens a window and shows the learned (or random) cart |
| `pyproject.toml`, `uv.lock` | The exact Python and library versions we tested (used by uv) |
| `requirements.txt` | The same versions, for pip users |
| `output.txt` | The real output of each program from our test runs |

License: MIT (see `LICENSE`). Gymnasium is also MIT licensed.
