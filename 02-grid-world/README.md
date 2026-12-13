# Episode 2: Rewards, returns and discounting

Code for the video "Rewards, Returns and Discounting Explained", Reinforcement Learning Full Course, Episode 2 of 33,
by HERE AND NOW AI.

Pip the delivery robot lives on an 8 x 8 grid, like a chessboard. A small coin (+1) sits right next to the start, and a
big prize (+10) sits in the far corner. Two robots follow two different rules: the coin grabber takes the coin at once;
the long-route robot walks past it, 7 tiles down and 7 tiles right, and picks up the prize on its 14th move. Which one
did better? It depends on how much the future counts: the discount factor, gamma.

Plain Python, nothing to install except uv. No randomness, so you get exactly the same numbers as we did. It runs on any
normal laptop, on Mac, Windows and Linux.

## Step 1: Install uv

uv is a free tool that sets up Python for you.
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

Open the folder `02-grid-world` in your editor (for example Visual Studio Code), and open the terminal inside the editor
so it starts in that folder.

## Step 3: Meet the grid world

The same command on Mac, Linux and Windows:

```
uv run grid_world.py
```

The first time, uv downloads a recent Python if you don't have one. Then each robot prints its rewards and its path
(P = start, c = coin, $ = prize, * = a tile it walked on):

```
Coin grabber: rewards [1], moves 1, total 1
P c . . . . . .
. . . . . . . .
. . . . . . . .
. . . . . . . .
. . . . . . . .
. . . . . . . .
. . . . . . . .
. . . . . . . $

Long-route robot: rewards [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 10], moves 14, total 10
P c . . . . . .
* . . . . . . .
* . . . . . . .
* . . . . . . .
* . . . . . . .
* . . . . . . .
* . . . . . . .
* * * * * * * $
```

## Step 4: Add up the rewards, with discounting

```
uv run returns.py
```

It computes the return G = r0 + gamma × r1 + gamma² × r2 + ... for both robots, for three values of gamma:

```
Coin grabber rewards: [1]
Long-route rewards:   [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 10]

gamma 1.0: coin grabber 1.00, long route 10.00  ->  the long-route robot wins
gamma 0.9: coin grabber 1.00, long route 2.54  ->  the long-route robot wins
gamma 0.8: coin grabber 1.00, long route 0.55  ->  the coin grabber wins
```

The +10 arrives on the 14th move, so it waits 13 steps and counts as 10 × gamma¹³. With gamma 0.9 that is still 2.54,
more than the coin. With gamma 0.8 it shrinks to 0.55, and the coin right now wins. The two robots tie when
gamma¹³ = 0.1, at gamma of about 0.84.

## Step 5: Try it yourself

1. In `returns.py`, change the gammas `[1.0, 0.9, 0.8]` to `[0.85, 0.83]` and run it again. At 0.85 the long route
   still wins (1.21); at 0.83 the coin grabber wins (0.89). The switch sits in between, at about 0.84.
2. Or make the coin bigger: change `coin_grabber = [1]` to `coin_grabber = [3]`. Now the coin grabber wins even with
   gamma 0.9 (3.00 against 2.54).

The full output, including these two tests, is in `output.txt`.

## How the code works (every line commented)

**`grid_world.py`** (52 lines)

1. **The world:** the grid size (8 x 8), the start tile, the two rewards (coin +1, prize +10) and the four moves.
2. **`step()`, the rule of the world:** move one tile; if that would leave the grid, stay put; get the reward of the
   new tile; picking up the coin or the prize ends the trip (the episode).
3. **Two policies (a rule for every tile):** `coin_grabber()` always heads for the coin; `long_route()` goes down to the
   bottom row, then right to the prize.
4. **`run()`:** lets a robot follow its policy until the trip ends, then prints its rewards and draws its path.

**`returns.py`** (28 lines)

1. **Two fixed reward lists:** the same ones `grid_world.py` prints (`[0] * 13 + [10]` means thirteen zeros, then a ten).
2. **`discounted_return()`:** each reward that is t steps away counts as gamma to the power t times its value; add them up.
3. **The loop:** for gamma 1.0, 0.9 and 0.8, compute both returns and print which robot wins.

## Files

| File | What it does |
|---|---|
| `grid_world.py` | The 8 x 8 grid world, two robots with two policies, their rewards and paths |
| `returns.py` | The discounted return of both robots for gamma 1.0, 0.9 and 0.8 |
| `pyproject.toml`, `uv.lock` | The Python version we tested (used by uv); no extra libraries |
| `output.txt` | The real output of each program from our test runs |

If you already have Python 3.12 or newer, `python returns.py` (or `python3 returns.py` on Mac and Linux) works too.

## Further reading

Returns, episodes and discounting are covered in Chapter 3 of *Reinforcement Learning: An Introduction* (2nd edition),
which its authors share free on their official page: http://incompleteideas.net/book/the-book-2nd.html

License: MIT (see `LICENSE` in the main folder of this repository).
