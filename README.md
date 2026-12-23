# Reinforcement Learning Full Course in Python: Learn How AI Learns From Rewards (Gymnasium, CartPole, uv)

**HERE AND NOW AI** · *AI is Good*

Free, tested, step-by-step code for the **Reinforcement Learning Full Course** on the
[HERE AND NOW AI YouTube channel](https://youtube.com/@hereandnow_ai), explained simply for everyone. Every program runs
on a normal laptop (no graphics card) on Mac, Windows and Linux, and every line has a comment in plain English.

## Episodes

| # | Topic | Code |
|---|---|---|
| 1 | How AI learns from rewards: your first learning agent balances a pole on a cart, from the score alone | [01-first-agent](01-first-agent) |
| 2 | Returns and discounting: why a robot walks past a nearby coin, and what gamma does | [02-grid-world](02-grid-world) |
| 3 | Explore or exploit: multi-armed bandits, why a little random exploring beats always picking your favorite | [03-bandits](03-bandits) |
| 4 | Smarter exploring: UCB and Thompson sampling, why it pays to explore where you're unsure, not at random | [04-ucb-thompson](04-ucb-thompson) |

Each folder has its own `README.md` (the handout) and an `output.txt` with the real output we got when we ran it.

## Quick start

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) (free; it installs Python and the libraries for you).

```bash
git clone https://github.com/hereandnowai/reinforcement-learning-tutorial.git
cd reinforcement-learning-tutorial/01-first-agent
uv run learn_cart.py      # the cart learns its two knobs from the score alone (36 rounds)
uv run watch_cart.py      # a window opens: watch it balance the pole
```

No git? On this page, click **Code**, then **Download ZIP**, unzip it, and open the `01-first-agent` folder.

## About HERE AND NOW AI

HERE AND NOW AI teaches AI, generative AI and agentic AI, explained simply.

- Website: https://hereandnowai.com
- Email: info@hereandnowai.com
- Phone: +91 996 296 1000
- YouTube: https://youtube.com/@hereandnow_ai

## License

[MIT](LICENSE). Gymnasium (MIT) and NumPy (BSD) are installed from their official packages, not included here.
