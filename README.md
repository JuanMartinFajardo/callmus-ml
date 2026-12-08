# callmus-ml

The machine-learning code behind the bot at [callmus.com](https://callmus.com), an online platform for
Mus, a Spanish card game. This repository holds the game engine, the Deep CFR training loop, a tabular
CFR+ solver used as a baseline, and the tools used to measure how strong an agent is. It has no web
server, database or interface; those live in the private application repository.

It covers the **two-player** variant of Mus (a duel to 40 points). The 2v2 bot is not included.

## What is learned, and what is not

Only the **betting phase** is learned. A hand has four stages: deciding whether to discard ("mus"),
discarding, betting over four *lances* (Grande, Chica, Pares, Juego), and the count. In training and in the arena, mus/no-mus and discards are decided
with a lookup table of expected values per hand (`mus_discard_chooser.py`,
`learn/global_variables/mus_data.json`). Betting is where bluffing happens, so that is what the Deep CFR
network handles. Bets are discretised: every bet and raise is 2 points.

Training states are synthetic: `MusBettingEnv.reset()` deals a hand, plays the mus/discard stage with the
tables, and draws each player's score uniformly in 0–39 and the number of previous mus rounds in 0–4.

More detail in [docs/game.md](docs/game.md) and [docs/training.md](docs/training.md).

## Layout

| File | What it is |
| --- | --- |
| `mus_mecanicas.py` | Game engine: deck, hand comparison, bets, the count (`PartidaMus`) |
| `mus_env.py` | `MusBettingEnv`: the betting game as a CFR environment (legal actions, information set, `clone`) |
| `mus_discard_chooser.py` | Expected value per hand and best discard; generates `mus_data.json` |
| `redes_mus.py` | Regret and strategy networks, state encoder (18 inputs), reservoir-sampled replay buffer |
| `train_cfr.py` | Deep CFR training loop (external sampling, Linear CFR weights) |
| `tabular_cfr_2p.py`, `solver_2p.py`, `solver_fast_engine.py` | Tabular CFR+ over a bucketed state, with a fast re-implementation of the betting tree |
| `arena.py` | Head-to-head matches between two agents, seats swapped, Wilson confidence interval |
| `tools/lbr_probe.py`, `exact_br_2p.py` | Exploitability bounds: Local Best Response (lower) and a clairvoyant best response (upper) |
| `learn/cfr/deep_cfr_mus_bot_cfr5_iter_2350.pth` | Strategy network that is the default bot in the application |
| `results/` | Raw output of the evaluations quoted below |
| `tests/` | 29 tests, about 5 seconds |

Comments and identifiers are in Spanish, as in the original code. The documentation is in English.

## Running it

```bash
pip install -r requirements.txt
python3 -m pytest                       # run from the repository root

# Deep CFR training (defaults: 5000 iterations x 2 players x 1000 traversals; slow)
python3 train_cfr.py --iterations 2 --traversals 30      # quick smoke run

# Exploitability bounds for a trained network
python3 exact_br_2p.py --cfr learn/cfr/deep_cfr_mus_bot_cfr5_iter_2350.pth --manos 400

# Match between two agents (.pth network or .pkl tabular checkpoint)
python3 arena.py --m1 learn/cfr/deep_cfr_mus_bot_cfr5_iter_2350.pth --m2 <other.pth> --n 200
```

Scripts read `learn/...` paths relative to the repository root. The tabular solver checkpoint used below
is about 670 MB and is not included; `solver_2p.py` produces one (`--score-buckets 4 --minutos 600` was
the run used).

## Results

The network evaluated here is `cfr5` at iteration 2350 of a 5000-iteration schedule, the default checkpoint in the application code.

**Match play** (`results/arena_cfr5_vs_tabular_solver.log`). 1000 games to 40 points against a tabular
CFR+ solver (4 score buckets, 1,088,008 iterations, about 10 hours of training), seats swapped every
game. The network won 598 (59.8 %, 95 % interval 56.7–62.8 %). Both agents use the same mus and discard
tables, so this compares betting only.

**Exploitability bounds** (400 hands, `results/exploitability_*.log`), in points per hand:

| Agent | LBR (lower bound) | Clairvoyant best response (upper bound) |
| --- | --- | --- |
| Deep CFR network, iteration 2350 | −2.41 ± 0.72 | 8.38 ± 0.44 |
| Tabular solver | −1.47 ± 1.33 | 12.86 ± 0.43 |

LBR's estimate is negative for both agents (the probe lost points against them), and the network's upper bound is lower than the tabular
solver's. That is all these numbers support. The upper bound lets the responder see the opponent's cards,
so it is far above zero even for a perfect strategy; the true exploitability lies somewhere in
[0, 8.4]. They do not show that the network is close to a Nash equilibrium. A tighter bound would need an
exact best response computed per information set, which is not implemented here.

## Limitations

- Betting only; mus and discard decisions are heuristic, and bet sizes are fixed.
- Training starts from synthetic scores and mus counts, not from the distribution seen in real games.
- The tabular baseline buckets the score into 4 classes, so beating it says less than beating an exact
  solution of the game would.
- The strategy network is trained with a weighted mean-squared error on the average strategy. No
  ablations on the architecture or the hyper-parameters are included.
- The 29 tests check the rules against the standard hand rankings, environment invariants, the Deep CFR
  components and the evaluation tools. They do not prove convergence of the training.

## Differences from the application code

Changes made when extracting this repository: removed the card-image paths from `mus_mecanicas.py` and
`mus_log.py`; moved the checkpoint-resume and logging code in `train_cfr.py` under `__main__` so the module
can be imported, made tensorboard optional, added `--iterations` and `--traversals`, and initialised the
loss values that were undefined when the buffers were smaller than a batch; made `tools/lbr_probe.py` read
`mus_data.json` directly instead of importing the 2v2 bot; changed the default models in `arena.py`.
Nothing in the game rules or the training algorithm was changed.

## References

Brown, Lerer, Gross, Sandholm. *Deep Counterfactual Regret Minimization.* ICML 2019,
[arXiv:1811.00164](https://arxiv.org/abs/1811.00164).
Lisý, Bowling. *Equilibrium Approximation Quality of Current No-Limit Poker Bots.* 2017 (Local Best Response).

## License

AGPL-3.0, as the application. See `LICENSE`.
