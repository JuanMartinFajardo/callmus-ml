# Training and evaluation

## Deep CFR (`train_cfr.py`)

The structure follows Brown et al. (2019). Per outer iteration `t`, for each of the two players:

1. **Traversals.** 1000 hands are dealt (`MusBettingEnv.reset()`) and the game tree is walked with
   *external sampling*: at the traversing player's nodes every legal action is explored, at the rival's
   nodes one action is sampled from the current strategy. Strategies come from regret matching on the
   output of the regret network.
2. **Data.** At the traversing player's nodes the vector of instantaneous regrets
   `v(a) − Σ σ(b) v(b)` is stored in the regret buffer with weight `t`. At the rival's nodes the current
   strategy is stored in the strategy buffer, also with weight `t`.
3. **Networks.** The regret network is **re-initialised** every iteration and trained from scratch on its
   buffer, as in the original algorithm. The strategy network is never reset and is the only one kept as
   the final agent. Both are trained for 2000 Adam steps (lr 1e-3, batch 1024) on a weighted squared
   error. The weights are `t · 2/T`, which gives Linear CFR.

Other details:

- Networks are MLPs, 3 hidden layers of 128 units (`redes_mus.py`). The strategy network ends in a
  softmax.
- Both buffers hold 100,000 entries and use **reservoir sampling**, so after `n` insertions every
  entry seen so far is kept with the same probability.
- Rewards are normalised to [−1, 1] by dividing the point difference by 40.
- The script can warm-start the strategy network from an earlier generation if
  `learn/cfr/deep_cfr_mus_bot_iter_1000.pth` exists, and resumes from `checkpoint_mus_cfr5_latest.pth`.
- Checkpoints of the strategy network are written every 50 iterations.

## Tabular CFR+ baseline (`solver_2p.py`)

A CFR+ solver with chance sampling and a full walk of the betting tree. It runs on
`solver_fast_engine.py`, a pure-function re-implementation of the betting tree and the count that is
much faster than `PartidaMus` (its docstring reports 10–100×). `tests/test_engine.py` checks it against the real engine, node by node,
on random play. The state is bucketed (score into 4 classes), and the table is shared with
`tabular_cfr_2p.py`, which is the older, slower sampled version.

## Measuring strength

- `arena.py`: matches to 40 points between two policies, seats swapped on alternate games. Reports wins and
  a Wilson 95 % interval.
- `tools/lbr_probe.py`: Local Best Response (Lisý and Bowling). A probe keeps a belief over the rival's
  hand, scores a restricted set of actions assuming the hand is then settled, and plays the best one. What it
  wins is a **lower bound** on exploitability.
- `exact_br_2p.py`: a responder that sees the rival's cards and plays its best full line against the fixed
  strategy. What it wins is an **upper bound**. Rival actions are sampled instead of expanded, so the value
  is a Monte Carlo estimate.
- Reading them together: LBR ≤ true exploitability ≤ clairvoyant best response. The gap between them is
  wide for this game (see the README).

## Known limitations of the encoding

The 18 inputs do not say whether Juego is being played as Punto (nobody has 31 or more). The legal-action
mask separates the cases when an action is chosen, but the network receives the same input in both.
