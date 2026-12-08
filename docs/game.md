# The game as the code implements it

Two players, Mano (leads, wins ties) and Postre (the dealer). The game is played to **40 points**.
Source of truth: `mus_mecanicas.py` (`PartidaMus`).

## Cards

Spanish deck of 40 cards, values 1–7, 10 (sota), 11 (caballo), 12 (rey). For comparison the **3s count as
kings and the 2s as aces** (`get_valores_mus`), so a hand is one of the 330 multisets of 4 values taken
from {1, 4, 5, 6, 7, 10, 11, 12}. The tables in `learn/global_variables/mus_data.json` are indexed by
those 330 hands.

## A hand

1. Each player receives 4 cards. Postre speaks first: *mus* (discard and draw) or *no mus*. Rounds of
   mus repeat until someone cuts.
2. The four lances are played in order, with betting in each:
   - **Grande**: highest cards, compared from the top card down.
   - **Chica**: lowest cards, compared from the bottom card up.
   - **Pares**: only if both have a pair. Par < medias (three equal) < duples (two pairs or four equal).
   - **Juego**: only for hands whose points sum to 31 or more (figures and 3s count 10, aces and 2s count 1).
     Order 31, 32, 40, 37, 36, 35, 34, 33. If nobody has 31 or more, the lance is played as **Punto**:
     the highest sum wins.
   Ties go to Mano.
3. Count, in lance order. A hand ends when someone reaches 40.

## Betting

Actions in `MusBettingEnv`: `pasar`, `envidar` (bet 2), `ver` (call), `nover` (fold), `subir` (raise 2),
`ordago` (all-in for the game). Rules enforced by `get_valid_actions`:

- A player without pares (or without juego, when it is not being played as Punto) can only pass or fold.
- If both pass, the lance is settled at the count, and Grande and Chica pay 1 point.
- On a fold the bettor collects the *deje*: what had already been accepted, or 1 if nothing had.
- A fold is turned into a call if the deje would give the rival 40 points.
- An accepted órdago pays the lance winner enough to reach 40.

At the count the winner of each lance collects what was called plus a premium: pares 1 (par), 2 (medias),
3 (duples); juego 3 with 31 and 2 otherwise; punto 1.

## Information set (input to the network)

`MusBettingEnv.get_information_set()` returns the data below, and `estado_a_vector` turns it into
18 numbers in [0, 1].

| Inputs | Content | Scaling |
| --- | --- | --- |
| 1 | Is Mano | 0/1 |
| 4 | Own cards, values sorted high to low | / 12 |
| 1 | Lance index | / 3 |
| 1 | Pending raise (órdago counts as 40) | / 40 |
| 3 | Pots of Grande, Chica, Pares | / 40 each |
| 1 | Bet already seen | / 40 |
| 2 | Own and rival score | / 40 each |
| 1 | Rounds of mus before betting | / 5, capped at 1 |
| 1 | Cards the rival discarded last | / 4 |
| 3 | Who is winning Grande, Chica, Pares so far | 1 mine, 0 rival, 0.5 undecided |

Reward at the end of a hand: (own points − rival points) / 40.
