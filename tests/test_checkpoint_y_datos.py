"""La red desplegada (cfr5, iteración 2350) y las tablas de EV."""
import json
import random

import torch

from exact_br_2p import sigma_cfr
from mus_discard_chooser import get_best_discard_strategy
from mus_env import MusBettingEnv
from redes_mus import StrategyNetwork

PTH = 'learn/cfr/deep_cfr_mus_bot_cfr5_iter_2350.pth'


def test_el_checkpoint_carga_con_la_arquitectura_actual():
    net = StrategyNetwork(18)
    net.load_state_dict(torch.load(PTH, map_location='cpu'))


def test_la_politica_desplegada_solo_reparte_probabilidad_entre_acciones_legales():
    sigma = sigma_cfr(PTH)
    rng = random.Random(0)
    random.seed(0)
    env = MusBettingEnv()
    nodos = 0
    for _ in range(60):
        env.reset()
        done = False
        while not done:
            legales = env.get_valid_actions()
            dist = sigma(env, env.partida.turno_de)
            assert set(dist) == set(legales)
            assert abs(sum(dist.values()) - 1.0) < 1e-6 and min(dist.values()) >= 0
            nodos += 1
            _, _, done = env.step(rng.choice(legales))
    assert nodos > 100


def test_tabla_de_ev_y_probabilidades():
    d = json.load(open('learn/global_variables/mus_data.json'))
    # 330 manos = multiconjuntos de 4 cartas entre 8 valores distintos (3→12, 2→1)
    assert len(d['expected_values']) == len(d['probabilities']) == 330
    for clave, p in d['probabilities'].items():
        assert len(p) == 8 and all(0.0 <= x <= 1.0 for x in p)
        # ser mano nunca perjudica en cada lance (la mano gana los empates)
        assert all(p[i] >= p[i + 4] - 1e-9 for i in range(4)), clave
    # cuatro reyes: Grande segura, Chica imposible
    p = d['probabilities']['[12, 12, 12, 12]']
    assert p[0] == 1.0 and p[1] < 1e-3


def test_el_descarte_elegido_es_valido():
    ev = json.load(open('learn/global_variables/mus_data.json'))['expected_values']
    rng = random.Random(1)
    for _ in range(50):
        mano = rng.choices([1, 4, 5, 6, 7, 10, 11, 12], k=4)
        r = get_best_discard_strategy(my_hand=mano, ev_lookup_table=ev, am_i_mano=bool(rng.getrandbits(1)))
        tirar = [int(i) for i in r['best_action']['discard']]
        assert len(set(tirar)) == len(tirar) and all(0 <= i < 4 for i in tirar)
