"""Sanidad de las herramientas de evaluación: LBR (cota inferior) y mejor respuesta
clarividente (cota superior) sobre estrategias conocidas."""
import random

import exact_br_2p as X
import tools.lbr_probe as L


def uniforme(env, jugador):
    legales = env.get_valid_actions()
    return {a: 1.0 / len(legales) for a in legales}


def test_lbr_explota_a_un_rival_aleatorio():
    media, error, _ = L.medir('aleatorio', 200, 1, 80)
    assert media - 3 * error > 0


def test_la_cota_superior_es_positiva_contra_la_estrategia_uniforme():
    random.seed(0)
    media, error = X.medir_br(uniforme, 80, 3)
    assert media - 3 * error > 0


def test_la_cota_superior_domina_a_lbr_contra_la_estrategia_uniforme():
    """LBR ≤ explotabilidad real ≤ BR clarividente."""
    random.seed(0)
    br, e_br = X.medir_br(uniforme, 150, 4)
    lbr, e_lbr = X.medir_lbr(uniforme, 150, 80, 4)
    assert br + 3 * e_br > lbr - 3 * e_lbr
