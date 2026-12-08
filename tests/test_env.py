"""MusBettingEnv: el entorno de apuestas sobre el que se entrena Deep CFR."""
import random

import torch

from mus_env import MusBettingEnv
from redes_mus import estado_a_vector


def jugar_al_azar(env, rng):
    env.reset()
    done = False
    pasos = 0
    while not done:
        legales = env.get_valid_actions()
        assert legales, "un nodo no terminal siempre tiene alguna acción legal"
        _, _, done = env.step(rng.choice(legales))
        pasos += 1
        assert pasos < 200, "la mano no termina"
    return env.partida


def test_manos_aleatorias_terminan_y_los_puntos_son_validos():
    rng = random.Random(0)
    random.seed(0)
    env = MusBettingEnv()
    for _ in range(300):
        p = jugar_al_azar(env, rng)
        for j in ("IA_1", "IA_2"):
            assert 0 <= p.estado[j]['puntos'] <= 40


def test_el_vector_de_estado_tiene_18_dimensiones_en_0_1():
    rng = random.Random(1)
    random.seed(1)
    env = MusBettingEnv()
    for _ in range(100):
        env.reset()
        done = False
        while not done:
            v = estado_a_vector(env.get_information_set())
            assert v.shape == (1, 18)
            assert torch.isfinite(v).all()
            assert float(v.min()) >= 0.0 and float(v.max()) <= 1.0
            _, _, done = env.step(rng.choice(env.get_valid_actions()))


def test_acciones_legales_coherentes_con_la_apuesta_pendiente():
    rng = random.Random(2)
    random.seed(2)
    env = MusBettingEnv()
    for _ in range(200):
        env.reset()
        done = False
        while not done:
            legales = env.get_valid_actions()
            pendiente = env.partida.subida_pendiente != 0
            if pendiente:
                assert 'ver' in legales and 'pasar' not in legales and 'envidar' not in legales
            else:
                assert 'ver' not in legales and 'nover' not in legales and 'subir' not in legales
            _, _, done = env.step(rng.choice(legales))


def test_clone_bifurca_sin_tocar_el_original():
    random.seed(3)
    env = MusBettingEnv()
    env.reset()
    antes = env.get_information_set()
    legales = env.get_valid_actions()
    copia = env.clone()
    copia.step(legales[-1])
    assert env.get_information_set() == antes
    assert env.get_valid_actions() == legales


def test_misma_semilla_misma_mano():
    def correr():
        random.seed(42)
        rng = random.Random(42)
        env = MusBettingEnv()
        p = jugar_al_azar(env, rng)
        return p.estado['IA_1']['puntos'], p.estado['IA_2']['puntos']
    assert correr() == correr()
