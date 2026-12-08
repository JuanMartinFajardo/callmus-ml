"""Piezas de Deep CFR: redes, buffer con reservoir sampling, regret matching y recorrido."""
import importlib
import random

import pytest
import torch

import redes_mus
from redes_mus import RegretNetwork, ReplayBuffer, StrategyNetwork, estado_a_vector


@pytest.fixture
def cfr():
    """train_cfr con el estado global limpio (redes, buffers y optimizadores nuevos)."""
    import train_cfr
    return importlib.reload(train_cfr)


def info_ejemplo():
    return {'es_mano': 1, 'cartas': [12, 10, 6, 1], 'indice_fase': 0, 'subida_pendiente': 0,
            'bote_grande': 0, 'bote_chica': 0, 'bote_pares': 0, 'apuesta_vista': 0,
            'puntos_propios': 20, 'puntos_rival': 10, 'rondas_mus': 2, 'descartes_rival': 1,
            'owner_grande': 0.5, 'owner_chica': 0.5, 'owner_pares': 0.5}


def test_codificacion_del_estado():
    v = estado_a_vector(info_ejemplo())[0]
    assert v.shape == (18,)
    assert v[0] == 1.0                                   # es_mano
    assert torch.allclose(v[1:5], torch.tensor([1.0, 10 / 12, 6 / 12, 1 / 12]))
    assert v[11] == pytest.approx(20 / 40) and v[12] == pytest.approx(10 / 40)


def test_la_red_de_estrategia_da_una_distribucion():
    net = StrategyNetwork(18)
    p = net(torch.rand(7, 18))
    assert p.shape == (7, 6)
    assert torch.allclose(p.sum(dim=1), torch.ones(7), atol=1e-5)
    assert (p >= 0).all()


def test_la_red_de_regrets_admite_valores_negativos():
    out = RegretNetwork(18)(torch.rand(64, 18))
    assert out.shape == (64, 6) and (out < 0).any()


def test_reservoir_sampling_no_favorece_lo_reciente():
    random.seed(0)
    buf = ReplayBuffer(capacidad=1000)
    n = 20000
    for i in range(n):
        buf.guardar(torch.zeros(1, 18), [0.0] * 6, i)
    assert len(buf) == 1000 and buf.items_vistos == n
    # Cada elemento tiene probabilidad capacidad/n de estar dentro, sea viejo o nuevo:
    # la mitad de lo guardado debe venir de la primera mitad del flujo (±5σ ≈ 0.08).
    de_la_primera_mitad = sum(1 for (_, _, it) in buf.buffer if it < n // 2) / 1000
    assert 0.42 < de_la_primera_mitad < 0.58


def test_el_muestreo_del_buffer_devuelve_lotes_con_la_forma_correcta():
    buf = ReplayBuffer(capacidad=50)
    for i in range(30):
        buf.guardar(estado_a_vector(info_ejemplo()), [float(i)] * 6, i + 1)
    estados, targets, pesos = buf.sample(16)
    assert estados.shape == (16, 18) and targets.shape == (16, 6) and pesos.shape == (16, 1)


def test_regret_matching(cfr, monkeypatch):
    class Fija(torch.nn.Module):
        def __init__(self, r):
            super().__init__()
            self.r = torch.tensor([r], dtype=torch.float32)

        def forward(self, x):
            return self.r

    x = torch.zeros(1, 18)
    # regrets positivos se normalizan; los negativos y las acciones ilegales valen 0
    monkeypatch.setattr(cfr, 'regret_net', Fija([-1.0, 2.0, 6.0, 5.0, 0, 0]))
    s = cfr.get_strategy_from_regret(x, [0, 1, 2])
    assert torch.allclose(s, torch.tensor([0, 0.25, 0.75, 0, 0, 0]))
    # sin regrets positivos se elige la acción legal de mayor regret
    monkeypatch.setattr(cfr, 'regret_net', Fija([-3.0, -2.0, -1.0, 0, 0, 0]))
    s = cfr.get_strategy_from_regret(x, [0, 1, 2])
    assert torch.allclose(s, torch.tensor([0, 0, 1.0, 0, 0, 0]))


def test_el_recorrido_guarda_regrets_coherentes(cfr):
    """En cada nodo propio, regret(a) = v(a) − Σ σ(b)·v(b). Ponderado por σ eso suma 0, así que
    el vector no puede tener todos sus regrets estrictamente positivos ni todos estrictamente
    negativos entre las acciones legales. Las ilegales valen 0, de modo que sobre el vector
    entero la comprobación es min ≤ 0 ≤ max (necesaria, no suficiente)."""
    random.seed(5)
    for _ in range(40):
        env = cfr.MusBettingEnv()
        env.reset()
        valor = cfr.traverse(env, 'IA_1', t=1)
        assert -1.0 <= valor <= 1.0
    assert len(cfr.regret_buffer) > 0 and len(cfr.strategy_buffer) > 0
    for _, regret, t in cfr.regret_buffer.buffer:
        assert len(regret) == 6 and t == 1
        assert min(regret) <= 1e-6 and max(regret) >= -1e-6
        assert all(abs(r) <= 2.0 for r in regret)    # recompensas normalizadas a [-1, 1]


def test_un_paso_de_entrenamiento_mueve_las_redes(cfr):
    random.seed(6)
    while len(cfr.regret_buffer) < cfr.BATCH_SIZE:
        env = cfr.MusBettingEnv()
        env.reset()
        cfr.traverse(env, 'IA_1', t=1)
        env = cfr.MusBettingEnv()
        env.reset()
        cfr.traverse(env, 'IA_2', t=1)
    antes = [p.clone() for p in cfr.regret_net.parameters()]
    l_r, l_s = cfr.train_networks(1)
    assert l_r > 0 and l_s > 0 and l_r == l_r and l_s == l_s
    assert any(not torch.equal(a, b) for a, b in zip(antes, cfr.regret_net.parameters()))
