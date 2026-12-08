#!/usr/bin/env python3
"""Fase 1.5 — Graduación de explotabilidad 2p por BRACKET [LBR, BR-clarividente].

El "número real" que perseguíamos ("¿cómo de lejos del Nash está mi bot?") sin
reentrenar NADA: lee una estrategia ya entrenada y la gradúa.

Idea del bracket:
  * LBR (`tools/lbr_probe.py`): mira UN paso y acciones restringidas -> **cota
    INFERIOR** de explotabilidad. Si LBR saca N, el bot es explotable ≥ N.
  * BR-clarividente (este módulo): el que responde VE la mano rival y juega su
    mejor secuencia completa contra la estrategia fija -> **cota SUPERIOR** (es
    demasiado fuerte: en el juego real no ve las cartas). Explotabilidad real
    ≤ este número.

Entonces:  LBR  ≤  explotabilidad real  ≤  BR-clarividente.

Un bracket estrecho ya dice mucho; el best-response EXACTO agregado por info-set
(que estrecha el techo hasta la explotabilidad real) es el siguiente escalón, más
caro de código. La unidad es puntos/mano, la misma que arena y LBR.

Gradúa dos familias de estrategia (interfaz `sigma(env, jugador) -> {accion: prob}`):
  * tabular  — tabla de `tabular_cfr_2p.py` (checkpoint .pkl)
  * cfr      — red Deep CFR de la línea cfr5 (checkpoint .pth)

    python3 exact_br_2p.py --tabular learn/jobs/<id>/checkpoint.pkl --manos 400
    python3 exact_br_2p.py --cfr learn/cfr/deep_cfr_mus_bot_cfr5_iter_2500.pth
    python3 exact_br_2p.py --cfr ...  --sin-lbr        # solo cota superior
"""

import argparse
import os
import pickle
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mus_env import MusBettingEnv                      # noqa: E402
import tabular_cfr_2p as T                             # noqa: E402

OTRO = {'IA_1': 'IA_2', 'IA_2': 'IA_1'}


# ==========================================================================
# Proveedores de estrategia  sigma(env, jugador) -> dict accion->prob
# ==========================================================================
def sigma_tabular(tabla, cfg):
    """`tabla` = strat_sum del checkpoint (dict key->np.array(6))."""
    def sigma(env, jugador):
        info = env.get_information_set()
        legal = env.get_valid_actions()
        legal_idx = [T.AM[a] for a in legal]
        key = T.clave(info, cfg)
        S = tabla.get(key)
        if S is None or float(np.maximum(S, 0)[legal_idx].sum()) <= 0:
            return {a: 1.0 / len(legal) for a in legal}
        pos = np.maximum(S, 0)
        tot = pos[legal_idx].sum()
        return {a: float(pos[T.AM[a]] / tot) for a in legal}
    return sigma


def sigma_cfr(ruta_pth):
    """Red StrategyNetwork de la línea cfr5. Mapea info-set -> estrategia igual
    que hace el entrenamiento (redes_mus.estado_a_vector)."""
    import torch
    from redes_mus import StrategyNetwork, estado_a_vector
    net = StrategyNetwork(18)
    estado = torch.load(ruta_pth, map_location='cpu')
    if isinstance(estado, dict) and 'strategy_net_state' in estado:
        estado = estado['strategy_net_state']
    net.load_state_dict(estado)
    net.eval()

    def sigma(env, jugador):
        info = env.get_information_set()
        legal = env.get_valid_actions()
        legal_idx = [T.AM[a] for a in legal]
        with torch.no_grad():
            vec = estado_a_vector(info)
            out = net(vec).squeeze(0).numpy()
        pos = np.maximum(out[legal_idx], 0)
        if pos.sum() <= 0:
            return {a: 1.0 / len(legal) for a in legal}
        pos = pos / pos.sum()
        return {a: float(pos[j]) for j, a in enumerate(legal)}
    return sigma


# ==========================================================================
# Best response CLARIVIDENTE (cota superior): el que responde ve las cartas.
#
# En los nodos del rival MUESTREAMOS una acción de su estrategia fija (en vez de
# expandir la expectativa completa): expandir todas las ramas del rival hace
# explotar el árbol (cadenas envidar→subir a lo largo de 4 lances). El promedio
# sobre `manos` absorbe esa varianza y la cota sigue siendo superior porque el
# que responde SÍ maximiza con pleno conocimiento de las cartas.
# ==========================================================================
def br_clarividente(env, responder, sigma_opp, rng):
    p = env.partida
    if p.fase == 'recuento':
        p.calcular_recuento()
        return float(p.estado[responder]['puntos']
                     - p.estado[OTRO[responder]]['puntos'])
    legal = env.get_valid_actions()
    if not legal:
        return 0.0
    if p.turno_de == responder:
        mejor = -1e9
        for a in legal:
            c = env.fork(); c.step(a)
            mejor = max(mejor, br_clarividente(c, responder, sigma_opp, rng))
        return mejor
    # turno del rival: MUESTREA una acción de su estrategia fija
    dist = sigma_opp(env, p.turno_de)
    a = rng.choices(legal, weights=[dist.get(x, 0.0) for x in legal], k=1)[0]
    env.step(a)
    return br_clarividente(env, responder, sigma_opp, rng)


def medir_br(sigma_opp, manos, semilla, repeticiones=4):
    rng = random.Random(semilla)
    deltas = []
    for k in range(manos):
        semilla_mano = rng.randrange(1 << 30)
        responder = 'IA_1' if k % 2 == 0 else 'IA_2'
        # Varias muestras del rival por reparto para bajar la varianza del techo.
        for _ in range(repeticiones):
            random.seed(semilla_mano)            # mismo reparto/score
            env = MusBettingEnv(); env.reset()
            deltas.append(br_clarividente(env, responder, sigma_opp, rng))
    m = float(np.mean(deltas))
    e = float(np.std(deltas) / np.sqrt(len(deltas)))
    return m, e


# ==========================================================================
# LBR (cota inferior) reutilizando tools/lbr_probe.py con sigma como rival
# ==========================================================================
def medir_lbr(sigma_opp, manos, muestra, semilla):
    import tools.lbr_probe as lbr

    def rival(motor, jugador, rng):
        vista = MusBettingEnv.__new__(MusBettingEnv)
        vista.partida = motor
        if motor.turno_de != jugador:
            return None
        legal = vista.get_valid_actions()
        if not legal:
            return None
        dist = sigma_opp(vista, jugador)
        return rng.choices(legal, weights=[dist.get(a, 0.0) for a in legal], k=1)[0]

    lbr.RIVALES['sigma_graduada'] = rival
    m, e, _ = lbr.medir('sigma_graduada', manos, semilla, muestra)
    return m, e


# ==========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tabular', help='checkpoint .pkl de tabular_cfr_2p')
    ap.add_argument('--cfr', help='checkpoint .pth de la red cfr5')
    ap.add_argument('--manos', type=int, default=400)
    ap.add_argument('--lbr-muestra', type=int, default=250)
    ap.add_argument('--semilla', type=int, default=17)
    ap.add_argument('--sin-lbr', action='store_true')
    args = ap.parse_args()

    if not args.tabular and not args.cfr:
        ap.error('da --tabular <pkl> o --cfr <pth>')

    if args.tabular:
        with open(args.tabular, 'rb') as f:
            d = pickle.load(f)
        sigma = sigma_tabular(d['strat_sum'], d['cfg'])
        etiqueta = f"tabular {os.path.basename(args.tabular)} (iter {d.get('iter')})"
    else:
        sigma = sigma_cfr(args.cfr)
        etiqueta = f"cfr {os.path.basename(args.cfr)}"

    print(f"Graduando: {etiqueta} · {args.manos} manos")
    print("-" * 60)

    lbr_m = lbr_e = None
    if not args.sin_lbr:
        lbr_m, lbr_e = medir_lbr(sigma, args.manos, args.lbr_muestra, args.semilla)
        print(f"  LBR (cota INFERIOR):        {lbr_m:6.3f} ± {lbr_e:.3f} pts/mano")

    br_m, br_e = medir_br(sigma, args.manos, args.semilla)
    print(f"  BR-clarividente (cota SUP): {br_m:6.3f} ± {br_e:.3f} pts/mano")
    print("-" * 60)
    if lbr_m is not None:
        print(f"  => explotabilidad ∈ [{max(0,lbr_m):.3f}, {br_m:.3f}] pts/mano")
    print("  (cuanto más cerca de 0 el techo, más cerca del Nash está la estrategia)")


if __name__ == '__main__':
    main()
