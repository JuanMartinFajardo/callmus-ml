#!/usr/bin/env python3
"""Fase 1.5 — Piloto: CFR+ tabular sobre el juego de apuestas de 2 jugadores.

Objetivo del PILOTO (no del solve definitivo): medir la **velocidad de
convergencia** — ε (cota inferior LBR, en puntos/mano) frente a **tiempo de
pared** — para poder elegir a ojo cuántos buckets de score usar antes de lanzar
la corrida larga de noche. Con la pendiente real en TU M1, la estimación deja de
ser el "una noche" del roadmap y pasa a ser un número.

Qué es y qué NO es:
  * SÍ: External-sampling MCCFR con flooring CFR+ (regrets ≥ 0) y promedio lineal
    (LCFR), tabla en RAM, reutilizando el motor real (`MusBettingEnv`) para no
    reimplementar reglas. Checkpoint reanudable. Cancelación limpia por SIGTERM.
  * NO: el `exact_br_2p.py` (best-response EXACTO) de la fase 1.5 definitiva. Aquí
    la ε se estima con LBR (cota inferior barata, ya existente en
    `tools/lbr_probe.py`); sirve de sobra para comparar bucketings entre sí.

El info-set se construye desde `MusBettingEnv.get_information_set()` y se
BUCKETIZA el marcador según `CONFIG['score_buckets']` — ese es justo el mando que
el piloto existe para calibrar.

Ejecutar suelto (calibración manual):
    python3 tabular_cfr_2p.py --score-buckets 4 --iters 400 --eval-cada 40
    python3 tabular_cfr_2p.py --score-buckets 8 --minutos 30      # piloto de 30 min

Bajo el panel (lo hace el orquestador; escribe estado/métricas para la web):
    python3 tabular_cfr_2p.py --job-dir learn/jobs/<id> --score-buckets 8 ...
"""

import argparse
import json
import os
import pickle
import random
import sys
import time
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mus_env import MusBettingEnv  # noqa: E402

# ---------------------------------------------------------------------------
# Configuración por defecto (un dict arriba, como el resto de entrenadores).
# ---------------------------------------------------------------------------
CONFIG = {
    'score_buckets': 8,     # buckets sobre 0..39 por jugador (EL mando a calibrar)
    'use_owners': True,     # incluir propiedad de botes en el info-set
    'use_rondas_mus': False,
    'linear': True,         # promedio de estrategia ponderado por iteración (LCFR)
    'iters': 2000,          # tope de iteraciones (0 => sin tope, usar --minutos)
    'minutos': 0.0,         # tope por tiempo de pared en min (0 => sin tope)
    'eval_cada': 50,        # cada cuántas iteraciones medir LBR
    'lbr_manos': 800,       # manos por medición LBR (barato)
    'lbr_muestra': 200,     # tamaño de creencia de la sonda
    'ckpt_cada': 100,       # cada cuántas iteraciones guardar checkpoint
    'semilla': 17,
}

ACCIONES = ['pasar', 'envidar', 'ver', 'nover', 'subir', 'ordago']
AM = {a: i for i, a in enumerate(ACCIONES)}
NA = len(ACCIONES)


# ---------------------------------------------------------------------------
# Info-set: clave hashable a partir del dict del entorno, con score bucketizado.
# ---------------------------------------------------------------------------
def _bucket(pts, nb):
    if nb >= 40:
        return int(pts)
    return min(nb - 1, int(pts) * nb // 40)


def clave(info, cfg):
    nb = cfg['score_buckets']
    k = [
        info['es_mano'],
        tuple(info['cartas']),
        info['indice_fase'],
        info['subida_pendiente'],
        info['apuesta_vista'],
        _bucket(info['puntos_propios'], nb),
        _bucket(info['puntos_rival'], nb),
    ]
    if cfg['use_owners']:
        k += [info['owner_grande'], info['owner_chica'], info['owner_pares']]
    if cfg['use_rondas_mus']:
        k.append(min(int(info.get('rondas_mus', 0)), 4))
    return tuple(k)


# ---------------------------------------------------------------------------
# Regret matching+ : de regrets (ya ≥0 por CFR+) a estrategia sobre las legales.
# ---------------------------------------------------------------------------
def estrategia_rm(regret_vec, legal_idx):
    sigma = np.zeros(NA)
    pos = np.array([max(regret_vec[i], 0.0) for i in legal_idx])
    s = pos.sum()
    if s > 0:
        for j, i in enumerate(legal_idx):
            sigma[i] = pos[j] / s
    else:
        for i in legal_idx:
            sigma[i] = 1.0 / len(legal_idx)
    return sigma


class SolverTabular:
    def __init__(self, cfg):
        self.cfg = cfg
        self.regrets = defaultdict(lambda: np.zeros(NA))       # R+[I][a]
        self.strat_sum = defaultdict(lambda: np.zeros(NA))     # promedio acumulado
        self.iter = 0
        self.wall = 0.0

    # -- una traversal external-sampling para el jugador `i` -----------------
    def traverse(self, env, i, t):
        p = env.partida
        if p.fase == 'recuento':
            p.calcular_recuento()
            opp = 'IA_2' if i == 'IA_1' else 'IA_1'
            return float(p.estado[i]['puntos'] - p.estado[opp]['puntos'])

        cur = p.turno_de
        info = env.get_information_set()
        key = clave(info, self.cfg)
        legal = env.get_valid_actions()
        if not legal:
            # No debería ocurrir en un nodo no terminal de apuestas; si ocurre,
            # es un estado degenerado: lo tratamos como neutro en vez de romper.
            return 0.0
        legal_idx = [AM[a] for a in legal]
        sigma = estrategia_rm(self.regrets[key], legal_idx)

        if cur == i:
            # Nodo del que explora: recorrer TODAS las acciones (external sampling).
            vals = np.zeros(NA)
            util = 0.0
            for a, ai in zip(legal, legal_idx):
                hijo = env.fork()
                hijo.step(a)
                v = self.traverse(hijo, i, t)
                vals[ai] = v
                util += sigma[ai] * v
            R = self.regrets[key]
            for ai in legal_idx:                       # CFR+: floor a 0
                R[ai] = max(0.0, R[ai] + vals[ai] - util)
            return util
        else:
            # Nodo del rival: acumular estrategia media y MUESTREAR una acción.
            S = self.strat_sum[key]
            peso = t if self.cfg['linear'] else 1.0
            for ai in legal_idx:
                S[ai] += peso * sigma[ai]
            a = random.choices(legal, weights=[sigma[ai] for ai in legal_idx], k=1)[0]
            env.step(a)
            return self.traverse(env, i, t)

    def una_iteracion(self, t):
        for i in ('IA_1', 'IA_2'):
            env = MusBettingEnv()
            env.reset()                     # reparto + score aleatorios = chance
            self.traverse(env, i, t)
        self.iter = t

    # -- estrategia media consultable (para LBR y para servir el bot) --------
    def politica_media(self):
        """Devuelve dict key -> np.array(6) con la estrategia media normalizada."""
        pol = {}
        for key, S in self.strat_sum.items():
            s = S.sum()
            pol[key] = (S / s) if s > 0 else S
        return pol

    def regret_medio_positivo(self, muestra=2000):
        keys = list(self.regrets.keys())
        if not keys:
            return 0.0
        if len(keys) > muestra:
            keys = random.sample(keys, muestra)
        tot = sum(float(np.maximum(self.regrets[k], 0).sum()) for k in keys)
        return tot / len(keys)

    # -- checkpoint ----------------------------------------------------------
    def guardar(self, ruta):
        tmp = ruta + '.tmp'
        with open(tmp, 'wb') as f:
            pickle.dump({
                'cfg': self.cfg,
                'iter': self.iter,
                'wall': self.wall,
                'regrets': dict(self.regrets),
                'strat_sum': dict(self.strat_sum),
                'rng': random.getstate(),
            }, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, ruta)

    def cargar(self, ruta):
        with open(ruta, 'rb') as f:
            d = pickle.load(f)
        self.cfg = d['cfg']
        self.iter = d['iter']
        self.wall = d.get('wall', 0.0)
        self.regrets = defaultdict(lambda: np.zeros(NA), d['regrets'])
        self.strat_sum = defaultdict(lambda: np.zeros(NA), d['strat_sum'])
        if 'rng' in d:
            random.setstate(d['rng'])


# ---------------------------------------------------------------------------
# Medición de ε con LBR (cota inferior). Reutiliza tools/lbr_probe.py enchufando
# la estrategia tabular como "rival".
# ---------------------------------------------------------------------------
def medir_lbr(pol, cfg, manos, muestra, semilla):
    import tools.lbr_probe as lbr
    vista = MusBettingEnv.__new__(MusBettingEnv)

    def rival_tabular(motor, jugador, rng):
        vista.partida = motor
        if motor.turno_de != jugador:
            return None
        info = vista.get_information_set()
        if info is None:
            return None
        legal = vista.get_valid_actions()
        if not legal:
            return None
        key = clave(info, cfg)
        S = pol.get(key)
        legal_idx = [AM[a] for a in legal]
        if S is None or S.sum() <= 0:
            return rng.choice(legal)
        w = [max(S[ai], 0.0) for ai in legal_idx]
        if sum(w) <= 0:
            return rng.choice(legal)
        return rng.choices(legal, weights=w, k=1)[0]

    lbr.RIVALES['tabular_pilot'] = rival_tabular
    media, err, n = lbr.medir('tabular_pilot', manos, semilla, muestra)
    return media, err


# ---------------------------------------------------------------------------
# Bucle principal
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--job-dir', default=None,
                    help='si se da, escribe status.json/metrics.jsonl ahí (panel)')
    ap.add_argument('--resume', action='store_true')
    def _abool(x):
        return str(x).strip().lower() not in ('0', 'false', 'no', '')
    for k, v in CONFIG.items():
        if isinstance(v, bool):
            # Booleanos como valor explícito 0/1, no como flag: así el orquestador
            # los pasa igual que el resto de config (--use-owners 0).
            ap.add_argument('--' + k.replace('_', '-'), dest=k,
                            type=_abool, default=None)
        else:
            ap.add_argument('--' + k.replace('_', '-'), dest=k,
                            type=(int if isinstance(v, int) else
                                  (float if isinstance(v, float) else str)),
                            default=None)
    args = ap.parse_args()

    cfg = dict(CONFIG)
    for k in CONFIG:
        val = getattr(args, k, None)
        if val is not None:
            cfg[k] = val

    random.seed(cfg['semilla'])
    np.random.seed(cfg['semilla'])

    minutos_sesion = cfg['minutos']
    iters_sesion = cfg['iters']

    # Estado del panel (opcional).
    sw = None
    ckpt_path = None
    if args.job_dir:
        from training.status import StatusWriter
        sw = StatusWriter(args.job_dir, kind='tabular',
                          name=f"tabular b{cfg['score_buckets']} "
                               f"{'+own' if cfg['use_owners'] else '-own'}")
        ckpt_path = os.path.join(args.job_dir, 'checkpoint.pkl')

    solver = SolverTabular(cfg)
    if args.resume and ckpt_path and os.path.exists(ckpt_path):
        solver.cargar(ckpt_path)
        cfg = solver.cfg
        cfg['minutos'] = minutos_sesion
        cfg['iters'] = iters_sesion
        solver.cfg = cfg
        print(f"🔄 Reanudando desde iter {solver.iter} ({len(solver.regrets)} info-sets)")

    if sw:
        sw.update(state='running', total=cfg['iters'], config=cfg,
                  checkpoint=ckpt_path)

    print(f"🚀 CFR+ tabular · buckets={cfg['score_buckets']} · "
          f"owners={cfg['use_owners']} · objetivo={cfg['iters']} iters"
          + (f" / {cfg['minutos']} min" if cfg['minutos'] else ""))

    # `minutos` es tope de ESTA sesión (Reanudar en el panel), no de la vida
    # del checkpoint. Ver el mismo comentario en solver_2p.py.
    wall0 = solver.wall
    t_sesion = time.time()
    it = solver.iter
    tope_iter = cfg['iters']
    tope_seg = cfg['minutos'] * 60 if cfg['minutos'] else None

    try:
        while True:
            it += 1
            if tope_iter and it > tope_iter:
                break
            solver.una_iteracion(it)
            solver.wall = wall0 + (time.time() - t_sesion)

            if tope_seg and (time.time() - t_sesion) >= tope_seg:
                _eval_y_log(solver, cfg, sw, it, solver.wall, forzar=True)
                break

            if it % cfg['eval_cada'] == 0:
                _eval_y_log(solver, cfg, sw, it, solver.wall)

            if ckpt_path and it % cfg['ckpt_cada'] == 0:
                solver.guardar(ckpt_path)
                if sw:
                    sw.update(checkpoint=ckpt_path)

            if sw and sw.cancelled:
                if ckpt_path:
                    solver.guardar(ckpt_path)
                print("🛑 Cancelado: checkpoint guardado.")
                sw.close('cancelado')
                return

        # cierre normal
        if ckpt_path:
            solver.guardar(ckpt_path)
        _eval_y_log(solver, cfg, sw, it, solver.wall, forzar=True)
        if sw:
            sw.close('terminado')
        print(f"✅ Fin: {it} iters, {len(solver.regrets)} info-sets, "
              f"{solver.wall/60:.1f} min.")
    except Exception as e:
        if sw:
            sw.close('error', error=e)
        raise


def _eval_y_log(solver, cfg, sw, it, wall, forzar=False):
    ips = len(solver.regrets)
    # Regret MEDIO (acumulado/T): esto es lo que debe tender a 0 al converger,
    # no el acumulado a secas (que crece por construcción).
    reg = solver.regret_medio_positivo() / max(it, 1)
    lbr_media = lbr_err = None
    try:
        pol = solver.politica_media()
        lbr_media, lbr_err = medir_lbr(pol, cfg, cfg['lbr_manos'],
                                       cfg['lbr_muestra'], cfg['semilla'])
    except Exception as e:
        print(f"⚠️  LBR falló: {e}")

    iters_s = it / wall if wall > 0 else 0.0
    linea = (f"iter {it:>5} · {wall/60:6.1f} min · {iters_s:6.1f} it/s · "
             f"{ips:>8} info-sets · regret+ {reg:.3f}")
    if lbr_media is not None:
        linea += f" · LBR ε≈{lbr_media:.3f}±{lbr_err:.3f} pts/mano"
    print(linea)

    if sw:
        sw.metric(iter=it, wall=round(wall, 1), iters_s=round(iters_s, 2),
                  infosets=ips, regret_pos=round(reg, 4),
                  lbr=(round(lbr_media, 4) if lbr_media is not None else None),
                  lbr_err=(round(lbr_err, 4) if lbr_err is not None else None))


if __name__ == '__main__':
    main()
