#!/usr/bin/env python3
"""Fase 1.5 — SOLVER DEDICADO 2p: CFR+ de barrido completo sobre el motor rápido.

Por qué, en una frase
---------------------
El piloto `tabular_cfr_2p.py` no hace converger b4/b8 porque (1) bifurca el motor
pesado en cada nodo y (2) usa external-sampling (1 reparto/iter, mucha varianza):
cada uno de los ~130-235k info-sets se visita ≈1 vez. Este solver ataca las dos
cosas:

  1. **Motor rápido** (`solver_fast_engine.Estado`), validado nodo a nodo contra
     el motor real → 10-100× más nodos/s, sin fork pesado.
  2. **CFR+ con muestreo SOLO del azar (chance sampling) y recorrido COMPLETO del
     árbol de apuestas**: por cada reparto se actualizan los regrets de LOS DOS
     jugadores en TODOS los nodos alcanzables. Nada de muestrear acciones → la
     varianza se desploma y cada info-set del reparto se visita de verdad.

El azar (reparto + score + distribución post-mus) se toma de un BANCO precomputado
con el motor REAL (`MusBettingEnv.reset`), así que la distribución de manos que
llega a apuestas es exactamente la del juego (incluye la heurística de mus/descarte).

La tabla resultante es COMPATIBLE con `tabular_cfr_2p` (misma `clave`, mismo
formato de checkpoint con `strat_sum`/`cfg`): la gradúa `exact_br_2p.py` y la
sirve el mismo panel sin tocar nada.

Uso suelto:
    python3 solver_2p.py --score-buckets 4 --iters 200000 --eval-cada 5000
    python3 solver_2p.py --score-buckets 8 --minutos 480          # corrida de noche

Bajo el panel (lo lanza el orquestador):
    python3 solver_2p.py --job-dir learn/jobs/<id> --score-buckets 8 ...
"""

import argparse
import os
import pickle
import random
import sys
import time
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import solver_fast_engine as FE                      # noqa: E402
import tabular_cfr_2p as T                           # clave/AM/ACCIONES comunes  # noqa: E402

NA = T.NA
AM = T.AM

CONFIG = {
    'score_buckets': 4,     # EL mando; ahora sí debería converger con más visitas
    'use_owners': True,
    'use_rondas_mus': False,
    'linear': True,         # promedio LCFR (ponderado por iteración)
    'iters': 300000,        # nº de repartos procesados (0 => sin tope, usar --minutos)
    'minutos': 0.0,
    'deals_por_iter': 1,    # repartos por "iteración" (chance sampling)
    'bank_size': 200000,    # tamaño del banco de azar precomputado
    'eval_cada': 5000,      # cada cuántos repartos medir LBR
    'lbr_manos': 800,
    'lbr_muestra': 200,
    'ckpt_cada': 10000,
    'semilla': 17,
}


# ===========================================================================
# Banco de azar: repartos reales (post-mus) tomados del motor de verdad.
# Se cachea en learn/solver_banks/ para no repetir el coste entre corridas.
# ===========================================================================
def _ruta_banco(bank_size, semilla):
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     'learn', 'solver_banks')
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f'bank_{bank_size}_{semilla}.pkl')


def construir_banco(bank_size, semilla, log=print):
    """Lista de tuplas (vals_m, vals_p, pts_m, pts_p, quien_empieza)."""
    ruta = _ruta_banco(bank_size, semilla)
    if os.path.exists(ruta):
        with open(ruta, 'rb') as f:
            banco = pickle.load(f)
        log(f"🎴 Banco cargado: {len(banco)} repartos ({os.path.basename(ruta)})")
        return banco
    from mus_env import MusBettingEnv
    log(f"🎴 Construyendo banco de {bank_size} repartos con el motor real…")
    rng = random.Random(semilla)
    env = MusBettingEnv()
    banco = []
    t0 = time.time()
    for k in range(bank_size):
        random.seed(rng.randrange(1 << 30))
        env.reset()
        p = env.partida
        vm = tuple(12 if c['valor'] == 3 else 1 if c['valor'] == 2 else c['valor']
                   for c in p.estado[p.id_mano]['cartas'])
        vp = tuple(12 if c['valor'] == 3 else 1 if c['valor'] == 2 else c['valor']
                   for c in p.estado[p.id_postre]['cartas'])
        q = 'M' if p.turno_de == p.id_mano else 'P'
        banco.append((vm, vp, p.estado[p.id_mano]['puntos'],
                      p.estado[p.id_postre]['puntos'], q))
        if (k + 1) % 50000 == 0:
            log(f"   {k+1}/{bank_size} ({(k+1)/(time.time()-t0):.0f}/s)")
    with open(ruta, 'wb') as f:
        pickle.dump(banco, f, protocol=pickle.HIGHEST_PROTOCOL)
    log(f"🎴 Banco listo en {time.time()-t0:.1f}s → {os.path.basename(ruta)}")
    return banco


# ===========================================================================
# Solver CFR+ (chance-sampled, full-tree)
# ===========================================================================
class SolverDedicado:
    # Regrets/strat_sum se guardan como listas Python de 6 floats (NA pequeño:
    # las listas baten a numpy en el camino caliente). Al serializar se convierten
    # a np.array para que exact_br_2p/tabular_cfr_2p los lean igual.
    def __init__(self, cfg):
        self.cfg = cfg
        self.regrets = defaultdict(lambda: [0.0] * NA)
        self.strat_sum = defaultdict(lambda: [0.0] * NA)
        self.iter = 0
        self.wall = 0.0

    def _sigma(self, R, legal_idx):
        """Regret matching+ sobre las legales -> lista de 6 floats."""
        s = 0.0
        pos = {}
        for ai in legal_idx:
            r = R[ai]
            if r > 0.0:
                pos[ai] = r
                s += r
        sigma = [0.0] * NA
        if s > 0.0:
            for ai in legal_idx:
                sigma[ai] = pos.get(ai, 0.0) / s
        else:
            u = 1.0 / len(legal_idx)
            for ai in legal_idx:
                sigma[ai] = u
        return sigma

    def traverse(self, est, i, t):
        """External-sampling MCCFR sobre el motor rápido. `i` ∈ {'M','P'} es el
        jugador cuyo regret se actualiza: en SUS nodos se abren TODAS las
        acciones; en los del rival se MUESTREA una (así el árbol NO explota de
        forma multiplicativa a lo largo de los 4 lances). Devuelve la utilidad
        para `i` (puntos_i − puntos_rival). Idéntico al de tabular_cfr_2p pero
        sin motor pesado."""
        if est.fase == 'recuento':
            pm, pp = est.recuento()
            return float(pm - pp) if i == 'M' else float(pp - pm)

        actor = est.turno
        legal = est.legales()
        if not legal:
            pm, pp = est.recuento()
            return float(pm - pp) if i == 'M' else float(pp - pm)
        legal_idx = [AM[a] for a in legal]
        key = T.clave(FE.info_dict(est), self.cfg)
        R = self.regrets[key]
        sigma = self._sigma(R, legal_idx)

        if actor == i:
            # Nodo del que explora: recorrer TODAS las acciones.
            vals = [0.0] * NA
            util = 0.0
            for a, ai in zip(legal, legal_idx):
                hijo = est.clon()
                hijo.aplicar(a)
                v = self.traverse(hijo, i, t)
                vals[ai] = v
                util += sigma[ai] * v
            for ai in legal_idx:                       # CFR+: suelo en 0
                nr = R[ai] + vals[ai] - util
                R[ai] = nr if nr > 0.0 else 0.0
            return util
        else:
            # Nodo del rival: acumular estrategia media y MUESTREAR una acción.
            S = self.strat_sum[key]
            peso = t if self.cfg['linear'] else 1.0
            for ai in legal_idx:
                S[ai] += peso * sigma[ai]
            a = random.choices(legal, weights=[sigma[ai] for ai in legal_idx], k=1)[0]
            est.aplicar(a)
            return self.traverse(est, i, t)

    def iteracion(self, banco, t):
        for _ in range(self.cfg['deals_por_iter']):
            vm, vp, pm, pp, q = banco[random.randrange(len(banco))]
            for i in ('M', 'P'):
                est = FE.Estado(list(vm), list(vp), pm, pp, quien_empieza=q)
                self.traverse(est, i, t)
        self.iter = t

    def politica_media(self):
        """dict key -> np.array(6) normalizado (formato que espera LBR/exact_br)."""
        pol = {}
        for key, S in self.strat_sum.items():
            s = sum(S)
            arr = np.asarray(S, dtype=float)
            pol[key] = (arr / s) if s > 0 else arr
        return pol

    def regret_medio_positivo(self, muestra=2000):
        keys = list(self.regrets.keys())
        if not keys:
            return 0.0
        if len(keys) > muestra:
            keys = random.sample(keys, muestra)
        tot = 0.0
        for k in keys:
            for r in self.regrets[k]:
                if r > 0.0:
                    tot += r
        return tot / len(keys)

    def guardar(self, ruta):
        # Serializamos como np.array para que exact_br_2p/tabular_cfr_2p lo lean igual.
        tmp = ruta + '.tmp'
        with open(tmp, 'wb') as f:
            pickle.dump({
                'cfg': self.cfg, 'iter': self.iter, 'wall': self.wall,
                'regrets': {k: np.asarray(v) for k, v in self.regrets.items()},
                'strat_sum': {k: np.asarray(v) for k, v in self.strat_sum.items()},
                'rng': random.getstate(),
            }, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, ruta)

    def cargar(self, ruta):
        with open(ruta, 'rb') as f:
            d = pickle.load(f)
        self.cfg = d['cfg']
        self.iter = d['iter']
        self.wall = d.get('wall', 0.0)
        self.regrets = defaultdict(lambda: [0.0] * NA,
                                   {k: list(v) for k, v in d['regrets'].items()})
        self.strat_sum = defaultdict(lambda: [0.0] * NA,
                                     {k: list(v) for k, v in d['strat_sum'].items()})
        if 'rng' in d:
            random.setstate(d['rng'])


# ===========================================================================
# Bucle principal (mismo contrato de panel que tabular_cfr_2p)
# ===========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--job-dir', default=None)
    ap.add_argument('--resume', action='store_true')

    def _abool(x):
        return str(x).strip().lower() not in ('0', 'false', 'no', '')
    for k, v in CONFIG.items():
        if isinstance(v, bool):
            ap.add_argument('--' + k.replace('_', '-'), dest=k, type=_abool, default=None)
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

    # Topes de ESTA sesión (CLI / panel). Tras cargar el checkpoint no se
    # heredan los de la corrida anterior: si no, MIN=0 RESUME=1 seguiría
    # cortando a las 10 h viejas.
    minutos_sesion = cfg['minutos']
    iters_sesion = cfg['iters']

    sw = None
    ckpt_path = None
    if args.job_dir:
        from training.status import StatusWriter
        sw = StatusWriter(args.job_dir, kind='solver',
                          name=f"solver b{cfg['score_buckets']} "
                               f"{'+own' if cfg['use_owners'] else '-own'}")
        ckpt_path = os.path.join(args.job_dir, 'checkpoint.pkl')

    banco = construir_banco(cfg['bank_size'], cfg['semilla'])

    solver = SolverDedicado(cfg)
    if args.resume and ckpt_path and os.path.exists(ckpt_path):
        solver.cargar(ckpt_path)
        cfg = solver.cfg
        cfg['minutos'] = minutos_sesion
        cfg['iters'] = iters_sesion
        solver.cfg = cfg
        print(f"🔄 Reanudando desde iter {solver.iter} ({len(solver.regrets)} info-sets)")

    if sw:
        sw.update(state='running', total=cfg['iters'], config=cfg, checkpoint=ckpt_path)

    print(f"🚀 SOLVER dedicado · buckets={cfg['score_buckets']} · "
          f"owners={cfg['use_owners']} · banco={len(banco)} · "
          f"objetivo={cfg['iters']} iters"
          + (f" / {cfg['minutos']} min" if cfg['minutos'] else ""))

    # `minutos` es tope de ESTA sesión (el botón Reanudar del panel), no de la
    # vida del checkpoint. Si no, un job que cerró a las 10 h no se puede
    # continuar: wall ya es ≥ tope y sale en la primera iteración.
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
            solver.iteracion(banco, it)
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

        if ckpt_path:
            solver.guardar(ckpt_path)
        _eval_y_log(solver, cfg, sw, it, solver.wall, forzar=True)
        if sw:
            sw.close('terminado')
        print(f"✅ Fin: {it} iters, {len(solver.regrets)} info-sets, {solver.wall/60:.1f} min.")
    except Exception as e:
        if sw:
            sw.close('error', error=e)
        raise


def _eval_y_log(solver, cfg, sw, it, wall, forzar=False):
    ips = len(solver.regrets)
    reg = solver.regret_medio_positivo() / max(it, 1)
    lbr_media = lbr_err = None
    try:
        pol = solver.politica_media()
        lbr_media, lbr_err = T.medir_lbr(pol, cfg, cfg['lbr_manos'],
                                         cfg['lbr_muestra'], cfg['semilla'])
    except Exception as e:
        print(f"⚠️  LBR falló: {e}")

    iters_s = it / wall if wall > 0 else 0.0
    linea = (f"iter {it:>7} · {wall/60:6.1f} min · {iters_s:7.1f} it/s · "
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
