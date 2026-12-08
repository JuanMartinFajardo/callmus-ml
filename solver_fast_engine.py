#!/usr/bin/env python3
"""Motor de apuestas 2p RÁPIDO y PURO para el solver dedicado (fase 1.5).

Por qué existe
--------------
`tabular_cfr_2p.py` reutiliza el motor real `PartidaMus` (vía `MusBettingEnv`) y
lo BIFURCA en cada nodo del árbol. Eso es fiel pero lento (~7.500 nodos/s) y, con
external-sampling, cada info-set de b4/b8 se visita ≈1 vez → no converge. Este
módulo reimplementa SOLO el árbol de apuestas + el recuento como funciones puras
sobre un estado minúsculo (sin dicts de carta, sin logger, sin fork pesado), 10-100×
más rápido, para poder hacer CFR de barrido completo del árbol.

Fidelidad
---------
Todo el resultado por cartas depende EXCLUSIVAMENTE del multiconjunto de 4
"valores mus" de cada mano (los 330 buckets): 3→12(rey), 2→1(as), resto igual.
Incluso *la real* (comp_juego) = exactamente tres 7 + una sota ⟺ multiconjunto
{10,7,7,7} de forma única (el valor-mus 7 solo sale del 7 real y el 10 solo de la
sota), así que no se pierde nada al colapsar palos. `validar()` comprueba, contra
el `MusBettingEnv` real y con las MISMAS acciones, que coinciden acciones legales
y puntos finales — es la garantía de que el ancla no está sesgada.

Las reglas están calcadas de `mus_mecanicas.PartidaMus` (accion_apuesta,
preparar_subfase, calcular_recuento) y del filtro de `mus_env.get_valid_actions`.
"""

FASES = ('Grande', 'Chica', 'Pares', 'Juego')
ORDAGO = 'ÓRDAGO'   # mismo sentinel textual que el motor real


# ===========================================================================
# Evaluación de manos por multiconjunto de valores-mus (lista de 4 ints).
# Calcadas de mus_mecanicas: tiene_pares/get_pares_info/get_suma_juego/es_la_real
# y los comparadores, pero tomando ya los valores-mus (no dicts de carta).
# ===========================================================================
def tiene_pares_v(v):
    vistos = set()
    for x in v:
        if x in vistos:
            return True
        vistos.add(x)
    return False


def pares_info_v(v):
    counts = {}
    for x in v:
        counts[x] = counts.get(x, 0) + 1
    pares = [[val, c] for val, c in counts.items() if c >= 2]
    if not pares:
        return {'tipo': 0, 'premio': 0}
    if len(pares) == 1:
        val, c = pares[0]
        if c == 2:
            return {'tipo': 1, 'v1': val, 'premio': 1}
        if c == 3:
            return {'tipo': 2, 'v1': val, 'premio': 2}
        if c == 4:
            return {'tipo': 3, 'v1': val, 'v2': val, 'premio': 3}
    mayor = max(pares[0][0], pares[1][0])
    menor = min(pares[0][0], pares[1][0])
    return {'tipo': 3, 'v1': mayor, 'v2': menor, 'premio': 3}


def suma_juego_v(v):
    s = 0
    for x in v:
        s += 10 if x >= 10 else x   # valores-mus: 12/11/10 valen 10; as(1) vale 1
    return s


def tiene_juego_v(v):
    return suma_juego_v(v) >= 31


def es_la_real_v(v):
    # {10,7,7,7}: tres 7 + una sota. Único en valores-mus.
    return sorted(v) == [7, 7, 7, 10]


def _cmp_grande_chica(vm, vp, is_grande):
    a = sorted(vm, reverse=is_grande)
    b = sorted(vp, reverse=is_grande)
    for i in range(4):
        if a[i] > b[i]:
            return 'mano' if is_grande else 'postre'
        if a[i] < b[i]:
            return 'postre' if is_grande else 'mano'
    return 'mano'


def _cmp_pares(im, ip):
    if im['tipo'] != ip['tipo']:
        return 'mano' if im['tipo'] > ip['tipo'] else 'postre'
    if im['v1'] != ip['v1']:
        return 'mano' if im['v1'] > ip['v1'] else 'postre'
    if 'v2' in im and 'v2' in ip and im['v2'] != ip['v2']:
        return 'mano' if im['v2'] > ip['v2'] else 'postre'
    return 'mano'


_J_RANK = {31: 8, 32: 7, 40: 6, 37: 5, 36: 4, 35: 3, 34: 2, 33: 1}


def _cmp_juego(vm, vp):
    rm, rp = es_la_real_v(vm), es_la_real_v(vp)
    if rm and not rp:
        return 'mano'
    if rp and not rm:
        return 'postre'
    a = _J_RANK.get(suma_juego_v(vm), 0)
    b = _J_RANK.get(suma_juego_v(vp), 0)
    if a > b:
        return 'mano'
    if a < b:
        return 'postre'
    return 'mano'


def _cmp_punto(vm, vp):
    a, b = suma_juego_v(vm), suma_juego_v(vp)
    if a > b:
        return 'mano'
    if a < b:
        return 'postre'
    return 'mano'


# ===========================================================================
# Estado ligero del subjuego de apuestas.
#   'M' = id_mano, 'P' = id_postre  (identidad de asiento irrelevante: la
#   estrategia se indexa por es_mano+cartas, como en tabular_cfr_2p.clave).
# ===========================================================================
class Estado:
    __slots__ = ('vals_m', 'vals_p', 'pts_m', 'pts_p', 'indice_fase', 'turno',
                 'apuesta_vista', 'subida', 'pases', 'ganador', 'botes',
                 'juego_es_punto', 'ordago_en', 'fase', 'quien_empieza')

    def __init__(self, vals_m, vals_p, pts_m, pts_p, quien_empieza='M'):
        self.vals_m = vals_m
        self.vals_p = vals_p
        self.pts_m = pts_m
        self.pts_p = pts_p
        self.indice_fase = 0
        self.apuesta_vista = 0
        self.subida = 0
        self.pases = 0
        self.ganador = {'Grande': None, 'Chica': None, 'Pares': None, 'Juego': None}
        self.botes = {'Grande': 0, 'Chica': 0, 'Pares': 0, 'Juego': 0}
        self.juego_es_punto = False
        self.ordago_en = None
        self.fase = 'apuestas'          # 'apuestas' | 'recuento'
        self.quien_empieza = quien_empieza
        self.turno = quien_empieza
        self._preparar_desde(0, arranque=True)

    def clon(self):
        o = object.__new__(Estado)
        o.vals_m = self.vals_m
        o.vals_p = self.vals_p
        o.pts_m = self.pts_m
        o.pts_p = self.pts_p
        o.indice_fase = self.indice_fase
        o.turno = self.turno
        o.apuesta_vista = self.apuesta_vista
        o.subida = self.subida
        o.pases = self.pases
        o.ganador = dict(self.ganador)
        o.botes = dict(self.botes)
        o.juego_es_punto = self.juego_es_punto
        o.ordago_en = self.ordago_en
        o.fase = self.fase
        o.quien_empieza = self.quien_empieza
        return o

    # -- utilidades de mano según el actor -----------------------------------
    def _vals(self, actor):
        return self.vals_m if actor == 'M' else self.vals_p

    # -- preparar la subfase indice `idx`, saltando lances no jugables --------
    def _preparar_desde(self, idx, arranque=False):
        """Equivale a preparar_subfase + el while de auto-transición de
        mus_env.step: avanza hasta un lance jugable o hasta 'recuento'."""
        self.indice_fase = idx
        while True:
            if self.indice_fase >= 4:
                self.fase = 'recuento'
                return
            nombre = FASES[self.indice_fase]
            self.apuesta_vista = 0
            self.subida = 0
            self.pases = 0
            # Grande arranca con quien corta el mus; el resto, la mano.
            self.turno = self.quien_empieza if (nombre == 'Grande' and arranque) else 'M'
            arranque = False
            if nombre == 'Pares':
                m = tiene_pares_v(self.vals_m)
                p = tiene_pares_v(self.vals_p)
                if not (m and p):        # solo se apuesta a Pares si AMBOS tienen
                    self.indice_fase += 1
                    continue
            elif nombre == 'Juego':
                m = tiene_juego_v(self.vals_m)
                p = tiene_juego_v(self.vals_p)
                if not m and not p:
                    self.juego_es_punto = True   # se juega como Punto
                elif m != p:                     # solo uno tiene → se salta
                    self.indice_fase += 1
                    continue
            return

    # -- acciones legales: calcado de mus_env.get_valid_actions --------------
    def legales(self):
        if self.fase != 'apuestas':
            return []
        actor = self.turno
        vals = self._vals(actor)
        nombre = FASES[self.indice_fase]
        subida = self.subida
        if nombre == 'Pares' and not tiene_pares_v(vals):
            return ['pasar'] if subida == 0 else ['nover']
        if nombre == 'Juego' and not tiene_juego_v(vals) and not self.juego_es_punto:
            return ['pasar'] if subida == 0 else ['nover']

        pts_prop = self.pts_m if actor == 'M' else self.pts_p
        pts_riv = self.pts_p if actor == 'M' else self.pts_m
        pts_max = max(pts_prop, pts_riv)
        restantes = 40 - pts_max
        bote_actual = self.apuesta_vista + (subida if isinstance(subida, int) else 0)
        deje = self.apuesta_vista if self.apuesta_vista > 0 else 1
        obligado = (pts_riv + deje >= 40)

        if subida == 0:
            if restantes <= 2:
                return ['pasar', 'ordago']
            return ['pasar', 'envidar', 'ordago']
        elif subida == ORDAGO:
            return ['ver'] if obligado else ['ver', 'nover']
        else:
            acc = ['ver']
            if not obligado:
                acc.append('nover')
            if bote_actual >= 8 or bote_actual >= restantes:
                acc.append('ordago')
            else:
                acc.extend(['subir', 'ordago'])
            return acc

    # -- aplicar una acción: calcado de accion_apuesta (cantidad 2 fija) ------
    def aplicar(self, accion):
        actor = self.turno
        rival = 'P' if actor == 'M' else 'M'
        nombre = FASES[self.indice_fase]

        if accion == 'pasar':
            self.pases += 1
            if self.pases == 2:
                punto = 1 if nombre in ('Grande', 'Chica') else 0
                self.botes[nombre] += punto
                self._preparar_desde(self.indice_fase + 1)
            else:
                self.turno = rival

        elif accion == 'nover':
            deje = self.apuesta_vista if self.apuesta_vista > 0 else 1
            pts_riv = self.pts_m if rival == 'M' else self.pts_p
            if pts_riv + deje >= 40:                # obligado a ver
                if self.subida == ORDAGO:
                    self.botes[nombre] = 40
                    self.ordago_en = nombre
                    self.fase = 'recuento'
                else:
                    self.botes[nombre] += (self.apuesta_vista + self.subida)
                    self._preparar_desde(self.indice_fase + 1)
            else:
                if rival == 'M':
                    self.pts_m += deje
                else:
                    self.pts_p += deje
                self.ganador[nombre] = rival
                self._preparar_desde(self.indice_fase + 1)

        elif accion in ('envidar', 'subir'):
            self.pases = 0
            pts_prop = self.pts_m if actor == 'M' else self.pts_p
            pts_riv = self.pts_m if rival == 'M' else self.pts_p
            pts_max = max(pts_prop, pts_riv)
            if accion == 'subir':
                self.apuesta_vista += self.subida
            tope = 40 - pts_max - self.apuesta_vista
            if tope <= 0:
                self.subida = ORDAGO
            else:
                self.subida = max(1, min(2, tope))   # cantidad pedida = 2
            self.turno = rival

        elif accion == 'ver':
            if self.subida == ORDAGO:
                self.botes[nombre] = 40
                self.ordago_en = nombre
                self.fase = 'recuento'
            else:
                self.botes[nombre] += (self.apuesta_vista + self.subida)
                self._preparar_desde(self.indice_fase + 1)

        elif accion == 'ordago':
            self.pases = 0
            if self.subida != ORDAGO:
                self.apuesta_vista += self.subida
            self.subida = ORDAGO
            self.turno = rival
        else:
            raise ValueError(f"acción desconocida: {accion}")

    # -- recuento: calcado de calcular_recuento -> (pts_m_final, pts_p_final) -
    def recuento(self):
        vm, vp = self.vals_m, self.vals_p
        fases_eval = [self.ordago_en] if self.ordago_en else FASES
        for fase in fases_eval:
            if self.pts_m >= 40 or self.pts_p >= 40:
                break
            gan = self.ganador.get(fase)      # 'M'/'P'/None
            bote = self.botes.get(fase, 0)
            bonus = 0

            if self.ordago_en:
                # órdago aceptado: el lance vale 40; si nadie lo cerró, deciden cartas
                if not gan:
                    if fase == 'Grande':
                        rol = _cmp_grande_chica(vm, vp, True)
                    elif fase == 'Chica':
                        rol = _cmp_grande_chica(vm, vp, False)
                    elif fase == 'Pares':
                        rol = _cmp_pares(pares_info_v(vm), pares_info_v(vp))
                    else:  # Juego
                        if not tiene_juego_v(vm) and not tiene_juego_v(vp):
                            rol = _cmp_punto(vm, vp)
                        else:
                            rol = _cmp_juego(vm, vp)
                    gan = 'M' if rol == 'mano' else 'P'
                total = 40
            else:
                if fase == 'Grande' and not gan:
                    gan = 'M' if _cmp_grande_chica(vm, vp, True) == 'mano' else 'P'
                elif fase == 'Chica' and not gan:
                    gan = 'M' if _cmp_grande_chica(vm, vp, False) == 'mano' else 'P'
                elif fase == 'Pares':
                    tm, tp = tiene_pares_v(vm), tiene_pares_v(vp)
                    if not tm and not tp:
                        continue
                    if not gan:
                        if tm and not tp:
                            gan = 'M'
                        elif tp and not tm:
                            gan = 'P'
                        else:
                            gan = 'M' if _cmp_pares(pares_info_v(vm), pares_info_v(vp)) == 'mano' else 'P'
                    bonus = pares_info_v(vm)['premio'] if gan == 'M' else pares_info_v(vp)['premio']
                elif fase == 'Juego':
                    tm, tp = tiene_juego_v(vm), tiene_juego_v(vp)
                    if not tm and not tp:
                        if not gan:
                            gan = 'M' if _cmp_punto(vm, vp) == 'mano' else 'P'
                        bonus = 1
                    else:
                        if not gan:
                            if tm and not tp:
                                gan = 'M'
                            elif tp and not tm:
                                gan = 'P'
                            else:
                                gan = 'M' if _cmp_juego(vm, vp) == 'mano' else 'P'
                        suma = suma_juego_v(vm) if gan == 'M' else suma_juego_v(vp)
                        bonus = 3 if suma == 31 else 2
                total = bote + bonus

            if total > 0:
                if gan == 'M':
                    self.pts_m = min(40, self.pts_m + total)
                else:
                    self.pts_p = min(40, self.pts_p + total)
        return self.pts_m, self.pts_p


# ===========================================================================
# Info-set: construimos el dict que espera tabular_cfr_2p.clave para keying
# IDÉNTICO (misma tabla, mismo LBR, mismo exact_br_2p).
# ===========================================================================
def info_dict(est):
    actor = est.turno
    vals = est.vals_m if actor == 'M' else est.vals_p
    pts_prop = est.pts_m if actor == 'M' else est.pts_p
    pts_riv = est.pts_p if actor == 'M' else est.pts_m
    subida = 40 if est.subida == ORDAGO else est.subida

    def owner(fase):
        g = est.ganador.get(fase)
        if g is None:
            return 0.5
        return 1.0 if g == actor else 0.0

    return {
        'es_mano': 1 if actor == 'M' else 0,
        'cartas': sorted(vals, reverse=True),
        'indice_fase': est.indice_fase,
        'subida_pendiente': subida,
        'apuesta_vista': est.apuesta_vista,
        'puntos_propios': pts_prop,
        'puntos_rival': pts_riv,
        'rondas_mus': 0,
        'owner_grande': owner('Grande'),
        'owner_chica': owner('Chica'),
        'owner_pares': owner('Pares'),
    }


# ===========================================================================
# Validación contra el motor real: mismas acciones -> mismos legales y puntos.
# ===========================================================================
def validar(n=3000, semilla=12345, verbose=True):
    """Juega `n` manos con acciones aleatorias en el motor REAL y, en paralelo,
    reproduce la misma secuencia en el motor rápido. Falla si difieren las
    acciones legales en cualquier nodo o los puntos finales."""
    import random
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from mus_env import MusBettingEnv

    rng = random.Random(semilla)
    fallos = 0
    revisados = 0
    for k in range(n):
        random.seed(rng.randrange(1 << 30))     # el env real usa random global
        env = MusBettingEnv()
        env.reset()
        p = env.partida
        vals_m = [12 if c['valor'] == 3 else 1 if c['valor'] == 2 else c['valor']
                  for c in p.estado[p.id_mano]['cartas']]
        vals_p = [12 if c['valor'] == 3 else 1 if c['valor'] == 2 else c['valor']
                  for c in p.estado[p.id_postre]['cartas']]
        quien = 'M' if p.turno_de == p.id_mano else 'P'
        est = Estado(vals_m, vals_p, p.estado[p.id_mano]['puntos'],
                     p.estado[p.id_postre]['puntos'], quien_empieza=quien)

        done = False
        paso = 0
        while not done:
            legal_real = env.get_valid_actions()
            legal_fast = est.legales()
            revisados += 1
            if sorted(legal_real) != sorted(legal_fast):
                fallos += 1
                if verbose and fallos <= 8:
                    print(f"[LEGALES] mano {k} paso {paso}: real={sorted(legal_real)} "
                          f"fast={sorted(legal_fast)} | fase={FASES[est.indice_fase]} "
                          f"sub={est.subida} vista={est.apuesta_vista}")
                break
            if not legal_real:
                break
            a = rng.choice(legal_real)
            _, rec, done = env.step(a)
            est.aplicar(a)
            # sincronía de turno/fase tras la acción
            if not done and est.fase == 'apuestas':
                turno_real = 'M' if p.turno_de == p.id_mano else 'P'
                if turno_real != est.turno:
                    fallos += 1
                    if verbose and fallos <= 8:
                        print(f"[TURNO] mano {k} paso {paso}: real={turno_real} fast={est.turno}")
                    break
            paso += 1

        if done:
            pm, pp = est.recuento()
            rm = rec[p.id_mano if False else 'IA_1']  # rec por seat
            # rec viene por 'IA_1'/'IA_2'; mapeamos M/P -> seat
            real_m = rec['IA_1'] if p.id_mano == 'IA_1' else rec['IA_2']
            real_p = rec['IA_1'] if p.id_postre == 'IA_1' else rec['IA_2']
            if (pm, pp) != (real_m, real_p):
                fallos += 1
                if verbose and fallos <= 8:
                    print(f"[PUNTOS] mano {k}: real=({real_m},{real_p}) fast=({pm},{pp}) "
                          f"| ordago={est.ordago_en} botes={est.botes} gan={est.ganador}")
    if verbose:
        estado = "✅ OK" if fallos == 0 else f"❌ {fallos} FALLOS"
        print(f"{estado} · {n} manos · {revisados} nodos comprobados")
    return fallos == 0


if __name__ == '__main__':
    import sys
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    ok = validar(n)
    sys.exit(0 if ok else 1)
