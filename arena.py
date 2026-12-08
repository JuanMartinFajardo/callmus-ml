import argparse
import json
import os
import pickle
import random

import numpy as np
import torch
from mus_discard_chooser import get_best_discard_strategy
from mus_mecanicas import PartidaMus, tiene_juego, tiene_pares
from redes_mus import StrategyNetwork, estado_a_vector
import tabular_cfr_2p as T

# ==========================================
# CONFIGURACIÓN DE LA ARENA
# ==========================================
NUM_PARTIDAS = 2000
PATH_MODELO_1 = "learn/cfr/deep_cfr_mus_bot_cfr5_iter_2350.pth"
PATH_MODELO_2 = None   # obligatorio: --m2

ACTION_MAP = {'pasar': 0, 'envidar': 1, 'ver': 2, 'nover': 3, 'subir': 4, 'ordago': 5}
INDEX_TO_ACTION = {v: k for k, v in ACTION_MAP.items()}

AQUI = os.path.dirname(os.path.abspath(__file__))


# ==========================================
# 1. CARGA DE MODELOS (red .pth o tabla .pkl)
# ==========================================
def cargar_modelo(ruta):
    modelo = StrategyNetwork(input_size=18)
    # Soporte para cargar tanto un state_dict directo como un checkpoint maestro
    datos = torch.load(ruta, weights_only=False)
    if 'strategy_net_state' in datos:
        modelo.load_state_dict(datos['strategy_net_state'])
    else:
        modelo.load_state_dict(datos)
    modelo.eval()
    return modelo


def _info_desde_partida(partida, jugador):
    rival = partida.id_postre if jugador == partida.id_mano else partida.id_mano
    cartas = partida.estado[jugador]['cartas']
    c_vals = sorted([12 if c['valor'] == 3 else 1 if c['valor'] == 2 else c['valor']
                     for c in cartas], reverse=True)
    subida = 40 if partida.subida_pendiente == 'ÓRDAGO' else partida.subida_pendiente

    def get_owner(fase):
        g = partida.ganadores_fase.get(fase)
        return 0.5 if g is None else (1.0 if g == jugador else 0.0)

    return {
        'es_mano': 1 if jugador == partida.id_mano else 0,
        'cartas': c_vals,
        'indice_fase': partida.indice_fase,
        'subida_pendiente': subida,
        'bote_grande': partida.botes.get('Grande', 0),
        'bote_chica': partida.botes.get('Chica', 0),
        'bote_pares': partida.botes.get('Pares', 0),
        'apuesta_vista': partida.apuesta_vista,
        'puntos_propios': partida.estado[jugador]['puntos'],
        'puntos_rival': partida.estado[rival]['puntos'],
        'rondas_mus': getattr(partida, 'rondas_mus', 0),
        'descartes_rival': partida.estado[rival].get('descartes_hechos', 0),
        'owner_grande': get_owner('Grande'),
        'owner_chica': get_owner('Chica'),
        'owner_pares': get_owner('Pares'),
    }


def _samplear(probs_filtradas, acciones_validas):
    suma = probs_filtradas.sum()
    if suma > 0:
        probs_filtradas = probs_filtradas / suma
    else:
        for a in acciones_validas:
            probs_filtradas[ACTION_MAP[a]] = 1.0 / len(acciones_validas)
    eleccion_idx = random.choices(range(6), weights=probs_filtradas, k=1)[0]
    accion = INDEX_TO_ACTION[eleccion_idx]
    cantidad = 2 if accion in ['envidar', 'subir'] else 0
    return accion, cantidad


def cargar_politica(ruta):
    """Devuelve (callable partida,jugador -> (accion, cantidad), etiqueta)."""
    ruta = os.path.abspath(ruta)
    if not os.path.exists(ruta):
        raise FileNotFoundError(ruta)

    if ruta.endswith('.pkl'):
        print(f"📂 Cargando tabla tabular {os.path.basename(ruta)} …")
        with open(ruta, 'rb') as f:
            datos = pickle.load(f)
        tabla = datos['strat_sum']
        cfg = datos['cfg']
        n_iter = datos.get('iter')
        del datos
        etiqueta = f"tabular {os.path.basename(os.path.dirname(ruta)) or os.path.basename(ruta)} iter={n_iter}"

        def politica(partida, jugador):
            info = _info_desde_partida(partida, jugador)
            acciones_validas = obtener_acciones_validas(partida, jugador)
            legal_idx = [ACTION_MAP[a] for a in acciones_validas]
            key = T.clave(info, cfg)
            S = tabla.get(key)
            probs = np.zeros(6)
            if S is None or float(np.maximum(S, 0)[legal_idx].sum()) <= 0:
                for idx in legal_idx:
                    probs[idx] = 1.0
            else:
                pos = np.maximum(S, 0)
                for idx in legal_idx:
                    probs[idx] = float(pos[idx])
            return _samplear(probs, acciones_validas)

        print(f"   {len(tabla):,} info-sets · {etiqueta}")
        return politica, etiqueta

    print(f"🧠 Cargando red Deep CFR {os.path.basename(ruta)} …")
    modelo = cargar_modelo(ruta)
    etiqueta = os.path.basename(ruta)

    def politica(partida, jugador):
        return elegir_accion(modelo, partida, jugador)

    return politica, etiqueta


expected_values_mus = {}
# Usamos una ruta absoluta relativa al archivo para evitar fallos de ejecución
ruta_json = os.path.join(AQUI, 'learn/global_variables/mus_data.json')

if os.path.exists(ruta_json):
    with open(ruta_json, 'r') as f:
        datos = json.load(f)
        expected_values_mus = datos.get('expected_values', {})
    print("💾 [GIMNASIO] Tabla de Expected Values cargada en caché global.")
else:
    print("⚠️ [GIMNASIO] Alerta: No se encontró mus_data.json. Las decisiones de mus colapsarán.")


# ==========================================
# 2. FUNCIONES AUXILIARES DE INFERENCIA
# ==========================================
def obtener_acciones_validas(partida, jugador):
    subida = partida.subida_pendiente
    cartas = partida.estado[jugador]['cartas']
    fase_actual = partida.fases_apuesta[partida.indice_fase]
    rival = partida.id_postre if jugador == partida.id_mano else partida.id_mano

    if fase_actual == 'Pares' and not tiene_pares(cartas):
        return ['pasar'] if subida == 0 else ['nover']
    if (fase_actual == 'Juego' and not tiene_juego(cartas)
            and not getattr(partida, 'juego_es_punto', False)):
        return ['pasar'] if subida == 0 else ['nover']

    puntos_propios = partida.estado[jugador]['puntos']
    puntos_rival = partida.estado[rival]['puntos']
    pts_maximos = max(puntos_propios, puntos_rival)
    puntos_restantes_global = 40 - pts_maximos

    bote_actual = partida.apuesta_vista + (subida if isinstance(subida, int) else 0)
    deje = partida.apuesta_vista if partida.apuesta_vista > 0 else 1
    obligado_a_ver = (puntos_rival + deje >= 40)

    if subida == 0:
        return ['pasar', 'ordago'] if puntos_restantes_global <= 2 else ['pasar', 'envidar', 'ordago']
    elif subida == 'ÓRDAGO':
        return ['ver'] if obligado_a_ver else ['ver', 'nover']
    else:
        acciones = ['ver']
        if not obligado_a_ver:
            acciones.append('nover')

        if bote_actual >= 8 or bote_actual >= puntos_restantes_global:
            acciones.append('ordago')
        else:
            acciones.extend(['subir', 'ordago'])
        return acciones


def elegir_accion(modelo, partida, jugador):
    estado_dict = _info_desde_partida(partida, jugador)
    tensor = estado_a_vector(estado_dict)

    with torch.no_grad():
        probs_raw = modelo(tensor).squeeze(0).numpy()

    acciones_validas = obtener_acciones_validas(partida, jugador)
    valid_indices = [ACTION_MAP[a] for a in acciones_validas]

    probs_filtradas = np.zeros(6)
    for idx in valid_indices:
        probs_filtradas[idx] = max(0.0, probs_raw[idx])

    return _samplear(probs_filtradas, acciones_validas)


# ==========================================
# 3. EL BUCLE DE LA ARENA (LA SIMULACIÓN)
# ==========================================
def jugar_partida(pol1, pol2):
    # Forzamos los nombres para saber quién es quién
    partida = PartidaMus("MODELO_1", "MODELO_2")
    partida.iniciar_ronda()   # el motor arranca con NullLogger: no escribe

    while True:
        jugador = partida.turno_de

        if partida.fase == 'espera_reparto':
            partida.repartir_inicial()

        elif partida.fase == 'mus':
            # Comportamiento semi-aleatorio para generar diversidad de situaciones
            es_mano = (jugador == partida.id_mano)
            cartas = partida.estado[jugador]['cartas']

            # Normalizamos igual que en el bot
            cartas_norm = [12 if c['valor'] == 3 else 1 if c['valor'] == 2 else c['valor']
                           for c in cartas]
            c_ord = sorted(cartas_norm, reverse=True)
            llave_mano = str(c_ord)

            # Consultamos el diccionario
            ev_valores = expected_values_mus.get(llave_mano, [0.0, 0.0])
            ev_final = ev_valores[0] if es_mano else ev_valores[1]

            # Si rinde más de 0.5, cortamos mus (False), de lo contrario damos mus (True)
            if ev_final > 0.5:
                partida.cantar_mus(jugador, False)
            else:
                partida.cantar_mus(jugador, True)

        elif partida.fase == 'descarte':
            # ¡CORRECCIÓN AL BUCLE INFINITO DE DESCARTES!
            for p in ["MODELO_1", "MODELO_2"]:
                if not partida.estado[p]['descartes_listos']:
                    cartas = partida.estado[p]['cartas']
                    # Extraemos los valores crudos de las cartas (3, 12, 1, etc.)
                    hand_vals = [c['valor'] for c in cartas]
                    es_mano = (p == partida.id_mano)

                    # El algoritmo evalúa las 16 combinaciones posibles basándose en la tabla EV
                    indices_a_tirar = get_best_discard_strategy(
                        my_hand=hand_vals,
                        ev_lookup_table=expected_values_mus,
                        am_i_mano=es_mano
                    )
                    best_action = indices_a_tirar['best_action']

                    # Si best_action es un diccionario, extraemos la lista de la llave 'discard'
                    if isinstance(best_action, dict) and 'discard' in best_action:
                        indices_brutos = best_action['discard']
                    else:
                        indices_brutos = best_action  # Por si acaso a veces devuelve la lista directamente

                    # Convertimos a enteros
                    indices_a_tirar = [int(i) for i in indices_brutos]
                    partida.procesar_descarte(p, indices_a_tirar)

        elif partida.fase == 'apuestas':
            # 1. Consumir automáticamente los avisos de "Nadie tiene pares" o "No juego"
            while partida.fase == 'apuestas' and partida.mensaje_transicion is not None:
                partida.mensaje_transicion = None
                partida.preparar_subfase()

            # 2. Si la fase cambió a recuento tras la subfase, abortamos esta vuelta
            if partida.fase != 'apuestas':
                continue

            # 3. Refrescamos quién tiene el turno (la subfase pudo haberlo cambiado)
            jugador = partida.turno_de

            # ¡AQUÍ ES DONDE PIENSAN LAS REDES / LA TABLA!
            politica = pol1 if jugador == "MODELO_1" else pol2
            accion, cantidad = politica(partida, jugador)
            partida.accion_apuesta(jugador, accion, cantidad)

        elif partida.fase == 'recuento':
            partida.calcular_recuento()
            pts1 = partida.estado["MODELO_1"]['puntos']
            pts2 = partida.estado["MODELO_2"]['puntos']
            # Si alguien ha llegado a 40, se acaba la partida y devolvemos el ganador
            if pts1 >= 40 or pts2 >= 40:
                return 1 if pts1 >= 40 else 2

            partida.cambiar_roles()
            partida.iniciar_ronda()
            partida.recuento_calculado = False
            partida.jugadores_listos = []


def _wilson(k, n, z=1.96):
    """Intervalo de Wilson ~95% para una proporción."""
    if n <= 0:
        return 0.5, 0.0, 1.0
    p = k / n
    den = 1 + z * z / n
    centro = (p + z * z / (2 * n)) / den
    radio = z * np.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return p, max(0.0, centro - radio), min(1.0, centro + radio)


# ==========================================
# 4. EJECUCIÓN Y GRÁFICAS
# ==========================================
def combatir(pol1, pol2, n, etiqueta1, etiqueta2, swap_seats=True, grafica=None,
             verbose=True):
    victorias_1 = 0
    victorias_2 = 0
    historial_v1 = [0]
    historial_v2 = [0]

    if verbose:
        print(f"⚔️ ¡Comienza el combate! {n} partidas.")
        print(f"   M1 = {etiqueta1}")
        print(f"   M2 = {etiqueta2}")
        if swap_seats:
            print("   (asientos permutados: partidas pares intercambian MODELO_1/2)")

    for i in range(1, n + 1):
        if swap_seats and i % 2 == 0:
            crudo = jugar_partida(pol2, pol1)
            ganador = 2 if crudo == 1 else 1
        else:
            ganador = jugar_partida(pol1, pol2)
        if ganador == 1:
            victorias_1 += 1
        else:
            victorias_2 += 1

        historial_v1.append(victorias_1)
        historial_v2.append(victorias_2)

        if verbose and i % 50 == 0:
            p, lo, hi = _wilson(victorias_1, i)
            ventaja = "M1" if victorias_1 > victorias_2 else ("M2" if victorias_2 > victorias_1 else "—")
            print(f"Partida {i}/{n} | Marcador: M1 [{victorias_1} - {victorias_2}] M2 "
                  f"| Lidera {ventaja} | WR M1 {p:.1%} [{lo:.1%}, {hi:.1%}]")

    p, lo, hi = _wilson(victorias_1, n)
    if verbose:
        print("\n🏁 FINAL DEL COMBATE")
        print(f"🏆 M1 ({etiqueta1}): {victorias_1} victorias ({p*100:.1f}%)  IC95% [{lo*100:.1f}, {hi*100:.1f}]")
        print(f"🏆 M2 ({etiqueta2}): {victorias_2} victorias ({victorias_2/n*100:.1f}%)")
        if lo > 0.5:
            print("➡️  Gana M1 con claridad (el IC95% queda entero por encima de 50%).")
        elif hi < 0.5:
            print("➡️  Gana M2 con claridad (el IC95% queda entero por debajo de 50% para M1).")
        else:
            print("➡️  Empate estadístico a este tamaño de muestra (el 50% entra en el IC95%).")

    if grafica:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        A = np.array(historial_v1)
        B = np.array(historial_v2)
        total_partidas = A + B
        C = np.divide(A, total_partidas, out=np.full_like(A, 0.5, dtype=float),
                      where=(total_partidas != 0))
        plt.figure(figsize=(10, 6))
        plt.plot(C, color='blue', linewidth=2, label='Win Rate Modelo 1')
        plt.axhline(y=0.5, color='gray', linestyle='--', alpha=0.7, label='Empate Perfecto (0.5)')
        plt.ylim(0, 1)
        plt.title(f'Convergencia de Tasa de Victoria (M1 vs M2)\nResultado Final: {victorias_1} - {victorias_2}',
                  fontsize=14)
        plt.xlabel('Número de Partidas Jugadas', fontsize=12)
        plt.ylabel('Win Rate (Modelo 1)', fontsize=12)
        plt.legend(loc='upper right', fontsize=10)
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.savefig(grafica, dpi=120)
        plt.close()
        print(f"📈 Gráfica: {grafica}")

    return victorias_1, victorias_2, p, lo, hi


def main():
    ap = argparse.ArgumentParser(description='Arena 2p: red Deep CFR (.pth) o tabla CFR+ (.pkl).')
    ap.add_argument('--m1', default=PATH_MODELO_1, help='checkpoint del modelo 1 (.pth o .pkl)')
    ap.add_argument('--m2', required=True, help='checkpoint del modelo 2 (.pth o .pkl)')
    ap.add_argument('--n', type=int, default=NUM_PARTIDAS, help='número de partidas')
    ap.add_argument('--no-swap', action='store_true', help='no permutar asientos')
    ap.add_argument('--plot', metavar='PNG', default=None, help='guardar gráfica de winrate')
    ap.add_argument('--json-out', default=None, help='escribir resultado {v1,v2,wr,lo,hi} en JSON')
    args = ap.parse_args()

    print("🥊 Cargando gladiadores en la Arena...")
    try:
        pol1, et1 = cargar_politica(args.m1)
        pol2, et2 = cargar_politica(args.m2)
        print("✅ Modelos listos.")
    except Exception as e:
        print(f"❌ Error cargando modelos: {e}")
        raise SystemExit(1)

    v1, v2, p, lo, hi = combatir(pol1, pol2, args.n, et1, et2,
             swap_seats=not args.no_swap, grafica=args.plot)
    if args.json_out:
        with open(args.json_out, 'w') as f:
            json.dump({
                'm1': et1, 'm2': et2, 'n': args.n,
                'v1': v1, 'v2': v2, 'wr': p, 'lo': lo, 'hi': hi,
                'swap': not args.no_swap,
            }, f, indent=2)


if __name__ == "__main__":
    main()
