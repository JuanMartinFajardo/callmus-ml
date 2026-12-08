"""Reglas del motor (mus_mecanicas) contrastadas con el reglamento del mus de 2 jugadores,
y el motor rápido del solver contrastado con el motor real."""
import mus_mecanicas as M
import solver_fast_engine as FE


def mano(*valores):
    return [{'valor': v, 'palo': 'Oros'} for v in valores]


def test_baraja_espanola_de_40_cartas():
    b = M.crear_baraja()
    assert len(b) == 40
    assert len({(c['valor'], c['palo']) for c in b}) == 40
    assert sorted({c['valor'] for c in b}) == [1, 2, 3, 4, 5, 6, 7, 10, 11, 12]


def test_los_treses_son_reyes_y_los_doses_ases():
    assert M.get_valores_mus(mano(3, 2, 7, 10)) == [12, 1, 7, 10]


def test_suma_de_juego():
    assert M.get_suma_juego(mano(12, 11, 10, 3)) == 40     # figuras y treses valen 10
    assert M.get_suma_juego(mano(1, 2, 1, 2)) == 4         # ases y doses valen 1
    assert M.get_suma_juego(mano(10, 10, 10, 1)) == 31
    assert M.tiene_juego(mano(10, 10, 10, 1))
    assert not M.tiene_juego(mano(10, 10, 5, 5))                  # 30: le falta uno


def test_pares():
    assert not M.tiene_pares(mano(12, 11, 10, 7))
    assert M.get_pares_info(mano(5, 5, 11, 7))['premio'] == 1      # par
    assert M.get_pares_info(mano(5, 5, 5, 7))['premio'] == 2       # medias
    assert M.get_pares_info(mano(5, 5, 7, 7))['premio'] == 3       # duples
    assert M.get_pares_info(mano(5, 5, 5, 5))['premio'] == 3       # duples
    # 3 y 12 son la misma carta a efectos de pares
    assert M.get_pares_info(mano(3, 12, 7, 6))['premio'] == 1


def test_orden_de_los_pares():
    medias = M.get_pares_info(mano(5, 5, 5, 7))
    duples = M.get_pares_info(mano(4, 4, 6, 6))
    assert M.comp_pares_info(medias, duples) == 'postre'           # duples > medias
    assert M.comp_pares_info(M.get_pares_info(mano(11, 11, 1, 4)),
                             M.get_pares_info(mano(7, 7, 1, 4))) == 'mano'


def test_grande_y_chica():
    # Grande: gana la carta más alta, comparando de mayor a menor
    assert M.comparar_cartas(mano(12, 12, 7, 4), mano(12, 11, 11, 11), True) == 'mano'
    assert M.comparar_cartas(mano(12, 11, 11, 11), mano(12, 12, 7, 4), True) == 'postre'
    # Chica: gana la carta más baja, comparando de menor a mayor
    assert M.comparar_cartas(mano(1, 1, 5, 7), mano(1, 4, 4, 4), False) == 'mano'
    assert M.comparar_cartas(mano(1, 4, 4, 4), mano(1, 1, 5, 7), False) == 'postre'
    # El empate absoluto lo gana la mano
    assert M.comparar_cartas(mano(12, 7, 5, 4), mano(12, 7, 5, 4), True) == 'mano'
    assert M.comparar_cartas(mano(12, 7, 5, 4), mano(12, 7, 5, 4), False) == 'mano'


def test_orden_del_juego():
    # 31 > 32 > 40 > 37 > 36 > 35 > 34 > 33
    manos = [mano(10, 10, 10, 1),    # 31
             mano(10, 10, 7, 5),     # 32
             mano(10, 10, 10, 10),   # 40
             mano(10, 10, 10, 7),    # 37
             mano(10, 10, 10, 6),    # 36
             mano(10, 10, 10, 5),    # 35
             mano(10, 10, 7, 7),     # 34
             mano(10, 10, 7, 6)]     # 33
    assert [M.get_suma_juego(m) for m in manos] == [31, 32, 40, 37, 36, 35, 34, 33]
    for i in range(len(manos) - 1):
        for j in range(i + 1, len(manos)):
            assert M.comp_juego(manos[j], manos[i]) == 'postre'   # el de más abajo pierde como mano
            assert M.comp_juego(manos[i], manos[j]) == 'mano'


def test_punto_gana_la_suma_mas_alta():
    assert M.comp_punto(mano(10, 10, 5, 4), mano(10, 10, 5, 5)) == 'postre'   # 29 < 30
    assert M.comp_punto(mano(10, 10, 5, 5), mano(10, 10, 5, 4)) == 'mano'


def test_motor_rapido_coincide_con_el_motor_real():
    """El solver tabular usa solver_fast_engine; validar() juega manos aleatorias en
    los dos motores y compara acciones legales en cada nodo y puntos finales."""
    assert FE.validar(n=1500, semilla=7, verbose=False) is True
