import os
import sys

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
# Varios módulos leen rutas relativas ('learn/...'), así que se trabaja desde la raíz.
os.chdir(RAIZ)
