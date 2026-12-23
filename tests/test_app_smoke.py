import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
RAIZ = Path(__file__).resolve().parents[1]


def test_la_app_carga_completa_con_datos_simulados():
    """Abre la app con login, 7 pestañas, cadena de opciones con NaN y noticias con HTML/URL maliciosos."""
    r = subprocess.run([sys.executable, str(RAIZ / "tests" / "smoke_app.py"), str(RAIZ)],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and "SMOKE_OK" in r.stdout, r.stdout[-1500:] + r.stderr[-1500:]
