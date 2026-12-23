"""Prueba de humo de la app completa con un yfinance simulado (sin red).

Se ejecuta en un proceso aparte desde test_app_smoke.py. Uso manual: python tests/smoke_app.py <raiz_del_proyecto>"""
import sys, types, os
import numpy as np, pandas as pd

RAIZ = sys.argv[1]
sys.path.insert(0, RAIZ); os.chdir(RAIZ)

rng = np.random.default_rng(5)
def serie(n, interval="1d"):
    if interval == "1d": idx = pd.bdate_range(end=pd.Timestamp.now().normalize(), periods=n, tz="America/New_York")
    else: idx = pd.date_range(end=pd.Timestamp.now().floor("min"), periods=n, freq="5min", tz="America/New_York")
    c = 12 + np.cumsum(rng.normal(0, 0.15, n))
    return pd.DataFrame({"Open": c, "High": c*1.01, "Low": c*0.99, "Close": c, "Volume": rng.integers(1e6, 3e6, n).astype(float),
                         "Dividends": 0.0, "Stock Splits": 0.0}, index=idx)

class FakeTicker:
    def __init__(self, s): self.s = s
    def history(self, period="1y", interval="1d", **k):
        n = {"1d": 400, "1h": 300, "15m": 300, "5m": 300, "1m": 300}.get(interval, 300)
        if period in ("1d", "2d") and interval != "1d": n = 120
        return serie(n, "1d" if interval == "1d" else "5m")
    info = {"shortName": "Nu Holdings", "longName": "Nu Holdings Ltd.", "marketState": "REGULAR", "sector": "Financial Services",
            "industry": "Banks", "exchange": "NYSE", "country": "Brazil", "marketCap": 6e10, "totalRevenue": 1e10,
            "recommendationKey": "buy", "longBusinessSummary": "Banco digital <b>latam</b> & más."}
    news = [{"content": {"title": "Nu <script>x</script> sube", "summary": "Resumen & prueba " * 30, "provider": {"displayName": "Reuters"},
             "canonicalUrl": {"url": "javascript:alert(1)"}}}]
    insider_transactions = pd.DataFrame({"Insider": ["Ana"], "Text": ["Venta"], "Shares": [100], "Value": [1500.0]})
    calendar = {"Earnings Date": [pd.Timestamp.now().date() + pd.Timedelta(days=40)]}
    earnings_dates = None
    options = [(pd.Timestamp.now() + pd.Timedelta(days=d)).strftime("%Y-%m-%d") for d in (10, 24, 45)]
    class _FI(dict): __getattr__ = dict.get
    @property
    def fast_info(self): return {"last_price": 12.6, "previous_close": 12.2, "day_low": 12.1, "day_high": 12.7, "last_volume": 2e6}
    def option_chain(self, v):
        k = np.arange(8.0, 18.0, 1.0)
        mk = lambda: pd.DataFrame({"strike": k, "bid": np.where(k > 14, np.nan, 0.5), "ask": np.where(k > 14, np.nan, 0.6), "lastPrice": 0.55,
              "volume": np.where(k > 14, np.nan, 20.0), "openInterest": np.where(k > 14, np.nan, 300.0),
              "impliedVolatility": 0.45, "change": 0.0, "percentChange": 0.0, "inTheMoney": False, "contractSymbol": "X"})
        return types.SimpleNamespace(calls=mk(), puts=mk())

def download(sym, period="10d", **k):
    n = 2500 if period.endswith("y") else 12
    d = serie(n); d.columns = pd.MultiIndex.from_product([d.columns, [sym]]); return d

yf = types.ModuleType("yfinance"); yf.Ticker = FakeTicker; yf.download = download
sys.modules["yfinance"] = yf

from streamlit.testing.v1 import AppTest
at = AppTest.from_file(os.path.join(RAIZ, "app_dashboard.py"), default_timeout=180)
at.secrets["APP_PASSWORD"] = "clave"
at.run()
print("1) sin login ->", [e.value[:40] for e in at.error], "| text_input:", len(at.text_input), "| tabs:", len(at.tabs))
at.text_input[0].set_value("mala").run(); print("2) clave mala ->", [e.value for e in at.error])
at.text_input[0].set_value("clave").run()
print("3) con login -> excepciones:", len(at.exception), "| tabs:", len(at.tabs), "| metricas:", len(at.metric))
for e in at.exception: print("   EXC:", str(e.value)[:300]); print(str(e.stack_trace)[-600:])
n_tabs = len(at.tabs)          # antes de pulsar botones (el multi-marco agrega pestañas internas)
print("   errores UI:", [e.value[:120] for e in at.error])
print("   avisos:", [w.value[:100] for w in at.sidebar.warning] if hasattr(at.sidebar,'warning') else [])

# Analista de gráfico: pulsar el botón y comprobar que dibuja y muestra el veredicto
botones = [b for b in at.button if "Analizar" in str(b.label)]
if not botones:
    print("   no se encontró el botón del analista")
else:
    botones[0].click().run()
    print("4) analista -> excepciones:", len(at.exception), "| veredicto en pantalla:",
          any("Por qué este veredicto" in m.value for m in at.markdown))

mm_botones = [b for b in at.button if "varios marcos" in str(b.label)]
if mm_botones:
    mm_botones[0].click().run()
    print("5) multi-marco -> excepciones:", len(at.exception), "| síntesis en pantalla:",
          any(("ENTRADA" in m.value or "ESPERAR" in m.value or "VIGILAR" in m.value or "NO COMPRAR" in m.value or "SIN DATOS" in m.value)
              for m in list(at.success) + list(at.warning) + list(at.error) + list(at.info)))
else:
    print("   no se encontró el botón multi-marco")

fallos = []
if not mm_botones: fallos.append("falta el botón del análisis multi-marco")
if not botones: fallos.append("falta el botón del Analista de gráfico")
elif not any("Por qué este veredicto" in m.value for m in at.markdown): fallos.append("el analista no mostró el veredicto")
if at.exception: fallos.append("la app lanzó excepciones")
if n_tabs != 9: fallos.append(f"se esperaban 5 pestañas principales + 4 internas (9) y hay {n_tabs}")
if at.error: fallos.append("la app muestra errores en pantalla")
if fallos:
    print("FALLO:", "; ".join(fallos)); sys.exit(1)
print("SMOKE_OK")
