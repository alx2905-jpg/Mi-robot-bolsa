import json
import base64
import urllib.request

def sincronizar_watchlist_github(lista_tickers: list[str]) -> bool:
    gh_token = st.secrets.get("GITHUB_TOKEN", "")
    if not gh_token:
        st.sidebar.error("Falta GITHUB_TOKEN en Streamlit Secrets.")
        return False
    try:
        api_url = "https://api.github.com/repos/alx2905-jpg/Mi-robot-bolsa/contents/watchlist.json"
        headers = {
            "Authorization": f"token {gh_token}",
            "Accept": "application/vnd.github.v3+json",
            "User-Agent": "OptionBotPro"
        }
        req_get = urllib.request.Request(api_url, headers=headers)
        with urllib.request.urlopen(req_get, timeout=10) as resp_get:
            sha_actual = json.loads(resp_get.read().decode("utf-8"))["sha"]

        nuevo_contenido = json.dumps({"tickers": lista_tickers}, indent=2)
        payload = json.dumps({
            "message": f"Watchlist actualizada: {', '.join(lista_tickers)}",
            "content": base64.b64encode(nuevo_contenido.encode("utf-8")).decode("utf-8"),
            "sha": sha_actual
        }).encode("utf-8")

        req_put = urllib.request.Request(api_url, data=payload, headers=headers, method="PUT")
        with urllib.request.urlopen(req_put, timeout=10):
            return True
    except Exception as e:
        st.sidebar.error(f"Error GitHub: {e}")
        return False

# Leer lista actual guardada
try:
    with open("watchlist.json", "r", encoding="utf-8") as f:
        wl_guardada = json.load(f).get("tickers", [])
except Exception:
    wl_guardada = []

# Botón dinámico para el ticker que acabas de digitar
if ticker not in wl_guardada:
    if st.sidebar.button(f"➕ Vigilar {ticker} 24/7", use_container_width=True):
        nueva_wl = wl_guardada + [ticker]
        if sincronizar_watchlist_github(nueva_wl):
            st.sidebar.success(f"✅ {ticker} agregado a vigilancia 24/7")
            st.rerun()
else:
    if st.sidebar.button(f"🗑️ Quitar {ticker} de Vigilancia", use_container_width=True):
        nueva_wl = [t for t in wl_guardada if t != ticker]
        if sincronizar_watchlist_github(nueva_wl):
            st.sidebar.info(f"Eliminado {ticker} de vigilancia")
            st.rerun()

if wl_guardada:
    st.sidebar.caption(f"👁️ Vigilando 24/7: **{', '.join(wl_guardada)}**")
