"""Colores corporativos para el Informe Fundamental.

Orden de prioridad:
1) Tabla curada de marcas conocidas.
2) Color dominante extraído del logo/ícono de la empresa (si hay red y Pillow).
3) Paleta por sector (siempre disponible).
Todos los colores pasan por un ajuste de contraste para que el texto siga legible sobre blanco.
"""
from __future__ import annotations

import colorsys
import io
import urllib.request

# ticker: (color principal de marca, color oscuro de fondo)  — hex
MARCAS = {
    "NU": ("#820AD1", "#11052C"), "AMZN": ("#FF9900", "#232F3E"), "TSLA": ("#E31937", "#171A20"),
    "AAPL": ("#555555", "#1D1D1F"), "MSFT": ("#0078D4", "#0B2A4A"), "GOOGL": ("#4285F4", "#1A2A4A"),
    "GOOG": ("#4285F4", "#1A2A4A"), "META": ("#0866FF", "#0A1F44"), "NVDA": ("#76B900", "#1A1A1A"),
    "NFLX": ("#E50914", "#141414"), "DIS": ("#113CCF", "#0B1E5B"), "MELI": ("#2D3277", "#1B1F4B"),
    "KO": ("#F40009", "#1A1A1A"), "PEP": ("#004B93", "#0A1F3D"), "WMT": ("#0071CE", "#0A2A4A"),
    "COST": ("#E31837", "#0B2A5B"), "JPM": ("#117ACA", "#0B2A44"), "BAC": ("#E31837", "#012169"),
    "V": ("#1A1F71", "#0E1245"), "MA": ("#EB001B", "#1A1A1A"), "PYPL": ("#0070E0", "#001C64"),
    "UBER": ("#276EF1", "#000000"), "SHOP": ("#5A863E", "#1A2E12"), "SPY": ("#1F4E8C", "#0B1F3A"),
    "QQQ": ("#1F4E8C", "#0B1F3A"), "AMD": ("#ED1C24", "#1A1A1A"), "INTC": ("#0071C5", "#0A2A4A"),
    "ORCL": ("#C74634", "#312D2A"), "CRM": ("#00A1E0", "#032D60"), "ADBE": ("#EB1000", "#2C2C2C"),
    "NKE": ("#F36F21", "#111111"), "SBUX": ("#00704A", "#1E3932"), "MCD": ("#DA291C", "#27251F"),
    "XOM": ("#ED1B2D", "#1A1A1A"), "CVX": ("#0054A4", "#0A2A4A"), "PFE": ("#0093D0", "#0B2A4A"),
    "JNJ": ("#D51900", "#1A1A1A"), "T": ("#009FDB", "#0B2A44"), "VZ": ("#CD040B", "#1A1A1A"),
    "BA": ("#1D439C", "#0B1F4A"), "GE": ("#3B73B9", "#0B2A44"), "F": ("#00356B", "#0A1F3D"),
    "GM": ("#0170CE", "#0A2A4A"), "COIN": ("#0052FF", "#0A1F5B"), "PLTR": ("#5F6368", "#101113"),
    "SOFI": ("#00A0DF", "#0B2A44"), "SQ": ("#3E4348", "#101113"), "BABA": ("#FF6A00", "#1A1A1A"),
    "TSM": ("#C8102E", "#1A1A1A"), "SNAP": ("#B8A800", "#1A1A1A"), "SPOT": ("#1DB954", "#121212"),
    "PBR": ("#00843D", "#0B3A24"), "VALE": ("#00A19B", "#0B3A38"), "ITUB": ("#EC7000", "#003A70"),
    "BBD": ("#CC092F", "#1A1A1A"), "STNE": ("#00A868", "#0B3A28"), "PAGS": ("#41B649", "#12331A"),
}

# Por sector (Yahoo) cuando no hay marca conocida ni logo
SECTORES = {
    "Technology": ("#2563EB", "#0B1F4A"), "Communication Services": ("#7C3AED", "#1E1146"),
    "Consumer Cyclical": ("#EA580C", "#2A1408"), "Consumer Defensive": ("#16A34A", "#0F2E1A"),
    "Financial Services": ("#0F766E", "#08302D"), "Healthcare": ("#0891B2", "#082F3A"),
    "Energy": ("#B45309", "#2A1A08"), "Industrials": ("#475569", "#111827"),
    "Basic Materials": ("#65A30D", "#1C2E08"), "Real Estate": ("#BE185D", "#2E0B1E"),
    "Utilities": ("#0369A1", "#082F49"),
}
DEFECTO = ("#2563EB", "#0B1F4A")


# ------------------------------------------------------------------ utilidades de color
def _hex_a_rgb(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


def _rgb_a_hex(r: float, g: float, b: float) -> str:
    return "#{:02X}{:02X}{:02X}".format(*(int(round(max(0, min(1, v)) * 255)) for v in (r, g, b)))


def _luminancia(rgb) -> float:
    def c(v):
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    r, g, b = (c(v) for v in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contraste_con_blanco(rgb) -> float:
    return 1.05 / (_luminancia(rgb) + 0.05)


def _oscurecer_hasta(hex_color: str, minimo: float) -> str:
    """Oscurece (mismo tono) hasta que el contraste con blanco sea >= minimo."""
    r, g, b = _hex_a_rgb(hex_color)
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    for _ in range(60):
        if _contraste_con_blanco((r, g, b)) >= minimo:
            break
        l = max(0.0, l - 0.02)
        r, g, b = colorsys.hls_to_rgb(h, l, s)
    return _rgb_a_hex(r, g, b)


def _suave(hex_color: str, mezcla: float = 0.90) -> str:
    r, g, b = _hex_a_rgb(hex_color)
    return _rgb_a_hex(r + (1 - r) * mezcla, g + (1 - g) * mezcla, b + (1 - b) * mezcla)


def _fondo_oscuro_de(hex_color: str) -> str:
    r, g, b = _hex_a_rgb(hex_color)
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    return _rgb_a_hex(*colorsys.hls_to_rgb(h, 0.13, min(1.0, s * 0.8 + 0.1)))


def _brillo_sobre(hex_color: str, fondo: str, minimo: float = 2.5) -> str:
    """Aclara el color (mismo tono) hasta que se distinga sobre el fondo oscuro (franja y borde del encabezado)."""
    r, g, b = _hex_a_rgb(hex_color)
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    lf = _luminancia(_hex_a_rgb(fondo))
    for _ in range(60):
        ratio = (_luminancia((r, g, b)) + 0.05) / (lf + 0.05)
        if ratio >= minimo:
            break
        l = min(0.9, l + 0.02)
        r, g, b = colorsys.hls_to_rgb(h, l, s)
    return _rgb_a_hex(r, g, b)


def _paleta(principal: str, oscuro: str | None = None) -> dict:
    """Devuelve las 3 variables CSS: --navy (fondo oscuro), --accent (acentos/texto) y --accent-soft."""
    accent = _oscurecer_hasta(principal, 3.0)                # legible como texto y borde sobre blanco
    navy = oscuro or _fondo_oscuro_de(principal)
    navy = _oscurecer_hasta(navy, 10.0)                      # el texto blanco debe leerse sobre él
    return {"navy": navy, "accent": accent, "accent_soft": _suave(accent), "brillo": _brillo_sobre(principal, navy),
            "accent_rgb": ", ".join(str(int(round(v * 255))) for v in _hex_a_rgb(principal))}


# ------------------------------------------------------------------ extracción desde el logo
def _color_dominante_logo(dominio: str) -> str | None:
    try:
        from PIL import Image
    except Exception:
        return None
    try:
        url = f"https://www.google.com/s2/favicons?domain={dominio}&sz=128"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=5) as r:
            img = Image.open(io.BytesIO(r.read())).convert("RGBA").resize((48, 48))
    except Exception:
        return None

    buckets: dict[tuple[int, int], float] = {}
    for r, g, b, a in img.getdata():
        if a < 200:
            continue
        h, l, s = colorsys.rgb_to_hls(r / 255, g / 255, b / 255)
        if s < 0.35 or l < 0.15 or l > 0.88:      # descarta grises, casi negro y casi blanco
            continue
        clave = (int(h * 24), int(l * 4))
        buckets[clave] = buckets.get(clave, 0.0) + s
    if not buckets:
        return None
    (hb, _), _ = max(buckets.items(), key=lambda kv: kv[1])
    r, g, b = colorsys.hls_to_rgb((hb + 0.5) / 24, 0.45, 0.75)
    return _rgb_a_hex(r, g, b)


def colores_corporativos(symbol: str, sector: str = "", dominio: str = "", usar_red: bool = True) -> dict:
    """{navy, accent, accent_soft, origen}. Nunca lanza excepción."""
    sym = (symbol or "").upper().strip()
    try:
        if sym in MARCAS:
            p, o = MARCAS[sym]
            return {**_paleta(p, o), "origen": "marca"}
        if usar_red and dominio:
            c = _color_dominante_logo(dominio)
            if c:
                return {**_paleta(c), "origen": "logo"}
        p, o = SECTORES.get(sector, DEFECTO)
        return {**_paleta(p, o), "origen": "sector"}
    except Exception:
        p, o = DEFECTO
        return {**_paleta(p, o), "origen": "defecto"}
