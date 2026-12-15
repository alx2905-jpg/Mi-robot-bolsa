"""Registro común del proyecto. Los avisos salen por stderr: en Streamlit Cloud se ven en Manage app → Logs
y en GitHub Actions dentro del paso que falló."""
import logging

logger = logging.getLogger("optionbot")
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    logger.addHandler(_h)
    logger.setLevel(logging.INFO)
    logger.propagate = False
