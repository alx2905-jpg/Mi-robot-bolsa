"""Guardia del radar: decide si ESTA corrida de GitHub Actions debe ejecutarse.

Los cron de GitHub van en UTC y no siguen el horario de verano de EE. UU., así que cada franja se programa
dos veces (una para EST y otra para EDT). Este script deja pasar solo la que cae en la hora correcta de
Nueva York y descarta fines de semana y feriados de la NYSE. Las ejecuciones manuales siempre corren.

Uso (en el workflow): python guardia_horario.py   -> escribe ejecutar=true|false en $GITHUB_OUTPUT
"""
import os
import sys
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")

# Franjas objetivo (hora de Nueva York): 9:45 (apertura), 13:00 (mediodía), 15:45 (antes del cierre)
FRANJAS_ET = [(9, 45), (13, 0), (15, 45)]
# GitHub retrasa los cron. Se acepta de 15 min antes a 40 min después; la corrida "gemela" de la otra
# estación del año queda siempre a ~60 min de distancia y se descarta.
TOLERANCIA_ANTES_MIN = 15
TOLERANCIA_DESPUES_MIN = 40

# Feriados NYSE (mercado cerrado). VERIFICAR/ACTUALIZAR cada año con el calendario oficial de NYSE.
FERIADOS_NYSE = {
    date(2026, 12, 25),
    date(2027, 1, 1), date(2027, 1, 18), date(2027, 2, 15), date(2027, 3, 26), date(2027, 5, 31),
    date(2027, 6, 18), date(2027, 7, 5), date(2027, 9, 6), date(2027, 11, 25), date(2027, 12, 24),
}


def debe_correr(ahora_utc: datetime, evento: str = "schedule") -> tuple[bool, str]:
    if evento != "schedule":
        return True, f"Ejecución manual/otro evento ({evento}): corre siempre."
    ny = ahora_utc.astimezone(NY)
    if ny.weekday() >= 5:
        return False, f"{ny:%a %H:%M} ET: fin de semana."
    if ny.date() in FERIADOS_NYSE:
        return False, f"{ny.date()} es feriado NYSE."
    minutos = ny.hour * 60 + ny.minute
    for h, m in FRANJAS_ET:
        delta = minutos - (h * 60 + m)
        if -TOLERANCIA_ANTES_MIN <= delta <= TOLERANCIA_DESPUES_MIN:
            return True, f"{ny:%H:%M} ET dentro de la franja {h:02d}:{m:02d}."
    return False, f"{ny:%H:%M} ET fuera de las franjas (corrida gemela de otro horario)."


def franja_actual(ahora_utc: datetime) -> str:
    """Franja objetivo ('09:45', '13:00', '15:45') más cercana dentro de la tolerancia, o '' si ninguna."""
    ny = ahora_utc.astimezone(NY)
    minutos = ny.hour * 60 + ny.minute
    for h, m in FRANJAS_ET:
        if -TOLERANCIA_ANTES_MIN <= minutos - (h * 60 + m) <= TOLERANCIA_DESPUES_MIN:
            return f"{h:02d}:{m:02d}"
    return ""


def main() -> int:
    ahora = os.environ.get("AHORA_UTC_PRUEBA")  # solo para pruebas locales (ISO 8601)
    ahora_utc = datetime.fromisoformat(ahora).astimezone(timezone.utc) if ahora else datetime.now(timezone.utc)
    ok, motivo = debe_correr(ahora_utc, os.environ.get("GITHUB_EVENT_NAME", "schedule"))
    print(("EJECUTAR: " if ok else "OMITIR: ") + motivo)
    salida = os.environ.get("GITHUB_OUTPUT")
    if salida:
        with open(salida, "a", encoding="utf-8") as f:
            f.write(f"ejecutar={'true' if ok else 'false'}\n")
            f.write(f"franja={franja_actual(ahora_utc)}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
