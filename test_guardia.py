import pytest
from datetime import datetime, timezone

from guardia_horario import debe_correr


def t(s):
    return datetime.fromisoformat(s).replace(tzinfo=timezone.utc)


def test_invierno_deja_pasar_solo_la_corrida_correcta():
    assert debe_correr(t("2026-12-14T14:45"))[0] is True     # 9:45 ET (EST)
    assert debe_correr(t("2026-12-14T13:45"))[0] is False    # 8:45 ET: gemela de verano
    assert debe_correr(t("2026-12-14T15:10"))[0] is True     # retraso de GitHub de 25 min


def test_verano():
    assert debe_correr(t("2027-07-13T13:45"))[0] is True     # 9:45 ET (EDT)
    assert debe_correr(t("2027-07-13T14:45"))[0] is False


def test_feriado_y_fin_de_semana():
    assert debe_correr(t("2026-12-25T14:45"))[0] is False
    assert debe_correr(t("2026-12-12T14:45"))[0] is False


def test_manual_siempre_corre():
    assert debe_correr(t("2026-12-12T03:00"), "workflow_dispatch")[0] is True


def test_franja_actual():
    from datetime import datetime, timezone
    import guardia_horario as g
    assert g.franja_actual(datetime(2026, 12, 16, 14, 50, tzinfo=timezone.utc)) == "09:45"
    assert g.franja_actual(datetime(2026, 12, 16, 18, 5, tzinfo=timezone.utc)) == "13:00"
    assert g.franja_actual(datetime(2026, 12, 16, 19, 40, tzinfo=timezone.utc)) == ""


def test_workflow_yaml_valido_y_con_memoria():
    import pathlib
    yaml = pytest.importorskip("yaml")
    raiz = pathlib.Path(__file__).resolve().parents[1]
    d = yaml.safe_load((raiz / ".github/workflows/diario.yml").read_text(encoding="utf-8"))
    assert d["permissions"]["contents"] == "write"
    nombres = [s.get("name", "") for s in d["jobs"]["vigilancia-ia"]["steps"]]
    assert any("memoria" in n.lower() for n in nombres)
    texto = (raiz / ".github/workflows/diario.yml").read_text(encoding="utf-8")
    assert "def franja_actual" in texto and "franja=" in texto      # copia en línea sincronizada
