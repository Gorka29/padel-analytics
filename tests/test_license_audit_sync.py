"""T-203: la lista de licencias de `LICENSE_AUDIT.md` coincide con `model_card.ALLOWED_LICENSES`."""

import re
from pathlib import Path

import pytest

from padel import model_card as mc

DOC = Path(__file__).resolve().parents[1] / "docs/research/LICENSE_AUDIT.md"
BEGIN = "<!-- allowed-licenses:begin -->"
END = "<!-- allowed-licenses:end -->"


def doc_allowed(text: str) -> list[str]:
    """Identificadores (primer fragmento entre comillas invertidas) de las viñetas entre marcadores."""
    assert text.count(BEGIN) == 1, f"se esperaba exactamente un marcador {BEGIN}"
    assert text.count(END) == 1, f"se esperaba exactamente un marcador {END}"
    start, stop = text.index(BEGIN), text.index(END)
    assert start < stop, "el marcador begin debe ir antes que end"
    ids = []
    for line in text[start + len(BEGIN):stop].splitlines():
        if not line.startswith("- "):
            continue
        m = re.search(r"`([^`]+)`", line)
        assert m, f"viñeta sin identificador entre comillas invertidas: {line!r}"
        ids.append(m.group(1))
    return ids


def normalized(ids: list[str]) -> set[str]:
    out = {mc._normalize_license(i) for i in ids}
    assert len(out) == len(ids), f"licencias duplicadas tras normalizar: {ids}"
    return out


def real_text() -> str:
    return DOC.read_text(encoding="utf-8")


def diff_message(got: set[str]) -> str:
    return (f"en el código y no en el doc: {sorted(mc.ALLOWED_LICENSES - got)}; "
            f"en el doc y no en el código: {sorted(got - mc.ALLOWED_LICENSES)}")


def assert_synced(text: str) -> None:
    got = normalized(doc_allowed(text))
    assert got == mc.ALLOWED_LICENSES, diff_message(got)


def test_doc_matches_code():
    assert_synced(real_text())


def test_section_and_own_license_explained():
    text = real_text()
    assert "## Licencias permitidas para datasets y pesos" in text
    assert "LicenseRef-padel-own" in text.split(END)[1]


@pytest.mark.parametrize("lic", sorted(mc.ALLOWED_LICENSES))
def test_removing_one_bullet_is_detected(lic):
    text = real_text()
    lines = text.splitlines()
    kept = [ln for ln in lines
            if not (ln.startswith("- ") and (m := re.search(r"`([^`]+)`", ln))
                    and mc._normalize_license(m.group(1)) == lic
                    and BEGIN in text and text.index(ln) > text.index(BEGIN))]
    assert len(kept) == len(lines) - 1
    got = normalized(doc_allowed("\n".join(kept)))
    assert mc.ALLOWED_LICENSES ^ got == {lic}
    with pytest.raises(AssertionError):
        assert_synced("\n".join(kept))


def test_extra_bullet_is_detected():
    text = real_text().replace(END, "- `CC-BY-NC-4.0` — no permitida.\n" + END)
    got = normalized(doc_allowed(text))
    assert mc.ALLOWED_LICENSES ^ got == {"CC-BY-NC-4.0"}
    with pytest.raises(AssertionError):
        assert_synced(text)


@pytest.mark.parametrize("text", [
    "sin marcadores\n- `MIT`\n",
    f"{BEGIN}\n- `MIT`\n{END}\n{BEGIN}\n- `MIT`\n{END}\n",
    f"{END}\n- `MIT`\n{BEGIN}\n",
    f"{BEGIN}\n- MIT sin comillas\n{END}\n",
])
def test_extractor_fails_loudly(text):
    with pytest.raises(AssertionError):
        doc_allowed(text)


def test_duplicate_in_other_spelling_fails():
    with pytest.raises(AssertionError, match="duplicadas"):
        normalized(["Apache-2.0", "APACHE_2.0"])
