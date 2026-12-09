import pytest

from aloud.normalize import normalize, spoken_text


def readings(text: str) -> list[str]:
    """All readings of the single number token in `text`."""
    nums = [t for t in normalize(text) if t.kind == "number"]
    assert len(nums) == 1, nums
    return [" ".join(v) for v in nums[0].variants]


@pytest.mark.parametrize(
    "text, first",
    [
        ("1975", "millenovecentosettantacinque"),
        ("21", "ventuno"),
        ("1,5", "uno virgola cinque"),
        ("3,05", "tre virgola zero cinque"),
        ("1.500", "millecinquecento"),
        ("€ 3,50", "tre euro e cinquanta"),
        ("3,50 €", "tre euro e cinquanta"),
        ("3,50 euro", "tre euro e cinquanta"),
        ("€ 1", "un euro"),
        ("€0,80", "ottanta centesimi"),
        ("25%", "venticinque per cento"),
        ("2,5 %", "due virgola cinque per cento"),
        ("ore 14:30", "quattordici e trenta"),
        ("alle 9.15", "nove e quindici"),
        ("il 3º posto", "terzo"),
        ("la 1ª volta", "prima"),
        ("il XIX secolo", "diciannovesimo"),
        ("Luigi XIV", "quattordicesimo"),
        ("gli anni '60", "sessanta"),
        ("il '900", "novecento"),
        ("12/05/1975", "dodici maggio millenovecentosettantacinque"),
        ("1/5/2024", "primo maggio duemilaventiquattro"),
        ("30°C", "trenta gradi"),
    ],
)
def test_first_reading(text, first):
    assert readings(text)[0] == first


def test_alternative_readings():
    assert "ventun" in readings("21")
    assert "quattordici e mezza" in readings("ore 14:30")
    assert "tre euro e cinquanta centesimi" in readings("€ 3,50")
    assert "una e trenta" in readings("alle 1:30")


def test_dot_number_is_not_a_time_without_cue():
    assert readings("costa 14.30")[0] == "quattordici virgola trenta"


def test_roman_numeral_needs_context():
    toks = normalize("I ragazzi")
    assert toks[0].kind == "word"
    assert normalize("Vado al cinema")[0].kind == "word"


def test_token_offsets_point_at_original_text():
    text = "Nel 1975, a € 3,50."
    for t in normalize(text):
        assert text[t.start : t.end] == t.text


def test_apostrophes_and_accents_stay_one_word():
    words = [t.text for t in normalize("Dell’anno l'amico, perché è città un po'")]
    assert words == ["Dell'anno", "l'amico", "perché", "è", "città", "un", "po'"]


def test_spoken_text():
    assert spoken_text("Nel 1975 costava € 3,50.") == "Nel millenovecentosettantacinque costava tre euro e cinquanta."
