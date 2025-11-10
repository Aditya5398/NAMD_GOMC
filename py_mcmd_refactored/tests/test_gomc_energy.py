import pandas as pd
import pytest

from py_mcmd_refactored.engines.gomc.energy import get_gomc_energy_data_kcal_per_mol, GomcEnergyParser


def sample_df():
    return pd.DataFrame({
        "TOTAL_ELECT": [-10.0, -8.0, -6.0],
        "TOTAL":       [-25.0, -22.0, -20.0],
        "INTRA(NB)":   [ -3.0,  -2.0,  -1.0],
        "INTER(LJ)":   [ -7.0,  -6.0,  -5.0],
        "LRC":         [ -5.0,  -5.0,  -5.0],
    })


def test_tuple_signature_and_values():
    tup = get_gomc_energy_data_kcal_per_mol(sample_df())
    assert isinstance(tup, tuple) and len(tup) == 12

    (e_elec, e_elec_i, e_elec_f,
     e_pot, e_pot_i, e_pot_f,
     e_lrc, e_lrc_i, e_lrc_f,
     e_vdw_elec, e_vdw_i, e_vdw_f) = tup

    assert e_elec == [-10.0, -8.0, -6.0]
    assert (e_elec_i, e_elec_f) == (-10.0, -6.0)

    assert e_pot == [-25.0, -22.0, -20.0]
    assert (e_pot_i, e_pot_f) == (-25.0, -20.0)

    assert e_lrc == [-5.0, -5.0, -5.0]
    assert (e_lrc_i, e_lrc_f) == (-5.0, -5.0)

    # VDW+ELEC = INTRA(NB) + INTER(LJ) + TOTAL_ELECT + LRC
    assert e_vdw_elec == [-25.0, -21.0, -17.0]
    assert (e_vdw_i, e_vdw_f) == (-25.0, -17.0)


def test_non_strict_missing_column_zero_fill():
    df = sample_df().drop(columns=["LRC"])
    parser = GomcEnergyParser(strict=False)
    tup = parser.parse(df).to_tuple()

    e_lrc = tup[6]
    e_vdw_elec = tup[9]

    assert e_lrc == [0.0, 0.0, 0.0]
    # VDW+ELEC = INTRA + INTER + TOTAL_ELECT + 0
    assert e_vdw_elec == [-20.0, -16.0, -12.0]


def test_strict_raises_on_missing():
    df = sample_df().drop(columns=["TOTAL"])
    parser = GomcEnergyParser(strict=True)
    with pytest.raises(KeyError):
        parser.parse(df)