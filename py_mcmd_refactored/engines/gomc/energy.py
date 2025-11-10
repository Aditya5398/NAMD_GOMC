
from dataclasses import dataclass
from typing import List, Sequence, Tuple
import pandas as pd


@dataclass(frozen=True)
class GomcEnergyResult:
    e_electro_list: List[float]
    e_electro_initial: float
    e_electro_final: float
    e_potential_list: List[float]
    e_potential_initial: float
    e_potential_final: float
    e_lrc_list: List[float]
    e_lrc_initial: float
    e_lrc_final: float
    e_vdw_plus_elec_list: List[float]
    e_vdw_plus_elec_initial: float
    e_vdw_plus_elec_final: float

    def to_tuple(self) -> Tuple[
        List[float], float, float, List[float], float, float,
        List[float], float, float, List[float], float, float
    ]:
        return (
            self.e_electro_list,
            self.e_electro_initial,
            self.e_electro_final,
            self.e_potential_list,
            self.e_potential_initial,
            self.e_potential_final,
            self.e_lrc_list,
            self.e_lrc_initial,
            self.e_lrc_final,
            self.e_vdw_plus_elec_list,
            self.e_vdw_plus_elec_initial,
            self.e_vdw_plus_elec_final,
        )


class GomcEnergyParser:
    """
    Parse a GOMC energy DataFrame (kcal/mol) and return energy components.

    Expected columns (exact names by default):
        - "TOTAL_ELECT"
        - "TOTAL"
        - "INTRA(NB)"
        - "INTER(LJ)"
        - "LRC"

    If your CSV uses different headers, pass a column_map like:
        {"TOTAL_ELECT": "TotalElect", ...}
    """

    REQUIRED = ("TOTAL_ELECT", "TOTAL", "INTRA(NB)", "INTER(LJ)", "LRC")

    def _init_(self, column_map: dict[str, str] | None = None, strict: bool = True) -> None:
        self.column_map = column_map or {}
        self.strict = strict

    def _resolve(self, df: pd.DataFrame) -> dict[str, str]:
        out: dict[str, str] = {}
        for key in self.REQUIRED:
            col = self.column_map.get(key, key)
            if col not in df.columns:
                if self.strict:
                    raise KeyError(
                        f"Required column '{col}' (for '{key}') not found. "
                        f"Have: {list(df.columns)}"
                    )
                # Non-strict: add zero column
                df[col] = 0.0
            out[key] = col
        return out

    @staticmethod
    def _to_floats(series: pd.Series) -> List[float]:
        s = pd.to_numeric(series, errors="coerce").fillna(0.0)
        return s.astype(float).tolist()

    @staticmethod
    def _first_last(vals: Sequence[float]) -> Tuple[float, float]:
        if not vals:
            return 0.0, 0.0
        return float(vals[0]), float(vals[-1])

    def parse(self, df: pd.DataFrame) -> GomcEnergyResult:
        cols = self._resolve(df)

        e_electro = self._to_floats(df[cols["TOTAL_ELECT"]])
        e_pot    = self._to_floats(df[cols["TOTAL"]])
        e_lrc    = self._to_floats(df[cols["LRC"]])
        e_intra  = self._to_floats(df[cols["INTRA(NB)"]])
        e_inter  = self._to_floats(df[cols["INTER(LJ)"]])

        n = min(len(e_electro), len(e_pot), len(e_lrc), len(e_intra), len(e_inter))
        e_electro, e_pot, e_lrc, e_intra, e_inter = (
            e_electro[:n], e_pot[:n], e_lrc[:n], e_intra[:n], e_inter[:n]
        )

        # VDW + ELECT = INTRA(NB) + INTER(LJ) + TOTAL_ELECT + LRC
        e_vdw_plus_elec = [
            float(e_intra[i] + e_inter[i] + e_electro[i] + e_lrc[i]) for i in range(n)
        ]

        e_electro_i, e_electro_f = self._first_last(e_electro)
        e_pot_i,     e_pot_f     = self._first_last(e_pot)
        e_lrc_i,     e_lrc_f     = self._first_last(e_lrc)
        e_vdw_i,     e_vdw_f     = self._first_last(e_vdw_plus_elec)

        return GomcEnergyResult(
            e_electro_list=e_electro,
            e_electro_initial=e_electro_i,
            e_electro_final=e_electro_f,
            e_potential_list=e_pot,
            e_potential_initial=e_pot_i,
            e_potential_final=e_pot_f,
            e_lrc_list=e_lrc,
            e_lrc_initial=e_lrc_i,
            e_lrc_final=e_lrc_f,
            e_vdw_plus_elec_list=e_vdw_plus_elec,
            e_vdw_plus_elec_initial=e_vdw_i,
            e_vdw_plus_elec_final=e_vdw_f,
        )


def get_gomc_energy_data_kcal_per_mol(gomc_energy_data_box_x_df: pd.DataFrame):
    """
    Legacy-compatible wrapper returning the exact 12-item tuple:
    (
      gomc_e_electro_box_x_kcal_per_mol,
      gomc_e_electro_box_x_initial_value_kcal_mol,
      gomc_e_electro_box_x_final_value_kcal_mol,
      gomc_e_potential_box_x_kcal_per_mol,
      gomc_e_potential_box_x_initial_value_kcal_mol,
      gomc_e_potential_box_x_final_value_kcal_mol,
      gomc_e_lrc_box_x_kcal_per_mol,
      gomc_e_lrc_box_x_initial_value_kcal_per_mol,
      gomc_e_lrc_box_x_final_value_kcal_per_mol,
      gomc_e_vdw_plus_elec_box_x_kcal_per_mol,
      gomc_e_vdw_plus_elec_box_x_initial_value_kcal_mol,
      gomc_e_vdw_plus_elec_box_x_final_value_kcal_mol,
    )
    """
    parser = GomcEnergyParser()
    return parser.parse(gomc_energy_data_box_x_df).to_tuple()