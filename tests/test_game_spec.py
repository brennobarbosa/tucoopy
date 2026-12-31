import sys
from pathlib import Path
import unittest

PKG_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG_ROOT / "src"))


class TestGameSpecHelpers(unittest.TestCase):
    def test_select_frame_allocation_synthesizes_default_when_series_missing(self) -> None:
        from tucoopy.io.game_spec import select_frame_allocation  # noqa: E402

        spec = {
            "schema_version": "0.2.0",
            "game": {
                "n_players": 2,
                "characteristic_function": [
                    {"coalition_mask": 1, "value": 1.0},
                    {"coalition_mask": 2, "value": 2.0},
                    {"coalition_mask": 3, "value": 10.0},
                ],
            },
        }

        out = select_frame_allocation(spec, series_id=None, frame_index=None, t=None)
        self.assertEqual(out, [4.5, 5.5])

    def test_select_frame_allocation_synthesizes_default_when_series_empty(self) -> None:
        from tucoopy.io.game_spec import select_frame_allocation  # noqa: E402

        spec = {
            "schema_version": "0.2.0",
            "game": {
                "n_players": 2,
                "characteristic_function": [
                    {"coalition_mask": 1, "value": 1.0},
                    {"coalition_mask": 2, "value": 2.0},
                    {"coalition_mask": 3, "value": 10.0},
                ],
            },
            "series": [],
        }

        out = select_frame_allocation(spec, series_id=None, frame_index=None, t=None)
        self.assertEqual(out, [4.5, 5.5])

    def test_select_frame_allocation_falls_back_to_equal_split_when_infeasible(self) -> None:
        from tucoopy.io.game_spec import select_frame_allocation  # noqa: E402

        spec = {
            "schema_version": "0.2.0",
            "game": {
                "n_players": 2,
                "characteristic_function": [
                    {"coalition_mask": 1, "value": 2.0},
                    {"coalition_mask": 2, "value": 2.0},
                    {"coalition_mask": 3, "value": 2.0},
                ],
            },
        }

        out = select_frame_allocation(spec, series_id=None, frame_index=None, t=None)
        self.assertEqual(out, [1.0, 1.0])


if __name__ == "__main__":
    unittest.main()
