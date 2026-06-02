import unittest

from avh_spectro.training.splits import grouped_train_val_test_split


class TestGroupedSplits(unittest.TestCase):
    def test_groups_do_not_leak_between_splits(self):
        data = [
            {"segment_id": "a1", "speaker_id": "spk_a", "label": 1},
            {"segment_id": "a2", "speaker_id": "spk_a", "label": 1},
            {"segment_id": "b1", "speaker_id": "spk_b", "label": 0},
            {"segment_id": "b2", "speaker_id": "spk_b", "label": 0},
            {"segment_id": "c1", "speaker_id": "spk_c", "label": 0},
            {"segment_id": "d1", "speaker_id": "spk_d", "label": 1},
        ]

        split_rows = grouped_train_val_test_split(data, group_col="speaker_id", random_state=1)

        split_map = {}
        for row in split_rows:
            split_map.setdefault(row["speaker_id"], set()).add(row["split"])

        for splits in split_map.values():
            self.assertEqual(len(splits), 1)

        self.assertEqual({row["split"] for row in split_rows}, {"train", "val", "test"})


if __name__ == "__main__":
    unittest.main()
