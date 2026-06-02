from __future__ import annotations

import random
from collections import defaultdict


def _to_records(data):
    if hasattr(data, "to_dict"):
        return data.to_dict(orient="records"), "dataframe"
    return [dict(row) for row in data], "records"


def grouped_train_val_test_split(
    data,
    group_col: str = "speaker_id",
    test_size: float = 0.20,
    val_size: float = 0.20,
    random_state: int = 42,
):
    records, data_type = _to_records(data)
    if not records:
        return data

    groups = sorted({row.get(group_col) for row in records if row.get(group_col)})
    if not groups:
        raise ValueError(f"No non-empty groups found for column '{group_col}'")
    if len(groups) < 3:
        raise ValueError("At least 3 distinct groups are required for train/val/test split")

    rng = random.Random(random_state)
    rng.shuffle(groups)

    n_test = max(1, int(round(len(groups) * test_size)))
    n_test = min(n_test, len(groups) - 1)

    test_groups = set(groups[:n_test])
    train_val_groups = [g for g in groups if g not in test_groups]

    n_val = max(1, int(round(len(train_val_groups) * val_size)))
    max_allowed_val_groups = max(0, len(train_val_groups) - 1)  # keep at least one train group
    n_val = min(n_val, max_allowed_val_groups)
    val_groups = set(train_val_groups[:n_val])

    for row in records:
        group = row.get(group_col)
        if group in test_groups:
            row["split"] = "test"
        elif group in val_groups:
            row["split"] = "val"
        else:
            row["split"] = "train"

    if data_type == "dataframe":
        try:
            import pandas as pd
            return pd.DataFrame(records)
        except Exception:
            return records
    return records
