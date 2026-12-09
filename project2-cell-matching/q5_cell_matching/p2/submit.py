"""build_submission copied from the competition page (validation included)."""
import csv
import json
from pathlib import Path


def build_submission(predict_region, test_dir, sample_csv, output_csv, n_expected=29):
    test_dir, sample_csv, output_csv = Path(test_dir), Path(sample_csv), Path(output_csv)
    columns = ["sample_id", "invivo_instances", "exvivo_instances", "match_pairs"]
    with sample_csv.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != columns:
            raise ValueError("Unexpected sample submission columns")
        sample_ids = [row["sample_id"] for row in reader]
    if len(sample_ids) != n_expected or len(set(sample_ids)) != n_expected:
        raise ValueError(f"Expected {n_expected} unique sample IDs")
    rows = []
    for sample_id in sample_ids:
        subject, sep, region = sample_id.partition("__")
        if not sep or not subject or not region:
            raise ValueError(f"Unexpected sample ID: {sample_id}")
        rdir = test_dir / subject / region
        for fn in ("invivo.tif", "exvivo.tif"):
            if not (rdir / fn).is_file():
                raise FileNotFoundError(rdir / fn)
        invivo, exvivo, pairs = predict_region(rdir)
        for inst in (invivo, exvivo):
            if not isinstance(inst, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in inst.items()):
                raise ValueError("Instances must map string IDs to RLE strings")
        if not isinstance(pairs, list):
            raise ValueError("match_pairs must be a list")
        used_iv, used_ex = set(), set()
        for pair in pairs:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2 or not all(isinstance(c, str) for c in pair):
                raise ValueError("Each match must contain two string cell IDs")
            iv_id, ex_id = pair
            if iv_id not in invivo or ex_id not in exvivo:
                raise ValueError(f"Match references an undefined cell: {pair}")
            if iv_id in used_iv or ex_id in used_ex:
                raise ValueError(f"Cell appears in multiple matches: {pair}")
            used_iv.add(iv_id)
            used_ex.add(ex_id)
        rows.append({"sample_id": sample_id, "invivo_instances": json.dumps(invivo),
                     "exvivo_instances": json.dumps(exvivo), "match_pairs": json.dumps([list(p) for p in pairs])})
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)
    return output_csv
