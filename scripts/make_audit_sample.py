"""Sample images for the label audit. Shared by all three students.

Randomly sample 300 grouped-TEST images (100 per student) plus 30 extra
images that all three label. Writes results/audit/audit_template.csv with
image_id, assigned_to, and blank columns: your_label, confidence
(high/low), note. Volunteer labels are NOT included in the file.

Usage: python scripts/make_audit_sample.py
"""

import _path  # noqa: F401

AUDIT_SEED = 0


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
