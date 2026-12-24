"""Download, validate, and canonicalise the ESOL dataset.

    python scripts/prepare_data.py [--config configs/default.yaml] [--force-download]

Writes the prepared modelling table plus a provenance JSON recording exactly
what was excluded and why.
"""

from __future__ import annotations

import argparse
import logging

from _common import configure_logging, load_config, resolve, write_json, environment_metadata

from molecular_al import data as data_module
from molecular_al import features as features_module

LOGGER = logging.getLogger("prepare_data")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--force-download", action="store_true", help="Re-download even if the raw file exists.")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    configure_logging(args.verbose)
    config = load_config(args.config)
    data_config = config["data"]

    raw_path = resolve(data_config["raw_path"])
    prepared_path = resolve(data_config["prepared_path"])
    provenance_path = resolve(data_config["provenance_path"])

    data_module.download_esol(raw_path, overwrite=args.force_download)
    checksum = data_module.sha256_of_file(raw_path)
    LOGGER.info("Raw file SHA-256: %s", checksum)

    raw = data_module.load_raw(raw_path)
    prepared, provenance = data_module.prepare(
        raw,
        source_url=data_module.ESOL_URL,
        source_sha256=checksum,
        duplicate_policy=data_config.get("duplicate_policy", "mean"),
    )

    # Generate features now, so that any descriptor failure surfaces here rather
    # than midway through a long active-learning run.
    LOGGER.info("Computing %d descriptors per molecule", len(features_module.FEATURE_NAMES))
    feature_frame = features_module.build_feature_frame(prepared)
    validation_report = features_module.validate_features(feature_frame)

    combined = prepared.join(feature_frame)
    prepared_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(prepared_path, index=False)
    LOGGER.info("Wrote prepared dataset (%d rows) to %s", len(combined), prepared_path)

    payload = provenance.__dict__ | {
        "feature_names": list(features_module.FEATURE_NAMES),
        "feature_validation": validation_report,
        "target_summary": {
            "mean": float(prepared["target"].mean()),
            "std": float(prepared["target"].std()),
            "min": float(prepared["target"].min()),
            "max": float(prepared["target"].max()),
        },
        "environment": environment_metadata(),
    }
    write_json(payload, provenance_path)

    print()
    print(f"  raw records          : {provenance.n_raw}")
    print(f"  missing target       : {provenance.n_missing_target}")
    print(f"  unparseable SMILES   : {provenance.n_unparseable_smiles}")
    print(f"  duplicates collapsed : {provenance.n_duplicate_structures_collapsed}")
    print(f"  final records        : {provenance.n_final}")
    print(f"  features             : {len(features_module.FEATURE_NAMES)}")
    if validation_report["constant"]:
        print(f"  constant features    : {validation_report['constant']}")
    print(f"  target range         : "
          f"{prepared['target'].min():.2f} to {prepared['target'].max():.2f} {data_module.TARGET_UNITS}")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
