"""Verify tracked files against their DVC manifests; optionally audit input contract."""
import argparse
import hashlib
import logging
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ('features.parquet', 'churn_truth.csv')


def verify_file(manifest, expected_name):
    outs = yaml.safe_load(manifest.read_text(encoding='utf-8'))['outs']
    if len(outs) != 1 or outs[0]['path'] != expected_name or outs[0]['hash'] != 'md5':
        raise ValueError(f'Unexpected DVC manifest: {manifest}')
    record = outs[0]
    data = manifest.parent / expected_name
    with data.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'md5').hexdigest()
    if digest != record['md5'] or data.stat().st_size != record['size']:
        raise ValueError(f'DVC checksum or size mismatch: {data.name}')
    return digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validate', action='store_true', help='Check input data without training')
    args = parser.parse_args()
    for name in TARGETS:
        digest = verify_file(ROOT / 'data' / (name + '.dvc'), name)
        print(f'PASS {name}: {digest}')
    if args.validate:
        logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
        from src.pipeline import load_data_safe, preprocess
        from src.quality import check_quality_gates
        data = load_data_safe(ROOT / 'data' / TARGETS[0], ROOT / 'data' / TARGETS[1])
        check_quality_gates(data)
        X_train, X_val, X_test, _, _, _, cols, scaler = preprocess(data)
        if scaler.n_samples_seen_ != len(X_train):
            raise ValueError('Scaler sample count does not match train split')
        print(f'PASS input contract: {len(data)} matched subscribers; {len(cols)} numeric features')
        print(f'PASS split: {len(X_train)}/{len(X_val)}/{len(X_test)}; scaler fit on {scaler.n_samples_seen_} rows; no model training')


if __name__ == '__main__':
    main()
