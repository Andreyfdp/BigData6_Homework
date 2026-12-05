import hashlib
import pytest
from scripts.verify_data import verify_file


def test_manifest_verification(tmp_path):
    f = tmp_path / 'features.parquet'
    f.write_bytes(b'example')
    manifest = tmp_path / 'features.parquet.dvc'
    digest = hashlib.md5(b'example').hexdigest()
    manifest.write_text(f'outs:\n- md5: {digest}\n  size: 7\n  hash: md5\n  path: features.parquet\n')
    assert verify_file(manifest, 'features.parquet') == digest
    f.write_bytes(b'changed')
    with pytest.raises(ValueError, match='mismatch'):
        verify_file(manifest, 'features.parquet')
