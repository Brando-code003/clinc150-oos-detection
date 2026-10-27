"""Download the public frozen encoder and record its exact revision."""
import json
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

PROJECT = Path(__file__).resolve().parents[1]
MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
revision_file = PROJECT / 'model_revision.json'
if revision_file.exists():
    revision = json.loads(revision_file.read_text())['revision']
else:
    revision = HfApi().model_info(MODEL).sha
snapshot_download(
    MODEL, revision=revision, cache_dir=str(PROJECT / '.cache' / 'models'),
    allow_patterns=['*.json', '*.safetensors', '*.txt'],
)
revision_file.write_text(json.dumps({'model': MODEL, 'revision': revision}, indent=2) + '\n')
print(f'Downloaded {MODEL} at {revision}')
