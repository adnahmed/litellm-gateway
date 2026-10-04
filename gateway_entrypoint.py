"""Install the revision adapter before the standard single-worker LiteLLM CLI."""
import os
from pathlib import Path
import sys

from gateway_runtime import bootstrap, read_json, revision_path

root = Path(os.getenv('GATEWAY_RUNTIME_DIR', '/gateway'))
bootstrap(Path('/app/gateway-source'), root)
applied = read_json(root / 'applied.json') or read_json(root / 'requested.json')
path = revision_path(root, applied['revision'])
os.environ['PROVIDER_QUOTA_CONFIG'] = str(path / 'provider_quotas.generated.json')
os.environ['LITELLM_CONFIG_PATH'] = str(path / 'litellm.yaml')
os.environ['CONFIG_FILE_PATH'] = str(path / 'litellm.yaml')

from gateway_live import install
install()

from litellm.proxy.proxy_cli import run_server
run_server(['--config', str(path / 'litellm.yaml'), '--port', '4000', '--num_workers', '1', *sys.argv[1:]])
