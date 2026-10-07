"""Install the revision adapter before the standard single-worker LiteLLM CLI."""
import os
from pathlib import Path
import sys

from gateway_runtime import bootstrap, revision_path, write_json

root = Path(os.getenv('GATEWAY_RUNTIME_DIR', '/gateway'))
revision = bootstrap(Path('/app/gateway-source'), root, deployment=True)
path = revision_path(root, revision)
os.environ['GATEWAY_STARTUP_REVISION'] = revision
os.environ['PROVIDER_QUOTA_CONFIG'] = str(path / 'provider_quotas.generated.json')
os.environ['LITELLM_CONFIG_PATH'] = str(path / 'litellm.yaml')
os.environ['CONFIG_FILE_PATH'] = str(path / 'litellm.yaml')
write_json(root / 'serving.json', {'revision': revision, 'ready': False, 'pid': os.getpid()})

from gateway_live import install
install()

from litellm.proxy.proxy_cli import run_server
run_server(['--config', str(path / 'litellm.yaml'), '--port', '4000', '--num_workers', '1', *sys.argv[1:]])
