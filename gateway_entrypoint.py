"""Install the revision adapter before the standard single-worker LiteLLM CLI."""
import os
from pathlib import Path
import sys

# A broken/masked image cache is an infrastructure error, not a prompt overflow.
# Verification runs in an isolated process with networking forbidden.
import subprocess
subprocess.run([sys.executable, "/opt/gateway-tools/tokenizer_cache.py", "verify"],
               check=True, timeout=70)

from gateway_runtime import bootstrap, revision_path, write_json
from gateway_compat import check_config, check_gateway_interfaces
from gateway_cloudflare_auth import configure_cloudflare_bases

# Bind each account-specific Workers AI endpoint to its numbered key before
# LiteLLM resolves os.environ/ references from any immutable revision.
configure_cloudflare_bases()

# Fail before publishing a revision if a future :latest changes required APIs.
check_gateway_interfaces()

root = Path(os.getenv('GATEWAY_RUNTIME_DIR', '/gateway'))
revision = bootstrap(Path('/app/gateway-source'), root, deployment=True)
path = revision_path(root, revision)
check_config(path / "litellm.yaml")
os.environ['GATEWAY_STARTUP_REVISION'] = revision
# Historical env name: still supplies immutable lane metadata to routing and resilience.
os.environ['PROVIDER_QUOTA_CONFIG'] = str(path / 'provider_quotas.generated.json')
os.environ['LITELLM_CONFIG_PATH'] = str(path / 'litellm.yaml')
os.environ['CONFIG_FILE_PATH'] = str(path / 'litellm.yaml')
write_json(root / 'serving.json', {'revision': revision, 'ready': False, 'pid': os.getpid()})

from gateway_live import install
install()

from litellm.proxy.proxy_cli import run_server
run_server(['--config', str(path / 'litellm.yaml'), '--port', '4000', '--num_workers', '1', *sys.argv[1:]])
