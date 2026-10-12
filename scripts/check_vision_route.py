"""Read-only native-schema agent-vision inspection of the *serving* revision."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import yaml

source = Path('/app/gateway-source')
sys.path.insert(0, str(source if source.is_dir() else Path(__file__).resolve().parents[1]))
from gateway_vision_contract import agent_vision_contract_state


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runtime', type=Path, default=Path('/gateway'))
    args = ap.parse_args()
    root = args.runtime
    serving = root / 'serving.json'
    current = root / 'current'
    if not serving.is_file() or not (current / 'litellm.yaml').is_file() or not (current / 'provider_quotas.generated.json').is_file():
        print('status=NOT_READY reason=serving_revision_unavailable')
        return 2
    status = json.loads(serving.read_text(encoding='utf-8'))
    config = yaml.load((current / 'litellm.yaml').read_text(encoding='utf-8'),
                       Loader=getattr(yaml, 'CSafeLoader', yaml.SafeLoader)) or {}
    quotas = json.loads((current / 'provider_quotas.generated.json').read_text(encoding='utf-8'))
    state = agent_vision_contract_state(config, quotas)
    serving_revision_matches = current.resolve().name == status.get('revision')
    ready = bool(status.get('ready'))
    configured = bool(ready and serving_revision_matches and state['config_ready'])
    print('ready=' + str(ready).lower())
    print('serving_revision_matches_current=' + str(serving_revision_matches).lower())
    print('serving_revision=' + str(status.get('revision', 'unknown'))[:16])
    print('agent_vision_fallback_groups=' + str(state['fallback_groups']))
    print('agent_vision_native_compatible_candidate_groups=' + str(state['verified_candidate_groups']))
    print('agent_vision_fallbacks_contract_safe=' + str(state['fallbacks_schema_and_vision_compatible']).lower())
    print('agent_vision_context_fallbacks_contract_safe=' + str(state['context_fallbacks_schema_and_vision_compatible']).lower())
    print('agent_vision_preserves_output_parameters=' + str(state['preserves_output_parameters']).lower())
    print('status=' + ('CONFIG_READY_NEEDS_LIVE_PROBE' if configured else 'NOT_READY'))
    return 0 if configured else 2


if __name__ == '__main__':
    raise SystemExit(main())
