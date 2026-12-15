"""Install LiteLLM's declared upstream Switchyard optional dependency."""
from importlib.metadata import requires
import importlib.util
import shutil
import subprocess
import sys

from packaging.requirements import Requirement

specs = []
for raw in requires("litellm") or ():
    requirement = Requirement(raw)
    if requirement.name.lower().replace("_", "-") == "nemo-switchyard":
        if requirement.marker is None or requirement.marker.evaluate({"extra": "switchyard"}):
            specs.append(requirement.name + str(requirement.specifier))
if len(specs) != 1:
    raise RuntimeError("Installed LiteLLM does not declare one compatible Switchyard dependency")
# Install the optional library without replacing LiteLLM or its dependencies.
if importlib.util.find_spec("pip"):
    command = [sys.executable, "-m", "pip", "install"]
elif shutil.which("uv"):
    command = ["uv", "pip", "install", "--python", sys.executable]
else:
    raise RuntimeError("No supported package installer")
subprocess.run([*command, "--no-deps", "--no-cache-dir", specs[0]], check=True)
from litellm.router_strategy.switchyard_router.config import SwitchyardRouterConfig, build_algorithm
config = SwitchyardRouterConfig.model_validate({
    "models": {"efficient": "baseline", "capable": "recovery"}
})
build_algorithm(config)
print("Upstream LiteLLM Switchyard dependency and interface verified")
