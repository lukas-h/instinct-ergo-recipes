"""Apply the pinned upstream Ergo model changes and the gfx942 adapter to an isolated vLLM wheel."""
import json
import shutil
import sys
import sysconfig
from pathlib import Path

src=Path(sys.argv[1])
site=Path(sysconfig.get_paths()["purelib"])
adapter=Path(__file__).parent
manifest=json.loads((adapter/"upstream-files.json").read_text())
for rel in manifest:
    dest=site/rel
    dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(src/rel,dest)
root=site/"vllm/models/ergo"
rocm=root/"rocm"
rocm.mkdir(exist_ok=True)
(rocm/"__init__.py").touch()
for name in ["rocm_model.py","experts.py","activation.py"]:
    shutil.copyfile(adapter/name,rocm/name)
entry=root/"__init__.py"
entry.write_text(entry.read_text().replace("        from .nvidia import model","        from vllm.platforms import current_platform\n        if current_platform.is_rocm():\n            from .rocm import rocm_model as model\n        else:\n            from .nvidia import model"))
common=root/"nvidia/model.py"
line="from .moe import ErgoMLP, ErgoMoE, non_expert_linear_quant_config"
assert line in common.read_text()
common.write_text(common.read_text().replace(line,line+"\nfrom vllm.platforms import current_platform\nif current_platform.is_rocm():\n    from ..rocm.rocm_model import RocmErgoMoE as ErgoMoE"))
print("Applied upstream Ergo and gfx942 implementation",flush=True)

