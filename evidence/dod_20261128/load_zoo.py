import sys, types, os
HERE = os.path.dirname(os.path.abspath(__file__))
pkg = types.ModuleType("unsloth_zoo")  # empty package: skips unsloth_zoo/__init__ (needs torch>=2.4)
ZOO = os.path.abspath(os.environ.get("UNSLOTH_ZOO_DIR") or os.path.join(HERE, "zoo", "unsloth_zoo"))
pkg.__path__ = [ZOO]
sys.modules["unsloth_zoo"] = pkg
from unsloth_zoo.dataset_utils import train_on_responses_only

# training_utils imports gradient_checkpointing (torch>=2.4). train_on_responses_only uses one
# function from it, a post-check that all labels are not -100; dump() refuses that case itself.
stub = types.ModuleType("unsloth_zoo.training_utils")
stub.fix_zero_training_loss = lambda *a, **k: None
sys.modules["unsloth_zoo.training_utils"] = stub
