"""Stand-in DoD run on an Intel Mac: real trl SFTTrainer + the real train_on_responses_only
body from unsloth_zoo.dataset_utils (the unsloth package itself cannot be installed here:
it needs torch>=2.4, which has no macOS x86_64 wheel). The model is a tiny random-weight
Qwen3; the tokenizer is unsloth/Qwen3-0.6B's. Weights do not affect input ids or labels.

  pip install torch==2.2.2 'numpy<2' transformers==4.55.4 trl==0.21.0 'datasets>=3,<4' 'pyarrow<19' accelerate
  pip install --no-deps --target zoo unsloth_zoo==2026.11.12
  UNSLOTH_ZOO_DIR=zoo/unsloth_zoo python train_mac.py HF_HUB_CACHE CHATPARITY_REPO OUT_DIR
"""
import glob, json, os, platform, sys
cache, repo, out_dir = sys.argv[1:]
sys.path.insert(0, repo)
import load_zoo
from load_zoo import train_on_responses_only
import torch, transformers, trl, datasets
from datasets import Dataset
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
from trl import SFTTrainer, SFTConfig
from chatparity.dump_helper import dump

MODEL_ID = "unsloth/Qwen3-0.6B"
# tools and messages: the ones in the owner's procedure (Train-Infer_Parity_.md)
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "天気を取得する",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
PREFIX = [{"role": "user", "content": "東京の天気を教えて"}]
FULL = PREFIX + [{"role": "assistant", "content": "東京の天気を確認します。"}]

snap = glob.glob(os.path.join(cache, "models--unsloth--Qwen3-0.6B", "snapshots", "*"))[0]
tok = AutoTokenizer.from_pretrained(snap)
torch.manual_seed(0)
model = Qwen3ForCausalLM(Qwen3Config(vocab_size=151936, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                     num_attention_heads=2, num_key_value_heads=1, head_dim=8))
text = tok.apply_chat_template(FULL, tools=TOOLS, tokenize=False, add_generation_prompt=False)
trainer = SFTTrainer(model=model, processing_class=tok, train_dataset=Dataset.from_list([{"text": text}]),
                     args=SFTConfig(dataset_text_field="text", per_device_train_batch_size=1, max_steps=2,
                                    output_dir=os.path.join(out_dir, "tmp_out"), report_to="none",
                                    save_strategy="no", use_cpu=True))
trainer = train_on_responses_only(trainer, instruction_part="<|im_start|>user\n",
                                  response_part="<|im_start|>assistant\n", num_proc=1)
result = trainer.train()
got = dump(trainer, PREFIX, os.path.join(out_dir, "parity_dump.json"), tools=TOOLS, model_id=MODEL_ID)
env = {"machine": platform.machine(), "python": platform.python_version(), "torch": torch.__version__,
       "transformers": transformers.__version__, "trl": trl.__version__, "datasets": datasets.__version__,
       "unsloth_zoo": "dataset_utils loaded alone; training_utils.fix_zero_training_loss stubbed; unsloth package not installed",
       "unsloth_zoo_version": [d.split("-")[1].replace(".dist", "") for d in os.listdir(os.path.dirname(load_zoo.ZOO)) if d.startswith("unsloth_zoo-")][0],
       "model": "random-weight Qwen3, 1 layer, hidden 16", "hf_snapshot": os.path.basename(snap),
       "data_collator": type(trainer.data_collator).__name__, "steps": result.global_step,
       "prefix_tokens": len(got["train_prefix_ids"])}
json.dump(env, open(os.path.join(out_dir, "env.json"), "w"), indent=2)
print(env); print(repr(got["train_prefix_text"]))
