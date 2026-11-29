"""DoD run in a linux/amd64 container on the same Intel Mac, CPU: the unsloth package's own
train_on_responses_only. Random-weight Qwen3, unsloth/Qwen3-0.6B tokenizer.

  python train_linux.py - /work /work   (tokenizer files in /work/tok)
"""
import glob, json, os, platform, sys
cache, repo, out_dir = sys.argv[1:]
sys.path.insert(0, repo)
from unsloth.chat_templates import train_on_responses_only  # the public path
import torch, transformers, trl, datasets, unsloth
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

snap = "/work/tok"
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
env = {"machine": platform.machine(), "os": platform.system(), "python": platform.python_version(), "torch": torch.__version__,
       "cuda": torch.cuda.is_available(), "transformers": transformers.__version__, "trl": trl.__version__,
       "datasets": datasets.__version__, "unsloth": unsloth.__version__, "import": "from unsloth.chat_templates import train_on_responses_only",
       "model": "random-weight Qwen3, 1 layer, hidden 16", "hf_snapshot": "db4e90b8359f816f09bf5c944797ce116f26da3c",
       "data_collator": type(trainer.data_collator).__name__, "steps": result.global_step,
       "prefix_tokens": len(got["train_prefix_ids"])}
json.dump(env, open(os.path.join(out_dir, "env.json"), "w"), indent=2)
print(env); print(repr(got["train_prefix_text"]))
