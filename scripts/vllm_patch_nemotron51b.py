"""Patch vLLM so it can serve nvidia/Llama-3_1-Nemotron-51B-Instruct.

  ~/storage/envs/vllm/bin/python scripts/vllm_patch_nemotron51b.py           # apply (idempotent)
  ~/storage/envs/vllm/bin/python scripts/vllm_patch_nemotron51b.py --revert  # restore the original file
  ~/storage/envs/vllm/bin/python scripts/vllm_patch_nemotron51b.py --check   # report patched / not patched

Why: Nemotron-51B (DeciLM / "nemotron-nas") replaces attention with a single linear layer in
18 of its 80 layers (block_config.attention.replace_with_linear = true). vLLM 0.33's
nemotron_nas.py only knows normal attention and no-op layers, so loading fails with
  config.num_attention_heads // block_config.attention.n_heads_in_group  ->  int // None.

What the patch does (vllm/model_executor/models/nemotron_nas.py only), following the
reference implementation shipped with the checkpoint (modeling_decilm.py,
DeciLMLinearAttention / DeciLMLinearMLP):
  - replace_with_linear attention: input_layernorm -> Linear(hidden, hidden, no bias) -> residual add.
    No KV cache, no rotary embedding. Weight: model.layers.N.self_attn.linear_attn.weight
  - replace_with_linear FFN (not used by 51B, added for completeness):
    post_attention_layernorm -> Linear(hidden, hidden) -> residual add. Weight: mlp.linear_mlp.weight
Layers without replace_with_linear are unchanged, so Nemotron-Super-49B behaves exactly as before.
The original file is kept as nemotron_nas.py.orig. Running servers are not affected (the file is
read only when a server starts).
"""
import argparse
import importlib.util
import os
import shutil
import sys

MARK = "# [graphplanner patch] replace_with_linear support"

EDITS = [
    # 1. import
    ("from vllm.model_executor.layers.layernorm import RMSNorm\n",
     "from vllm.model_executor.layers.layernorm import RMSNorm\n"
     "from vllm.model_executor.layers.linear import ReplicatedLinear  " + MARK + "\n"),
    # 2. linear replacement modules, before the decoder layer
    ("class DeciLMDecoderLayer(nn.Module):\n",
     "class DeciLMLinearReplacement(nn.Module):  " + MARK + "\n"
     "    \"\"\"hidden -> hidden linear map that replaces attention or FFN in some DeciLM layers.\"\"\"\n"
     "\n"
     "    def __init__(self, hidden_size, name, quant_config=None, prefix=\"\"):\n"
     "        super().__init__()\n"
     "        self.name = name\n"
     "        setattr(self, name, ReplicatedLinear(hidden_size, hidden_size, bias=False,\n"
     "                                             quant_config=quant_config, prefix=f\"{prefix}.{name}\"))\n"
     "\n"
     "    def forward(self, hidden_states, positions=None):\n"
     "        out, _ = getattr(self, self.name)(hidden_states)\n"
     "        return out\n"
     "\n"
     "\n"
     "class DeciLMDecoderLayer(nn.Module):\n"),
    # 3. attention: build the linear replacement instead of DeciLMAttention
    ("        if not self._is_no_op_attention:\n"
     "            num_kv_heads = (\n",
     "        self._is_linear_attention = bool(getattr(block_config.attention, \"replace_with_linear\", False))  " + MARK + "\n"
     "        self._is_linear_ffn = bool(getattr(block_config.ffn, \"replace_with_linear\", False))\n"
     "        if not self._is_no_op_attention and self._is_linear_attention:\n"
     "            self.self_attn = DeciLMLinearReplacement(config.hidden_size, \"linear_attn\", quant_config,\n"
     "                                                     prefix=f\"{prefix}.self_attn\")\n"
     "            self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)\n"
     "        elif not self._is_no_op_attention:\n"
     "            num_kv_heads = (\n"),
    # 4. FFN: build the linear replacement instead of LlamaMLP
    ("        if not self._is_no_op_ffn:\n"
     "            if hasattr(block_config.ffn, \"ffn_mult\"):\n",
     "        if not self._is_no_op_ffn and self._is_linear_ffn:  " + MARK + "\n"
     "            self.mlp = DeciLMLinearReplacement(config.hidden_size, \"linear_mlp\", quant_config,\n"
     "                                               prefix=f\"{prefix}.mlp\")\n"
     "            self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)\n"
     "        elif not self._is_no_op_ffn:\n"
     "            if hasattr(block_config.ffn, \"ffn_mult\"):\n"),
]


def target():
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        sys.exit("vllm not found: run this with the vLLM environment's python (~/storage/envs/vllm/bin/python)")
    return os.path.join(list(spec.submodule_search_locations)[0], "model_executor", "models", "nemotron_nas.py")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--revert", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    f = target()
    backup = f + ".orig"
    src = open(f).read()
    patched = MARK in src

    if a.check:
        print(f"{f}: {'PATCHED' if patched else 'not patched'}")
        return
    if a.revert:
        if not os.path.exists(backup):
            sys.exit(f"no backup at {backup}; nothing to revert")
        shutil.copy2(backup, f)
        print(f"restored {f} from {backup}")
        return
    if patched:
        print(f"{f}: already patched")
        return

    new = src
    for old, rep in EDITS:
        if new.count(old) != 1:
            sys.exit(f"patch does not apply (expected exactly one match, found {new.count(old)}):\n{old}"
                     "\nThis vLLM version differs from 0.33.0; nothing was changed.")
        new = new.replace(old, rep)
    # The forward pass needs no change: for a linear layer self_attn(positions=..., hidden_states=...)
    # is called with keyword arguments, which DeciLMLinearReplacement.forward accepts, and the
    # layernorm / residual handling is the same as for normal attention and FFN.
    compile(new, f, "exec")          # syntax check before writing
    if not os.path.exists(backup):
        shutil.copy2(f, backup)
    with open(f, "w") as fh:
        fh.write(new)
    print(f"patched {f}\n  backup: {backup}")


if __name__ == "__main__":
    main()
