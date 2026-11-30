#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Save a copy of a causal LM keeping only its first N decoder layers.

The emulated GPU runs every kernel in software: one step through all 30
layers of SmolLM2-135M takes minutes.  The KV round-trip test compares a
cold completion with a warm one, so a truncated model, whose KV blocks have
the same geometry per layer, checks the same thing in a fraction of the time.

    truncate_model.py SRC DST LAYERS
"""

import sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
src, dst, layers = sys.argv[1], sys.argv[2], int(sys.argv[3])
model = AutoModelForCausalLM.from_pretrained(src, dtype=torch.float32)
model.model.layers = model.model.layers[:layers]
model.config.num_hidden_layers = layers
model.save_pretrained(dst)
AutoTokenizer.from_pretrained(src).save_pretrained(dst)
print("saved", dst, model.config.num_hidden_layers, "layers", sum(p.numel() for p in model.parameters()) // 10**6, "M params")
