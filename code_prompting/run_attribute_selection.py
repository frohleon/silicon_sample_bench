import pandas as pd
import numpy as np
import os, json
from collections import Counter

os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
os.environ["FLASHINFER_DISABLE_JIT"] = "1"

from vllm import LLM, SamplingParams

### set up gemma 3
llm = LLM(
    model="google/gemma-3-12b-it",
    gpu_memory_utilization=0.95,
    max_model_len=2500, # max prompt length is 2033,
    enable_prefix_caching = True,
)

### read prompts
with open('selection_prompt.txt', 'r') as f:
    selection_prompt = " ".join(f.readlines())

### set parameters
params = SamplingParams(temperature=1.0, max_tokens=512, n=1000, seed=42)

selection_response = llm.chat(
    [[{"role": "system", "content": "You are an expert survey practitioner, helping with the preparation of a research project."}, {"role": "user", "content": selection_prompt}]], 
    params,
    chat_template_kwargs={"enable_thinking": False}
)

### process generated responses
selections = [o.text.split(',') for o in selection_response[0].outputs]
new_selections = []
for l in selections:
    new_l = []
    for e in l:
        new_l.append(e.strip().replace('"','').replace('[','').replace(']',''))
    new_selections.append(new_l)

list_selections = [e for l in new_selections for e in l]
counted_selections = Counter(list_selections)
selected_attributes = [e[0] for e in counted_selections.most_common()[:25]]
with open('selected_attributes.txt', 'w') as f:
    for line in selected_attributes:
        f.write(line+'\n')