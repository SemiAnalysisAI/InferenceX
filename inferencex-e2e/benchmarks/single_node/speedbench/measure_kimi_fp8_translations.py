import hashlib
import json
import os
import random
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


def measured_prompts():
    def read(repo, rev, filename):
        path = hf_hub_download(repo, filename, repo_type="dataset", revision=rev)
        return pq.read_table(path).to_pylist()

    speed = read("nvidia/SPEED-Bench", "454f88454792dfa3ccfd7ef15fff248efde44cd1",
                 "qualitative/test-00000-of-00001.parquet")
    coding = [r for r in speed if r["category"] == "coding"]
    assert len(coding) == 80
    prepared = {r["question_id"]:r["prompt"] for r in map(json.loads,Path(os.environ["FP8_PROMPTS"]).read_text().splitlines())}
    for r in coding:
        r["turns"] = [prepared[r["question_id"]]]
    digest = hashlib.sha256(json.dumps([r["turns"][0] for r in coding], ensure_ascii=False).encode()).hexdigest()
    assert digest == "6f1845452f1cfbc1930ea779ba6c3d5b437a9d5853eca199dd9b7619b20a0c18", digest
    hep = {}
    for lang in ("cpp", "go", "java", "js", "python", "rust"):
        trans = read("bigcode/humanevalpack", "9a41762f73a8cb23bb5811b73d5aab164efcf378",
                     f"{lang}/test-00000-of-00001.parquet")
        hep.update({r["task_id"]: r["prompt"] for r in trans})
    selected = {r["src_id"] for r in coding if r["src_id"] in hep}
    problems = {key.split("/")[1] for key in selected}
    forms = [("selected" if key in selected else "sibling", key, text) for key,text in hep.items()
             if key.split("/")[1] in problems]
    for r in coding:
        if r["src_id"] in selected:
            assert r["turns"][0] == hep[r["src_id"]]
        else:
            forms.append(("other19", str(r["question_id"]), r["turns"][0]))
    assert len(problems)==44 and Counter(x[0] for x in forms)=={"selected":61,"sibling":203,"other19":19}
    return forms


def main():
    forms = measured_prompts()
    target = os.environ["MODEL_PATH"]
    if not Path(target, "config.json").exists():
        snapshot_download(os.environ["MODEL"], local_dir=target)
    tokenizer = AutoTokenizer.from_pretrained(target, trust_remote_code=True)
    draft = snapshot_download("Inferact/Kimi-K3.1-Pro-DSpark", revision="e4e6e6261e9f8b6d5f249f9627eb6b109d762d5f")
    engine = LLM(model=target, tensor_parallel_size=8, trust_remote_code=True, load_format="fastsafetensors",
                 enable_prefix_caching=True, kv_cache_dtype="fp8", mamba_ssm_cache_dtype="float32",
                 gpu_memory_utilization=0.90, max_num_seqs=64, max_model_len=16384, max_cudagraph_capture_size=64,
                 speculative_config=dict(method="dspark",model=draft,num_speculative_tokens=4,
                                         draft_sample_method="probabilistic",rejection_sample_method="block",
                                         kv_cache_dtype="fp8"), per_request_spec_decode_metrics="detailed",seed=0)
    inputs = {}
    for group,key,text in forms:
        formatted=tokenizer.apply_chat_template([{"role":"user","content":text}],tokenize=False,
                                                 add_generation_prompt=True,thinking=True,thinking_effort="max")
        inputs[group,key]={"prompt_token_ids":tokenizer.encode(formatted,add_special_tokens=False)}
    assert len(inputs)==283
    jobs=[(key,seed) for key in inputs for seed in range(6)]
    random.Random(82775).shuffle(jobs)
    counts={group:[0,0,0] for group in ("selected","sibling","other19")}
    for start in range(0,len(jobs),80):
        batch=jobs[start:start+80]
        params=[SamplingParams(temperature=1.,top_p=.95,max_tokens=4096,seed=seed,repetition_penalty=1.) for _,seed in batch]
        result=engine.generate([inputs[key] for key,_ in batch],params,use_tqdm=False)
        assert len(result)==len(batch)
        for ((key,seed),response) in zip(batch,result,strict=True):
            output=response.outputs[0]
            hist=list(output.spec_decode_metrics.histogram)
            assert output.finish_reason in ("length","stop") and 0<len(hist)<=5 and min(hist)>=0 and sum(hist)>0
            acc=sum(i*n for i,n in enumerate(hist))
            nsteps=sum(hist)
            c=counts[key[0]];c[0]+=acc;c[1]+=nsteps;c[2]+=1
        print(f"{start+len(batch)}/{len(jobs)} responses",flush=True)
    s,h,o=[counts[k] for k in ("selected","sibling","other19")]
    assert [s[2],h[2],o[2]]==[366,1218,114]
    steps=s[1]+o[1]
    adjusted=1+(s[1]*(h[0]/h[1])+o[0])/steps
    print("FP8_K4_COUNTS "+json.dumps(counts),flush=True)
    print(f"Reproduced AL {1+(s[0]+o[0])/steps:.8f}, selected step share {s[1]/steps:.8f}, adjusted AL {adjusted:.8f}")
    Path(os.environ["OUT_YAML"]).write_text(f"# FP8 draft KV, translation-adjusted estimate; counters in workflow log\nkimi-k3.1-pro:\n  thinking_on:\n    4: {adjusted:.3f}\n")


if __name__ == "__main__":
    main()
