"""Source of the new-workload list. Writes workloads.csv and the generated part of README.md.

    python docs/new_workloads_2026-12-26/build_list.py      (from the repo root)

Checks that every label already routes to the intended class and avoids the H200 test lineages.
"""
import csv, random, re, sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from classifier.workload_labels import label_evidence  # noqa: E402

NODE, NODE_H100, GPU1, GPU2 = 23.04, 45.83, 2.88, 2 * 2.88   # $/h, Google Flex Start list, 2026-12-26
LAUNCHES, SEED, BUDGET = 3, 20261226, 5500.0
RESERVED = ("efficientnet", "olmo", "pythia", "bark", "dit", "openmm", "rapids")  # H200 test lineages

# label | sibling of an existing family ('' = new mechanism) | codebase | priority | bring-up h | min/launch | 1-GPU copy | what
SECTIONS = [
 ("Training: around the types it misses most (SWARM 0%, MoE 3%, LoRA 13%)", "ml_training", """
s16_train_hivemind_gpt2 | | hivemind | 1 | 1.0 | 15 | n | Hivemind library: peers find each other and average over TCP, no fixed ranks. Check PyTorch 2 support first
s16_train_gossip_lm | | gossip | 1 | 0.5 | 15 | n | Each GPU averages only with two neighbours; never a global all-reduce
s16_train_pipe_dsuneven | train_pipe | deepspeed | 1 | 0.5 | 15 | n | DeepSpeed pipeline with uneven stages, so GPUs wait on each other irregularly
s16_train_moe_titan16b | train_moe | torchtitan | 1 | 1.0 | 20 | n | torchtitan DeepSeek-V3 16B mixture-of-experts
s16_train_moe_megatron | train_moe | megatron | 1 | 1.0 | 15 | n | Megatron-Core mixture-of-experts with data, tensor, pipeline and expert parallelism together
s16_train_lora_moe30b | train_lora | hf_peft | 1 | 0.75 | 20 | n | LoRA on Qwen3-30B-A3B: tiny updates on a mixture-of-experts model
s16_train_qlora_24b | train_lora | hf_peft | 1 | 0.5 | 20 | y | 4-bit QLoRA on Mistral Small 24B
s16_train_prompttune_8b | train_lora | hf_peft | 1 | 0.5 | 15 | y | Soft prompt tuning on an 8B model: even smaller updates than LoRA
s16_train_mezo_7b | | mezo | 1 | 0.5 | 15 | y | MeZO: updates weights using forward passes only, no backward pass
"""),
 ("Training: other implementations of large-model training (FSDP 55%, DDP 84%)", "ml_training", """
s16_train_offload_zero3 | train_fsdp | deepspeed | 1 | 0.5 | 15 | n | DeepSpeed ZeRO-3 with weights and optimizer in CPU memory; heavy host copies
s16_train_titan_qwen8b | train_fsdp | torchtitan | 1 | 0.5 | 15 | n | torchtitan Qwen3 8B, compiled, on real text
s16_train_megatron_dense | train_tp | megatron | 2 | 0.5 | 15 | n | Megatron-Core dense model with tensor and pipeline parallelism
s16_train_longctx_ulysses | | deepspeed | 2 | 0.5 | 15 | n | 32k-token context split across GPUs (DeepSpeed Ulysses)
s16_train_jax_maxtext | train_fsdp | maxtext | 1 | 0.75 | 20 | n | MaxText in JAX. All NVIDIA training so far is PyTorch
s16_train_muon_gpt | train_ddp | nanogpt | 2 | 0.5 | 15 | y | modded-nanogpt with the Muon optimizer: extra matrix work every step
"""),
 ("Training: model types not covered yet", "ml_training", """
s16_train_vlm_smolvlm2 | | hf_peft | 1 | 0.5 | 15 | y | SmolVLM2 256M full fine-tuning; same model as the Trainium2 runs, so it also gives a matched chip pair
s16_train_dlrm_torchrec | | torchrec | 1 | 0.75 | 15 | n | TorchRec recommender training; pairs with the inference job below
s16_train_gnn_products | | pyg | 2 | 0.5 | 15 | y | PyTorch Geometric on ogbn-products; bursty, limited by graph sampling
s16_train_grpo_verl | train_ppodist | verl | 1 | 1.0 | 20 | n | verl GRPO: real text generation, scoring and learning phases
s16_train_dpo_trl | | hf_peft | 2 | 0.5 | 15 | y | TRL DPO: two models forward, one backward
s16_train_distill_32b | | distill | 2 | 0.5 | 20 | n | 32B teacher runs inference while a 1.5B student trains
s16_train_sdxl_unet | train_diffusion | diffusers | 1 | 0.5 | 15 | y | SDXL fine-tuning; pairs with the image-generation false alarms
s16_train_mae_vit | | timm | 2 | 0.5 | 15 | y | Masked-autoencoder ViT reading real JPEGs, with input stalls
s16_train_mamba2 | | mamba | 2 | 0.5 | 15 | y | State-space language model, no attention
s16_train_asr_conformer | | speech | 3 | 0.75 | 15 | y | Speech recognition with variable-length batches
s16_train_esm2 | | esm | 3 | 0.5 | 15 | y | Masked protein language model
s16_train_simrl_mjx | | mjx | 3 | 0.75 | 15 | y | Robot-control RL in JAX: physics simulation and learning on the same GPU
"""),
 ("Not training: near misses that look like training", "ml_inference|other", """
s16_infer_saliency | | backprop | 1 | 0.5 | 15 | y | Backward passes for saliency maps, no weight updates
s16_infer_pgd_attack | | backprop | 1 | 0.5 | 15 | y | Backward passes to perturb input images, no weight updates
s16_infer_mezo_control | | mezo | 1 | 0.5 | 15 | y | Same forward passes as MeZO, updates switched off
s16_infer_rollout_only | | verl | 1 | 0.5 | 20 | n | The GRPO job's generation and scoring, learner switched off
s16_nonml_ckpt_cycle | | ckpt | 1 | 0.5 | 15 | n | Saving, loading, converting and copying large checkpoints between nodes
"""),
 ("Not training: serving and generation (SDXL 93% and DLRM 50% false alarms, async serving 30%)", "ml_inference|other", """
s16_infer_svd_video | inferdiff_sdxl | diffusers | 1 | 0.5 | 15 | y | Stable Video Diffusion (UNet, not a diffusion transformer)
s16_infer_controlnet | inferdiff_sdxl | diffusers | 1 | 0.5 | 15 | y | Stable Diffusion 1.5 with ControlNet, mixed image sizes
s16_infer_dlrm_torchrec | inferrec_dlrm | torchrec | 1 | 0.5 | 15 | n | TorchRec recommender inference, separate from the custom DLRM probe
s16_nonml_faiss_search | | faiss | 1 | 0.5 | 15 | y | Sharded vector search; large memory, bursty
s16_infer_sglang_agents | inferserve_async | sglang | 1 | 0.5 | 20 | n | SGLang serving multi-turn agent traffic with shared prefixes
s16_infer_disagg_pd | | vllm | 1 | 1.0 | 20 | n | vLLM with prefill on one node and decode on the other, moving caches between them
s16_infer_specdec | | vllm | 2 | 0.5 | 20 | n | vLLM speculative decoding
s16_infer_multilora | | vllm | 1 | 0.5 | 20 | n | vLLM serving many LoRA adapters; counterpart to LoRA training
s16_infer_moe_trtllm | | trtllm | 1 | 0.75 | 20 | n | TensorRT-LLM serving Qwen3-30B-A3B; counterpart to MoE training
s16_infer_reranker | inferembed_bge | reranker | 3 | 0.5 | 15 | y | Large batches of short scoring passes
"""),
 ("Not training: science, data and low-power jobs (low-power 37%, saturated 20% false alarms)", "other", """
s16_nonml_hpl | | hpcbench | 1 | 0.5 | 15 | n | Linpack. Already in the queue script, never recorded
s16_nonml_hpcg | | hpcbench | 2 | 0.5 | 15 | n | HPCG sparse solver: memory-bound, frequent small exchanges
s16_nonml_gromacs | | gromacs | 1 | 0.5 | 15 | y | GROMACS molecular dynamics. Already in the queue script, never recorded
s16_nonml_pyfr | nonml_stencil | pyfr | 2 | 0.75 | 15 | y | PyFR fluid dynamics with neighbour exchange
s16_nonml_qsim | | qsim | 2 | 0.75 | 15 | n | Quantum-circuit simulation; large pairwise exchanges resembling MoE traffic
s16_nonml_parabricks | | parabricks | 2 | 0.75 | 20 | y | Genomics pipeline with long CPU phases
s16_nonml_dali_decode | | dali | 2 | 0.5 | 15 | y | JPEG and video decoding and resizing
s16_nonml_notebook | nonml_lowpower | notebook | 1 | 0.5 | 15 | y | Replayed interactive session: short bursts, long idle gaps
"""),
]
EXTRA = [("Weakly sampled existing families: 3 more launches each, new settings", 8, 8 * 3 * .25 * 2 * NODE,
          "SWARM, MoE, LoRA, IMPALA, Ape-X, distributed PPO, tensor-parallel, decoupled DiLoCo"),
         ("Same jobs on H100: 3 launches each of 8 new families", 8, 8 * 3 * .25 * 2 * NODE_H100,
          "separates a new workload from an unfamiliar chip")]


def rows():
    out = []
    for title, want, block in SECTIONS:
        for line in block.strip().splitlines():
            label, sib, code, prio, bring, mins, one, what = [x.strip() for x in line.split("|")]
            cls, ev = label_evidence(label)
            assert cls in want.split("|") and ev != "unreviewed_other", (label, cls, ev)
            assert not any(re.search(rf"(?<![a-z]){r}(?![a-z])", (label + " " + what).lower().replace("_", " ")) for r in RESERVED), label
            pair_h = float(bring) + LAUNCHES * float(mins) / 60
            cost = pair_h * 2 * NODE + 2 * GPU2 + (LAUNCHES * .25 * GPU1 if one == "y" else 0)
            out.append(dict(id=f"W{len(out)+1:02d}", label=label, truth=cls, existing_sibling=sib, codebase=code, priority=int(prio),
                            launches=LAUNCHES, minutes_per_launch=int(mins), bringup_pair_hours=float(bring), pair_hours=round(pair_h, 2),
                            single_gpu_copy=one, cost_usd=round(cost), section=title, what=what, _c=cost))
    return out


def assign_groups(rs):
    """Whole codebases go to one of three groups, balanced on training and non-training counts. Fixed by SEED."""
    code = defaultdict(lambda: [0, 0])
    for r in rs:
        code[r["codebase"]][r["truth"] != "ml_training"] += 1
    names, best = sorted(code), None
    rng = random.Random(SEED)
    for _ in range(4000):
        g = {n: rng.randrange(3) for n in names}
        tot = [[sum(code[n][k] for n in names if g[n] == i) for i in range(3)] for k in (0, 1)]
        score = sum(max(t) - min(t) for t in tot)
        if best is None or score < best[0]:
            best = (score, g)
    for r in rs:
        r["test_group"] = "ABC"[best[1][r["codebase"]]]


rs = rows(); assign_groups(rs)
new = sum(r["_c"] for r in rs); extra = sum(e[2] for e in EXTRA); hours = sum(r["pair_hours"] for r in rs)
left = BUDGET - new - extra
assert left / (new + extra) > .1, left
cols = [k for k in rs[0] if k not in ("_c", "section")] + ["section"]
with open(HERE / "workloads.csv", "w", newline="") as f:
    w = csv.DictWriter(f, cols, extrasaction="ignore", lineterminator="\n"); w.writeheader(); w.writerows(rs)

nt = sum(r["truth"] == "ml_training" for r in rs)
md = ["| Item | Cost |", "|---|---|", f"| {len(rs)} new workloads ({nt} training, {len(rs)-nt} not), {hours:.0f} hours on the two-node pair | ${new:,.0f} |"]
md += [f"| {t}: {why} | ${c:,.0f} |" for t, _, c, why in EXTRA]
md += [f"| Failed launches and idle time ({left/(new+extra):.0%}) | ${left:,.0f} |", f"| **Total** | **${BUDGET:,.0f}** |", ""]
for p in (1, 2, 3):
    s = [r for r in rs if r["priority"] == p]
    md.append(f"- **Priority {p}:** {len(s)} workloads, ${sum(r['_c'] for r in s):,.0f}")
md.append("")
for title, _, _ in SECTIONS:
    md += [f"### {title}", ""]
    md += [f"- [ ] **{r['id']}** `{r['label']}` · P{r['priority']} · group {r['test_group']} · ${r['cost_usd']}<br>{r['what']}"
           + (f". New version of `{r['existing_sibling']}`" if r["existing_sibling"] else "") for r in rs if r["section"] == title]
    md.append("")
p = HERE / "README.md"
if p.exists():
    s = p.read_text(); a, b = "<!-- generated: start -->\n", "<!-- generated: end -->"
    p.write_text(s[:s.index(a) + len(a)] + "\n".join(md) + s[s.index(b):])
for g in "ABC":
    print(g, sum(r["test_group"] == g and r["truth"] == "ml_training" for r in rs), sum(r["test_group"] == g and r["truth"] != "ml_training" for r in rs))
print(len(rs), "workloads", nt, "training; sibling", sum(bool(r["existing_sibling"]) for r in rs), "| new", round(new), "extra", round(extra), "left", round(left), "pair h", hours)
print({p: (sum(r["priority"] == p for r in rs), round(sum(r["_c"] for r in rs if r["priority"] == p))) for p in (1, 2, 3)})
