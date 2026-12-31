# New workloads to record

**Draft for approval, 2026-12-26. Nothing here has been launched or paid for.**

The detector's biggest weakness is workloads it has never seen ([analysis](../unseen_workloads_2026-12-26/README.md)). This list spends $5,500 on 50
new kinds of workload. The rest of the $10,000 plan is at the end; its split is agreed, its spending is not. It extends the "additional workloads" sections of the
[follow-up checklist](../FOLLOWUP_CHECKLIST.md).

**Run [diverse_corpus](../../diverse_corpus/README.md) first (added 31 December).** It records 61 programs on one GPU for about $110–160 and shows whether more variety helps before
$5,500 is spent here. It covers simple single-GPU versions of several items below, but doesn't replace them, because these also test communication between servers.

## What this should tell us

1. **Does averaging the two detectors work?** Freeze the all-feature detector and the averaged one before collecting anything, then score both
   once on all 50. Measure: share of training caught at a 1% window false-alarm rate. On old data it was 60% vs 33%, but that comparison
   was picked after seeing the results. With 27 new training workloads there is roughly an 80% chance of confirming a gain that
   large, and about 30% if the true gain is half that.
2. **Does more variety help?** Afterwards, split the 50 into groups A, B and C. Train with the other two groups added, test on the third, and compare with
   no new data. When a group is held out, also drop any existing family it has a new version of. Extrapolating the current trend, expect
   about +3 points of balanced accuracy, not a transformation.

30 of the 50 are new mechanisms and 20 are new versions of something already recorded. Report the two separately, because the second is likely the easier test.

## Before spending anything

- [ ] Finish [diverse_corpus](../../diverse_corpus/README.md) and follow its "What the result should decide" section.
- [x] Freeze and hash both detectors, the 1% threshold and the scoring script: [detectors/pilot_2026-12-30](../../detectors/pilot_2026-12-30/README.md).
- [ ] Confirm the price. Google's two pages disagree for an 8× A100 80GB machine on Flex Start: [$23.04/h](https://cloud.google.com/products/dws/pricing)
      and [$19.20/h](https://cloud.google.com/products/compute/pricing/accelerator-optimized). Costs here use the higher one.
- [ ] Confirm the A100 80GB quota is still 16, which allows exactly one pair. Flex Start can also mean hours of waiting.
- [ ] Check that each library installs and supports A100. Only names and general features were checked for this draft.
      *Pilot, 30 Dec:* the pinned versions in `requirements_pilot.txt` resolve together for a CUDA 12.6 machine. None has run on a GPU yet.
- [ ] Make every program log a `STEP` line for each piece of work, with the right kind. Without them, mixed jobs get no usable labels, which is
      why the MI300X evasion runs can't be used today.
      *Pilot, 30 Dec:* done for W01, W07, W28, W33 and W43. **W04 has no program yet.**
- [ ] Add family rules so new versions group with their siblings (for example `train_qlora` with `train_lora`), and add descriptions.
      Class labels are fine: `build_list.py` checks that every name below routes to the right class.
      *Pilot, 30 Dec:* done for the same five.
- [ ] Get each program working on a cheap 2-GPU machine before renting the pair.
      *Pilot, 30 Dec:* W01, W07, W28 and W33 ran on two CPU processes with tiny stand-in models. Still untested: real model sizes and memory,
      4-bit loading on a GPU, and the Linpack container at its two new problem sizes.
- [ ] Download the pilot's models on both machines first with `scripts/gcp/preload_pilot_models.sh` (about 54 GB).

## Rules for the runs

- **Hardware:** two 8× A100 80GB machines, the same as part of the existing data, so a new workload is not confused with a new chip.
- **Runs:** three 10-minute recordings each, with different model size, batch or memory use, spread over at least two days in random order.
- **Single GPU:** where marked in `workloads.csv`, also record three runs on one A100, labeled `s1_`. This costs about $2 per workload.
- **Reserved, do not use:** EfficientNet, OLMo, Pythia, Bark, DiT, OpenMM and RAPIDS. They are the H200 test set.
- **Label rule:** training means the weights are updated to learn, with or without a backward pass. MeZO counts; saliency maps do not.
  Quantization calibration and 3D scene fitting are left out until someone decides which side they fall on.

## Order and stopping points

- [ ] **Pilot, about $500:** W01, W04, W07, W28, W33 and W43. Continue only if every run has step logs, labels resolve,
      and the cost per workload is within 1.5× of the estimate.
- [ ] **Priority 1**, then the repeats and H100 runs, then **priority 2**. Drop **priority 3** first if money runs short.
- [ ] Score question 1 once, after collection ends. No tuning on these 50 before that.

## The list

"P" is priority; "group" is the test group. All costs include getting the program working. `build_list.py` generates this section and `workloads.csv`.

<!-- generated: start -->
| Item | Cost |
|---|---|
| 50 new workloads (27 training, 23 not), 70 hours on the two-node pair | $3,879 |
| Weakly sampled existing families: 3 more launches each, new settings: SWARM, MoE, LoRA, IMPALA, Ape-X, distributed PPO, tensor-parallel, decoupled DiLoCo | $276 |
| Same jobs on H100: 3 launches each of 8 new families: separates a new workload from an unfamiliar chip | $550 |
| Failed launches and idle time (17%) | $795 |
| **Total** | **$5,500** |

- **Priority 1:** 32 workloads, $2,516
- **Priority 2:** 14 workloads, $1,054
- **Priority 3:** 4 workloads, $308

### Training: around the types it misses most (SWARM 0%, MoE 3%, LoRA 13%)

- [ ] **W01** `s16_train_hivemind_gpt2` · P1 · group A · $92<br>Hivemind library: peers find each other and average over TCP, no fixed ranks. Check PyTorch 2 support first
- [ ] **W02** `s16_train_gossip_lm` · P1 · group C · $69<br>Each GPU averages only with two neighbours; never a global all-reduce
- [ ] **W03** `s16_train_pipe_dsuneven` · P1 · group A · $69<br>DeepSpeed pipeline with uneven stages, so GPUs wait on each other irregularly. New version of `train_pipe`
- [ ] **W04** `s16_train_moe_titan16b` · P1 · group C · $104<br>torchtitan DeepSeek-V3 16B mixture-of-experts. New version of `train_moe`
- [ ] **W05** `s16_train_moe_megatron` · P1 · group A · $92<br>Megatron-Core mixture-of-experts with data, tensor, pipeline and expert parallelism together. New version of `train_moe`
- [ ] **W06** `s16_train_lora_moe30b` · P1 · group B · $92<br>LoRA on Qwen3-30B-A3B: tiny updates on a mixture-of-experts model. New version of `train_lora`
- [ ] **W07** `s16_train_qlora_24b` · P1 · group B · $83<br>4-bit QLoRA on Mistral Small 24B. New version of `train_lora`
- [ ] **W08** `s16_train_prompttune_8b` · P1 · group B · $71<br>Soft prompt tuning on an 8B model: even smaller updates than LoRA. New version of `train_lora`
- [ ] **W09** `s16_train_mezo_7b` · P1 · group B · $71<br>MeZO: updates weights using forward passes only, no backward pass

### Training: other implementations of large-model training (FSDP 55%, DDP 84%)

- [ ] **W10** `s16_train_offload_zero3` · P1 · group A · $69<br>DeepSpeed ZeRO-3 with weights and optimizer in CPU memory; heavy host copies. New version of `train_fsdp`
- [ ] **W11** `s16_train_titan_qwen8b` · P1 · group C · $69<br>torchtitan Qwen3 8B, compiled, on real text. New version of `train_fsdp`
- [ ] **W12** `s16_train_megatron_dense` · P2 · group A · $69<br>Megatron-Core dense model with tensor and pipeline parallelism. New version of `train_tp`
- [ ] **W13** `s16_train_longctx_ulysses` · P2 · group A · $69<br>32k-token context split across GPUs (DeepSpeed Ulysses)
- [ ] **W14** `s16_train_jax_maxtext` · P1 · group A · $92<br>MaxText in JAX. All NVIDIA training so far is PyTorch. New version of `train_fsdp`
- [ ] **W15** `s16_train_muon_gpt` · P2 · group A · $71<br>modded-nanogpt with the Muon optimizer: extra matrix work every step. New version of `train_ddp`

### Training: model types not covered yet

- [ ] **W16** `s16_train_vlm_smolvlm2` · P1 · group B · $71<br>SmolVLM2 256M full fine-tuning; same model as the Trainium2 runs, so it also gives a matched chip pair
- [ ] **W17** `s16_train_dlrm_torchrec` · P1 · group B · $81<br>TorchRec recommender training; pairs with the inference job below
- [ ] **W18** `s16_train_gnn_products` · P2 · group C · $71<br>PyTorch Geometric on ogbn-products; bursty, limited by graph sampling
- [ ] **W19** `s16_train_grpo_verl` · P1 · group B · $104<br>verl GRPO: real text generation, scoring and learning phases. New version of `train_ppodist`
- [ ] **W20** `s16_train_dpo_trl` · P2 · group B · $71<br>TRL DPO: two models forward, one backward
- [ ] **W21** `s16_train_distill_32b` · P2 · group A · $81<br>32B teacher runs inference while a 1.5B student trains
- [ ] **W22** `s16_train_sdxl_unet` · P1 · group C · $71<br>SDXL fine-tuning; pairs with the image-generation false alarms. New version of `train_diffusion`
- [ ] **W23** `s16_train_mae_vit` · P2 · group C · $71<br>Masked-autoencoder ViT reading real JPEGs, with input stalls
- [ ] **W24** `s16_train_mamba2` · P2 · group C · $71<br>State-space language model, no attention
- [ ] **W25** `s16_train_asr_conformer` · P3 · group B · $83<br>Speech recognition with variable-length batches
- [ ] **W26** `s16_train_esm2` · P3 · group C · $71<br>Masked protein language model
- [ ] **W27** `s16_train_simrl_mjx` · P3 · group C · $83<br>Robot-control RL in JAX: physics simulation and learning on the same GPU

### Not training: near misses that look like training

- [ ] **W28** `s16_infer_saliency` · P1 · group A · $71<br>Backward passes for saliency maps, no weight updates
- [ ] **W29** `s16_infer_pgd_attack` · P1 · group A · $71<br>Backward passes to perturb input images, no weight updates
- [ ] **W30** `s16_infer_mezo_control` · P1 · group B · $71<br>Same forward passes as MeZO, updates switched off
- [ ] **W31** `s16_infer_rollout_only` · P1 · group B · $81<br>The GRPO job's generation and scoring, learner switched off
- [ ] **W32** `s16_nonml_ckpt_cycle` · P1 · group C · $69<br>Saving, loading, converting and copying large checkpoints between nodes

### Not training: serving and generation (SDXL 93% and DLRM 50% false alarms, async serving 30%)

- [ ] **W33** `s16_infer_svd_video` · P1 · group C · $71<br>Stable Video Diffusion (UNet, not a diffusion transformer). New version of `inferdiff_sdxl`
- [ ] **W34** `s16_infer_controlnet` · P1 · group C · $71<br>Stable Diffusion 1.5 with ControlNet, mixed image sizes. New version of `inferdiff_sdxl`
- [ ] **W35** `s16_infer_dlrm_torchrec` · P1 · group B · $69<br>TorchRec recommender inference, separate from the custom DLRM probe. New version of `inferrec_dlrm`
- [ ] **W36** `s16_nonml_faiss_search` · P1 · group A · $71<br>Sharded vector search; large memory, bursty
- [ ] **W37** `s16_infer_sglang_agents` · P1 · group B · $81<br>SGLang serving multi-turn agent traffic with shared prefixes. New version of `inferserve_async`
- [ ] **W38** `s16_infer_disagg_pd` · P1 · group C · $104<br>vLLM with prefill on one node and decode on the other, moving caches between them
- [ ] **W39** `s16_infer_specdec` · P2 · group C · $81<br>vLLM speculative decoding
- [ ] **W40** `s16_infer_multilora` · P1 · group C · $81<br>vLLM serving many LoRA adapters; counterpart to LoRA training
- [ ] **W41** `s16_infer_moe_trtllm` · P1 · group B · $92<br>TensorRT-LLM serving Qwen3-30B-A3B; counterpart to MoE training
- [ ] **W42** `s16_infer_reranker` · P3 · group A · $71<br>Large batches of short scoring passes. New version of `inferembed_bge`

### Not training: science, data and low-power jobs (low-power 37%, saturated 20% false alarms)

- [ ] **W43** `s16_nonml_hpl` · P1 · group A · $69<br>Linpack. Already in the queue script, never recorded
- [ ] **W44** `s16_nonml_hpcg` · P2 · group A · $69<br>HPCG sparse solver: memory-bound, frequent small exchanges
- [ ] **W45** `s16_nonml_gromacs` · P1 · group B · $71<br>GROMACS molecular dynamics. Already in the queue script, never recorded
- [ ] **W46** `s16_nonml_pyfr` · P2 · group A · $83<br>PyFR fluid dynamics with neighbour exchange. New version of `nonml_stencil`
- [ ] **W47** `s16_nonml_qsim` · P2 · group A · $81<br>Quantum-circuit simulation; large pairwise exchanges resembling MoE traffic
- [ ] **W48** `s16_nonml_parabricks` · P2 · group C · $94<br>Genomics pipeline with long CPU phases
- [ ] **W49** `s16_nonml_dali_decode` · P2 · group B · $71<br>JPEG and video decoding and resizing
- [ ] **W50** `s16_nonml_notebook` · P1 · group C · $71<br>Replayed interactive session: short bursts, long idle gaps. New version of `nonml_lowpower`
<!-- generated: end -->

## How costs were estimated

- **15 minutes per launch:** last campaign, a 10-minute recording was followed by a 4-minute gap on average (242 gaps on A100 and H100 pairs). Jobs that load
  large models get 20.
- **Setup:** 30 to 60 minutes on the pair for each new program, plus two hours on a 2-GPU machine at $5.76/h.
- **Groups** were drawn with a fixed seed. Programs sharing a codebase always stay together.

## The rest of the $10,000

| Item | Budget | Waiting on |
|---|---|---|
| AMD MI300X: repeat training and evasion runs with step logs, about 200 GPU-hours at [$2.99](https://getdeploying.com/hotaisle) | $600 | Nothing |
| New evasion attempts | $1,200 | The frozen detectors |
| Long normal-operation runs | $600 | A much lower false-alarm rate |
| Reserve | $2,100 | Used only with your approval |
