# OpenRLHF Codebase Overview

## What is OpenRLHF?

**OpenRLHF** is the first high-performance, production-ready open-source RLHF (Reinforcement Learning from Human Feedback) framework. It combines:
- **Ray + vLLM distributed architecture** for scalable training
- **Unified agent-based design paradigm** for extensible RL

The framework enables training LLMs up to **70B+ parameters** efficiently across multiple GPUs and nodes.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                         OpenRLHF                                │
├─────────────────────────────────────────────────────────────────┤
│  CLI Layer (openrlhf/cli/)                                      │
│  - train_sft.py, train_ppo_ray.py, train_dpo.py, etc.          │
├─────────────────────────────────────────────────────────────────┤
│  Trainer Layer (openrlhf/trainer/)                              │
│  - PPO, DPO, KTO, SFT, Reward Model trainers                   │
│  - Ray-based distributed actors (ray/)                          │
│  - Experience making (ppo_utils/)                               │
├─────────────────────────────────────────────────────────────────┤
│  Models Layer (openrlhf/models/)                                │
│  - Actor (policy model)                                         │
│  - Critic/Reward models                                         │
│  - Loss functions (PPO, DPO, KTO, etc.)                        │
├─────────────────────────────────────────────────────────────────┤
│  Data Layer (openrlhf/datasets/)                                │
│  - SFT, Reward, Prompt, Preference datasets                    │
├─────────────────────────────────────────────────────────────────┤
│  Infrastructure Layer (openrlhf/utils/, openrlhf/trainer/ray/)  │
│  - DeepSpeed integration                                        │
│  - Ray distributed scheduling                                   │
│  - vLLM inference engine                                        │
└─────────────────────────────────────────────────────────────────┘
```

---

## Directory Structure

```
openrlhf/
├── cli/                    # Command-line entry points
│   ├── train_sft.py        # SFT training
│   ├── train_ppo_ray.py    # PPO/REINFORCE++ training (main RL entry)
│   ├── train_dpo.py        # DPO training
│   ├── train_rm.py         # Reward model training
│   ├── train_kto.py        # KTO training
│   ├── train_prm.py        # Process reward model training
│   ├── train_kd.py         # Knowledge distillation
│   ├── batch_inference.py  # Batch inference utility
│   ├── lora_combiner.py    # LoRA adapter merging
│   └── serve_rm.py         # Serve reward model via HTTP
│
├── models/                 # Model definitions
│   ├── actor.py            # Actor (policy) model wrapper
│   ├── model.py            # Critic/Reward model builders
│   ├── loss.py             # All loss functions (PPO, DPO, KTO, etc.)
│   ├── utils.py            # Log probs, KL computation, etc.
│   └── ring_attn_utils.py  # Ring attention utilities
│
├── trainer/                # Training logic
│   ├── sft_trainer.py      # SFT trainer
│   ├── dpo_trainer.py      # DPO trainer
│   ├── kto_trainer.py      # KTO trainer
│   ├── rm_trainer.py       # Reward model trainer
│   ├── prm_trainer.py      # Process reward model trainer
│   ├── kd_trainer.py       # Knowledge distillation trainer
│   ├── ppo_trainer.py      # Main PPO trainer (sync mode)
│   ├── ppo_trainer_async.py # Async PPO trainer
│   │
│   ├── ppo_utils/          # PPO-specific utilities
│   │   ├── experience_maker.py  # Create experiences from rollouts
│   │   ├── kl_controller.py     # KL coefficient controller
│   │   └── replay_buffer.py     # Experience replay buffer
│   │
│   └── ray/                # Ray distributed components
│       ├── launcher.py     # Ray actor groups (Actor, Critic, Ref, Reward)
│       ├── ppo_actor.py    # Policy model Ray actor
│       ├── ppo_critic.py   # Critic model Ray actor
│       ├── vllm_engine.py  # vLLM engine wrapper
│       ├── vllm_worker_wrap.py # vLLM worker integration
│       └── utils.py        # Ray utilities
│
├── datasets/               # Dataset classes
│   ├── sft_dataset.py      # SFT dataset (input-output pairs)
│   ├── reward_dataset.py   # Preference dataset (chosen/rejected)
│   ├── prompts_dataset.py  # Prompt-only dataset for PPO
│   ├── unpaired_preference_dataset.py # KTO dataset
│   ├── process_reward_dataset.py      # Step-level reward dataset
│   └── utils.py            # Dataset utilities
│
└── utils/                  # General utilities
    ├── agent.py            # Agent executors (single/multi-turn)
    ├── utils.py            # Tokenizer, dtype conversion, etc.
    ├── logging_utils.py    # WandB, TensorBoard loggers
    ├── distributed_sampler.py
    ├── seqlen_balancing.py # Sequence length balancing
    ├── processor.py        # Data processing utilities
    └── deepspeed/          # DeepSpeed integration
        ├── deepspeed.py    # DeepSpeed strategy
        └── deepspeed_utils.py
```

---

## Core Components

### 1. Models (`openrlhf/models/`)

#### Actor Model (`actor.py`)
The policy model that generates responses. Wraps HuggingFace's `AutoModelForCausalLM` with:
- Flash Attention support
- LoRA/QLoRA integration
- 4-bit quantization support
- MoE (Mixture of Experts) support
- Sample packing for efficiency

```python
class Actor(nn.Module):
    def forward(sequences, action_mask, attention_mask, ...):
        # Returns action log probabilities
```

#### Critic/Reward Models (`model.py`)
Creates models for value estimation and reward prediction:
- `get_llm_for_sequence_regression()` - Factory function
- `RewardModel` - For reward prediction (last token score)
- `CriticModel` - For value estimation (per-token values)

#### Loss Functions (`loss.py`)
All training objectives are implemented here:
- `PolicyLoss` - PPO clipped objective with optional dual-clip
- `ValueLoss` - Value function loss with clipping
- `DPOLoss` - Direct Preference Optimization
- `KTOLoss` - Kahneman-Tversky Optimization
- `PairWiseLoss` / `LogExpLoss` - Reward model training
- `PRMLoss` - Process reward model loss
- `KDLoss` - Knowledge distillation
- `SFTLoss` / `GPTLMLoss` - Supervised fine-tuning

### 2. Trainers (`openrlhf/trainer/`)

#### PPO Trainer (`ppo_trainer.py`)
The main RL training loop:
1. **Sample Generation**: Uses vLLM engines to generate responses
2. **Experience Making**: Computes log probs, values, rewards, KL divergence
3. **Advantage Estimation**: GAE, REINFORCE, RLOO, GRPO, etc.
4. **Policy/Value Updates**: PPO clipped updates

Key classes:
- `SamplesGenerator` - Generates rollout samples from prompts
- `RemoteExperienceMaker` - Creates training experiences
- `PPOTrainer` - Main trainer orchestrating the pipeline

#### Advantage Estimators
Support for multiple algorithms via `--advantage_estimator`:
- `gae` - Generalized Advantage Estimation (PPO default)
- `reinforce` - REINFORCE++
- `reinforce_baseline` - REINFORCE++-baseline (best for RLVR)
- `rloo` - Leave-one-out
- `group_norm` - GRPO
- `dr_grpo` - Dr. GRPO

### 3. Ray Distributed Components (`openrlhf/trainer/ray/`)

#### RayActorGroup (`launcher.py`)
Manages groups of Ray actors for distributed training:
- `ReferenceModelActor` - Frozen reference model
- `RewardModelActor` - Reward scoring
- `PolicyModelActor` - Actor model (trainable)
- `CriticModelActor` - Critic model (trainable)

Features:
- Placement groups for GPU scheduling
- Async method execution
- Batch processing across actors

#### vLLM Engine (`vllm_engine.py`)
High-performance inference with vLLM:
- Tensor parallelism
- Sleep mode for memory efficiency
- Agent executor integration

### 4. Agent System (`openrlhf/utils/agent.py`)

#### SingleTurnAgentExecutor
Default execution mode for standard RLHF:
- One-shot generation per prompt
- Optional custom reward functions
- HTTP reward model support

#### MultiTurnAgentExecutor
For complex multi-step interactions:
- `reset()` + `step()` interface
- Environment feedback loops
- Action range tracking

### 5. Datasets (`openrlhf/datasets/`)

| Dataset | Purpose | Key Fields |
|---------|---------|------------|
| `SFTDataset` | Supervised fine-tuning | input, output |
| `RewardDataset` | Preference learning | chosen, rejected |
| `PromptDataset` | PPO training | prompt only |
| `UnpairedPreferenceDataset` | KTO training | input, label (chosen/rejected) |
| `ProcessRewardDataset` | Step-level rewards | step markers |

---

## Training Pipelines

### 1. Supervised Fine-Tuning (SFT)
```bash
deepspeed --module openrlhf.cli.train_sft \
    --pretrain meta-llama/Meta-Llama-3-8B \
    --dataset your_dataset \
    --input_key question --output_key response
```

### 2. Reward Model Training
```bash
deepspeed --module openrlhf.cli.train_rm \
    --pretrain your_sft_model \
    --dataset preference_dataset \
    --chosen_key chosen --rejected_key rejected
```

### 3. PPO/REINFORCE++ Training (Main RL)
```bash
ray start --head
ray job submit -- python3 -m openrlhf.cli.train_ppo_ray \
    --pretrain your_sft_model \
    --reward_pretrain your_reward_model \
    --prompt_data your_prompts \
    --vllm_num_engines 4 \
    --advantage_estimator reinforce_baseline  # or gae, rloo, group_norm
```

### 4. DPO Training (No Reward Model Needed)
```bash
deepspeed --module openrlhf.cli.train_dpo \
    --pretrain your_sft_model \
    --dataset preference_dataset
```

---

## Key Features

### Hybrid Engine
Colocates all models on shared GPUs with sleep mode:
```bash
--colocate_all_models --vllm_enable_sleep --deepspeed_enable_sleep
```

### Custom Reward Functions
Provide a Python file with `reward_func(queries, prompts, labels)`:
```python
def reward_func(queries, prompts, labels):
    return {"rewards": scores, "scores": scores, "extra_logs": {}}
```
Use with: `--remote_rm_url /path/to/reward_func.py`

### Multi-Turn Agents
Implement `AgentInstanceBase` with `reset()` and `step()` methods:
```python
class AgentInstance(AgentInstanceBase):
    async def reset(self, states, **kwargs): ...
    async def step(self, states, **kwargs): ...
```
Use with: `--agent_func_path /path/to/agent_func.py`

### Dynamic Filtering (DAPO)
Filter samples based on reward scores:
```bash
--dynamic_filtering --dynamic_filtering_reward_range 0.0 1.0 --n_samples_per_prompt 4
```

---

## Configuration Highlights

### Efficiency Options
| Flag | Description |
|------|-------------|
| `--packing_samples` | Pack multiple sequences for efficient training |
| `--use_dynamic_batch` | Dynamic batching based on sequence length |
| `--vllm_num_engines N` | Number of vLLM engines for generation |
| `--colocate_all_models` | Share GPUs between all models |

### LoRA Support
```bash
--lora_rank 16 --lora_alpha 32 --target_modules all-linear
```

### Context Parallelism
```bash
--ring_attn_size 2  # Ring attention for long context
--ds_tensor_parallel_size 2  # DeepSpeed tensor parallelism
```

---

## Example Workflow

1. **SFT**: Fine-tune base model on instructions
2. **RM**: Train reward model on preferences
3. **RL**: Run PPO/REINFORCE++ to align with human preferences
4. **(Optional) DPO**: Direct preference optimization (alternative to RL)

---

## File Dependencies

```
train_ppo_ray.py
    └── PPOTrainer (ppo_trainer.py)
            ├── SamplesGenerator (experience_maker.py)
            │       └── vLLM engines (vllm_engine.py)
            │               └── Agent executors (agent.py)
            ├── RemoteExperienceMaker (experience_maker.py)
            │       ├── Actor forward → log probs
            │       ├── Critic forward → values
            │       ├── Reference forward → base log probs
            │       └── Reward forward → rewards
            └── RayActorGroup (launcher.py)
                    ├── PolicyModelActor (ppo_actor.py)
                    ├── CriticModelActor (ppo_critic.py)
                    ├── ReferenceModelActor (launcher.py)
                    └── RewardModelActor (launcher.py)
```

---

## Summary

OpenRLHF provides a complete, production-ready RLHF pipeline with:
- **Multiple RL algorithms**: PPO, REINFORCE++, GRPO, RLOO
- **Distributed training**: Ray + DeepSpeed + vLLM
- **Flexible execution**: Single-turn or multi-turn agents
- **Custom rewards**: Python functions or HTTP APIs
- **Efficiency**: Sample packing, dynamic batching, hybrid engine

The codebase follows a clean separation between models, trainers, and infrastructure, making it extensible for research and production use.
