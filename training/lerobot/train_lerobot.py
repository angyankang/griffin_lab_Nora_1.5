import os
import logging
import pathlib
import sys
import torchvision
import dataclasses
import numpy as np
import torch
import wandb

from typing import Callable, Collection, List, Any, Optional
from torch.utils.data import DataLoader, default_collate
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import set_seed
from transformers import AutoProcessor, get_scheduler
from qwen_vl_utils import process_vision_info
from tqdm import tqdm
from PIL import Image

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from inference.modelling_expert import VLAWithExpert

import lerobot.processor
from lerobot.datasets.lerobot_dataset import MultiLeRobotDataset
from lerobot.configs.types import NormalizationMode

logger = get_logger(__name__)
set_seed(42)

# --- 1. Configuration ---
class TrainingConfig:
    def __init__(
        self,
        per_device_batch_size: int = 1,   ##修改
        learning_rate: float = 8e-5,
        gradient_accumulation_steps: int = 24,   #修改
        num_warmup_steps: int = 1000,
        max_train_steps: int = 10000,
        output_dir: str = './checkpoints',
        resume_from_checkpoint: str = '',
        load_model_weights: Optional[str] = None, # 如果有 Qwen3 预训练权重，填在这里
        vlm_model_id: str = "Qwen/Qwen3-VL-4B-Instruct", 
        processor_id: str = "declare-lab/nora", # 需要确认该 processor 是否已升级支持 Qwen3
        lerobot_dataset_repo_id: str | None = None,
        lerobot_dataset_root: str = "C:/Users/yankang.ang/Downloads/sample_dataset_lerobot_head_only/agibotworld",
        wandb_project_name: str = "Nora-Qwen3-Lerobot",
        checkpoint_save_frequency: int = 2000,
        logging_frequency: int = 50,
        delta_transform: bool = True,
        gradient_clipping: Optional[float] = 1.0, 
    ):
        self.per_device_batch_size = per_device_batch_size
        self.learning_rate = learning_rate
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.num_warmup_steps = num_warmup_steps
        self.max_train_steps = max_train_steps
        self.output_dir = output_dir
        self.resume_from_checkpoint = resume_from_checkpoint 
        self.load_model_weights = load_model_weights 
        self.vlm_model_id = vlm_model_id
        self.processor_id = processor_id
        self.lerobot_dataset_repo_id = lerobot_dataset_repo_id
        self.lerobot_dataset_root = lerobot_dataset_root
        self.delta_transform = delta_transform 
        self.wandb_project_name = wandb_project_name
        self.checkpoint_save_frequency = checkpoint_save_frequency
        self.logging_frequency = logging_frequency
        self.gradient_clipping = gradient_clipping
        self.image_keys = (
            'observation.images.head',
            # 'observation.images.hand_left',
            # 'observation.images.hand_right',
        )
        self.fps = 30
        self.action_chunk_size = 50

# --- 2. Data Loading and Preprocessing ---
def load_and_prepare_dataset(config: TrainingConfig) -> tuple[MultiLeRobotDataset, dict[str, dict[str, np.ndarray]]]:
    delta_timestamps = [i / config.fps for i in range(config.action_chunk_size)]
    dataset = MultiLeRobotDataset(
        [p.name for p in pathlib.Path(config.lerobot_dataset_root).glob("task_*")],
        root = config.lerobot_dataset_root,
        delta_timestamps = {
            "actions.joint.position": delta_timestamps,
            "actions.effector.position": delta_timestamps,
        }
    )
    raw_norm_stats = lerobot.datasets.utils.cast_stats_to_numpy(
        lerobot.datasets.utils.load_json(pathlib.Path(config.lerobot_dataset_root) / 'norm_stats.json')
    )['norm_stats']
    
    norm_stats = {
        "action": {
            "min": np.append(np.insert(raw_norm_stats['actions.joint.position']['q01'], 7, 0), 0),
            "max": np.append(np.insert(raw_norm_stats['actions.joint.position']['q99'], 7, 1), 1),
        }
    }
    return dataset, norm_stats

def agibot_world_to_nora_instance(batch: dict[str, Any], img_keys: Collection[str]):
    prev_dim_sizes = batch['actions.joint.position'].shape[:2]
    action = torch.cat(
        [
            batch['actions.joint.position'].view(*prev_dim_sizes, 2, 7),
            1 - batch['actions.effector.position'].view(*prev_dim_sizes, 2, 1)
        ],
        dim = -1
    ).view(*prev_dim_sizes, 16)
    batch = {k: v for k, v in batch.items() if not k.startswith('actions.')}
    batch['action'] = action
    return batch

def map_fast_token_to_vlm_action(tokens: List[str]) -> str:
    return ''.join([f"<robot_action_{token}>" for token in tokens])

@dataclasses.dataclass
@lerobot.processor.ProcessorStepRegistry.register("abs2delta_action_processor")
class Abs2DeltaActionProcessorStep(lerobot.processor.ProcessorStep):
    mask: torch.Tensor
    get_reference_state: Callable[[lerobot.processor.EnvTransition], torch.Tensor]

    def __call__(self, transition):
        new_transition = transition.copy()
        action = transition['action']
        assert self.mask.shape[-1] == action.shape[-1]
        deltas = action - self.get_reference_state(transition).unsqueeze(-2)
        new_transition['action'] = torch.where(self.mask.expand(action.shape), deltas, action)
        return new_transition

    def transform_features(self, features):
        return features

@dataclasses.dataclass
@lerobot.processor.ProcessorStepRegistry.register("nora_processor")
class NoraPolicyProcessorStep(lerobot.processor.ProcessorStep):
    config: TrainingConfig

    def __post_init__(self):
        self.fast_tokenizer = AutoProcessor.from_pretrained(
            "physical-intelligence/fast", trust_remote_code=True
        )
        # ⚠️ 修改 1：使用 Qwen3 的 processor 处理图像和文本
        self.transformer_processor = AutoProcessor.from_pretrained(self.config.vlm_model_id) 
        self.transformer_processor.tokenizer.padding_side = 'left'

    def __call__(self, transition):
        # list of lists, shape (batch_size, n_keys)
        per_sample_images = [
            [
                torchvision.transforms.functional.to_pil_image(img)
                for img in image_tuple
            ]
            for image_tuple in zip(*(transition['observation'][k] for k in self.config.image_keys))
        ]

        action = transition['action']
        lang = transition['complementary_data']['task']
        fast_tokens = self.fast_tokenizer(action.cpu())
        vlm_action = [map_fast_token_to_vlm_action(ft) for ft in fast_tokens]

        messages = [
            [
                {
                    "role": "user",
                    "content": [
                        *(
                            # ⚠️ 修改 2：移除强行 resize 的硬编码，让 Qwen3 处理器自己决定分辨率
                            {"type": "image", "image": img}
                            for img in imgs
                        ),
                        {"type": "text", "text": l},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": act},
                    ],
                }
            ]
            for imgs, l, act in zip(per_sample_images, lang, vlm_action)
        ]

        text = self.transformer_processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        
        # ⚠️ 修改 3：确保 process_vision_info 的调用兼容
        image_inputs, video_inputs = process_vision_info(messages)
        batch_input = self.transformer_processor(
            text=text,
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )

        # ⚠️ 修改 4：由于我们换成了 Qwen3 的 Tokenizer，必须确保 action token 的 ID 是准确的。
        # 如果之前在 modelling_expert.py 扩充了词表，新 token 的范围可能会变。
        # 暂时保持你之前的逻辑，但如果你发现 labels 都是 -100，这里就需要查一下确切的 ID。
        action_token_min = 151665
        action_token_max = 153712
        labels = batch_input['input_ids'].clone()
        expert_attention_mask = batch_input['attention_mask'].clone()

        for i in range(labels.size(0)):
            seq = labels[i]
            mask_seq = (seq >= action_token_min) & (seq <= action_token_max)
            nonzero_indices = torch.nonzero(mask_seq, as_tuple=False)
            if nonzero_indices.numel() > 0:
                first_action_index = nonzero_indices[0].item()
                seq[:first_action_index] = -100
                expert_attention_mask[i, first_action_index:] = 0
            else:
                seq[:] = -100

        labels[labels == self.transformer_processor.tokenizer.pad_token_id] = -100 
        batch_input['labels'] = labels
        batch_input['expert_attention'] = expert_attention_mask

        return lerobot.processor.create_transition(action = action, complementary_data = batch_input)

    def transform_features(self, features):
        return {
            lerobot.processor.PipelineFeatureType.ACTION: {},
            lerobot.processor.PipelineFeatureType.OBSERVATION: {},
        }

def make_policy_processor(
        config: TrainingConfig,
        norm_stats: dict[str, dict[str, np.ndarray]],
) -> lerobot.processor.PolicyProcessorPipeline:
    norm_map = {
        'ACTION': NormalizationMode.MIN_MAX,
    }

    # 修复：匹配 Agibot 数据集中的复数 states 键名
    def _get_agibot_ref_state(transition):
        obs = transition['observation']
        
        # 精准匹配你报错信息里的键名
        if 'observation.states.joint.position' in obs:
            state = obs['observation.states.joint.position']
        else:
            raise KeyError(f"Missing state key! Available observation keys are: {list(obs.keys())}")
        
        # 按照双臂 (7 DoF) + 夹爪的格式进行拼接
        return torch.cat(
            [
                state[:, :7],
                torch.zeros(*state.shape[:-1], 1, dtype=state.dtype, device=state.device),
                state[:, 7:14],
                torch.zeros(*state.shape[:-1], 1, dtype=state.dtype, device=state.device),
            ],
            dim=-1
        )

    return lerobot.processor.PolicyProcessorPipeline(
        steps = [
            Abs2DeltaActionProcessorStep(
                mask = torch.tensor(
                    [
                        True, True, True, True, True, True, True, False,
                        True, True, True, True, True, True, True, False,
                    ],
                    dtype=torch.bool,
                ),
                get_reference_state=_get_agibot_ref_state,
            ),
            lerobot.processor.NormalizerProcessorStep({}, norm_map , norm_stats),
            NoraPolicyProcessorStep(config),
        ],
        to_transition=lambda batch:
            lerobot.processor.converters.batch_to_transition(agibot_world_to_nora_instance(batch, config.image_keys)),
        to_output=lerobot.processor.converters.transition_to_batch,
    )

# --- 3. Model Initialization ---
def load_model_and_processor(config: TrainingConfig, accelerator: Accelerator):
    """Load the model with Qwen3 adaptation."""
    if config.load_model_weights:
        # 如果你已经有一个基于 Qwen3 训练过的 VLAWithExpert 权重
        model = VLAWithExpert.from_pretrained(config.load_model_weights)
        accelerator.print(f"Loaded custom weights from {config.load_model_weights}.")
    else:
        # 如果是从头初始化专家模型（VLM 层使用 Qwen3 权重）
        accelerator.print(f"Initializing VLAWithExpert with VLM backbone: {config.vlm_model_id}...")
        model = VLAWithExpert(
            vlm_model_id=config.vlm_model_id,
            processor_id=config.processor_id
        )
    return model

# --- 4. Training Loop ---
def train(config: TrainingConfig):
    """Main training loop."""
    from accelerate import DistributedDataParallelKwargs

    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(gradient_accumulation_steps=config.gradient_accumulation_steps, kwargs_handlers=[ddp_kwargs])
    accelerator.dataloader_config.dispatch_batches = False
    logger.info(accelerator.state, main_process_only=False)

    if accelerator.is_main_process:
        wandb.init(project=config.wandb_project_name)

    # Load model 
    model = load_model_and_processor(config, accelerator)

    with accelerator.main_process_first():
        train_dataset, norm_stats = load_and_prepare_dataset(config)
        policy_preprocessor = make_policy_processor(config, norm_stats)

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config.per_device_batch_size,
        collate_fn=lambda examples: policy_preprocessor(default_collate(examples)),
        pin_memory=True,
        num_workers=0,    ##修改
        shuffle=True,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        betas=(0.9, 0.95),
        weight_decay=1e-8,
        eps=1e-8,
    )

    max_train_steps = config.max_train_steps
    lr_scheduler = get_scheduler(
        name="cosine",
        optimizer=optimizer,
        num_warmup_steps=config.num_warmup_steps,
        num_training_steps=max_train_steps
    )

    model, optimizer, train_dataloader = accelerator.prepare(
        model, optimizer, train_dataloader
    )

    if config.resume_from_checkpoint:
        accelerator.load_state(config.resume_from_checkpoint)
        accelerator.print(f"Resumed from local checkpoint: {config.resume_from_checkpoint}")

    total_batch_size = config.per_device_batch_size * accelerator.num_processes * config.gradient_accumulation_steps
    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num steps = {config.max_train_steps}")
    logger.info(f"  Instantaneous batch size per device = {config.per_device_batch_size}")
    logger.info(f"  Total train batch size = {total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {config.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {max_train_steps}")

    completed_steps = 0
    progress_bar = tqdm(range(max_train_steps), disable=not accelerator.is_local_main_process)

    while completed_steps < max_train_steps:
        for batch in train_dataloader:
            with accelerator.accumulate(model):
                optimizer.zero_grad()
                actions = batch.pop('action')

                output = model(batch, actions, alpha=10.0) 

                loss = output['combined_loss']
                accelerator.backward(loss)

                # 同步梯度的判断仅用于裁剪梯度和更新步数记录
                if accelerator.sync_gradients:
                    if config.gradient_clipping is not None:
                        accelerator.clip_grad_norm_(model.parameters(), config.gradient_clipping)
                    
                    progress_bar.update(1)
                    completed_steps += 1
                    
                    # 移入 step 内部，确保按有效优化步数进行 Log
                    if completed_steps % config.logging_frequency == 0 and accelerator.is_main_process:
                        total_norm = 0.0
                        for p in model.parameters():
                            if p.grad is not None:
                                total_norm += p.grad.data.norm(2).item() ** 2
                        total_norm = total_norm**0.5
                        lr = lr_scheduler.get_last_lr()[0]

                        logger.info(f"Step {completed_steps}, Loss: {loss.item():.4f}, Grad Norm: {total_norm:.4f}, Expert Loss: {output['expert_loss'].item():.4f}, VLM Loss: {output['vlm_loss'].item():.4f}")

                        result = {
                            "train_combined_loss": loss.item(),
                            "expert_loss": output['expert_loss'].item(),
                            "vlm_loss": output['vlm_loss'].item(),
                            "grad_norm": total_norm,
                            "learning_rate": lr,
                        }
                        wandb.log(result, step=completed_steps)

                # 这两行必须在 if sync_gradients 之外，但在 accumulate(model) 之内
                optimizer.step()
                lr_scheduler.step()

                if accelerator.sync_gradients:
                    if completed_steps % config.checkpoint_save_frequency == 0 and completed_steps > 0:
                        accelerator.save_state(os.path.join(config.output_dir, f"steps_{completed_steps}"))

                if completed_steps >= max_train_steps:
                    break

    accelerator.save_state(os.path.join(config.output_dir, f"steps_{completed_steps}"))
    if accelerator.is_main_process:
        wandb.finish()

def main():
    config = TrainingConfig()

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )

    train(config)

if __name__ == "__main__":
    main()