# Nora 1.5 Bimanual 14 DOF Adaptation

This document describes the changes made to adapt Nora 1.5 from single 7 DOF arm operation to 14 DOF bimanual arm operation.

## Action Space Structure

The bimanual action space is structured as **[6 joints + 1 gripper] × 2 arms = 14 dimensions**:

| Dimension | Content | Transform Type |
|-----------|---------|----------------|
| 0-5 | Left arm joint positions | Delta (relative) |
| 6 | Left gripper | Absolute |
| 7-12 | Right arm joint positions | Delta (relative) |
| 13 | Right gripper | Absolute |

## Summary of Changes

### 1. Model Architecture (`inference/modelling_expert.py`, `training/post_training/modelling_expert_with_dpo.py`)

- **Default `action_dim`**: Changed from `7` to `14`
- **Instance variable**: Added `self.action_dim = action_dim` for runtime reference
- **Projection layers**: Automatically scale to handle 14-dimensional actions:
  - `action_in_proj`: Linear(14 → hidden_size)
  - `action_out_proj`: Linear(hidden_size → 14)

### 2. Inference (`sample_actions` method)

- Fixed hardcoded action shape from `(bsz, action_chunk_length, 7)` to `(bsz, action_chunk_length, self.action_dim)`
- This allows the model to generate 14-dimensional action chunks during inference

### 3. Unnormalization (`unnormalize_action` method)

- Added `gripper_dims` parameter to specify which dimensions are absolute (should not be unnormalized)
- Default behavior:
  - For 14 DOF: `gripper_dims=[6, 13]` (both grippers)
  - For 7 DOF: `gripper_dims=[6]` (single gripper)
- Grippers remain in their original 0-1 range after unnormalization

### 4. Delta Transform (`DeltaActions` class)

Updated in `training/lerobot/train_lerobot.py` and `utils/compute_norm_stats.py`:

```python
# Old (7 DOF single arm)
transform = DeltaActions(mask=[True,True,True,True,True,True,False])

# New (14 DOF bimanual)
transform = DeltaActions(mask=[
    True, True, True, True, True, True, False,   # Left arm (6 joints + gripper)
    True, True, True, True, True, True, False    # Right arm (6 joints + gripper)
])
```

### 5. Normalization (`normalize_action` function in `train_lerobot.py`)

- Rewritten to handle multiple gripper dimensions
- Accepts `gripper_dims` parameter (default: `[6, 13]`)
- Uses `torch.where` with a boolean mask to selectively apply normalization
- Grippers (dims 6 and 13) are preserved as absolute values

## Dataset Requirements

Your bimanual dataset must have:

1. **Actions**: 14-dimensional vectors with the structure described above
2. **Observation state**: At least 14-dimensional, matching the action structure:
   - dims 0-5: Left arm joint state
   - dim 6: Left gripper state  
   - dims 7-12: Right arm joint state
   - dim 13: Right gripper state

Update `REMAP_KEY` in `training/lerobot/train_lerobot.py` and `utils/compute_norm_stats.py` if your dataset uses different key names.

## Usage

### Training

1. Prepare your bimanual LeRobot dataset with 14 DOF actions
2. Compute normalization statistics:
   ```bash
   python utils/compute_norm_stats.py --dataset_path='YOUR_BIMANUAL_DATASET' --delta_transform
   ```
3. Update `REMAP_KEY` in `training/lerobot/train_lerobot.py` if needed
4. Run training:
   ```bash
   accelerate launch --config_file='config.yaml' training/lerobot/train_lerobot.py
   ```

### Inference

```python
from inference.modelling_expert import VLAWithExpert

# Model defaults to action_dim=14 for bimanual
model = VLAWithExpert.from_pretrained("your-bimanual-checkpoint")

# For custom action dimensions:
# model = VLAWithExpert(action_dim=14)

# Sample actions - returns (1, action_chunk_length, 14)
normalized_actions = model.sample_actions(image, instruction, num_steps=10)

# Unnormalize (automatically handles grippers at dims 6 and 13)
actions = model.unnormalize_action(normalized_actions, unnorm_key="your_dataset_key")
```

### Single Arm Compatibility

To use the original 7 DOF single arm configuration:

```python
model = VLAWithExpert(action_dim=7)
```

And update the delta masks in training scripts back to the 7 DOF version.

## Important Notes

1. **Pre-trained weights**: The original Nora 1.5 weights are for 7 DOF. For bimanual operation, you must train a new model or fine-tune with bimanual data (projection layers will be randomly initialized for the new dimensions).

2. **FAST tokenizer**: The discrete action path using FAST tokenizer should work with 14 dimensions if the tokenizer discretizes per-dimension. Verify compatibility with your setup.

3. **State matching**: The delta transform requires `observation_state` to have at least 14 dimensions matching the action structure. Ensure your dataset is properly formatted.

## Files Modified

| File | Changes |
|------|---------|
| `inference/modelling_expert.py` | `action_dim=14`, `self.action_dim`, fixed `sample_actions`, updated `unnormalize_action` |
| `training/post_training/modelling_expert_with_dpo.py` | Same as above |
| `training/lerobot/train_lerobot.py` | Delta mask, `normalize_action` function |
| `utils/compute_norm_stats.py` | Delta mask, added `REMAP_KEY` |

