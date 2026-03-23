"""Compute normalization statistics for a config.

This script is used to compute the normalization statistics for a given config. It
will compute the mean and standard deviation of the data in the dataset and save it
to the config assets directory.
"""

import os
import pathlib
import numpy as np
from scipy.interpolate import CubicSpline
import torch
import tqdm
import json
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata 
import normalize as normalize
from torch.utils.data import DataLoader, ConcatDataset
import dataclasses
from skip_episodes_lerobot_dataset import SkipEpisodesLeRobotDataset


@dataclasses.dataclass
class DeltaActions:
    """
    Repacks absolute actions into delta action space.
    Expects the first frame in the chunk to be the latest past frame,
    only used to calculate the first delta, never returned.
    """

    action_key: str
    state_key: str

    def __call__(self, data: dict) -> dict:
        action = data[self.action_key]
        assert isinstance(action, torch.Tensor)
        initial_state = data[self.state_key]
        assert isinstance(initial_state, torch.Tensor)

        deltas = action - initial_state.unsqueeze(-2)
        data[self.action_key] = deltas

        return data

@dataclasses.dataclass
class ResampleDeltaAction:
    """
    Resample the delta action tensor from one chunk size to another, by cubic spline interpolation.

    Assumes action is in delta space, hence initial state is assumed zero.
    """

    target_chunk_size: int
    action_key: str

    def __call__(self, data: dict):
        action = data[self.action_key]
        orig_chunk_size = action.shape[1]

        if orig_chunk_size == self.target_chunk_size:
            return data

        if orig_chunk_size % self.target_chunk_size == 0:
            # If the original chunk size is a multiple of the target chunk size, we can simply take every n-th action.
            step_size = orig_chunk_size // self.target_chunk_size
            data[self.action_key] = action[:, step_size-1::step_size]
            return data
        else:
            data[self.action_key] = self._interpolate(action, orig_chunk_size)
            return data

    def _interpolate(self, action, orig_chunk_size):
        trajectory = torch.cat([torch.zeros(action.shape[0], 1, action.shape[2]), action], dim=1)
        old_times = np.linspace(0, 1, orig_chunk_size + 1)
        new_times = np.linspace(1 / self.target_chunk_size, 1, self.target_chunk_size)

        traj_np = trajectory.cpu().numpy()
        cs = CubicSpline(old_times, traj_np, axis=1)
        resampled = cs(new_times)

        return torch.from_numpy(resampled).to(
            dtype=action.dtype, device=action.device
        )


def main(
    lerobot_dataset_path: list[str],
    action_keys: list[str],
    delta_state_keys: dict[str, str],
    chunk_size: int,
    is_local: bool,
    batch_size: int,
    num_workers: int,
    resample_chunk_size: int | None,
):
    if is_local:
        metadata = LeRobotDatasetMetadata(
            pathlib.Path(lerobot_dataset_path[0]).name,
            root=lerobot_dataset_path[0],
        )
    else:
        metadata = LeRobotDatasetMetadata(lerobot_dataset_path[0])

    delta_timestamps = {
        action_key: [t / metadata.fps for t in range(chunk_size)]
        for action_key in action_keys
    }

    common_ancestor = pathlib.Path(os.path.commonpath(lerobot_dataset_path))

    if is_local:
        ds = ConcatDataset([
            SkipEpisodesLeRobotDataset(pathlib.Path(p).name, root=p, delta_timestamps=delta_timestamps)
            for p in tqdm.tqdm(lerobot_dataset_path, desc="Loading datasets")
        ])
    else:
        ds = ConcatDataset([
            SkipEpisodesLeRobotDataset(p, delta_timestamps=delta_timestamps)
            for p in tqdm.tqdm(lerobot_dataset_path, desc="Loading datasets")
        ])

    # speed up by not loading videos: remove all `observation.images.*` from each dataset's `.meta.info['features']`
    for sub_ds in ds.datasets:
        sub_ds.lerobot_ds.meta.info['features'] = {
            k: v for k, v in sub_ds.lerobot_ds.meta.info['features'].items() if not k.startswith('observation.images.')
        }

    running_stats = {action_key: normalize.RunningStats() for action_key in action_keys}
    data_loader = DataLoader(
        ds,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    transforms = [
        DeltaActions(
            action_key=action_key,
            state_key=state_key,
        )
        for action_key, state_key in delta_state_keys.items()
    ]

    if resample_chunk_size is not None:
        # delta first, then resample, faster than the other way around (assuming upsampling)
        transforms.extend([
            ResampleDeltaAction(
                target_chunk_size=resample_chunk_size,
                action_key=action_key,
            )
            for action_key in action_keys
        ])

    for batch in tqdm.tqdm(data_loader, total=len(data_loader), desc="Computing stats"):
        for transform in transforms:
            batch = transform(batch)

        for action_key in action_keys:
            running_stats[action_key].update(np.asarray(batch[action_key]))

    norm_stats = {action_key: running_stats[action_key].get_statistics() for action_key in action_keys}

    print(f"Writing stats to: {common_ancestor / 'norm_stats.json'}")
    normalize.save(common_ancestor, norm_stats)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Compute normalization statistics for a LeRobot dataset.")

    parser.add_argument(
        "lerobot_dataset_path",
        type=str,
        nargs="+",
        help="Path(s) to LeRobot dataset(s) directory (local, remote, or HuggingFace hub dataset repo id)"
    )
    parser.add_argument(
        "--is-local",
        action="store_true",
        default=False,
        dest="is_local",
        help="Whether the dataset is local (default: False)."
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        required=True,
        help="Action chunk/horizon size."
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for computing stats (default: 32)."
    )
    default_num_workers = max(len(os.sched_getaffinity(0)) - 2, 0)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=default_num_workers,
        help=f"Number of workers for data loader (default: n_logical_cores - 2 = {default_num_workers})."
    )
    parser.add_argument(
        "--action-keys",
        type=json.loads,
        default=['action'],
        help="Dataset dict key for the action to compute stats on, in JSON format (default: ['action'])."
    )
    parser.add_argument(
        "--delta-state-keys",
        type=json.loads,
        default={},
        help="Mapping of action keys to corresponding state keys for delta transform, in JSON format. Missing keys will not be transformed."
    )
    parser.add_argument(
        "--resample-chunk-size",
        type=int,
        default=None,
        help="Chunk size to resample the action chunk to. If not provided, no resampling will be done."
    )
    args = parser.parse_args()
    
    main(**vars(args))