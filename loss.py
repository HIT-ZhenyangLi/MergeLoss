from multiprocessing import Pool, cpu_count

import numpy as np
import torch
import torch.nn as nn

from tree import TreeNode, getPatch_D0_tree, efficient_Patch_GTMergeTree
from matching import matchTree
from utils import PATCH_SIZE, MERGE_ALPHA, EPS


class DiceLoss(nn.Module):
    """Dice loss for binary segmentation.

    Expects:
        pred:  (B, C, H, W)
        target: (B, C, H, W)   or   (B, H, W)
    """

    def __init__(self):
        super().__init__()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if target.dim() == 3:
            target = target.unsqueeze(1)

        iflat = pred.view(*pred.shape[:2], -1)        # (B, C, -1)
        tflat = target.view(*target.shape[:2], -1)
        intersection = (iflat * tflat).sum(-1)
        return 1.0 - torch.mean(
            (2.0 * intersection + EPS) / (iflat.sum(-1) + tflat.sum(-1) + EPS)
        )


def _get_slice_matrices(
    pred_np: np.ndarray, target_np: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:

    topo_size = PATCH_SIZE
    s_mergeVertices = np.zeros(pred_np.shape)
    s_mergeMap = np.zeros(target_np.shape)

    for y in range(0, pred_np.shape[0], topo_size):
        for x in range(0, target_np.shape[1], topo_size):
            lh_patch = pred_np[
                y : min(y + topo_size, pred_np.shape[0]),
                x : min(x + topo_size, pred_np.shape[1]),
            ]
            gt_patch = target_np[
                y : min(y + topo_size, target_np.shape[0]),
                x : min(x + topo_size, target_np.shape[1]),
            ]

            lhtree = getPatch_D0_tree(lh_patch)
            gttree = efficient_Patch_GTMergeTree(gt_patch)
            mergeVertice_d0, mergeMap_d0 = matchTree(lhtree, gttree)

            s_mergeVertices[
                y : min(y + topo_size, pred_np.shape[0]),
                x : min(x + topo_size, pred_np.shape[1]),
            ] = mergeVertice_d0
            s_mergeMap[
                y : min(y + topo_size, target_np.shape[0]),
                x : min(x + topo_size, target_np.shape[1]),
            ] = mergeMap_d0

    return s_mergeVertices, s_mergeMap


def _process_batch(i: int, b_pred_np: np.ndarray, b_target_np: np.ndarray):
    return _get_slice_matrices(b_pred_np[i], b_target_np[i])


def get_merge_matrices(
    pred: torch.Tensor, target: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute merge-vertices and merge-map tensors for a whole batch.

    Args:
        pred:   (B, H, W) logits or probabilities (on CPU or GPU).
        target: (B, H, W) binary ground-truth.

    Returns:
        mergeVertice_tensor:  (B, H, W) – where critical points are.
        mergeMap_tensor:      (B, H, W) – whether each critical point matches.
    """
    b_pred_np = pred.cpu().detach().numpy()
    b_target_np = target.cpu().detach().numpy()

    num_processes = min(cpu_count(), b_pred_np.shape[0])
    with Pool(processes=num_processes) as pool:
        results = pool.starmap(
            _process_batch,
            [(i, b_pred_np, b_target_np) for i in range(b_pred_np.shape[0])],
        )

    b_mergevertices = np.zeros(b_pred_np.shape)
    b_mergemap = np.zeros(b_pred_np.shape)
    for i, (mergeVertices, mergeMap) in enumerate(results):
        b_mergevertices[i] = mergeVertices
        b_mergemap[i] = mergeMap

    mergeVertice_tensor = torch.from_numpy(b_mergevertices).float().to(pred.device)
    mergeMap_tensor = torch.from_numpy(b_mergemap).float().to(pred.device)
    return mergeVertice_tensor, mergeMap_tensor


class MergeLoss(nn.Module):

    def __init__(self):
        super().__init__()
        self.dice_loss = DiceLoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diceloss = self.dice_loss(pred, target)

        pred = pred[:, 0, :, :]        # (B, H, W)
        target = target[:, 0, :, :]

        pred_clone = pred.clone()
        target_clone = target.clone()

        mergeVertices_tensor, mergeMap_tensor = get_merge_matrices(
            pred_clone, target_clone
        )

        vertices_tensor = torch.mul(pred, mergeVertices_tensor)
        mergeloss = -(
            mergeMap_tensor * torch.log(vertices_tensor + EPS)
            + (1 - mergeMap_tensor) * torch.log(1 - vertices_tensor + EPS)
        ).sum()

        mergeloss = mergeloss / pred.shape[0]

        return MERGE_ALPHA * mergeloss + diceloss
