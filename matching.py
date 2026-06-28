import numpy as np

from tree import TreeNode


def _cal_precision(pd: np.ndarray, gt: np.ndarray) -> float:
    intersection = np.sum(pd * gt)
    sum_pd = np.sum(pd)
    return intersection / sum_pd


def _match_branch(
    lhtreenode: TreeNode,
    gttree: TreeNode,
    mergeVertice: np.ndarray,
    mergeMap: np.ndarray,
) -> None:

    for child in lhtreenode.children:
        matchnodes = [
            gt_child
            for gt_child in gttree.children
            if any(pl[0] == gt_child.id for pl in lhtreenode.precisionList)
        ]
        for gtnode in matchnodes:
            prec = _cal_precision(child.v_m, gtnode.v_m)
            if prec > 0.0:
                child.precisionList.append([gtnode.id, prec])

        mergeVertice[child.bp[0]][child.bp[1]] = 1.0
        mergeMap[child.bp[0]][child.bp[1]] = 0.0
        mergeVertice[child.dp[0]][child.dp[1]] = 1.0
        mergeMap[child.dp[0]][child.dp[1]] = 0.0

        if child.precisionList:
            max_precision_entry = max(child.precisionList, key=lambda x: x[1])
            max_id = max_precision_entry[0]
            child.matchedId = max_id
            if child.matchedId == lhtreenode.matchedId:
                mergeMap[child.bp[0]][child.bp[1]] = 1.0
                mergeMap[child.dp[0]][child.dp[1]] = 1.0
            else:
                mergeMap[child.bp[0]][child.bp[1]] = 1.0
                mergeMap[child.dp[0]][child.dp[1]] = 0.0

        _match_branch(child, gttree, mergeVertice, mergeMap)


def matchTree(lhtree: TreeNode, gttree: TreeNode) -> tuple[np.ndarray, np.ndarray]:
    
    mergeVertice = np.zeros_like(lhtree.v_m, dtype=np.float32)
    mergeMap = np.zeros_like(lhtree.v_m, dtype=np.float32)

    if gttree.children == []:
        for child in lhtree.children:
            mergeVertice[child.bp[0]][child.bp[1]] = 1.0
            mergeMap[child.bp[0]][child.bp[1]] = 0.0
            if not np.isnan(child.dp[0]):
                mergeVertice[child.dp[0]][child.dp[1]] = 1.0
                mergeMap[child.dp[0]][child.dp[1]] = 0.0
            _match_branch(child, gttree, mergeVertice, mergeMap)
    else:
        for lhtreechild in lhtree.children:
            for gttreechild in gttree.children:
                precision = _cal_precision(lhtreechild.v_m, gttreechild.v_m)
                if precision > 0.0:
                    lhtreechild.precisionList.append([gttreechild.id, precision])

            mergeVertice[lhtreechild.bp[0]][lhtreechild.bp[1]] = 1.0
            mergeMap[lhtreechild.bp[0]][lhtreechild.bp[1]] = 0.0

            if lhtreechild.precisionList:
                max_precision_entry = max(lhtreechild.precisionList, key=lambda x: x[1])
                max_id = max_precision_entry[0]
                lhtreechild.matchedId = max_id
                mergeMap[lhtreechild.bp[0]][lhtreechild.bp[1]] = 1.0

            _match_branch(lhtreechild, gttree, mergeVertice, mergeMap)

    return mergeVertice, mergeMap
