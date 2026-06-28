import cv2
import numpy as np

import gudhi as gd

from utils import HIGH_THRESHOLD, LOW_THRESHOLD


class TreeNode:

    def __init__(
        self,
        id: int,
        birth: np.float32,
        death: np.float32,
        bp: tuple[int, int],
        dp: tuple[int, int],
        v_m: np.ndarray,
    ):
        self.id = id
        self.birth = birth          # birth time (likelihood at appearance)
        self.death = death          # death time (likelihood at disappearance)
        self.bp = bp                # birth point coordinates
        self.dp = dp                # death point coordinates
        self.v_m = v_m              # binary mask of the connected component
        self.children: list["TreeNode"] = []
        self.matchedId = -1
        self.precisionList: list[list] = []

    def add_child(self, child_node: "TreeNode") -> None:
        self.children.append(child_node)

    def __repr__(self, level: int = 0) -> str:
        ret = (
            "\t" * level * 5
            + f"Node(birth={self.birth}, death={self.death}, "
            + f"bp={self.bp}, dp={self.dp}, v_m={self.v_m})\n"
        )
        for child in self.children:
            ret += child.__repr__(level + 1)
        return ret

# Tree construction helpers

def _match(node: TreeNode, barcode: list, patch: np.ndarray, predcom: np.ndarray) -> bool:
    if node.v_m[barcode[1][0]][barcode[1][1]] == 1:
        birth = patch[barcode[1][0]][barcode[1][1]]
        death = patch[barcode[2][0]][barcode[2][1]]
        born_v = (patch > death).astype(np.uint8)
        _, predcom = cv2.connectedComponents(born_v, connectivity=8)
        component_value = predcom[barcode[1][0], barcode[1][1]]
        component = (predcom == component_value).astype(np.uint8)
        component_m = np.logical_and(component, born_v).astype(np.uint8)
        child_node = TreeNode(
            id=barcode[3], birth=birth, death=death,
            bp=barcode[1], dp=barcode[2], v_m=component_m,
        )
        node.add_child(child_node)
        return True
    return False


def _addnode(node: TreeNode, barcode: list, patch: np.ndarray, predcom: np.ndarray) -> None:
    for child in node.children:
        if _match(child, barcode, patch, predcom):
            return
    if _match(node, barcode, patch, predcom):
        return


def _dfs_create_tree(barcodes: list, patch: np.ndarray, treeRoot: TreeNode, predcom: np.ndarray) -> None:
    for barcode in barcodes:
        _addnode(treeRoot, barcode, patch, predcom)


# Public API

def getPatch_D0_tree(patch: np.ndarray) -> TreeNode:
    """Build a dimension-0 merge tree from a single likelihood patch.

    Args:
        patch: 2D numpy array of likelihood values in [0, 1].

    Returns:
        treeRoot: Root TreeNode of the constructed merge tree.
    """
    patch = patch.astype(np.float32)
    patch[patch >= HIGH_THRESHOLD] = 1.0
    patch[patch <= LOW_THRESHOLD] = 0.0

    a = patch.shape[1]
    lh = 1.0 - patch                           # superlevel set
    lh_vector = lh.flatten().astype(np.float64)

    lh_cubic = gd.CubicalComplex(
        dimensions=[lh.shape[0], lh.shape[1]],
        top_dimensional_cells=lh_vector,
    )
    lh_cubic.persistence(homology_coeff_field=2, min_persistence=LOW_THRESHOLD)
    pairs_lh = lh_cubic.cofaces_of_persistence_pairs()

    c0_set = (patch > LOW_THRESHOLD).astype(np.uint8)

    treeRoot = TreeNode(
        id=-1,
        birth=1.0 - lh_vector[pairs_lh[1][0][0]],
        death=np.nan,
        bp=(pairs_lh[1][0][0] // a, pairs_lh[1][0][0] % a),
        dp=(np.nan, np.nan),
        v_m=c0_set,
    )

    # Case: all-zero pairs (no features die)
    if pairs_lh[0] == []:
        if lh_vector[pairs_lh[1][0][0]] > HIGH_THRESHOLD:
            return treeRoot
        else:
            pred_num, predcom = cv2.connectedComponents(c0_set, connectivity=8)
            component_value = predcom[pairs_lh[1][0][0] // a, pairs_lh[1][0][0] % a]
            component = (predcom == component_value).astype(np.uint8)
            mainbone = TreeNode(
                id=0,
                birth=1.0 - lh_vector[pairs_lh[1][0][0]],
                death=np.float32(0.0),
                bp=(pairs_lh[1][0][0] // a, pairs_lh[1][0][0] % a),
                dp=(np.nan, np.nan),
                v_m=component,
            )
            treeRoot.add_child(mainbone)
            return treeRoot

    pred_num, predcom = cv2.connectedComponents(c0_set, connectivity=8)
    component_value = predcom[pairs_lh[1][0][0] // a, pairs_lh[1][0][0] % a]
    component = (predcom == component_value).astype(np.uint8)

    # Root component that never dies
    mainbone = TreeNode(
        id=0,
        birth=1.0 - lh_vector[pairs_lh[1][0][0]],
        death=np.float32(0.0),
        bp=(pairs_lh[1][0][0] // a, pairs_lh[1][0][0] % a),
        dp=(np.nan, np.nan),
        v_m=component,
    )
    treeRoot.add_child(mainbone)

    barcodes = [
        [
            [lh_vector[pairs_lh[0][0][i][0]], lh_vector[pairs_lh[0][0][i][1]]],
            [pairs_lh[0][0][i][0] // a, pairs_lh[0][0][i][0] % a],
            [pairs_lh[0][0][i][1] // a, pairs_lh[0][0][i][1] % a],
            i + 1,
        ]
        for i in range(len(pairs_lh[0][0]))
    ]
    barcodes.sort(key=lambda x: x[0][1], reverse=True)

    _dfs_create_tree(barcodes, patch, treeRoot, predcom)
    return treeRoot


def efficient_Patch_GTMergeTree(gt_patch: np.ndarray) -> TreeNode:
    c0_set = gt_patch.astype(np.uint8)
    treeRoot = TreeNode(
        id=-1, birth=np.nan, death=np.nan,
        bp=(np.nan, np.nan), dp=(np.nan, np.nan),
        v_m=c0_set,
    )
    pred_num, predcom = cv2.connectedComponents(c0_set, connectivity=8)
    for i in range(1, pred_num):
        component_m = (predcom == i).astype(np.uint8)
        child_node = TreeNode(
            id=i - 1, birth=np.nan, death=np.nan,
            bp=(np.nan, np.nan), dp=(np.nan, np.nan),
            v_m=component_m,
        )
        treeRoot.add_child(child_node)
    return treeRoot


def printtree(treeroot: TreeNode) -> None:
    
    import matplotlib.pyplot as plt

    for child in treeroot.children:
        printtree(child)
    v = treeroot.v_m
    plt.figure()
    plt.imshow(v, cmap="gray")
    plt.axis("off")
    plt.title("v")
    plt.show()
