"""Primary root of every seedling, traced along the skeleton of a root mask.

1. The root mask is thinned to a 1-px skeleton. Where the mask breaks a root in two, the pieces are joined
   (bridge_gaps, join_root_ends).
2. The model marks where each primary root begins with a small disc. Each disc is a seedling, and its root
   starts on the largest skeleton piece near the disc. A long piece high on the plate that no disc claims is a
   seedling whose disc the model missed; its root starts at the piece's top.
3. A multi-source Dijkstra from all starts assigns every skeleton pixel to the nearest seedling along the
   skeleton. The tip of a primary root is the pixel of its seedling that is farthest along the skeleton and not
   above the start; the primary root is the path from the start to that tip, and its length is the path length.

Coordinates are (row, col) in the cropped plate. Lengths are in pixels.
"""

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

BRIDGE_DISTANCE = 80     # px: how far a loose piece may be joined to the root above it
END_JOIN_DISTANCE = 60   # px: how far a downward root end may be joined to an upward root end below it
GAP_DISTANCE = 60        # px: a root end may jump this far to another pixel of its own skeleton piece...
GAP_COST = 3             # ...at this many times the cost of the same distance along the root
MIN_START_AREA = 100     # px: smaller start discs are specks (a whole disc of radius 24 px is about 1800 px)
START_ZONE_END = 0.6     # fraction of the plate height: primary roots start above this
START_REACH = 40         # px: a root starts at the skeleton pixel closest to its disc's centre, if this close
ORPHAN_MIN_PX = 150      # skeleton px: a piece with no start this long becomes a seedling of its own...
ORPHAN_CLEARANCE = 150   # ...if its top is at least this far to the side of every other start
MAIN_TIP_GROW = 3        # px: the main-root mask is grown this much before it is used to choose the tip
OFF_MAIN_PX = 150        # px: at most this much of the path from the start to a tip may run off the main root
MIN_START_PIECE = 10     # skeleton px: smaller pieces cannot hold a root start


def skeleton_of(mask):
    """1-px-wide centre lines of a boolean mask."""
    return skeletonize(mask)


def bridge_gaps(skeleton, max_distance=BRIDGE_DISTANCE):
    """Join each skeleton piece to the closest skeleton pixel above it, if that is within max_distance px.

    A root broken in two leaves its lower part as a separate piece. Its top point is joined with a straight
    line to the nearest pixel of another piece higher up, within 45 degrees of vertical plus some slack, so a
    piece is not joined to a neighbouring root beside it. Pieces are handled from the top down, so a chain of
    fragments is joined one after the other. Returns the new skeleton and the number of joins.
    """
    skeleton = skeleton.copy()
    joins = 0
    _, labels, stats, _ = cv2.connectedComponentsWithStats(skeleton.astype(np.uint8), connectivity=8)
    for i in np.argsort(stats[1:, cv2.CC_STAT_TOP]) + 1:
        r0 = stats[i, cv2.CC_STAT_TOP]
        top_cols = np.flatnonzero(labels[r0] == i)
        if not len(top_cols):  # its top pixel was taken over by an earlier join line
            continue
        c0 = int(top_cols[0])
        y0, x0 = max(r0 - max_distance, 0), max(c0 - max_distance, 0)
        window = skeleton[y0:r0, x0:c0 + max_distance + 1] & (labels[y0:r0, x0:c0 + max_distance + 1] != i)
        rr, cc = np.nonzero(window)
        if not len(rr):
            continue
        rr, cc = rr + y0, cc + x0
        d = np.hypot(rr - r0, cc - c0)
        ok = (d <= max_distance) & (np.abs(cc - c0) <= 1.5 * (r0 - rr))
        if not ok.any():
            continue
        j = np.argmin(np.where(ok, d, np.inf))
        line = np.zeros(skeleton.shape, np.uint8)
        cv2.line(line, (c0, int(r0)), (int(cc[j]), int(rr[j])), 1, 1)
        line = line.astype(bool)
        skeleton |= line
        target = labels[rr[j], cc[j]]
        labels[line] = target
        labels[labels == i] = target
        joins += 1
    return skeleton, joins


def _neighbour_count(skeleton):
    """Number of skeleton pixels in each 3x3 neighbourhood, the pixel itself included."""
    kernel = np.ones((3, 3), np.float32)
    return cv2.filter2D(skeleton.astype(np.uint8), -1, kernel, borderType=cv2.BORDER_CONSTANT)


def _end_direction(skeleton, r, c, steps=8):
    """Row direction in which the skeleton continues from an end point: -1 (up), +1 (down) or 0."""
    h, w = skeleton.shape
    prev, cur = None, (r, c)
    for _ in range(steps):
        nxt = None
        for dr, dc in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
            rr, cc = cur[0] + dr, cur[1] + dc
            if 0 <= rr < h and 0 <= cc < w and skeleton[rr, cc] and (rr, cc) != prev and (rr, cc) != (r, c):
                nxt = (rr, cc)
                break
        if nxt is None:
            break
        prev, cur = cur, nxt
    return int(np.sign(cur[0] - r))


def join_root_ends(skeleton, max_distance=END_JOIN_DISTANCE):
    """Join a root end that points down to a root end just below it that points up (a gap in one root).

    bridge_gaps only joins loose pieces. When the lower part of a broken root still hangs on to the rest
    through another root, the shortest path to its tip makes a detour up and down that other root. Joining the
    two facing ends (the lower one within max_distance px, in a downward cone) lets the path go straight across
    the gap. Each end is used once, closest pairs first. Returns the skeleton and the number of joins.
    """
    skeleton = skeleton.copy()
    ends_r, ends_c = np.nonzero(skeleton & (_neighbour_count(skeleton) == 2))
    if len(ends_r) < 2:
        return skeleton, 0
    direction = np.array([_end_direction(skeleton, r, c) for r, c in zip(ends_r, ends_c)])
    lower = np.flatnonzero(direction < 0)   # the root goes on upwards: the top of a lower part
    upper = np.flatnonzero(direction > 0)   # the root goes on downwards: the bottom of an upper part
    pairs = []
    for u in upper:
        dy = ends_r[lower] - ends_r[u]
        dx = np.abs(ends_c[lower] - ends_c[u])
        d = np.hypot(dy, dx)
        ok = (dy > 0) & (dx <= 1.5 * dy) & (d <= max_distance) & (d > 3)
        pairs += [(d[k], u, lower[k]) for k in np.flatnonzero(ok)]
    used, joins = set(), 0
    for _, u, low in sorted(pairs):
        if u in used or low in used:
            continue
        line = np.zeros(skeleton.shape, np.uint8)
        cv2.line(line, (int(ends_c[u]), int(ends_r[u])), (int(ends_c[low]), int(ends_r[low])), 1, 1)
        skeleton |= line.astype(bool)
        used.update((u, low))
        joins += 1
    return skeleton, joins


def pixel_graph(skeleton):
    """Sparse graph of the skeleton pixels: 8-neighbours connected, weight 1 (straight) or sqrt(2) (diagonal)."""
    rows, cols = np.nonzero(skeleton)
    index = -np.ones(skeleton.shape, np.int64)
    index[rows, cols] = np.arange(len(rows))
    h, w = skeleton.shape
    src, dst, weight = [], [], []
    for dr, dc in ((0, 1), (1, -1), (1, 0), (1, 1)):  # each neighbour pair once
        r2, c2 = rows + dr, cols + dc
        inside = (r2 >= 0) & (r2 < h) & (c2 >= 0) & (c2 < w)
        nb = np.full(len(rows), -1)
        nb[inside] = index[r2[inside], c2[inside]]
        has = nb >= 0
        src.append(np.flatnonzero(has))
        dst.append(nb[has])
        weight.append(np.full(has.sum(), np.hypot(dr, dc)))
    src, dst, weight = np.concatenate(src), np.concatenate(dst), np.concatenate(weight)
    n = len(rows)
    graph = coo_matrix((np.r_[weight, weight], (np.r_[src, dst], np.r_[dst, src])), shape=(n, n)).tocsr()
    return graph, np.column_stack([rows, cols])


def add_gap_edges(graph, coords, max_distance=GAP_DISTANCE, cost=GAP_COST):
    """Let every skeleton end jump to pixels of its own piece within max_distance px, at cost x the distance.

    Where a root is broken but its lower part still hangs on through a side root, the cheapest path would make
    a detour down the side root and back up. The jump costs 3x its length, so it is only taken when the detour
    is more than 3x longer. The root length counts the jump at its real distance.
    """
    ends = np.flatnonzero(np.diff(graph.indptr) == 1)
    if not len(ends) or not max_distance:
        return graph
    _, piece = connected_components(graph, directed=False)
    a, b = [], []
    for e, near in zip(ends, cKDTree(coords).query_ball_point(coords[ends], max_distance)):
        near = np.asarray(near)
        d = np.hypot(*(coords[near] - coords[e]).T)
        near = near[(d > 3) & (piece[near] == piece[e])]
        a.append(np.full(len(near), e))
        b.append(near)
    a, b = np.concatenate(a), np.concatenate(b)
    if not len(a):
        return graph
    pairs = np.unique(np.column_stack([np.minimum(a, b), np.maximum(a, b)]), axis=0)
    a, b = pairs[:, 0], pairs[:, 1]
    weight = cost * np.hypot(*(coords[a] - coords[b]).T)
    n = len(coords)
    return (graph + coo_matrix((np.r_[weight, weight], (np.r_[a, b], np.r_[b, a])), shape=(n, n)).tocsr()).tocsr()


def _sum_to_start(values, pred):
    """Sum of `values` over every pixel's path back to its start, along Dijkstra's predecessors."""
    n = len(values)
    total = np.r_[values, 0.0]
    parent = np.r_[np.where(pred >= 0, pred, n), n]   # n: a dummy node above every start
    while (parent != n).any():                         # pointer jumping: about log2(longest path) rounds
        total = total + total[parent]
        parent = parent[parent]
    return total[:n]


def race(graph, coords, starts):
    """Multi-source Dijkstra from the starts: per pixel the real path length to its start, its plant and its
    predecessor. Plant -1 means not connected to any start."""
    index = {tuple(p): i for i, p in enumerate(coords)}
    sources = [index[s] for s in starts if s is not None]
    plant_of_source = dict(zip(sources, [k for k, s in enumerate(starts) if s is not None]))
    n = len(coords)
    if not sources:
        return np.full(n, np.inf), np.full(n, -1), np.full(n, -9999)
    cost, pred, source = dijkstra(graph, directed=False, indices=sources, min_only=True, return_predecessors=True)
    reached = np.isfinite(cost)
    plant = np.full(n, -1)
    plant[reached] = [plant_of_source[s] for s in source[reached]]
    step = np.zeros(n)
    has = pred >= 0
    step[has] = np.hypot(*(coords[has] - coords[pred[has]]).T)
    return np.where(reached, _sum_to_start(step, pred), np.inf), plant, pred


def find_seedlings(start_mask, min_area=MIN_START_AREA, zone_end=START_ZONE_END):
    """Seedlings from the model's start mask: one per disc, specks and discs low on the plate dropped.

    Returns dicts with the disc's centre (row, col), left to right.
    """
    n, _, stats, centroids = cv2.connectedComponentsWithStats(start_mask.astype(np.uint8), connectivity=8)
    seedlings = []
    for i in range(1, n):
        col, row = centroids[i]
        if stats[i, cv2.CC_STAT_AREA] >= min_area and row <= zone_end * start_mask.shape[0]:
            seedlings.append({"centre": (float(row), float(col))})
    return sorted(seedlings, key=lambda s: s["centre"][1])


def root_starts(skeleton, seedlings, reach=START_REACH, min_piece=MIN_START_PIECE):
    """Where each seedling's root starts: on the largest skeleton piece near its disc, the pixel closest to the centre.

    The largest piece, not simply the closest pixel: a small loose piece next to the root (a bit of hypocotyl or
    a lateral root) can lie closer to the centre than the primary root itself. Pieces under min_piece px are
    specks. Returns one (row, col) per seedling, or None when no piece comes within reach px of the centre.
    """
    _, labels, stats, _ = cv2.connectedComponentsWithStats(skeleton.astype(np.uint8), connectivity=8)
    rows, cols = np.nonzero(skeleton & (stats[labels, cv2.CC_STAT_AREA] >= min_piece))
    piece = labels[rows, cols]
    starts, gaps = [], []
    for s in seedlings:
        d = np.hypot(rows - s["centre"][0], cols - s["centre"][1])
        near = d <= reach
        if not near.any():
            starts.append(None)
            gaps.append(np.inf)
            continue
        best = max(np.unique(piece[near]), key=lambda i: stats[i, cv2.CC_STAT_AREA])
        k = int(np.argmin(np.where(near & (piece == best), d, np.inf)))
        starts.append((int(rows[k]), int(cols[k])))
        gaps.append(d[k])
    # Two discs can find the same pixel; it is the start of the nearer one.
    for i in range(len(starts)):
        for j in range(i + 1, len(starts)):
            if starts[i] is not None and starts[i] == starts[j]:
                starts[j if gaps[j] > gaps[i] else i] = None
    return starts


def unclaimed_root_tops(skeleton, starts, min_px=ORPHAN_MIN_PX, zone_end=START_ZONE_END, clearance=ORPHAN_CLEARANCE):
    """Tops of long skeleton pieces that hold no start: seedlings whose start disc the model missed.

    A piece counts if it has at least min_px pixels, its top lies above zone_end of the plate height (primary
    roots start near the seeds) and at least `clearance` px to the side of every other start, so a lateral root
    the mask has cut off from its primary root does not become a seedling.
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats(skeleton.astype(np.uint8), connectivity=8)
    taken = {labels[s] for s in starts if s is not None}
    cols_taken = [s[1] for s in starts if s is not None]
    tops = []
    for i in np.argsort(stats[1:, cv2.CC_STAT_TOP]) + 1:
        top = int(stats[i, cv2.CC_STAT_TOP])
        if i in taken or stats[i, cv2.CC_STAT_AREA] < min_px or top > zone_end * skeleton.shape[0]:
            continue
        col = int(np.flatnonzero(labels[top] == i)[0])
        if all(abs(col - c) >= clearance for c in cols_taken):
            tops.append((top, col))
            cols_taken.append(col)
    return tops


def trace_primary_roots(skeleton, starts, main_mask=None, off_main_px=None):
    """Primary root per start: length (px), start, tip and the path (array of (row, col)) from start to tip.

    The tip is the seedling's skeleton pixel farthest along the skeleton, not above the start. With main_mask
    (the predicted main root, slightly grown), a pixel can only be the tip if at most off_main_px of the path to
    it runs off the main root. A lateral root that grows longer than the primary root is then not taken for it,
    while short gaps in the main-root mask, or a mask that stops a little before the real tip, do no harm.
    """
    off_main_px = OFF_MAIN_PX if off_main_px is None else off_main_px
    graph, coords = pixel_graph(skeleton)
    graph = add_gap_edges(graph, coords)
    dist, plant, pred = race(graph, coords, starts)
    off_main = None
    if main_mask is not None and len(coords):
        step = np.zeros(len(coords))
        has = pred >= 0
        step[has] = np.hypot(*(coords[has] - coords[pred[has]]).T)
        off_main = _sum_to_start(step * ~main_mask[coords[:, 0], coords[:, 1]], pred)
    results = []
    for k, start in enumerate(starts):
        mine = np.flatnonzero(plant == k)
        if start is None or not len(mine):
            results.append({"length": 0.0, "start": start, "tip": None, "path": np.empty((0, 2), int)})
            continue
        lower = mine[coords[mine, 0] >= start[0]]  # roots grow down: the tip is not above the start
        mine = lower if len(lower) else mine
        if off_main is not None and (off_main[mine] <= off_main_px).any():
            mine = mine[off_main[mine] <= off_main_px]
        tip = mine[np.argmax(dist[mine])]
        path, node = [], tip
        while node >= 0:
            path.append(node)
            node = pred[node]
        results.append({"length": float(dist[tip]), "start": start, "tip": tuple(int(v) for v in coords[tip]),
                        "path": coords[path[::-1]]})
    return results


def measure_seedlings(root_mask, start_mask, main_mask=None):
    """Steps 1-3 on the masks of one plate: a list with one dict per seedling (its primary root), and the skeleton.

    The roots are traced on root_mask. With main_mask, a primary root can only end on the main root.
    """
    if main_mask is not None:
        size = 2 * MAIN_TIP_GROW + 1
        main_mask = cv2.dilate(main_mask.astype(np.uint8), np.ones((size, size), np.uint8)).astype(bool)
    skeleton, _ = bridge_gaps(skeleton_of(root_mask))
    skeleton, _ = join_root_ends(skeleton)
    seedlings = find_seedlings(start_mask)
    starts = root_starts(skeleton, seedlings)
    extra = unclaimed_root_tops(skeleton, starts)
    seedlings += [{"centre": top, "unclaimed": True} for top in extra]
    starts += extra
    for s, root in zip(seedlings, trace_primary_roots(skeleton, starts, main_mask)):
        s.update(root)
    seedlings.sort(key=lambda s: (s["start"] or s["centre"])[1])
    return seedlings, skeleton
