#!/usr/bin/env python3
"""kdtree_impl - K-d tree: nearest neighbor, range query, k-NN."""
import sys, argparse, math, random, heapq, json

class KDNode:
    def __init__(self, point, left=None, right=None, axis=0):
        self.point = point; self.left = left; self.right = right; self.axis = axis

def build_kdtree(points, depth=0):
    if not points: return None
    k = len(points[0]); axis = depth % k
    points.sort(key=lambda p: p[axis])
    mid = len(points) // 2
    return KDNode(points[mid], build_kdtree(points[:mid], depth+1), build_kdtree(points[mid+1:], depth+1), axis)

def nearest(node, target, best=None, best_dist=float("inf")):
    if node is None: return best, best_dist
    d = math.sqrt(sum((a-b)**2 for a,b in zip(node.point, target)))
    if d < best_dist: best, best_dist = node.point, d
    axis = node.axis; diff = target[axis] - node.point[axis]
    close, away = (node.left, node.right) if diff <= 0 else (node.right, node.left)
    best, best_dist = nearest(close, target, best, best_dist)
    if abs(diff) < best_dist:
        best, best_dist = nearest(away, target, best, best_dist)
    return best, best_dist

def knn(node, target, k, heap=None):
    if heap is None: heap = []
    if node is None: return heap
    d = math.sqrt(sum((a-b)**2 for a,b in zip(node.point, target)))
    if len(heap) < k: heapq.heappush(heap, (-d, node.point))
    elif d < -heap[0][0]: heapq.heapreplace(heap, (-d, node.point))
    axis = node.axis; diff = target[axis] - node.point[axis]
    close, away = (node.left, node.right) if diff <= 0 else (node.right, node.left)
    knn(close, target, k, heap)
    if len(heap) < k or abs(diff) < -heap[0][0]:
        knn(away, target, k, heap)
    return heap

def range_query(node, lo, hi, results=None):
    if results is None: results = []
    if node is None: return results
    if all(lo[i] <= node.point[i] <= hi[i] for i in range(len(lo))):
        results.append(node.point)
    axis = node.axis
    if lo[axis] <= node.point[axis]: range_query(node.left, lo, hi, results)
    if hi[axis] >= node.point[axis]: range_query(node.right, lo, hi, results)
    return results

def main():
    p = argparse.ArgumentParser(description="K-d tree")
    p.add_argument("--demo", action="store_true")
    args = p.parse_args()
    if args.demo:
        random.seed(42)
        points = [(random.uniform(0,100), random.uniform(0,100)) for _ in range(10000)]
        tree = build_kdtree(list(points))
        target = (50, 50)
        nn, d = nearest(tree, target)
        print(f"Nearest to {target}: {nn} dist={d:.4f}")
        neighbors = knn(tree, target, 5)
        print(f"5-NN: {sorted([(-d,tuple(p)) for d,p in neighbors])}")
        in_range = range_query(tree, (40,40), (60,60))
        print(f"Points in [40-60, 40-60]: {len(in_range)}")
        brute_nn = min(points, key=lambda p: math.sqrt(sum((a-b)**2 for a,b in zip(p, target))))
        print(f"Brute-force NN: {brute_nn} (match: {nn == brute_nn})")
    else: p.print_help()
if __name__ == "__main__": main()
