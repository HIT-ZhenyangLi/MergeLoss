HIGH_THRESHOLD = 0.95   # values >= this are clamped to 1.0
LOW_THRESHOLD = 0.03    # values <= this are clamped to 0.0

# Topology patch size (square side length)
PATCH_SIZE = 64

# Merge loss hyper-parameters
MERGE_ALPHA = 0.005     # weight of topological loss term
EPS = 1e-6              # numerical stability epsilon
