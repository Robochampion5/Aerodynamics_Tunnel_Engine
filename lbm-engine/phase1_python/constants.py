import numpy as np

# 9 discrete velocity vectors (cx, cy)
# Ordering: 0:Center, 1:E, 2:N, 3:W, 4:S, 5:NE, 6:NW, 7:SW, 8:SE
C_X = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], dtype=np.int32)
C_Y = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1], dtype=np.int32)
C_X.flags.writeable = False
C_Y.flags.writeable = False

# 9 lattice weights
W = np.array([4./9., 1./9., 1./9., 1./9., 1./9., 1./36., 1./36., 1./36., 1./36.], dtype=np.float64)
W.flags.writeable = False

# Opposite directional indices for bounce-back
OPPOSITE = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6], dtype=np.int32)
OPPOSITE.flags.writeable = False

# Transformation matrix M mapping the discrete velocity space to the moment space for MRT
M = np.array([
    [ 1,  1,  1,  1,  1,  1,  1,  1,  1],
    [-4, -1, -1, -1, -1,  2,  2,  2,  2],
    [ 4, -2, -2, -2, -2,  1,  1,  1,  1],
    [ 0,  1,  0, -1,  0,  1, -1, -1,  1],
    [ 0, -2,  0,  2,  0,  1, -1, -1,  1],
    [ 0,  0,  1,  0, -1,  1,  1, -1, -1],
    [ 0,  0, -2,  0,  2,  1,  1, -1, -1],
    [ 0,  1, -1,  1, -1,  0,  0,  0,  0],
    [ 0,  0,  0,  0,  0,  1, -1,  1, -1]
], dtype=np.float64)
M.flags.writeable = False

# Inverse of transformation matrix M
M_INV = np.linalg.inv(M)
M_INV.flags.writeable = False
