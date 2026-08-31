import numpy as np
from constants import C_X, C_Y, W, M, M_INV

def init_grid(nx, ny):
    rho = np.ones((ny, nx), dtype=np.float64)
    u = np.zeros((2, ny, nx), dtype=np.float64)
    
    # Initialize with a slight velocity perturbation
    u[0] += 0.01 * (np.random.rand(ny, nx) - 0.5)
    u[1] += 0.01 * (np.random.rand(ny, nx) - 0.5)
    
    f_in = np.empty((9, ny, nx), dtype=np.float64)
    f_out = np.empty((9, ny, nx), dtype=np.float64)
    
    get_equilibrium(rho, u, f_in)
    f_out[:] = f_in
    
    return f_in, f_out, rho, u

def update_macroscopic(f, rho, u):
    np.sum(f, axis=0, out=rho)
    
    # Calculate velocities via direct index summation (Branchless)
    u[0] = (f[1] + f[5] + f[8]) - (f[3] + f[6] + f[7])
    u[1] = (f[2] + f[5] + f[6]) - (f[4] + f[7] + f[8])
    
    u[0] /= rho
    u[1] /= rho

def get_equilibrium(rho, u, feq):
    usqr = u[0]**2 + u[1]**2
    for i in range(9):
        cu = C_X[i] * u[0] + C_Y[i] * u[1]
        feq[i] = W[i] * rho * (1.0 + 3.0*cu + 4.5*cu**2 - 1.5*usqr)

def step(f_in, f_out, rho, u, relaxation_rates, bc_callback=None, _cache={}):
    shape = f_in.shape
    if _cache.get('shape') != shape:
        _cache['shape'] = shape
        _cache['feq'] = np.empty_like(f_in)
        _cache['m'] = np.empty_like(f_in)
        _cache['meq'] = np.empty_like(f_in)
        _cache['S'] = np.array(relaxation_rates, dtype=np.float64).reshape(9, 1)

    feq = _cache['feq']
    m = _cache['m']
    meq = _cache['meq']
    S = _cache['S']

    # Streaming: Use np.roll on f_in to stream populations into f_out
    for i in range(9):
        f_out[i] = np.roll(f_in[i], shift=(C_Y[i], C_X[i]), axis=(0, 1))

    # Apply Boundary Conditions
    if bc_callback is not None:
        bc_callback(f_out)

    # Update macroscopic density and velocity from f_out
    update_macroscopic(f_out, rho, u)

    # Calculate equilibrium distribution in-place
    get_equilibrium(rho, u, feq)

    # MRT Collision
    f_out_flat = f_out.reshape(9, -1)
    feq_flat = feq.reshape(9, -1)
    m_flat = m.reshape(9, -1)
    meq_flat = meq.reshape(9, -1)

    # Transform f_out into moment space (m = M x f_out)
    np.matmul(M, f_out_flat, out=m_flat)
    
    # Calculate equilibrium moments (m_eq = M x f_eq)
    np.matmul(M, feq_flat, out=meq_flat)

    # Apply diagonal relaxation matrix S (m = m - S x (m - m_eq))
    np.subtract(m_flat, meq_flat, out=meq_flat)  # meq_flat now holds (m - m_eq)
    np.multiply(meq_flat, S, out=meq_flat)       # meq_flat now holds S * (m - m_eq)
    np.subtract(m_flat, meq_flat, out=m_flat)    # m_flat now holds m - S * (m - m_eq)

    # Transform back to velocity space (f_out = M^-1 x m)
    np.matmul(M_INV, m_flat, out=f_out_flat)
