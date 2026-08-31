import numpy as np
import matplotlib.pyplot as plt
from engine import init_grid, step
from constants import OPPOSITE

def main():
    # Simulation Parameters
    nx = 400
    ny = 100
    u_in = 0.12
    Re = 250.0
    
    # Cylinder Obstacle
    cx, cy, r = 80, 50, 12
    y, x = np.ogrid[:ny, :nx]
    obstacle = (x - cx)**2 + (y - cy)**2 <= r**2
    
    # Relaxation Rates for D2Q9 MRT
    D = 2 * r
    nu = u_in * D / Re
    tau = 3.0 * nu + 0.5
    omega = 1.0 / tau
    
    # S vector (s0 to s8)
    # s7 and s8 relate to kinematic viscosity
    s_nu = omega
    # Using standard relaxation parameters (e.g., Lallemand and Luo, 2000)
    relaxation_rates = [0.0, 1.19, 1.4, 0.0, 1.2, 0.0, 1.2, s_nu, s_nu]
    
    # Initialize Grid
    f_in, f_out, rho, u = init_grid(nx, ny)
    
    # Boundary Condition Callback
    def apply_bcs(f_curr):
        # Bounce-Back (Obstacle)
        # Store pre-bounce distributions on the obstacle
        f_obs = f_curr[:, obstacle].copy()
        for i in range(9):
            f_curr[OPPOSITE[i], obstacle] = f_obs[i]
            
        # Zou-He Inlet (Left Wall, x=0)
        rho_in = 1.0
        # Right-pointing unknown distributions (1: E, 5: NE, 8: SE)
        # Assuming f_curr shape is (9, ny, nx)
        f_curr[1, :, 0] = f_curr[3, :, 0] + (2.0/3.0) * rho_in * u_in
        f_curr[5, :, 0] = f_curr[7, :, 0] - 0.5 * (f_curr[2, :, 0] - f_curr[4, :, 0]) + (1.0/6.0) * rho_in * u_in
        f_curr[8, :, 0] = f_curr[6, :, 0] + 0.5 * (f_curr[2, :, 0] - f_curr[4, :, 0]) + (1.0/6.0) * rho_in * u_in
        
        # Outflow (Right Wall, x=-1)
        # ∂f/∂x = 0
        f_curr[:, :, -1] = f_curr[:, :, -2]

    # Visualization Setup
    plt.ion()
    fig, ax = plt.subplots(figsize=(10, 4))
    vel_mag = np.sqrt(u[0]**2 + u[1]**2)
    # Mask the obstacle for visualization
    vel_mag[obstacle] = 0
    img = ax.imshow(vel_mag, cmap='jet', vmin=0, vmax=0.15, origin='lower')
    ax.add_patch(plt.Circle((cx, cy), r, color='black'))
    plt.title("D2Q9 MRT LBM - Velocity Magnitude")
    plt.colorbar(img)

    # Main Simulation Loop
    max_iters = 5000
    for it in range(max_iters):
        # Execute one time-step
        step(f_in, f_out, rho, u, relaxation_rates, bc_callback=apply_bcs)
        
        # Swap pointers for the next time-step
        f_in, f_out = f_out, f_in
        
        # Visualization every 50 iterations
        if it % 50 == 0:
            vel_mag = np.sqrt(u[0]**2 + u[1]**2)
            vel_mag[obstacle] = 0
            img.set_data(vel_mag)
            plt.title(f"D2Q9 MRT LBM - Velocity Magnitude (Iter: {it})")
            plt.pause(0.01)

    plt.ioff()
    plt.show()

if __name__ == '__main__':
    main()
