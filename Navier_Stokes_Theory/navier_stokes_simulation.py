"""
Navier-Stokes Equation Simulation
==================================
This script simulates the 2D incompressible Navier-Stokes equations using
the finite difference method with a projection method for pressure.

The simulation demonstrates fluid flow behavior including:
- Lid-driven cavity flow
- Vortex formation
- Viscous diffusion
- Pressure-velocity coupling
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.colors import Normalize
import time

class NavierStokesSolver:
    """
    2D Incompressible Navier-Stokes Solver using Finite Difference Method
    """

    def __init__(self, nx, ny, lx, ly, Re, dt):
        """
        Initialize the solver.

        Parameters:
        -----------
        nx, ny : int
            Number of grid points in x and y directions
        lx, ly : float
            Domain size in x and y directions
        Re : float
            Reynolds number
        dt : float
            Time step size
        """
        self.nx = nx
        self.ny = ny
        self.lx = lx
        self.ly = ly
        self.Re = Re
        self.dt = dt

        # Grid spacing
        self.dx = lx / (nx - 1)
        self.dy = ly / (ny - 1)

        # Kinematic viscosity
        self.nu = 1.0 / Re

        # Initialize fields
        self.u = np.zeros((ny, nx))  # x-velocity
        self.v = np.zeros((ny, nx))  # y-velocity
        self.p = np.zeros((ny, nx))  # pressure

        # Temporary arrays for intermediate calculations
        self.u_temp = np.zeros_like(self.u)
        self.v_temp = np.zeros_like(self.v)

        # Grid coordinates
        self.x = np.linspace(0, lx, nx)
        self.y = np.linspace(0, ly, ny)
        self.X, self.Y = np.meshgrid(self.x, self.y)

    def apply_boundary_conditions(self, u, v):
        """
        Apply boundary conditions (lid-driven cavity).
        Top wall moves with unit velocity, other walls are stationary.
        """
        # Bottom wall (no-slip)
        u[0, :] = 0
        v[0, :] = 0

        # Top wall (moving lid)
        u[-1, :] = 1.0  # Lid velocity
        v[-1, :] = 0

        # Left wall (no-slip)
        u[:, 0] = 0
        v[:, 0] = 0

        # Right wall (no-slip)
        u[:, -1] = 0
        v[:, -1] = 0

    def compute_intermediate_velocity(self):
        """
        Compute intermediate velocity without pressure correction.
        Uses explicit time stepping for convection and diffusion terms.
        """
        u, v = self.u, self.v
        u_temp, v_temp = self.u_temp, self.v_temp
        dx, dy, dt, nu = self.dx, self.dy, self.dt, self.nu

        # Interior points only
        for i in range(1, self.ny - 1):
            for j in range(1, self.nx - 1):
                # Convective terms (upwind scheme for stability)
                dudx = (u[i, j] - u[i, j-1]) / dx if u[i, j] > 0 else (u[i, j+1] - u[i, j]) / dx
                dudy = (u[i, j] - u[i-1, j]) / dy if v[i, j] > 0 else (u[i+1, j] - u[i, j]) / dy

                dvdx = (v[i, j] - v[i, j-1]) / dx if u[i, j] > 0 else (v[i, j+1] - v[i, j]) / dx
                dvdy = (v[i, j] - v[i-1, j]) / dy if v[i, j] > 0 else (v[i+1, j] - v[i, j]) / dy

                convection_u = u[i, j] * dudx + v[i, j] * dudy
                convection_v = u[i, j] * dvdx + v[i, j] * dvdy

                # Diffusion terms (Laplacian)
                diffusion_u = nu * ((u[i, j+1] - 2*u[i, j] + u[i, j-1]) / dx**2 +
                                   (u[i+1, j] - 2*u[i, j] + u[i-1, j]) / dy**2)

                diffusion_v = nu * ((v[i, j+1] - 2*v[i, j] + v[i, j-1]) / dx**2 +
                                   (v[i+1, j] - 2*v[i, j] + v[i-1, j]) / dy**2)

                # Update intermediate velocity
                u_temp[i, j] = u[i, j] + dt * (-convection_u + diffusion_u)
                v_temp[i, j] = v[i, j] + dt * (-convection_v + diffusion_v)

        self.apply_boundary_conditions(u_temp, v_temp)

    def solve_pressure_poisson(self, max_iter=50, tol=1e-4):
        """
        Solve Poisson equation for pressure using Gauss-Seidel iteration.
        This enforces the incompressibility constraint (div(u) = 0).
        """
        dx, dy, dt = self.dx, self.dy, self.dt
        u_temp, v_temp = self.u_temp, self.v_temp
        p = self.p

        # Pressure boundary conditions (Neumann - zero gradient)
        p[:, 0] = p[:, 1]
        p[:, -1] = p[:, -2]
        p[0, :] = p[1, :]
        p[-1, :] = p[-2, :]

        for iteration in range(max_iter):
            p_old = p.copy()

            for i in range(1, self.ny - 1):
                for j in range(1, self.nx - 1):
                    # Divergence of intermediate velocity
                    div = ((u_temp[i, j+1] - u_temp[i, j-1]) / (2*dx) +
                          (v_temp[i+1, j] - v_temp[i-1, j]) / (2*dy))

                    # Pressure Poisson equation
                    p[i, j] = ((p[i, j+1] + p[i, j-1]) * dy**2 +
                              (p[i+1, j] + p[i-1, j]) * dx**2 -
                              div * dx**2 * dy**2 / dt) / (2 * (dx**2 + dy**2))

            # Update boundary conditions
            p[:, 0] = p[:, 1]
            p[:, -1] = p[:, -2]
            p[0, :] = p[1, :]
            p[-1, :] = p[-2, :]

            # Check convergence
            if np.max(np.abs(p - p_old)) < tol:
                break

    def correct_velocity(self):
        """
        Correct velocity field using pressure gradient to enforce incompressibility.
        """
        dx, dy, dt = self.dx, self.dy, self.dt
        p = self.p

        for i in range(1, self.ny - 1):
            for j in range(1, self.nx - 1):
                # Pressure gradient
                dpdx = (p[i, j+1] - p[i, j-1]) / (2 * dx)
                dpdy = (p[i+1, j] - p[i-1, j]) / (2 * dy)

                # Velocity correction
                self.u[i, j] = self.u_temp[i, j] - dt * dpdx
                self.v[i, j] = self.v_temp[i, j] - dt * dpdy

        self.apply_boundary_conditions(self.u, self.v)

    def step(self):
        """
        Perform one time step using the projection method.
        """
        # 1. Compute intermediate velocity (without pressure)
        self.compute_intermediate_velocity()

        # 2. Solve pressure Poisson equation
        self.solve_pressure_poisson()

        # 3. Correct velocity using pressure
        self.correct_velocity()

    def compute_vorticity(self):
        """
        Compute vorticity (curl of velocity field).
        Vorticity = dv/dx - du/dy
        """
        vorticity = np.zeros_like(self.u)

        for i in range(1, self.ny - 1):
            for j in range(1, self.nx - 1):
                dvdx = (self.v[i, j+1] - self.v[i, j-1]) / (2 * self.dx)
                dudy = (self.u[i+1, j] - self.u[i-1, j]) / (2 * self.dy)
                vorticity[i, j] = dvdx - dudy

        return vorticity

    def compute_speed(self):
        """
        Compute velocity magnitude.
        """
        return np.sqrt(self.u**2 + self.v**2)


def run_simulation(nx=50, ny=50, Re=100, total_time=10.0, dt=0.001,
                   plot_interval=50, save_animation=False):
    """
    Run the Navier-Stokes simulation with visualization.

    Parameters:
    -----------
    nx, ny : int
        Grid resolution
    Re : float
        Reynolds number
    total_time : float
        Total simulation time
    dt : float
        Time step
    plot_interval : int
        Update plot every N steps
    save_animation : bool
        Save animation to file
    """
    print("=" * 60)
    print("2D Navier-Stokes Simulation - Lid-Driven Cavity")
    print("=" * 60)
    print(f"Grid size: {nx} x {ny}")
    print(f"Reynolds number: {Re}")
    print(f"Time step: {dt}")
    print(f"Total time: {total_time}")
    print("=" * 60)

    # Initialize solver
    solver = NavierStokesSolver(nx=nx, ny=ny, lx=1.0, ly=1.0, Re=Re, dt=dt)

    # Setup figure
    fig, axes = plt.subplots(2, 2, figsize=(12, 11))
    fig.suptitle('Navier-Stokes Simulation: Lid-Driven Cavity', fontsize=14, fontweight='bold')

    # Initialize plots
    vorticity = solver.compute_vorticity()
    speed = solver.compute_speed()

    # Vorticity plot
    im1 = axes[0, 0].contourf(solver.X, solver.Y, vorticity, levels=20, cmap='RdBu_r')
    axes[0, 0].set_title('Vorticity Field')
    axes[0, 0].set_xlabel('x')
    axes[0, 0].set_ylabel('y')
    plt.colorbar(im1, ax=axes[0, 0])

    # Speed plot
    im2 = axes[0, 1].contourf(solver.X, solver.Y, speed, levels=20, cmap='viridis')
    axes[0, 1].set_title('Velocity Magnitude')
    axes[0, 1].set_xlabel('x')
    axes[0, 1].set_ylabel('y')
    plt.colorbar(im2, ax=axes[0, 1])

    # Velocity vectors
    skip = max(1, nx // 20)
    quiver = axes[1, 0].quiver(solver.X[::skip, ::skip], solver.Y[::skip, ::skip],
                               solver.u[::skip, ::skip], solver.v[::skip, ::skip])
    axes[1, 0].set_title('Velocity Vectors')
    axes[1, 0].set_xlabel('x')
    axes[1, 0].set_ylabel('y')
    axes[1, 0].set_aspect('equal')

    # Pressure plot
    im4 = axes[1, 1].contourf(solver.X, solver.Y, solver.p, levels=20, cmap='coolwarm')
    axes[1, 1].set_title('Pressure Field')
    axes[1, 1].set_xlabel('x')
    axes[1, 1].set_ylabel('y')
    plt.colorbar(im4, ax=axes[1, 1])

    time_text = fig.text(0.5, 0.02, '', ha='center', fontsize=10)

    # Simulation loop
    num_steps = int(total_time / dt)
    frames = []

    def update(frame):
        # Perform multiple steps between updates
        for _ in range(plot_interval):
            solver.step()

        current_time = frame * plot_interval * dt

        # Compute fields
        vorticity = solver.compute_vorticity()
        speed = solver.compute_speed()

        # Update plots
        axes[0, 0].clear()
        axes[0, 1].clear()
        axes[1, 0].clear()
        axes[1, 1].clear()

        # Vorticity
        im1 = axes[0, 0].contourf(solver.X, solver.Y, vorticity, levels=20, cmap='RdBu_r')
        axes[0, 0].set_title('Vorticity Field')
        axes[0, 0].set_xlabel('x')
        axes[0, 0].set_ylabel('y')

        # Speed
        im2 = axes[0, 1].contourf(solver.X, solver.Y, speed, levels=20, cmap='viridis')
        axes[0, 1].set_title('Velocity Magnitude')
        axes[0, 1].set_xlabel('x')
        axes[0, 1].set_ylabel('y')

        # Vectors
        axes[1, 0].quiver(solver.X[::skip, ::skip], solver.Y[::skip, ::skip],
                         solver.u[::skip, ::skip], solver.v[::skip, ::skip])
        axes[1, 0].set_title('Velocity Vectors')
        axes[1, 0].set_xlabel('x')
        axes[1, 0].set_ylabel('y')
        axes[1, 0].set_aspect('equal')

        # Pressure
        im4 = axes[1, 1].contourf(solver.X, solver.Y, solver.p, levels=20, cmap='coolwarm')
        axes[1, 1].set_title('Pressure Field')
        axes[1, 1].set_xlabel('x')
        axes[1, 1].set_ylabel('y')

        time_text.set_text(f'Time: {current_time:.3f} s | Reynolds Number: {Re} | Step: {frame * plot_interval}')

        return []

    # Create animation
    num_frames = num_steps // plot_interval
    anim = animation.FuncAnimation(fig, update, frames=num_frames,
                                  interval=50, blit=True, repeat=False)

    if save_animation:
        print("\nSaving animation (this may take a while)...")
        anim.save('navier_stokes_simulation.mp4', writer='ffmpeg', fps=20, dpi=100)
        print("Animation saved as 'navier_stokes_simulation.mp4'")

    plt.tight_layout()
    plt.show()

    print("\nSimulation complete!")
    print(f"Final time: {total_time} s")
    print(f"Total steps: {num_steps}")


def run_quick_demo():
    """
    Run a quick demonstration with lower resolution for testing.
    """
    print("\nRunning quick demonstration...")
    run_simulation(nx=40, ny=40, Re=100, total_time=5.0, dt=0.005,
                   plot_interval=20, save_animation=False)


def run_high_reynolds():
    """
    Run simulation with higher Reynolds number (more turbulent).
    """
    print("\nRunning high Reynolds number simulation (turbulent flow)...")
    run_simulation(nx=60, ny=60, Re=1000, total_time=10.0, dt=0.0005,
                   plot_interval=50, save_animation=False)


if __name__ == "__main__":
    print("\nNavier-Stokes Equation Simulator")
    print("=" * 60)
    print("\nThis simulation solves the 2D incompressible Navier-Stokes")
    print("equations for a lid-driven cavity flow.")
    print("\nThe top wall moves with constant velocity, creating")
    print("a primary vortex and secondary corner vortices.")
    print("\nChoose simulation mode:")
    print("1. Quick demo (low resolution, fast)")
    print("2. Standard simulation (moderate resolution)")
    print("3. High Reynolds number (turbulent, slower)")
    print("=" * 60)

    choice = input("\nEnter choice (1-3, or press Enter for quick demo): ").strip()

    if choice == "2":
        run_simulation(nx=50, ny=50, Re=100, total_time=10.0, dt=0.001,
                      plot_interval=50, save_animation=False)
    elif choice == "3":
        run_high_reynolds()
    else:
        run_quick_demo()
