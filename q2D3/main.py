import torch
import matplotlib.pyplot as plt
from standard import *
import solver
import render
from math import floor,ceil
from itertools import combinations
from math import sqrt
import numpy as np
torch.set_default_dtype(torch.float64)


phi = (sqrt(5)+1)/2
#mu_0 = 4 * torch.pi * 1e-7
mu_0 = 1
#vacumm_permitivity = 8.854187817e-12
vacumm_permitivity = 1
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

#width, height = 63,63
width, height = 512,512
#width, height = 128,127
Dt = 0.5
render_Dt = 10
Dx = 0.5
volume_element = Dx ** 2  # 2D area element
electric_permitivity = 1.0*vacumm_permitivity
magnetic_permeability = 1.0*mu_0
k = 1 / (4 * torch.pi * vacumm_permitivity)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
planck = 1
reduced_planck = planck / (2 * torch.pi)

grid = torch.stack(solver.invert_inputs((width, height), device), dim=-1)
grid_mag = torch.norm(grid)
grid_sum = torch.sum(grid[:,:,0])
elementary_charge = 10
nucleon_mass = 1e5
cooling_factor = (1-Dt*0.01)

def get_k_grid(w, h, device):
    # Generates frequencies for a 2D grid
    kx = torch.fft.fftfreq(w, d=Dx).to(device) * 2 * torch.pi
    ky = torch.fft.fftfreq(h, d=Dx).to(device) * 2 * torch.pi
    kx_g, ky_g = torch.meshgrid(kx, ky, indexing='ij')
    return kx_g**2 + ky_g**2

grid_mag_squared = get_k_grid(width, height, device)

def create_gaussian_charge(shape, center, sigma):
    """Creates a smooth Gaussian charge distribution to prevent FFT grid artifacts."""
    W, H = shape
    y, x = torch.meshgrid(torch.arange(W), torch.arange(H), indexing='ij')
    
    # Calculate squared distance from the center
    dist_sq = (x - center[0])**2 + (y - center[1])**2
    
    # Create Gaussian
    gaussian = torch.exp(-dist_sq / (2 * sigma**2))
    
    # Normalize and scale by total charge
    return (gaussian / gaussian.sum())

def mean_position(tensor):
        # Calculate the mean position of the particle based on |psi|^2
        prob_density = torch.sum(torch.abs(tensor)**2, dim=0) if tensor.dim() == 3 else torch.abs(tensor)**2
        total_prob = torch.sum(prob_density) + 1e-8  # Avoid division by zero
        
        # Create coordinate grids
        x, y = torch.meshgrid(torch.arange(width), torch.arange(height), indexing='ij')
        
        # Calculate mean positionRR
        mean_x = torch.sum(x.to(device) * prob_density) / total_prob
        mean_y = torch.sum(y.to(device) * prob_density) / total_prob
        
        return (mean_x.item(), mean_y.item())



cooling_factor = (1-Dt*0.1)
class particle:
    def __init__(self, charge, mass, position=None, uncertainty=1.0):
        # FORCE complex64 - complex32 is too unstable for FFTs
        if position is None:
            self.psi = torch.zeros((2, width, height), dtype=torch.complex128, device=device)
        else:
            p = create_gaussian_charge((width, height), position, uncertainty).to(device)
            self.psi = torch.stack([p, p], dim=0).to(torch.complex128).to(device)
            
        self.charge = charge
        self.mass = mass
        self.potential = torch.zeros((width, height), device=device)
        self.electric_potential = torch.zeros((width, height), device=device)
        self.hadron_pull_strength = 0.0


    def get_electric_potential(self):
        # 1. Density must be real and positive
        rho = self.charge * torch.sum(torch.abs(self.psi)**2, dim=0) / volume_element
        rho_f = torch.fft.fft2(rho)

        # 2. Safety grid: add epsilon to avoid ANY zero division
        eps = 1e-8
        phi_f = (k * rho_f) / (grid_mag_squared + eps)
        
        # 3. Force the DC component to zero
        phi_f[0, 0] = 0
        self.electric_potential = torch.fft.ifft2(phi_f).real
        # 4. Return real part
        return self.electric_potential

    def position_rotate(self, Dt):
        # Use -1j (standard) and clamp potential to avoid massive phases
        # If potential is e+30, exp(i*V) becomes NaN
        safe_v = torch.clamp(self.potential, min=-1e5, max=1e5)
        multiplier = torch.exp(-1j * safe_v * Dt / reduced_planck)
        self.psi = self.psi * multiplier
        
    def wipe_potential(self):
        self.potential = torch.zeros((width, height), device=device)

    def momentum_rotate(self, Dt):
        phi = torch.fft.fft2(self.psi)
        # Standard Kinetic Energy: exp(-i * k^2 * dt / 2m)
        ke = (grid_mag_squared * Dt) / (2 * self.mass * reduced_planck + 1e-8)
        multiplier = torch.exp(-1j * ke)
        self.psi = torch.fft.ifft2(phi * multiplier)

    def normalise(self):
        # Calculate norm with epsilon to avoid div by zero if psi is empty
        norm = torch.sqrt(torch.sum(torch.abs(self.psi)**2)) + 1e-8
        self.psi = self.psi / norm
    
    def electric_potential_update(self, total_grid_potential):
        """
        Calculates the external potential acting on this particle 
        by subtracting its own contribution from the global field.
        """
        # 1. 'total_grid_potential' is the sum of ALL particles' get_electric_potential()
        # 2. Subtract this particle's own potential to get the 'External Field'
        external_phi = total_grid_potential - self.electric_potential
        
        # 3. The potential energy V = q * Phi
        # We overwrite (not +=) because we want the instantaneous energy for this step
        self.potential = (external_phi * self.charge).real
    def mean_position(self):
        # Calculate the mean position of the particle based on |psi|^2
        prob_density = torch.sum(torch.abs(self.psi)**2, dim=0)
        total_prob = torch.sum(prob_density) + 1e-8  # Avoid division by zero
        
        # Create coordinate grids in 2D
        x, y = torch.meshgrid(torch.arange(width, device=device), torch.arange(height, device=device), indexing='ij')
        
        mean_x = torch.sum(x * prob_density) / total_prob
        mean_y = torch.sum(y * prob_density) / total_prob
        return (mean_x.item(), mean_y.item(), 0.0)

    def add_velocity_kick(self, velocity):
        # Convert velocity to momentum kick: p = m * v
        velocity = tuple(velocity)
        if len(velocity) == 2:
            velocity = (velocity[0], velocity[1], 0.0)
        momentum_kick = self.mass * torch.tensor(velocity, device=device)
        
        # Create actual SPATIAL coordinate grids in 2D (z is constant)
        x = torch.arange(width, device=device) * Dx
        y = torch.arange(height, device=device) * Dx
        x_g, y_g = torch.meshgrid(x, y, indexing='ij')
        
        # Calculate the real-space phase shift: exp(i * p * x / hbar)
        phase_shift = (x_g * momentum_kick[0] + y_g * momentum_kick[1]) / reduced_planck
        
        # Apply directly to real-space psi
        self.psi *= torch.exp(1j * phase_shift)
        self.normalise()

    def Dx_Planck_adjusted_momentum_kick(self, p):
        # Adjust the momentum kick based on grid spacing and Planck's constant
        p = tuple(p)
        if len(p) == 2:
            p = (p[0], p[1], 0.0)
        adjusted_kick = torch.tensor(p, device=device) * Dx / reduced_planck
        
        # Create actual SPATIAL coordinate grids in 2D (z is constant)
        x = torch.arange(width, device=device) * Dx
        y = torch.arange(height, device=device) * Dx
        x_g, y_g = torch.meshgrid(x, y, indexing='ij')
        
        # Calculate the real-space phase shift: exp(i * p * x / hbar)
        phase_shift = (x_g * adjusted_kick[0] + y_g * adjusted_kick[1])
        
        # Apply directly to real-space psi
        self.psi *= torch.exp(1j * phase_shift)
        self.normalise()


    def observeP(self,precision):
        # Simulate a position measurement by collapsing the wavefunction
        prob_density = torch.sum(torch.abs(self.psi)**2, dim=0)
        prob_density = prob_density / torch.sum(prob_density)  # Normalize to get probabilities
        
        # Flatten the probability density and sample an index based on it
        flat_probs = prob_density.flatten()
        sampled_index = torch.multinomial(flat_probs, num_samples=1).item()
        
        # Convert the flat index back to 2D coordinates
        x = sampled_index % width
        y = sampled_index // width
        new_center = (x, y)
        collapse_profile = create_gaussian_charge((width, height), new_center, precision).to(torch.complex128).to(device)
        self.psi = collapse_profile.unsqueeze(0) * self.psi
        self.normalise()  # Re-normalize after collapse
        return new_center

    def observeM(self,precision):
        # Simulate a momentum measurement by collapsing the wavefunction
        momentum = torch.fft.fft2(self.psi)
        prob_density = torch.sum(torch.abs(momentum)**2, dim=0)
        prob_density = prob_density / torch.sum(prob_density)  # Normalize to get probabilities
        
        # Flatten the probability density and sample an index based on it
        flat_probs = prob_density.flatten()
        sampled_index = torch.multinomial(flat_probs, num_samples=1).item()
        
        # Convert the flat index back to 2D coordinates
        x = sampled_index % width
        y = sampled_index // width
        new_center = (x, y)
        collapse_profile = create_gaussian_charge((width, height), new_center, precision).to(torch.complex128).to(device)
        self.psi = torch.fft.ifft2(torch.abs(momentum) * collapse_profile.unsqueeze(0))
        self.normalise()  # Re-normalize after collapse
        return new_center
    #at 2ms 
    def remove_overlap(self, other):
        # 1. Calculate global overlap (inner product across all spin & spatial states)
        # torch.sum() without arguments collapses the entire tensor to a single scalar
        overlap = torch.sum(self.psi * torch.conj(other.psi))
        removal_mask = torch.abs(overlap) > 1e-8  # Only apply if there's significant overlap
        
        # 2. Project out the overlap (Gram-Schmidt step)
        self.psi = torch.where(removal_mask, self.psi - overlap * other.psi, self.psi)

        # 3. Normalize the entire state globally
        # Compute the total norm across both spin components and all space
        total_norm = torch.sqrt(torch.sum(torch.abs(self.psi)**2))
        
       
        # Prevent division by zero if states were identical and completely cancelled out
        if total_norm > 1e-10:
            self.psi = self.psi / total_norm

        self.psi += 1e-10  # Add a tiny value to prevent exact zero states
    def __str__(self):
        return "pass"
    
    """
    if position_set_pull:
        def hadron_pull(self, center=None):
            if center is None:
                center = self.mean_position()
            #distances_sq = (grid[:,:,0] - center[0])**2 + (grid[:,:,1] - center[1])**2
            #self.potential += self.hadron_pull_strength * distances_sq/(Dx**2) # using SNF potential
            self.psi *= 1+ Dt*create_gaussian_charge((width, height), center, 1/self.hadron_pull_strength).to(device) - Dt
            self.normalise()"""
    def hadron_pull(self, center=None):
        # pull the hadron's position inwards to its center or specified center
        if center is None:
            center = self.mean_position()
        distances_sq = (grid[:,:,0] - center[0])**2 + (grid[:,:,1] - center[1])**2
        self.potential += self.hadron_pull_strength * distances_sq
        #self.psi *= create_gaussian_charge((width, height), center, Dt/self.hadron_pull_strength).to(device)
        #self.normalise()

    def mean_momentum(self):
        momentum = torch.fft.fft2(self.psi)
        prob_density = torch.sum(torch.abs(momentum)**2, dim=0)
        total_prob = torch.sum(prob_density) + 1e-8  # Avoid division by zero
        kx = torch.fft.fftfreq(width, d=Dx).to(device) * 2 * torch.pi
        ky = torch.fft.fftfreq(height, d=Dx).to(device) * 2 * torch.pi
        kx_g, ky_g = torch.meshgrid(kx, ky, indexing='ij')
        mean_kx = torch.sum(kx_g * prob_density) / total_prob
        mean_ky = torch.sum(ky_g * prob_density) / total_prob
        return (mean_kx.item(), mean_ky.item(), 0.0)

    def get_particle_b_field(r_vector, velocity, spin_vector, q=-1.602e-19, mass=9.109e-31):
        """
        Calculates the B-field vector at a displacement vector 'r_vector' from the particle.
        r_vector: torch.Tensor of shape (3,) -> [x, y, z]
        velocity: torch.Tensor of shape (3,) -> [vx, vy, vz]
        spin_vector: torch.Tensor of shape (3,) -> Expected magnitude is hbar/2
        """
        mu0_4pi = 1e-7
        r_mag = torch.norm(r_vector)
        r_hat = r_vector / r_mag
        
        # --- 1. Field from Motion ---
        B_motion = mu0_4pi * (q * torch.linalg.cross(velocity, r_hat)) / (r_mag**2)
        
        # --- 2. Field from Intrinsic Spin ---
        # Calculate magnetic moment vector (ge * q / 2m) * S
        g_e = 2.0023
        mu_vector = (g_e * q / (2 * mass)) * spin_vector
        
        # Calculate dipole field
        dot_product = torch.dot(mu_vector, r_hat)
        B_spin = mu0_4pi * (3 * r_hat * dot_product - mu_vector) / (r_mag**3)
        
        # Total Magnetic Field Vector at this point in space
        return B_motion + B_spin
        phi = torch.fft.fft2(self.psi)
        # Standard Kinetic Energy: exp(-i * k^2 * dt / 2m)
        multiplier = (64 - grid_mag * factor) / torch.sum(64 - grid_mag * factor)
        self.psi = torch.fft.ifft2(phi * multiplier)
        self.normalise()

    def dampen(self, factor):
        # Dampen the wavefunction to simulate energy loss or decoherence
        phi = torch.fft.fft2(self.psi)
        # Standard Kinetic Energy: exp(-i * k^2 * dt / 2m)
        multiplier = (64 - grid_mag * factor) / torch.sum(64 - grid_mag * factor)
        self.psi = torch.fft.ifft2(phi * multiplier)
        self.normalise()
    def mean_energy(self):
        prob_density = torch.sum(torch.abs(self.psi)**2, dim=0)
        mean_potential_energy = torch.sum(prob_density * self.potential) / (torch.sum(prob_density) + 1e-8)
        momentum = torch.fft.fft2(self.psi)
        kinetic_energy = (momentum.abs()**2 / (2 * self.mass))
        return kinetic_energy.mean().item() + mean_potential_energy.item()


def remove_overlap_list(particles):
    for p1, p2 in combinations(particles, 2):
        p1.remove_overlap(p2)

def randomise_list(particles):
    indices = torch.randperm(len(particles))
    return [particles[i] for i in indices]

def generate_cylinder_gaussian(shape, center, radius, sigma):
    """Creates a cylindrical Gaussian charge distribution."""
    W, H = shape
    y, x = torch.meshgrid(torch.arange(W), torch.arange(H), indexing='ij')
    
    # Calculate squared distance from the cylinder axis (assuming cylinder along z-axis)
    dist_sq = (x - center[0])**2 + (y - center[1])**2
    
    # Create Gaussian based on radial distance from the cylinder axis
    gaussian = torch.exp(-dist_sq / (2 * sigma**2))
    
    # Normalize and scale by total charge
    return (gaussian / gaussian.sum())



if __name__ == '__main__':

    added_potential = torch.zeros((width, height), device=device)
    """
    added_potential[21, :] = 1
    added_potential[22, :] = 2
    added_potential[23, :] = 3
    added_potential[24, :] = 2
    added_potential[25, :] = 1
    added_potential *= 0.0182 * 3 * 0.8
    added_potential[16, 16] = 0
    added_potential[15:17, 15:17] *= 0.5
    """
    blocked_regions = torch.zeros((width, height), device=device)
    blocked_regions[0, :] = 1
    blocked_regions[-1, :] = 1
    blocked_regions[:, 0] = 1
    blocked_regions[:, -1] = 1

    added_potential = torch.zeros_like(added_potential)
    """
    #added_potential[width//2-36:width//2-30,:] = 0.4**2/(nucleon_mass/1836)*10
    blocked_regions[width//2-31:width//2-30,:] = 1
    blocked_regions[width//2-31:width//2-30,height//2-9:height//2-6] = 0
    blocked_regions[width//2-31:width//2-30,height//2+6:height//2+9] = 0
    """
    added_potential += blocked_regions*1e4
    
    
    
    particles = []
    p1 = particle(position=(width//2, height//2), charge=5*elementary_charge, mass=nucleon_mass, uncertainty=3)
    p2 = particle(position=(width//2, height//2+3), charge=-1*elementary_charge, mass=nucleon_mass/1836, uncertainty=20)
    p3 = particle(position=(width//2-3, height//2), charge=-1*elementary_charge, mass=nucleon_mass/1836, uncertainty=20)
    p4 = particle(position=(width//2+3, height//2), charge=-1*elementary_charge, mass=nucleon_mass/1836,uncertainty=20)
    #p4.add_velocity_kick((0, 0.1))
    p5 = particle(position=(width//2, height//2-3), charge=-1*elementary_charge, mass=nucleon_mass/1836,uncertainty=20)
    electrons = [p2,p3,p4,p5]
    e_random = []
    for i in range(0):
        e_random.append(particle(position=(width//2 + torch.randint(-40, 40, (1,)).item(), height//2 + torch.randint(-40, 40, (1,)).item()), charge=-1*elementary_charge, mass=nucleon_mass/1836, uncertainty=20))
    for i in e_random:
        particles.append(i)
        electrons.append(i)


    particles.append(p1)
    particles.append(p2)
    particles.append(p3)
    
    particles.append(p4)
    particles.append(p5)
    

    for n in range(len(particles)):
        particles[n].psi*= torch.exp(1j*torch.rand(1)*2*torch.pi).to(device)

    particle_count = len(particles)

    hadrons = []
    #p2.add_velocity_kick((-3,0))

    #p2.psi = torch.rot90(generate_cylinder_gaussian((width, height), (width//2 + 6, height//2), radius=3, sigma=1).to(torch.complex128).to(device), dims=(0,1))
    p2.normalise()
    #p4.Dx_Planck_adjusted_momentum_kick((0,0.1))
    #p3.Dx_Planck_adjusted_momentum_kick((0,-0.1))
    def update():
        particle_count = 1
        total_electric_potential = torch.zeros((width, height), device=device)
        for f in particles:
            total_electric_potential += f.get_electric_potential()
        total_electric_potential += added_potential
        for f in particles:
            #f.electric_potential_update(total_electric_potential)
            f.position_rotate(Dt/2)
        for f in particles:
            f.momentum_rotate(Dt)
            f.position_rotate(Dt/2)
            f.psi *= 1 - blocked_regions
            f.normalise()
            f.wipe_potential()

        remove_overlap_list(randomise_list(electrons))
        for f in electrons:
            f.dampen(cooling_factor)

    print("Grid Max:", grid_mag_squared.max().item())
    print("Grid Min:", grid_mag_squared.min().item())
    print("Contains NaN:", torch.isnan(grid_mag_squared).any().item())
    tick = 0
    canvas = None
    volume = None
    volume2 = None
    volume3 = None
    volume4 = None
    volumes = [None]* len(electrons)
    canvs = [None]* len(electrons)
    print("initial mean position:", p3.mean_position())
    print("initial mean momentum:", p3.mean_momentum())
    it = time()
    mean_energies = []
    info_period = 50

    try:
        while True:
            
            update()
            if tick % 200 == -1:
                for p in particles:
                    print("observed position:", p.observeP(precision=4.0))
            if tick % 200 == -100:
                for p in particles:
                    print("observed momentum:", p.observeM(precision=16.0))
            if tick % info_period == 1:
                total_energy = 0
                mean_energies.append([])
                for f in particles:
                    
                    print(f)
                    print("value:", torch.max(torch.abs(f.psi))**2)
                    print("mean position:", f.mean_position())
                    print("mean momentum:", f.mean_momentum())
                    print(torch.sum(torch.abs(f.psi)**2))
                    mean_energy = f.mean_energy()
                    total_energy += mean_energy
                    print("mean energy:", mean_energy)
                    mean_energies[-1].append(mean_energy)
                print("total energy:", total_energy)
                mean_energies[-1].append(total_energy)
                    
            tick += 1
            if tick == 500:
                Dt = 0.05
            if tick == 1000:
                Dt = 0.05

            if tick % (render_Dt // Dt) == 0:
                print("mean update time:", (time()-it)*1000/(render_Dt // Dt), "ms")
                it2 = time()
                total_particle = torch.zeros((width, height), device=device)
                for f in particles:
                    total_particle += torch.sum(torch.abs(f.psi)**2, dim=0)
                total_particle = torch.sqrt(total_particle * height * width*8)
                if volume is None:
                    canvas, volume = render.render_scalar_grid(total_particle, canvas=canvas)
                volume.set_data(total_particle.cpu().numpy())
                canvas.update()
                #raw = torch.sum(torch.abs(electrons[1].psi)**2, dim=0) * sqrt(2) * 10

                """ 
                if volume3 is None:
                    canvas3, volume3 = render.render_scalar_grid(raw.cpu().numpy(), canvas=None)
                volume3.set_data(raw.cpu().numpy())
                canvas3.update()

                raw = torch.sum(torch.abs(electrons[2].psi)**2, dim=0) * sqrt(2) * 10
                if volume4 is None:
                    canvas4, volume4 = render.render_scalar_grid(raw.cpu().numpy(), canvas=None)
                volume4.set_data(raw.cpu().numpy())
                canvas4.update()"""

                if volumes[0] is None:
                    for i in range(len(electrons)):
                        canvs[i], vol = render.render_scalar_grid(torch.sum(torch.abs(electrons[i].psi)**2, dim=0).cpu().numpy(), canvas=None)
                        volumes[i] = vol
                raws = [torch.sum(torch.abs(e.psi)**2, dim=0) * sqrt(2) * 10 for e in electrons]
                for i in range(len(electrons)):
                    volumes[i].set_data(raws[i].cpu().numpy())
                for i in canvs:
                    i.update()


                render.app.process_events()
                print("render time:", (time()-it2)*1000, "ms")
                it = time()
    except KeyboardInterrupt:
        print("Interrupted by user, exiting loop.")
    except Exception as e:
        print("Loop exited due to exception:", e)
    finally:
        # Plot mean energies over time (collected every `info_period` ticks)
        try:
            # Prepare time axis and energy series
            if len(mean_energies) == 0:
                print("No mean energy data to plot.")
            else:
                times = [i * info_period for i in range(len(mean_energies))]
                particle_energies = {i: [] for i in range(1, len(particles))}  # Skip first particle (index 0)
                
                for entry in mean_energies:
                    if len(entry) == 0:
                        # skip empty records
                        continue
                    # per-particle energies are all elements except last
                    per_particle = entry[:-1]
                    # skip first particle, collect the rest
                    for idx, energy in enumerate(per_particle[1:], start=1):
                        if idx in particle_energies:
                            particle_energies[idx].append(float(energy))

                # Truncate times to match collected values
                num_entries = sum(1 for entry in mean_energies if len(entry) > 0)
                times = times[:num_entries]

                plt.figure(figsize=(10, 6))
                # Plot each particle (except the first) 
                for idx in sorted(particle_energies.keys()):
                    if len(particle_energies[idx]) > 0:
                        plt.plot(times, particle_energies[idx], label=f'Particle {idx}', alpha=0.7)
                plt.xlabel('Ticks')
                plt.ylabel('Energy')
                plt.title('Particle energies over time (excluding first particle)')
                plt.legend()
                plt.tight_layout()
                plt.show()
        except Exception as e:
            print('Error while plotting mean energies:', e)



