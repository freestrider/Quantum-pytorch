import torch
import matplotlib.pyplot as plt
from standard import *
import solver
import render
from math import floor,ceil
from itertools import combinations
from math import sqrt

#mu_0 = 4 * torch.pi * 1e-7
mu_0 = 1
#vacumm_permitivity = 8.854187817e-12
vacumm_permitivity = 1
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

#width, height = 63,63
width, height = 255,255
#width, height = 128,127
Dt = 0.05
render_Dt = 2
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
elementary_charge = 1
nucleon_mass = 2e5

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
        prob_density = torch.abs(tensor)**2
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
        if position == None:
            self.psi = torch.zeros((width, height), dtype=torch.complex64, device=device)
        else:
            p = create_gaussian_charge((width, height), position, uncertainty).to(device)
            self.psi = p.to(torch.complex64).to(device)
            
        self.charge = charge
        self.mass = mass
        self.potential = torch.zeros((width, height), device=device)
        self.electric_potential = torch.zeros((width, height), device=device)
        self.hadron_pull_strength = 0.0

    def get_electric_potential(self):
        # 1. Density must be real and positive
        rho = self.charge * (torch.abs(self.psi)**2) / volume_element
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
        prob_density = torch.abs(self.psi)**2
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
        prob_density = torch.abs(self.psi)**2
        prob_density = prob_density / torch.sum(prob_density)  # Normalize to get probabilities
        
        # Flatten the probability density and sample an index based on it
        flat_probs = prob_density.flatten()
        sampled_index = torch.multinomial(flat_probs, num_samples=1).item()
        
        # Convert the flat index back to 2D coordinates
        x = sampled_index % width
        y = sampled_index // width
        new_center = (x, y)
        self.psi = create_gaussian_charge((width, height), new_center, precision).to(torch.complex64).to(device) * self.psi
        self.normalise()  # Re-normalize after collapse
        return new_center

    def observeM(self,precision):
        # Simulate a momentum measurement by collapsing the wavefunction
        momentum = torch.fft.fft2(self.psi)
        prob_density = torch.abs(momentum)**2
        prob_density = prob_density / torch.sum(prob_density)  # Normalize to get probabilities
        
        # Flatten the probability density and sample an index based on it
        flat_probs = prob_density.flatten()
        sampled_index = torch.multinomial(flat_probs, num_samples=1).item()
        
        # Convert the flat index back to 2D coordinates
        x = sampled_index % width
        y = sampled_index // width
        new_center = (x, y)
        momentum = create_gaussian_charge((width, height), new_center, precision).to(torch.complex64).to(device) * abs(momentum)
        
        self.psi = torch.fft.ifft2(momentum)
        self.normalise()  # Re-normalize after collapse
        return new_center
    
    def remove_overlap(self, other):
        # Calculate the overlap between this particle and another
        overlap = torch.sum(self.psi * torch.conj(other.psi))
        
        # Gram-Schmidt orthogonalization
        self.psi = self.psi - overlap* other.psi
        self.normalise()  # Re-normalize after orthogonalization
        
        #overlap = torch.sum(self.psi * torch.conj(other.psi))
        
        # Gram-Schmidt orthogonalization
        #other.psi = other.psi - overlap* self.psi 
        #other.normalise()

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
        prob_density = torch.abs(momentum)**2
        total_prob = torch.sum(prob_density) + 1e-8  # Avoid division by zero
        kx = torch.fft.fftfreq(width, d=Dx).to(device) * 2 * torch.pi
        ky = torch.fft.fftfreq(height, d=Dx).to(device) * 2 * torch.pi
        kx_g, ky_g = torch.meshgrid(kx, ky, indexing='ij')
        mean_kx = torch.sum(kx_g * prob_density) / total_prob
        mean_ky = torch.sum(ky_g * prob_density) / total_prob
        return (mean_kx.item(), mean_ky.item(), 0.0)

    def reduce_momentum(self,factor):
        phi = torch.fft.fft2(self.psi)
        # Standard Kinetic Energy: exp(-i * k^2 * dt / 2m)
        multiplier = (64 - grid_mag * factor) / torch.sum(64 - grid_mag * factor)
        self.psi = torch.fft.ifft2(phi * multiplier)
        self.normalise()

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
    #added_potential[width//2-36:width//2-30,:] = 0.4**2/(nucleon_mass/1836)*10
    blocked_regions[width//2-31:width//2-30,:] = 1
    blocked_regions[width//2-31:width//2-30,height//2-9:height//2-6] = 0
    blocked_regions[width//2-31:width//2-30,height//2+6:height//2+9] = 0
    particles = []
    #p1 = particle(position=(width//2, height//2), charge=2*elementary_charge, mass=nucleon_mass, uncertainty=1)
    p2 = particle(position=(width//2, height//2), charge=-1*elementary_charge, mass=nucleon_mass/1836, uncertainty=20)
    #p3 = particle(position=(width//2-6, height//2), charge=-1*elementary_charge, mass=nucleon_mass/1836, uncertainty=4)
    #p4 = particle(position=(width//2, height//2+10), charge=-1*elementary_charge, mass=nucleon_mass*1e-8)
    #p4.add_velocity_kick((0, 0.1))
    #p5 = particle(position=(width//2, height//2-10), charge=-1*elementary_charge, mass=10)
    particles.append(p2)
    electrons = [p2]
    particle_count = len(particles)

    hadrons = []
    #p2.add_velocity_kick((-3,0))

    #p2.psi = torch.rot90(generate_cylinder_gaussian((width, height), (width//2 + 6, height//2), radius=3, sigma=1).to(torch.complex64).to(device), dims=(0,1))
    p2.normalise()
    p2.Dx_Planck_adjusted_momentum_kick((-0.4,0))

    def update():
        particle_count = 1
        total_electric_potential = torch.zeros((width, height), device=device)
        for f in particles:
            total_electric_potential += f.get_electric_potential()
        total_electric_potential += added_potential
        for f in particles:
            f.electric_potential_update(total_electric_potential)
            f.position_rotate(Dt/2)
        for f in particles:
            f.momentum_rotate(Dt)
            f.position_rotate(Dt/2)
            f.psi *= 1 - blocked_regions
            f.normalise()
            f.wipe_potential()

        remove_overlap_list(randomise_list(particles))

    print("Grid Max:", grid_mag_squared.max().item())
    print("Grid Min:", grid_mag_squared.min().item())
    print("Contains NaN:", torch.isnan(grid_mag_squared).any().item())
    tick = 0
    canvas = None
    volume = None
    volume2 = None
    volume3 = None

    print("initial mean position:", p2.mean_position())
    print("initial mean momentum:", p2.mean_momentum())
    it = time()
    while True:
        
        update()
        if tick % 200 == -1:
            for p in particles:
                print("observed position:", p.observeP(precision=4.0))
        if tick % 200 == -100:
            for p in particles:
                print("observed momentum:", p.observeM(precision=16.0))
        if tick % 50 == 1:
            for f in particles:
                
                print(f)
                print("value:", torch.max(torch.abs(f.psi))**2)
                print("mean position:", f.mean_position())
                print("mean momentum:", f.mean_momentum())
                print(torch.sum(torch.abs(f.psi)**2))
                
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
                total_particle += torch.abs(f.psi)**2
            total_particle = torch.sqrt(total_particle * height * width / particle_count)
            if volume is None:
                canvas, volume = render.render_scalar_grid(total_particle, canvas=canvas)
            volume.set_data(total_particle.cpu().numpy())
            canvas.update()
            if volume3 is None:
                raw = electrons[0].psi.real * sqrt(2)*10
                canvas3, volume3 = render.render_scalar_grid(raw.cpu().numpy(), canvas=None)
            else:
                raw = electrons[0].psi.real * sqrt(2)*10
                volume3.set_data(raw.cpu().numpy())
            canvas3.update()
            render.app.process_events()
            print("render time:", (time()-it2)*1000, "ms")
            it = time()
            


