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

#width, height, depth = 31,31,31
width, height, depth = 64,64,64
#width, height, depth = 127,127,127
Dt = 0.04
render_Dt = 1
Dx = 0.5
volume_element = Dx ** 3
electric_permitivity = 1.0*vacumm_permitivity
magnetic_permeability = 1.0*mu_0
k = 1 / (4 * torch.pi * vacumm_permitivity)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
planck = 1
reduced_planck = planck / (2 * torch.pi)

grid = torch.stack(solver.invert_inputs((width, height, depth), device),dim=-1)
grid_mag = torch.norm(grid)
grid_sum = torch.sum(grid[:,:,:,0])
elementary_charge = 10
nucleon_mass = 2e5

def get_k_grid_sq(w, h, d, device):
    # Generates frequencies: [0, 1, 2, ..., -2, -1]
    kx = torch.fft.fftfreq(w, d=Dx).to(device) * 2 * torch.pi
    ky = torch.fft.fftfreq(h, d=Dx).to(device) * 2 * torch.pi
    kz = torch.fft.fftfreq(d, d=Dx).to(device) * 2 * torch.pi
    
    kz_g, ky_g, kx_g = torch.meshgrid(kz, ky, kx, indexing='ij')
    return kx_g**2 + ky_g**2 + kz_g**2

def get_k_grid(w, h, d, device):
    # Generates frequencies: [0, 1, 2, ..., -2, -1]
    kx = torch.fft.fftfreq(w, d=Dx).to(device) * 2 * torch.pi
    ky = torch.fft.fftfreq(h, d=Dx).to(device) * 2 * torch.pi
    kz = torch.fft.fftfreq(d, d=Dx).to(device) * 2 * torch.pi
    
    kz_g, ky_g, kx_g = torch.meshgrid(kz, ky, kx, indexing='ij')
    return torch.stack([kx_g, ky_g, kz_g], dim=-1)

k_grid = get_k_grid(width, height, depth, device)
grid_mag_squared = get_k_grid_sq(width, height, depth, device)

def create_gaussian_charge(shape, center, sigma):
    """Creates a smooth Gaussian charge distribution to prevent FFT grid artifacts."""
    W, H, D = shape
    z, y, x = torch.meshgrid(torch.arange(W), torch.arange(H), torch.arange(D), indexing='ij')
    
    # Calculate squared distance from the center
    dist_sq = (x - center[0])**2 + (y - center[1])**2 + (z - center[2])**2
    
    # Create Gaussian
    gaussian = torch.exp(-dist_sq / (2 * sigma**2))
    
    # Normalize and scale by total charge
    return (gaussian / gaussian.sum())


def mean_position(tensor):
        # Calculate the mean position of the particle based on |psi|^2
        prob_density = torch.abs(tensor)**2
        total_prob = torch.sum(prob_density) + 1e-8  # Avoid division by zero
        
        # Create coordinate grids
        x, y, z = torch.meshgrid(torch.arange(width), torch.arange(height), torch.arange(depth), indexing='ij')
        
        # Calculate mean positionRR
        mean_x = torch.sum(x.to(device) * prob_density) / total_prob
        mean_y = torch.sum(y.to(device) * prob_density) / total_prob
        mean_z = torch.sum(z.to(device) * prob_density) / total_prob
        
        return (mean_x.item(), mean_y.item(), mean_z.item())



cooling_factor = (1-Dt*0.1)
class particle:
    def __init__(self, charge, mass, position=None, uncertainty=1.0):
        # FORCE complex64 - complex32 is too unstable for FFTs
        if position == None:
            position = (width//2, height//2, depth//2)
        
        p = create_gaussian_charge((width, height, depth), position, uncertainty).to(device)
        self.psi = p.to(torch.complex64).to(device)
            
        self.charge = charge
        self.mass = mass
        self.potential = torch.zeros((width, height, depth), device=device)
        self.electric_potential = torch.zeros((width, height, depth), device=device)
        self.hadron_pull_strength = 0.0
        self.Dx = Dx
        self.grid_mag_squared = grid_mag_squared
        self.volume_element = volume_element

    def get_electric_potential(self):
        # 1. Density must be real and positive
        rho = self.charge * (torch.abs(self.psi)**2) / self.volume_element
        rho_f = torch.fft.fftn(rho)

        # 2. Safety grid: add epsilon to avoid ANY zero division
        eps = 1e-8
        phi_f = (k * rho_f) / (self.grid_mag_squared + eps)
        
        # 3. Force the DC component to zero
        phi_f[0, 0, 0] = 0
        self.electric_potential = torch.fft.ifftn(phi_f).real
        # 4. Return real part
        return self.electric_potential

    def position_rotate(self, Dt):
        # Use -1j (standard) and clamp potential to avoid massive phases
        # If potential is e+30, exp(i*V) becomes NaN
        safe_v = torch.clamp(self.potential, min=-1e5, max=1e5)
        multiplier = torch.exp(-1j * safe_v * Dt / reduced_planck)
        self.psi = self.psi * multiplier
        
    def wipe_potential(self):
        self.potential = torch.zeros((width, height, depth), device=device)

    def momentum_rotate(self, Dt):
        """
        Applies the kinetic energy phase rotation in momentum space,
        properly scaled for physical grid units and Planck relations.
        """
        # 1. Move to momentum (wavenumber) space
        phi = torch.fft.fftn(self.psi)
        
        # 2. Convert dimensionless grid frequencies to physical k^2 units (rad^2 / m^2)
        physical_k_sq = self.grid_mag_squared / (self.Dx ** 2)
        
        # 3. Correct physical expression: ke_phase = (hbar * k^2 * dt) / (2 * m)
        # FIX: reduced_planck belongs in the NUMERATOR
        ke_phase = (physical_k_sq * reduced_planck * Dt) / (2 * self.mass + 1e-12)
        
        # 4. Generate phase multiplier and rotate
        multiplier = torch.exp(-1j * ke_phase)
        
        # 5. Return back to real coordinate space
        self.psi = torch.fft.ifftn(phi * multiplier)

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
        
        # Create coordinate grids
        x, y, z = torch.meshgrid(torch.arange(width), torch.arange(height), torch.arange(depth), indexing='ij')
        
        # Calculate mean positionRR
        mean_x = torch.sum(x.to(device) * prob_density) / total_prob
        mean_y = torch.sum(y.to(device) * prob_density) / total_prob
        mean_z = torch.sum(z.to(device) * prob_density) / total_prob
        
        return (mean_x.item(), mean_y.item(), mean_z.item())

    def add_velocity_kick(self, velocity):
        # Convert velocity to momentum kick: p = m * v
        momentum_kick = self.mass * torch.tensor(velocity, device=device)
        
        # Create actual SPATIAL coordinate grids (not k-space frequencies!)
        x = torch.arange(width, device=device) * self.Dx
        y = torch.arange(height, device=device) * self.Dx
        z = torch.arange(depth, device=device) * self.Dx
        z_g, y_g, x_g = torch.meshgrid(z, y, x, indexing='ij')
        
        # Calculate the real-space phase shift: exp(i * p * x / hbar)
        phase_shift = (x_g * momentum_kick[0] + y_g * momentum_kick[1] + z_g * momentum_kick[2]) / reduced_planck
        
        # Apply directly to real-space psi
        self.psi *= torch.exp(1j * phase_shift)
        self.normalise()

    def Dx_Planck_adjusted_momentum_kick(self, p):
        # Adjust the momentum kick based on grid spacing and Planck's constant
        adjusted_kick =torch.tensor(p, device=device) * self.Dx / reduced_planck
        
        # Create actual SPATIAL coordinate grids (not k-space frequencies!)
        x = torch.arange(width, device=device) * self.Dx
        y = torch.arange(height, device=device) * self.Dx
        z = torch.arange(depth, device=device) * self.Dx
        z_g, y_g, x_g = torch.meshgrid(z, y, x, indexing='ij')
        
        # Calculate the real-space phase shift: exp(i * p * x / hbar)
        phase_shift = (x_g * adjusted_kick[0] + y_g * adjusted_kick[1] + z_g * adjusted_kick[2])
        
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
        
        # Convert the flat index back to 3D coordinates
        z = sampled_index // (height * depth)
        y = (sampled_index % (height * depth)) // depth
        x = sampled_index % depth
        
        # Collapse the wavefunction to the observed position with some uncertainty
        new_center = (x, y, z)
        self.psi = create_gaussian_charge((width, height, depth), new_center, precision).to(torch.complex64).to(device) * self.psi
        self.normalise()  # Re-normalize after collapse
        return new_center

    def observeM(self,precision):
        # Simulate a position measurement by collapsing the wavefunction
        momentum = torch.fft.fftn(self.psi)
        prob_density = torch.abs(momentum)**2
        prob_density = prob_density / torch.sum(prob_density)  # Normalize to get probabilities
        
        # Flatten the probability density and sample an index based on it
        flat_probs = prob_density.flatten()
        sampled_index = torch.multinomial(flat_probs, num_samples=1).item()
        
        # Convert the flat index back to 3D coordinates
        z = sampled_index // (height * depth)
        y = (sampled_index % (height * depth)) // depth
        x = sampled_index % depth
        
        # Collapse the wavefunction to the observed position with some uncertainty
        new_center = (x, y, z)
        momentum = create_gaussian_charge((width, height, depth), new_center, precision).to(torch.complex64).to(device) *abs(momentum)
        
        self.psi = torch.fft.ifftn(momentum)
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
            #distances_sq = (grid[:,:,:,0] - center[0])**2 + (grid[:,:,:,1] - center[1])**2 + (grid[:,:,:,2] - center[2])**2
            #self.potential += self.hadron_pull_strength * distances_sq/(Dx**2) # using SNF potential
            self.psi *= 1+ Dt*create_gaussian_charge((width, height, depth), center, 1/self.hadron_pull_strength).to(device) - Dt
            self.normalise()"""
    def hadron_pull(self, center=None):
        #pull the hadrons position inwards to its center or specified center
        if center is None:
            center = self.mean_position()
        distances_sq = (grid[:,:,:,0] - center[0])**2 + (grid[:,:,:,1] - center[1])**2 + (grid[:,:,:,2] - center[2])**2
        self.potential += self.hadron_pull_strength * distances_sq # using SNF potential
        #self.psi *= create_gaussian_charge((width, height, depth), center, Dt/self.hadron_pull_strength).to(device)
        #self.normalise()

    def mean_momentum(self):
        momentum = torch.fft.fftn(self.psi)
        prob_density = torch.abs(momentum)**2
        total_prob = torch.sum(prob_density) + 1e-8  # Avoid division by zero
        kx = torch.fft.fftfreq(width, d=self.Dx).to(device) * 2 * torch.pi
        ky = torch.fft.fftfreq(height, d=self.Dx).to(device) * 2 * torch.pi
        kz = torch.fft.fftfreq(depth, d=self.Dx).to(device) * 2 * torch.pi
        ky_g, kx_g, kz_g = torch.meshgrid(kz, ky, kx, indexing='ij')
        mean_kx = torch.sum(kx_g.to(device) * prob_density) / total_prob
        mean_ky = torch.sum(ky_g.to(device) * prob_density) / total_prob
        mean_kz = torch.sum(kz_g.to(device) * prob_density) / total_prob
        return (mean_kx.item(), mean_ky.item(), mean_kz.item())


    def reduce_momentum(self,factor):
        phi = torch.fft.fftn(self.psi)
        # Standard Kinetic Energy: exp(-i * k^2 * dt / 2m)
        multiplier = (64-grid_mag* factor)/torch.sum(64-grid_mag* factor) 
        self.psi = torch.fft.ifftn(phi * multiplier)
        self.normalise()

class small_particle(particle):
    def __init__(self, charge, mass, position=None, uncertainty=1.0):
        super().__init__(charge, mass, position, uncertainty)
        self.hadron_pull_strength = 0.0
        self.precision = 16
        self.Dx= Dx/self.precision
        self.grid_mag_squared = get_k_grid_sq(self.precision, self.precision, self.precision, device)
        self.k_grid = get_k_grid(self.precision, self.precision, self.precision, device)
        p = create_gaussian_charge((self.precision, self.precision, self.precision), (self.precision//2, self.precision//2, self.precision//2), uncertainty).to(device)
        self.psi = p.to(torch.complex64).to(device)
        if position != None:
            self.position = position
        else:
            self.position = (width//2, height//2, depth//2)
        self.volume_element = (Dx/self.precision) ** 3

    def get_electric_potential(self):
        
        global_width, global_height, global_depth = width, height, depth
        """
        Computes the micro-particle's charge density and embeds it 
        into the global macro-grid to return a valid global potential field.
        """
        # 1. Compute local charge density on the fine micro-grid (16x16x16)
        local_rho = self.charge * (torch.abs(self.psi) ** 2) / (self.Dx ** 3)
        
        # 2. Create a blank global charge density grid (64x64x64)
        global_rho = torch.zeros((global_width, global_height, global_depth), device=self.psi.device)
        
        # 3. Calculate spatial slices to embed the 16x16x16 grid at self.position
        # Note: Assumes self.position represents the center index on the macro grid
        px, py, pz = int(self.position[0]), int(self.position[1]), int(self.position[2])
        r = self.precision // 2  # radius of the micro-grid block (e.g., 8)
        
        # Handle basic boundary slicing (without wrapping for simplicity)
        z_start, z_end = max(0, pz - r), min(global_depth, pz + r)
        y_start, y_end = max(0, py - r), min(global_height, py + r)
        x_start, x_end = max(0, px - r), min(global_width, px + r)
        
        # Slice matching portions from local_rho if near global boundaries
        loc_z_start, loc_z_end = r - (pz - z_start), r + (z_end - pz)
        loc_y_start, loc_y_end = r - (py - y_start), r + (y_end - py)
        loc_x_start, loc_x_end = r - (px - x_start), r + (x_end - px)
        
        global_rho[z_start:z_end, y_start:y_end, x_start:x_end] = local_rho[
            loc_z_start:loc_z_end, loc_y_start:loc_y_end, loc_x_start:loc_x_end
        ]
        
        # 4. Run the standard, stable global Poisson solver
        rho_f = torch.fft.fftn(global_rho)
        eps = 1e-8
        
        # Use the global grid_mag_squared (passed down or globally accessible)
        phi_f = (k * rho_f) / (grid_mag_squared + eps)
        phi_f[0, 0, 0] = 0  # Force DC component to zero
        
        self.electric_potential = torch.fft.ifftn(phi_f).real
        return self.electric_potential
    def electric_potential_update(self, global_electric_potential):
        """[']
        Extracts the local macro potential surrounding the particle's single-voxel 
        position and upsamples it to a 16x16x16 micro-grid.
        """
        # 1. Isolate the external potential field on the macro grid
        macro_external_phi = global_electric_potential - self.electric_potential

        # 2. Grab a tight 3x3x3 macro voxel bounding box centered on the particle
        px, py, pz = int(self.position[0]), int(self.position[1]), int(self.position[2])
        
        x_indices = torch.arange(px - 1, px + 2, device=self.psi.device) % width
        y_indices = torch.arange(py - 1, py + 2, device=self.psi.device) % height
        z_indices = torch.arange(pz - 1, pz + 2, device=self.psi.device) % depth

        lx, ly, lz = torch.meshgrid(x_indices, y_indices, z_indices, indexing='ij')
        macro_patch = macro_external_phi[lx, ly, lz]  # Shape: (3, 3, 3)

        # 3. Add Batch and Channel dimensions required by PyTorch's interpolate engine
        macro_patch = macro_patch.unsqueeze(0).unsqueeze(0)  # Shape: (1, 1, 3, 3, 3)

        # 4. Interpolate (stretch) the 3^3 macro region into a smooth 16^3 micro region
        local_phi = torch.nn.functional.interpolate(
            macro_patch,
            size=(self.precision, self.precision, self.precision),
            mode='trilinear',
            align_corners=True
        ).squeeze(0).squeeze(0)  # Shape back to: (16, 16, 16)

        # 5. Calculate potential energy V = q * Phi for the micro-grid
        self.potential = (local_phi * self.charge).real
    def mean_position(self):
        return self.position
    
    def mean_momentum(self):
        momentum = torch.fft.fftn(self.psi)
        prob_density = torch.abs(momentum)**2
        total_prob = torch.sum(prob_density) + 1e-8  # Avoid division by zero
        kx = torch.fft.fftfreq(self.precision, d=self.Dx).to(device) * 2 * torch.pi
        ky = torch.fft.fftfreq(self.precision, d=self.Dx).to(device) * 2 * torch.pi
        kz = torch.fft.fftfreq(self.precision, d=self.Dx).to(device) * 2 * torch.pi
        kz_g, ky_g, kx_g = torch.meshgrid(kz, ky, kx, indexing='ij')
        mean_kx = torch.sum(kx_g.to(device) * prob_density) / total_prob + self.position[0]
        mean_ky = torch.sum(ky_g.to(device) * prob_density) / total_prob + self.position[1]
        mean_kz = torch.sum(kz_g.to(device) * prob_density) / total_prob + self.position[2]
        return (mean_kx.item(), mean_ky.item(), mean_kz.item())

    def add_velocity_kick(self, velocity):
            # Convert velocity to momentum kick: p = m * v
            momentum_kick = self.mass * torch.tensor(velocity, device=device)
            
            # Create actual SPATIAL coordinate grids (not k-space frequencies!)
            x = torch.arange(self.precision, device=device) * self.Dx
            y = torch.arange(self.precision, device=device) * self.Dx
            z = torch.arange(self.precision, device=device) * self.Dx
            z_g, y_g, x_g = torch.meshgrid(z, y, x, indexing='ij')
            
            # Calculate the real-space phase shift: exp(i * p * x / hbar)
            phase_shift = (x_g * momentum_kick[0] + y_g * momentum_kick[1] + z_g * momentum_kick[2]) / reduced_planck
            
            # Apply directly to real-space psi
            self.psi *= torch.exp(1j * phase_shift)
            self.normalise()

def remove_overlap_list(particles):
    for p1, p2 in combinations(particles, 2):
        p1.remove_overlap(p2)

def randomise_list(particles):
    indices = torch.randperm(len(particles))
    return [particles[i] for i in indices]

def generate_cylinder_gaussian(shape, center, radius, sigma):
    """Creates a cylindrical Gaussian charge distribution."""
    W, H, D = shape
    z, y, x = torch.meshgrid(torch.arange(W), torch.arange(H), torch.arange(D), indexing='ij')
    
    # Calculate squared distance from the cylinder axis (assuming cylinder along z-axis)
    dist_sq = (x - center[0])**2 + (y - center[1])**2
    
    # Create Gaussian based on radial distance from the cylinder axis
    gaussian = torch.exp(-dist_sq / (2 * sigma**2))
    
    # Normalize and scale by total charge
    return (gaussian / gaussian.sum())

if __name__ == '__main__':

    added_potential = torch.zeros((width, height, depth), device=device)
    """
    added_potential[:,:,21] = 1
    added_potential[:,:,22] = 2
    added_potential[:,:,23] = 3
    added_potential[:,:,24] = 2
    added_potential[:,:,25] = 1
    added_potential*= 0.0182 * 3 *0.8
    added_potential[16,16,:]= 0
    added_potential[15:17,15:17,:]*= 0.5
    """
    #added_potential[:,:,depth//3-1:depth//3] = 0.2**2/(nucleon_mass/1836)*500
    #added_potential[:,height//2 -6,:]= 0
    #added_potential[:,height//2 +6,:]= 0
    particles = []
    p1 = small_particle(position=(width//2, height//2, depth//2), charge=2*elementary_charge, mass=nucleon_mass,uncertainty=2)
    p2 = particle(position=(width//2 +6, height//2, depth//2), charge=-1*elementary_charge, mass=nucleon_mass/1836,uncertainty=4)
    #p3 = particle(position=(width//2-6, height//2, depth//2), charge=-1*elementary_charge, mass=nucleon_mass/1836,uncertainty=4)
    large_Particles = [p2]
    small_particles = [p1]
    #p4 = particle(position=(width//2, height//2+10, depth//2), charge=-1*elementary_charge, mass=nucleon_mass*1e-8)
    #p4.add_velocity_kick((0, 0.1, 0))
    #p5 = particle(position=(width//2, height//2-10, depth//2), charge=-1*elementary_charge, mass=10)
    #electrons = [p2, p3,p4,p5]
    #p4 = particle(position=(width//2+10, height//2, depth//2), charge=1, mass=1)
    
    particles.append(p2)
    #particles.append(p3)
    particles.append(p1)
    #particles.append(p4)
    #particles.append(p5)
    electrons = [p2]
    particle_count = len(particles)
    
    hadrons = [p1]
    #p2.add_velocity_kick((-3,0,0))

    #p2.psi = torch.rot90(generate_cylinder_gaussian((width, height, depth), (width//2 +6, height//2, depth//2), radius=3, sigma=1).to(torch.complex64).to(device),dims=(0,1))
    #p2.normalise()
    #p2.Dx_Planck_adjusted_momentum_kick((-0.2,0,0))

    p1.add_velocity_kick((0.2, 0, 0))
    #fermions.append(p4)

    def update():
        particle_count = 1
        total_electric_potential = torch.zeros((width, height, depth), device=device)
        for f in particles:
            #f.to_momentum()
            total_electric_potential += f.get_electric_potential()
        total_electric_potential += added_potential        
        for f in large_Particles:
            #f.to_position()
            f.electric_potential_update(total_electric_potential)
            
        total_charge = torch.zeros((width, height, depth), device=device)
        for f in large_Particles:
            if f.charge != 0:
                total_charge += f.charge * (torch.abs(f.psi)**2) / f.volume_element
        for f in small_particles:
            f.electric_potential_update(total_charge)
            #f.to_momentum()
        #for f in hadrons:
            #f.hadron_pull()
        for f in particles:
            f.position_rotate(Dt/2)
            f.momentum_rotate(Dt)
            #f.to_position()
            f.position_rotate(Dt/2)
            f.normalise()
            f.wipe_potential()


        remove_overlap_list(randomise_list(electrons))

    tick = 0 
    canvas = None
    volume =None
    volume2 = None
    volume3 = None
    p1.add_velocity_kick((0.1, 0, 0))

    print("initial mean position:", p2.mean_position())
    print("initial mean momentum:", p2.mean_momentum())
    it = time()
    while True:
        
        update()
        #print("update time:",time()-it)
        if tick%200 == -1:
            for p in particles:
                print("observed position:", p.observeP(precision=4.0))
        if tick%200 == -100:
            for p in particles:
                print("observed momentum:", p.observeM(precision=16.0))
        if tick%50 ==1:
            print("mean update time:",(time()-it)*1000/50,"ms")
            for f in particles:
                
                print(f)
                #argmax = torch.argmax(torch.abs(f.psi))
                #print("index:",argmax//(height*depth),":",argmax%(height*width)//depth,":",argmax%depth)
                print("value:",torch.max(torch.abs(f.psi))**2)
                print("mean position:", f.mean_position())
                print("mean momentum:", f.mean_momentum())
            it = time()
        tick+=1
        if tick ==500:
            Dt = 0.05
        if tick == 1000:
            Dt = 0.05

        if tick%(render_Dt//Dt) == 0:
            total_particle = torch.zeros((width, height, depth), device=device)
            for f in large_Particles:
                total_particle += torch.abs(f.psi)**2
            total_particle = total_particle *0.5*height*width*depth/ 2  # Normalize for visualization
            if volume == None:
                canvas,volume = render.render_scalar_grid(total_particle,canvas=canvas)
            volume.set_data(total_particle.cpu().numpy())
            canvas.update()
            
            if volume2 == None:
                raw = (hadrons[0].psi.real)**2
                canvas2,volume2 = render.render_scalar_grid((raw*0.5*height*width*depth/ particle_count  ).cpu().numpy(),canvas=None)
                
            else:
                raw = hadrons[0].psi.real**2
                volume2.set_data((raw*0.5*height*width*depth/ particle_count  ).cpu().numpy())
            
            if volume3 == None:
                raw = electrons[0].psi.real**2 * sqrt(2)
                #raw = hadrons[0].psi.real
                canvas3,volume3 = render.render_scalar_grid((raw*0.3*height*width*depth/ particle_count ).cpu().numpy(),canvas=None)
            else:
                raw = electrons[0].psi.real**2 * sqrt(2)
                #raw = hadrons[0].psi.real
                volume3.set_data((raw*0.3*height*width*depth/ particle_count  ).cpu().numpy())
            canvas3.update()
            canvas2.update()
            
            render.app.process_events() 
            #render.app.run()
            


