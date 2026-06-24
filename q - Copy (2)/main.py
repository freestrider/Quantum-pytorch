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
width, height, depth = 63,63,63
#width, height, depth = 127,127,127
Dt = 1
render_Dt = 6
Dx = 1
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
elementary_charge = 1
nucleon_mass = 2e5
info_freq = 10
dampen = 1-Dt*0.01

def get_k_grid(w, h, d, device):
    # Generates frequencies: [0, 1, 2, ..., -2, -1]
    kx = torch.fft.fftfreq(w, d=Dx).to(device) * 2 * torch.pi
    ky = torch.fft.fftfreq(h, d=Dx).to(device) * 2 * torch.pi
    kz = torch.fft.fftfreq(d, d=Dx).to(device) * 2 * torch.pi
    
    kz_g, ky_g, kx_g = torch.meshgrid(kz, ky, kx, indexing='ij')
    return kx_g**2 + ky_g**2 + kz_g**2

grid_mag_squared = get_k_grid(width, height, depth, device)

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
            self.psi = torch.zeros((2, width, height, depth), dtype=torch.complex64, device=device)
        else:
            p = create_gaussian_charge((width, height, depth), position, uncertainty).to(device)
            self.psi = torch.stack([p, p], dim=0).to(torch.complex64).to(device)
            
        self.charge = charge
        self.mass = mass
        self.potential = torch.zeros((width, height, depth), device=device)
        self.electric_potential = torch.zeros((width, height, depth), device=device)
        self.hadron_pull_strength = 0.0

    def get_electric_potential(self):
        # 1. Density must be real and positive
        rho = self.charge * torch.sum(torch.abs(self.psi)**2, dim=0) / volume_element
        rho_f = torch.fft.fftn(rho)

        # 2. Safety grid: add epsilon to avoid ANY zero division
        eps = Dx/2
        phi_f = (k * rho_f) / (grid_mag_squared + eps)
        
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
        phi = torch.fft.fftn(self.psi)
        # Standard Kinetic Energy: exp(-i * k^2 * dt / 2m)
        ke = (grid_mag_squared * Dt) / (2 * self.mass * reduced_planck + 1e-8)
        multiplier = torch.exp(-1j * ke)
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
        prob_density = torch.sum(torch.abs(self.psi)**2, dim=0)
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
        x = torch.arange(width, device=device) * Dx
        y = torch.arange(height, device=device) * Dx
        z = torch.arange(depth, device=device) * Dx
        z_g, y_g, x_g = torch.meshgrid(z, y, x, indexing='ij')
        
        # Calculate the real-space phase shift: exp(i * p * x / hbar)
        phase_shift = (x_g * momentum_kick[0] + y_g * momentum_kick[1] + z_g * momentum_kick[2]) / reduced_planck
        
        # Apply directly to real-space psi
        self.psi *= torch.exp(1j * phase_shift)
        self.normalise()

    def Dx_Planck_adjusted_momentum_kick(self, p):
        # Adjust the momentum kick based on grid spacing and Planck's constant
        adjusted_kick =torch.tensor(p, device=device) * Dx / reduced_planck
        
        # Create actual SPATIAL coordinate grids (not k-space frequencies!)
        x = torch.arange(width, device=device) * Dx
        y = torch.arange(height, device=device) * Dx
        z = torch.arange(depth, device=device) * Dx
        z_g, y_g, x_g = torch.meshgrid(z, y, x, indexing='ij')
        
        # Calculate the real-space phase shift: exp(i * p * x / hbar)
        phase_shift = (x_g * adjusted_kick[0] + y_g * adjusted_kick[1] + z_g * adjusted_kick[2])
        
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
        
        # Convert the flat index back to 3D coordinates
        z = sampled_index // (height * depth)
        y = (sampled_index % (height * depth)) // depth
        x = sampled_index % depth
        
        # Collapse the wavefunction to the observed position with some uncertainty
        new_center = (x, y, z)
        collapse_profile = create_gaussian_charge((width, height, depth), new_center, precision).to(torch.complex64).to(device)
        self.psi = collapse_profile.unsqueeze(0) * self.psi
        self.normalise()  # Re-normalize after collapse
        return new_center

    def observeM(self,precision):
        # Simulate a momentum measurement by collapsing the wavefunction
        momentum = torch.fft.fftn(self.psi)
        prob_density = torch.sum(torch.abs(momentum)**2, dim=0)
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
        collapse_profile = create_gaussian_charge((width, height, depth), new_center, precision).to(torch.complex64).to(device)
        self.psi = torch.fft.ifftn(torch.abs(momentum) * collapse_profile.unsqueeze(0))
        self.normalise()  # Re-normalize after collapse
        return new_center
    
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
        prob_density = torch.sum(torch.abs(momentum)**2, dim=0)
        total_prob = torch.sum(prob_density) + 1e-8  # Avoid division by zero
        kx = torch.fft.fftfreq(width, d=Dx).to(device) * 2 * torch.pi
        ky = torch.fft.fftfreq(height, d=Dx).to(device) * 2 * torch.pi
        kz = torch.fft.fftfreq(depth, d=Dx).to(device) * 2 * torch.pi
        kz_g, ky_g, kx_g = torch.meshgrid(kz, ky, kx, indexing='ij')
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
    
    def mean_energy(self, total_grid_potential):
        # 1. Potential energy calculation (already spatial)
        prob_density = torch.sum(torch.abs(self.psi)**2, dim=0)
        potential_energy = torch.sum(prob_density * (total_grid_potential-self.potential))
        
        # 2. Momentum calculation
        momentum = torch.fft.fftn(self.psi)
        
        # FIX: Calculate total grid elements to undo the FFT scaling
        num_elements = width * height * depth
        
        # FIX: Divide by num_elements here
        kinetic_energy = torch.sum(torch.abs(momentum)**2 * grid_mag_squared) / (2 * self.mass * num_elements)
        
        # potential_energy is already a scalar sum, no need for .mean()
        return potential_energy.item() + kinetic_energy.item()

    def dampen_momentum(self, factor):
        phi = torch.fft.fftn(self.psi)
        # Standard Kinetic Energy: exp(-i * k^2 * dt / 2m)
        multiplier = (1 - factor) + factor * (64-grid_mag)/torch.sum(64-grid_mag) 
        self.psi = torch.fft.ifftn(phi * multiplier)
        self.normalise()

    def dampen_potential(self, factor):
        pd = torch.sum(torch.abs(self.psi)**2, dim=0)
        pd_pot = pd * self.potential
        total_pd_pot = torch.sum(pd_pot)
        self.psi += self.potential * factor * self.psi / (total_pd_pot + 1e-8)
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
    blocked_regions = torch.zeros((width, height, depth), device=device)
    blocked_regions[0,:,:] = 1
    blocked_regions[-1,:,:] = 1
    blocked_regions[:,0,:] = 1
    blocked_regions[:,-1,:]= 1
    blocked_regions[:,:,0] = 1
    blocked_regions[:,:,-1] = 1
                    
    #added_potential[:,:,depth//2-3:depth//2] = 0.2**2/(nucleon_mass/1836)*500
    #added_potential[width//2-1:width//2+1, height//2-6-1:height//2+6+1, depth//2-3:depth//2] = 0
    #blocked_regions = torch.where(added_potential > 0, torch.ones_like(added_potential), torch.zeros_like(added_potential))
    added_potential = torch.zeros_like(added_potential)

    #blocked_regions [:,:,depth//2-3:depth//2] = 1
    #blocked_regions[width//2-2, :, depth//2-3:depth//2] = 0
    #blocked_regions[width//2+2, :, depth//2-3:depth//2] = 0
    added_potential += 1e8 * (1-blocked_regions)
    #added_potential[:,height//2 -6,:]= 0
    #added_potential[:,height//2 +6,:]= 0
    particles = []
    p1 = particle(position=(width//2, height//2, depth//2), charge=3*elementary_charge, mass=nucleon_mass,uncertainty=1)
    p2 = particle(position=(width//2, height//2, depth//2 +10), charge=-1*elementary_charge, mass=nucleon_mass/1836,uncertainty=6)
    p3 = particle(position=(width//2-6, height//2, depth//2), charge=-1*elementary_charge, mass=nucleon_mass/1836,uncertainty=6)
    p4 = particle(position=(width//2, height//2+10, depth//2), charge=-1*elementary_charge, mass=nucleon_mass/1836,uncertainty=6)
    #p4.add_velocity_kick((0, 0.1, 0))
    #p5 = particle(position=(width//2, height//2-10, depth//2), charge=-1*elementary_charge, mass=10)
    #electrons = [p2, p3,p4,p5]
    #p4 = particle(position=(width//2+10, height//2, depth//2), charge=1, mass=1)
    particles.append(p1)
    particles.append(p2)
    particles.append(p3)
    particles.append(p4)
    #particles.append(p5)
    electrons = [p2,p3,p4]
    particle_count = len(particles)
    
    hadrons = []
    #p2.add_velocity_kick((-3,0,0))

    #p2.psi = torch.rot90(generate_cylinder_gaussian((width, height, depth), (width//2 +6, height//2, depth//2), radius=3, sigma=1).to(torch.complex64).to(device),dims=(0,1))
    p2.normalise()
    #p2.Dx_Planck_adjusted_momentum_kick((-0.4,0,0))

    #p1.add_velocity_kick((0.2, 0, 0))
    #fermions.append(p4)
    energies = []

    def plot_energies(energy_records):
        if len(energy_records) == 0:
            print("No energy records to plot.")
            return
        num_particles = len(energy_records[0])
        particle_series = [[record[i]-energy_records[0][i] for record in energy_records] for i in range(num_particles)]
        total_series = [sum(record) for record in energy_records]
        

        plt.figure(figsize=(12, 6))
        for i, series in enumerate(particle_series, start=1):
            plt.plot(series, marker='o', linestyle='-', linewidth=1, label=f'Particle {i}')
        plt.plot(total_series, marker='x', linestyle='--', linewidth=2, color='black', label='Total Energy')
        plt.title('Particle Energies vs. Recorded Ticks')
        plt.xlabel('Recorded Tick Index')
        plt.ylabel('Energy')
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.show()

    def update(tick):
        particle_count = 1
        total_electric_potential = torch.zeros((width, height, depth), device=device)
        for f in particles:
            #f.to_momentum()
            total_electric_potential += f.get_electric_potential()
        total_electric_potential += added_potential        
        for f in particles:
            #f.to_position()
            f.electric_potential_update(total_electric_potential)
            f.position_rotate(Dt/2)
            #f.to_momentum()
        #for f in hadrons:
            #f.hadron_pull()
        for f in particles:
            f.momentum_rotate(Dt)
            #f.to_position()
            f.position_rotate(Dt/2)
            f.psi *= 1-blocked_regions
            f.normalise()
            #f.dampen_momentum(0.01)
            #f.dampen_potential(0.01)
            f.dampen_momentum(0.1)

        if tick%info_freq ==1:
            particle_energies = []
            total_energy = 0
            for f in particles:
                mean_energy = f.mean_energy(total_electric_potential)
                particle_energies.append(mean_energy)
                total_energy += mean_energy
                print(f"Particle Energy: {mean_energy:.4f}")
            particle_energies.append(total_energy)
            energies.append(particle_energies)

        for f in particles:
            f.wipe_potential()


        remove_overlap_list(randomise_list(particles))


    print("Grid Max:", grid_mag_squared.max().item())
    print("Grid Min:", grid_mag_squared.min().item())
    print("Contains NaN:", torch.isnan(grid_mag_squared).any().item())
    tick = 0 
    canvas = None
    volume =None
    volume2 = None
    volume3 = None
    volumes = [None]* len(electrons)
    canvs = [None]* len(electrons)

    print("initial mean position:", p2.mean_position())
    print("initial mean momentum:", p2.mean_momentum())
    try:
        while True:
            it = time()
            update(tick)
            #print("update time:",time()-it)
            if tick%200 == -1:
                for p in particles:
                    print("observed position:", p.observeP(precision=4.0))
            if tick%200 == -100:
                for p in particles:
                    print("observed momentum:", p.observeM(precision=16.0))
            if tick%info_freq ==1:
                for f in particles:
                    print("update time:",(time()-it)*1000,"ms")
                    print(f)
                    #argmax = torch.argmax(torch.abs(f.psi))
                    #print("index:",argmax//(height*depth),":",argmax%(height*width)//depth,":",argmax%depth)
                    print("value:",torch.max(torch.abs(f.psi))**2)
                    print("mean position:", f.mean_position())
                    print("mean momentum:", f.mean_momentum())
                    print(torch.sum(torch.abs(f.psi[:,:,0:depth//2-3])**2))
            tick+=1
            if tick ==500:
                Dt = 0.05
            if tick == 1000:
                Dt = 0.05

            if tick%(render_Dt//Dt) == 0:
                total_particle = torch.zeros((width, height, depth), device=device)
                for f in particles:
                    total_particle += torch.sum(torch.abs(f.psi)**2,dim=0)
                total_particle = total_particle *0.5*height*width*depth/ particle_count  # Normalize for visualization
                if volume == None:
                    canvas,volume = render.render_scalar_grid(total_particle,canvas=canvas)
                volume.set_data(total_particle.cpu().numpy())
                canvas.update()
                """
                if volume2 == None:
                    raw = torch.abs(hadrons[0].psi)**2
                    canvas2,volume2 = render.render_scalar_grid((raw*0.5*height*width*depth/ particle_count  ).cpu().numpy(),canvas=None)
                    
                else:
                    raw = torch.abs(hadrons[0].psi)**2
                    volume2.set_data((raw*0.5*height*width*depth/ particle_count  ).cpu().numpy())
                """
                """
                if volume3 == None:
                    raw = torch.sum(electrons[0].psi.real**2 * sqrt(2),dim=0)
                    #raw = hadrons[0].psi.real
                    canvas3,volume3 = render.render_scalar_grid((raw*0.3*height*width*depth/ particle_count ).cpu().numpy(),canvas=None)
                else:
                    raw = torch.sum(electrons[0].psi.real**2 * sqrt(2),dim=0)
                    #raw = hadrons[0].psi.real
                    volume3.set_data((raw*0.3*height*width*depth/ particle_count  ).cpu().numpy())
                canvas3.update()"""
                #canvas2.update()
                if volumes[0] is None:
                    for i in range(len(electrons)):
                        canvs[i], vol = render.render_scalar_grid(torch.sum(torch.abs(electrons[i].psi)**2, dim=0).cpu().numpy(), canvas=None)
                        volumes[i] = vol
                raws = [torch.sum(torch.abs(e.psi)**2, dim=0) * sqrt(2) * 4000/Dx**3 for e in electrons]
                for i in range(len(electrons)):
                    volumes[i].set_data(raws[i].cpu().numpy())
                for i in canvs:
                    i.update()
                
                render.app.process_events() 
                #render.app.run()
    except KeyboardInterrupt:
        print("Simulation interrupted by user.")
        plot_energies(energies)


