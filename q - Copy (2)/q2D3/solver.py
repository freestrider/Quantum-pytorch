import torch
from standard import *
from torch import roll
from math import sqrt
from math import floor

def divergence_stable2D(velocity_grid):
    u = velocity_grid[:, :, 0]
    v = velocity_grid[:, :, 1]
    u_prev = torch.roll(u, shifts=1, dims=0)
    v_prev = torch.roll(v, shifts=1, dims=1)
    div = (u - u_prev) + (v - v_prev)
    div[0, :] = u[0, :]
    div[:, 0] = v[:, 0]
    return div

def divergence_stable3D(velocity_grid):
    # velocity_grid shape: (D, H, W, 3)
    u = velocity_grid[:, :, :, 0] # Velocity in X
    v = velocity_grid[:, :, :, 1] # Velocity in Y
    w = velocity_grid[:, :, :, 2] # Velocity in Z

    # Calculate differences using torch.roll
    u_prev = torch.roll(u, shifts=-1, dims=2) # Shift along Width (X)
    v_prev = torch.roll(v, shifts=-1, dims=1) # Shift along Height (Y)
    w_prev = torch.roll(w, shifts=-1, dims=0) # Shift along Depth (Z)

    # Standard central divergence components
    div = (u - u_prev) + (v - v_prev) + (w - w_prev)

    # Handle Boundary Conditions (Matching your 2D logic)
    # At index 0, the 'prev' value doesn't exist, so we treat 
    # the face velocity as the total flux for that boundary cell.
    div[:, :, 0] = u[:, :, 0] # X-boundary
    div[:, 0, :] = v[:, 0, :] # Y-boundary
    div[0, :, :] = w[0, :, :] # Z-boundary

    return div

def gradient_stable2D(p_grid):
    p_next_x = torch.roll(p_grid, shifts=-1, dims=0)
    p_next_y = torch.roll(p_grid, shifts=-1, dims=1)
    grad_x = p_next_x - p_grid
    grad_y = p_next_y - p_grid
    grad_x[-1, :] = 0
    grad_x[0, :] = 0
    grad_y[:, 0] = 0
    grad_y[:, -1] = 0
    return grad_x, grad_y

def gradient_stable3D_vec(p_grid):
    # p_grid shape: (D, H, W)
    p_grid_pad = torch.nn.functional.pad(p_grid, (1, 1, 1, 1, 1, 1), mode='replicate', value=0)

    # Compute shifts for all three dimensions
    p_next_z = torch.roll(p_grid_pad, shifts=1, dims=2) # Depth
    p_next_y = torch.roll(p_grid_pad, shifts=1, dims=1) # Height
    p_next_x = torch.roll(p_grid_pad, shifts=1, dims=0) # Width

    # Calculate differences (forward difference)
    grad_z = p_next_z[:,:,:,2] - p_grid_pad[:,:,:,2]
    grad_y = p_next_y[:,:,:,1] - p_grid_pad[:,:,:,1]
    grad_x = p_next_x[:,:,:,0] - p_grid_pad[:,:,:,0]

    # Handle Boundary Conditions
    # Zero out gradients at the boundaries to prevent "wrap-around" 
    # artifacts caused by torch.roll and to satisfy Dirichlet/Neumann conditions.
    
    # X-gradient boundaries (Width)
    #grad_x[-1, :, :] = 0
    #grad_x[0, :, :]  = 0
    
    # Y-gradient boundaries (Height)
    #grad_y[:, -1, :] = 0
    #grad_y[:, 0, :]  = 0
    
    # Z-gradient boundaries (Depth)
    #grad_z[:, :, -1] = 0
    #grad_z[:, :, 0]  = 0

    return grad_x[1:-1, 1:-1, 1:-1], grad_y[1:-1, 1:-1, 1:-1], grad_z[1:-1, 1:-1, 1:-1]

def gradient_stable3D(p_grid):
    # p_grid shape: (D=8, H=8, W=3)
    # dim 0: Depth (Z), dim 1: Height (Y), dim 2: Width (X)
    
    # Forward differences
    gz = torch.roll(p_grid, shifts=1, dims=0) - p_grid
    gy = torch.roll(p_grid, shifts=1, dims=1) - p_grid
    gx = torch.roll(p_grid, shifts=1, dims=2) - p_grid

    # Boundary conditions: Zero out the "wrap-around" face
    # We use explicit slicing to avoid dimension confusion
    gz[-1, :, :] = 0
    gy[:, -1, :] = 0
    gx[:, :, -1] = 0

    return gx, gy, gz

def isotropic_gradient(Field, Dx=1.0):
    # This samples neighbors in 3D (26-point neighborhood)
    # Using larger kernels helps "smear" the bias
    kernel = torch.tensor([[[0,0,0],[0,-1,0],[0,0,0]],
                           [[0,-1,0],[-6,0,1],[0,1,0]],
                           [[0,0,0],[0,1,0],[0,0,0]]], dtype=torch.float32)
    # Applying this via convolution (conv3d) is much more 
    # stable and isotropic than rolling individual axes.


"""
def curl3D(Field):
    # Field shape: (D, H, W, 3)
    u, v, w = Field[..., 0], Field[..., 1], Field[..., 2]
    
    # curl_x = dw/dy - dv/dz (Dim 1 and Dim 0)
    cx = (w - torch.roll(w, 1, 1)) - (v - torch.roll(v, 1, 0))
    # curl_y = du/dz - dw/dx (Dim 0 and Dim 2)
    cy = (u - torch.roll(u, 1, 0)) - (w - torch.roll(w, 1, 2))
    # curl_z = dv/dx - du/dy (Dim 2 and Dim 1)
    cz = (v - torch.roll(v, 1, 2)) - (u - torch.roll(u, 1, 1))

    # Crucial: Stack on the LAST dimension to keep shape (D, H, W, 3)
    return torch.stack([cx, cy, cz], dim=-1)
"""
def curl3D(Field):
    # Field shape: (D, H, W, 3)
    u, v, w = Field[..., 0], Field[..., 1], Field[..., 2]
    
    # curl_x = dw/dy - dv/dz (Dim 1 and Dim 0)
    cx = (torch.roll(w, -1, 1) - torch.roll(w, 1, 1)) - (torch.roll(v, -1, 0) - torch.roll(v, 1, 0))
    # curl_y = du/dz - dw/dx (Dim 0 and Dim 2)
    cy = ( torch.roll(u, -1, 0) - torch.roll(u, 1, 0)) - (torch.roll(w, -1, 2) - torch.roll(w, 1, 2))
    # curl_z = dv/dx - du/dy (Dim 2 and Dim 1)
    cz = (torch.roll(v, -1, 2) - torch.roll(v, 1, 2)) - (torch.roll(u, -1, 1) - torch.roll(u, 1, 1))

    # Crucial: Stack on the LAST dimension to keep shape (D, H, W, 3)
    return torch.stack([-cx, -cy, -cz], dim=-1)*0.5


def divergence_solver(Field,Dx=1.0, step_count =20.0):
    divergence = divergence_stable3D(Field)
    Pressure = torch.zeros_like(divergence)

    for i in range(step_count):
        pressure = (roll(divergence, shifts=-1, dims=0) + roll(divergence, shifts=1, dims=0) + roll(divergence, shifts=-1, dims=1) + roll(divergence, shifts=1, dims=1) +roll(divergence, shifts=-1, dims=2) + roll(divergence, shifts=1, dims=2)) / 6 - divergence
        Pressure += pressure
        divergence -= (roll(pressure, shifts=-1, dims=0) + roll(pressure, shifts=1, dims=0) + roll(pressure, shifts=-1, dims=1) + roll(pressure, shifts=1, dims=1) +roll(pressure, shifts=-1, dims=2) + roll(pressure, shifts=1, dims=2)) / 6 - pressure

    flow = torch.stack(gradient_stable3D(Pressure), dim=-1)
    return Field - flow


def inv_curl3D_step(Field, Dx=1.0):
    # Field shape: (D, H, W, 3) -> (z, y, x, [u, v, w])
    
    # 1. Compute central differences for the WHOLE field at once
    # This avoids messy indexing later.
    # diff_z: shift along dim 0
    diff_z = (torch.roll(Field, -1, 0) - torch.roll(Field, 1, 0)) / (2.0 * Dx)
    # diff_y: shift along dim 1
    diff_y = (torch.roll(Field, -1, 1) - torch.roll(Field, 1, 1)) / (2.0 * Dx)
    # diff_x: shift along dim 2
    diff_x = (torch.roll(Field, -1, 2) - torch.roll(Field, 1, 2)) / (2.0 * Dx)

    # 2. Extract specific derivatives for the Curl formula
    # curl_x = dw/dy - dv/dz
    u2 = diff_y[..., 2] - diff_z[..., 1]
    
    # curl_y = du/dz - dw/dx
    v2 = diff_z[..., 0] - diff_x[..., 2]
    
    # curl_z = dv/dx - du/dy
    w2 = diff_x[..., 1] - diff_y[..., 0]

    return u2, v2, w2

"""
@timer
def inv_curl3D(Field, iterations=10, step_size=0.2, Dx=1.0,div_f=0.5):
    field = Field.clone().float()
    out = torch.zeros_like(Field)
    for i in range(iterations):
        # step_tensors is (u2, v2, w2), each (D, H, W)
        #step_tensors = inv_curl3D_step(field, Dx=Dx)
        
        # Stack into (D, H, W, 3)
        #curr_curl = torch.stack(step_tensors, dim=-1)
        curr_curl = curl3D(field)
        
        # Apply the correction
        # Ensure your external curl3D(curr_curl) also respects (D, H, W, 3)
        field -= step_size * -curl3D(curr_curl)
        divergence_correction = torch.stack(gradient_stable3D(divergence_stable3D(field)), dim=-1)*0.2
        field += divergence_correction

        out += curr_curl *step_size# + divergence_correction
        #out += torch.stack(gradient_stable3D(divergence_stable3D(out)),dim=-1)*div_f
    return out*Dx
"""

@timer
def inv_curl3D(Field, iterations=10, step_size=0.2, Dx=1.0, div_f=0.5):
    field = Field.clone().float()
    potential = torch.zeros_like(Field) # This is your A
    
    for i in range(iterations):
        # 1. Update the potential A to match the curl
        curr_curl = curl3D(potential)
        residual = Field - curr_curl
        potential += step_size * residual
        potential = 0.96*potential + 0.04*torch.nn.functional.avg_pool3d(potential.permute(3,0,1,2), kernel_size=3, stride=1, padding=1).permute(1,2,3,0)
    
        # 2. OPTIONAL: Project the POTENTIAL if you want to keep 
        # the solution unique (Gauge fixing: Coulomb gauge)
        # potential -= div_f * grad(div(potential))
        
    # 3. Final projection: Ensure the RESULT (curl of A) is divergence-free
    final_field = curl3D(potential)
    final_field += div_f * torch.stack(gradient_stable3D(divergence_stable3D(final_field)), dim=-1)
    
    return final_field * Dx

def invert_inputs(shape,device='cpu'):
    *spatial_dims, last_dim = shape
    
    # 1. Full frequencies for all dimensions
    freqs = [torch.fft.fftfreq(n, device=device) for n in spatial_dims]
    
    # 2. Full frequencies for the last dimension
    freqs.append(torch.fft.fftfreq(last_dim, device=device))
    
    # 3. Convert to wavenumbers (k = 2 * pi * f)
    # meshgrid with indexing='ij' keeps W, H, D in order
    grid = tuple(2 * torch.pi * f for f in torch.meshgrid(*freqs, indexing='ij'))
    
    return grid

def invert_with_constraints(G_hat, grid, eps=1e-8):
    """
    Computes the unique vector field F given curl(F) = G, 
    assuming div(F) = 0 and no irrotational component.
    """
    W_x, W_y, W_z = grid[0], grid[1], grid[2]
    
    print("Curl: Grid shapes:", W_x.shape, W_y.shape, W_z.shape, G_hat.shape)

    # Calculate magnitude squared: ||w||^2
    omega_sq = W_x**2 + W_y**2 + W_z**2
    
    # Mask out the DC component (omega=0) to prevent division by zero
    mask = (omega_sq > eps).float()
    inv_omega_sq = torch.where(mask == 1, 1.0 / (omega_sq + eps), torch.zeros_like(omega_sq))
    
    # Cross product components: w x G
    cross_x = (W_y * G_hat[:,:,:,2] - W_z * G_hat[:,:,:,1])
    cross_y = (W_z * G_hat[:,:,:,0] - W_x * G_hat[:,:,:,2])
    cross_z = (W_x * G_hat[:,:,:,1] - W_y * G_hat[:,:,:,0])
    
    # Apply -i/||w||^2 factor
    F_x = -1.j * cross_x * inv_omega_sq
    F_y = -1.j * cross_y * inv_omega_sq
    F_z = -1.j * cross_z * inv_omega_sq
    
    return torch.stack([F_x, F_y, F_z],dim=-1)

def invert_divF(G_hat, grid, eps=1e-8):
    print("Grid shapes DivF:", grid[0].shape, grid[1].shape, grid[2].shape, G_hat.shape)
    return torch.unsqueeze(G_hat, dim=-1)*(torch.nn.functional.normalize(torch.stack(grid, dim=-1), dim=-1))

def CDtoEpF(G_hat, grid , eps=1e-8):
    W_x, W_y, W_z = grid[0], grid[1], grid[2]
    omega_sq = W_x**2 + W_y**2 + W_z**2
    mask = (omega_sq > eps).float()
    inv_omega_sq = torch.where(mask == 1, 1.0 / (omega_sq + eps), torch.zeros_like(omega_sq))
    
    # Dot product: w . G
    # Apply i/||w||^2 factor
    E_potential = -G_hat * torch.sqrt(inv_omega_sq)
    
    return E_potential 

def gradientF(G_hat,grid,eps=1e-8):
    return 1j*G_hat*(torch.stack(grid,dim=0))

def divergenceF(G_hat,grid,eps=1e-8):
    return 1j*torch.sum(G_hat*torch.stack(grid,dim=0),dim=0)


@timer
@torch.compile
def solve_Field(A, b):
    x = torch.zeros_like(b)
    r = b - torch.sparse.mm(A, x.unsqueeze(1)).squeeze()
    p = r.clone()
    rsold = torch.dot(r, r)
    if rsold < 1e-10: return x

    for i in range(50):
        Ap = torch.sparse.mm(A, p.unsqueeze(1)).squeeze()
        alpha = rsold / (torch.dot(p, Ap) + 1e-12)
        x += alpha * p
        r -= alpha * Ap
        rsnew = torch.dot(r, r)
        if torch.sqrt(rsnew) < 1e-4: break
        p = r + (rsnew / rsold) * p
        rsold = rsnew
    return x

@timer
@torch.compile
def solve_Field_3D(A, b):
    x = torch.zeros_like(b)
    r = b - torch.sparse.mm(A, x.unsqueeze(1)).squeeze()
    p = r.clone()
    rsold = torch.dot(r, r)
    if rsold < 1e-10: return x

    for i in range(50):
        Ap = torch.sparse.mm(A, p.unsqueeze(1)).squeeze()
        alpha = rsold / (torch.dot(p, Ap) + 1e-12)
        x += alpha * p
        r -= alpha * Ap
        rsnew = torch.dot(r, r)
        if torch.sqrt(rsnew) < 1e-4: break
        p = r + (rsnew / rsold) * p
        rsold = rsnew
    return x


if __name__ == '__main__':
    test = torch.randn((8, 8, 8, 3))
    test2 = -torch.stack(gradient_stable3D(divergence_stable3D(test)),dim=-1)
    #print(test2[4,4,4])
    #print(test2[1,1,1])
    print(sqrt(torch.sum(test2**2)))
    test3 = -curl3D(curl3D(test))
    test4 = divergence_stable3D(test2)

    print(test3[4,4,4])
    print(test3[1,1,1])

    print(test4[4,4,4])
    print(test4[1,1,1])

    print(test3[4,4,4] + test2[4,4,4]-test[4,4,4])