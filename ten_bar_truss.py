"""
10-Bar Truss FEA Solver - Differentiable PyTorch Implementation (IMPERIAL UNITS)

Enables gradient-based optimization of structural parameters.
All operations maintain computational graph for automatic differentiation.

UNITS: Imperial system (inches, kips, ksi)
  - Length: inches (in)
  - Force: kips (1 kip = 1000 lbf)
  - Stress: ksi (1 ksi = 1000 psi)
  - Area: square inches (in²)
  - Mass: kipm (1 kipm = 1000 lbm)
  - Density: pounds per cubic inch (lb/in³)
  - Acceleration: inches per second squared (in/s²)
"""

import torch

class TenBarTrussFEA:
    """
    Differentiable 10-bar truss finite element solver.
    
    All computations use PyTorch for automatic differentiation,
    enabling gradient-based optimization of design variables.
    
    IMPERIAL UNITS:
      - Geometry: inches
      - Forces: kips (1000 lbf)
      - Stresses: ksi
      - Areas: in²
      - Mass: kipm (1000 lbm)
      - Density: lb/in³
    """
    
    def __init__(self, E=10_000, density=0.0001,
                 include_self_weight=True, device='cpu', dtype=torch.float64):
        """
        Initialize the truss geometry and material properties.
        
        IMPERIAL UNITS SYSTEM (inches, pounds, seconds)
        
        Parameters:
        -----------
        E : float
            Young's modulus in ksi (default: 10,000 ksi for Al)
        density : float
            Material density in kip/in³ (default: 0.0001 kipm/in³ for Al)
        include_self_weight : bool
            Whether to include self-weight in analysis (default: True)
        device : str
            PyTorch device ('cpu' or 'cuda')
        dtype : torch.dtype
            Data type for computations (use float64 for better numerical stability)
        """
        self.device = device
        self.dtype = dtype
        self.include_self_weight = include_self_weight
        
        # Material properties (imperial units)
        self.E = torch.tensor(E, device=device, dtype=dtype)
        self.density = torch.tensor(density, device=device, dtype=dtype)
        
        # Standard 10-bar truss geometry (INCHES)
        # Node coordinates: [x, y]
        self.node_coord = torch.tensor([
            [720.0, 360.0],   # Node 0 (top right)
            [720.0, 0.0],     # Node 1 (bottom right, loaded)
            [360.0, 360.0],   # Node 2 (top middle)
            [360.0, 0.0],     # Node 3 (bottom middle, loaded)
            [0.0, 360.0],     # Node 4 (top left, fixed support)
            [0.0, 0.0]        # Node 5 (bottom left, fixed support)
        ], device=device, dtype=dtype)
        
        # Element connectivity (0-indexed)
        self.elem_con = torch.tensor([
            [2, 4],   # Element 0
            [0, 2],   # Element 1
            [3, 5],   # Element 2
            [1, 3],   # Element 3
            [2, 3],   # Element 4
            [0, 1],   # Element 5
            [3, 4],   # Element 6
            [2, 5],   # Element 7
            [1, 2],   # Element 8
            [0, 3]    # Element 9
        ], device=device, dtype=torch.long)
        
        self.n_nodes = self.node_coord.shape[0]
        self.n_elements = self.elem_con.shape[0]
        self.n_dof = 2 * self.n_nodes
        
        # External applied loads (at nodes 1 and 3, downward)
        self.external_loads = torch.zeros(self.n_dof, 1, device=device, dtype=dtype)
        F_applied = 150  # kips
        self.external_loads[2*1 + 1, 0] = -F_applied  # Node 1, y-direction
        self.external_loads[2*3 + 1, 0] = -F_applied  # Node 3, y-direction
        
        # Boundary conditions: nodes 4 and 5 are fixed
        self.fixed_dofs = torch.tensor([8, 9, 10, 11],
                                       device=device, dtype=torch.long)
        self.free_dofs = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7],
                                      device=device, dtype=torch.long)
        
        # Precompute element geometry (lengths and direction cosines)
        self._compute_element_geometry()
    
    def _compute_element_geometry(self):
        """Precompute element lengths and direction cosines."""
        x = self.node_coord[:, 0]
        y = self.node_coord[:, 1]
        
        # Element vectors
        node_i = self.elem_con[:, 0]
        node_j = self.elem_con[:, 1]
        
        dx = x[node_j] - x[node_i]
        dy = y[node_j] - y[node_i]
        
        self.elem_lengths = torch.sqrt(dx**2 + dy**2)
        self.cos_theta = dx / self.elem_lengths
        self.sin_theta = dy / self.elem_lengths
    
    def _build_element_stiffness(self, area, elem_idx):
        """
        Build element stiffness matrix in global coordinates.
        
        Parameters:
        -----------
        area : torch.Tensor
            Cross-sectional area of the element
        elem_idx : int
            Element index
        
        Returns:
        --------
        k_elem : torch.Tensor, shape (4, 4)
            Element stiffness matrix in global coordinates
        """
        c = self.cos_theta[elem_idx]
        s = self.sin_theta[elem_idx]
        L = self.elem_lengths[elem_idx]
        
        # Element stiffness matrix in global coordinates
        k_factor = self.E * area / L
        
        k_elem = k_factor * torch.tensor([
            [c*c,   c*s,  -c*c,  -c*s],
            [c*s,   s*s,  -c*s,  -s*s],
            [-c*c, -c*s,   c*c,   c*s],
            [-c*s, -s*s,   c*s,   s*s]
        ], device=self.device, dtype=self.dtype)
        
        return k_elem
    
    def _compute_self_weight_forces(self, cross_section_areas):
        """
        Compute nodal forces due to self-weight of truss elements.
        
        For each element, the weight is distributed equally (50/50) to the two nodes.
        This is the consistent load distribution for a linear bar element.
        
        IMPERIAL UNITS: Forces in kips, areas in in², lengths in inches
        
        Parameters:
        -----------
        cross_section_areas : torch.Tensor, shape (n_elements,)
            Cross-sectional area of each element in in²
        
        Returns:
        --------
        weight_forces : torch.Tensor, shape (n_dof, 1)
            Nodal forces due to self-weight in kips (in global coordinates)
        """
        weight_forces = torch.zeros(self.n_dof, 1, device=self.device, dtype=self.dtype)
        
        for e in range(self.n_elements):
            # Our density is measured in kips/in³
            # Therefore, to get weight we use:
            # Element weight = density * volume
            # Volume = area * length
            element_weight = self.density * cross_section_areas[e] * self.elem_lengths[e]
            
            # Distribute 50% to each node (in negative y-direction)
            node_i, node_j = self.elem_con[e]
            weight_per_node = element_weight / 2.0
            
            # Add to y-components (negative = downward)
            weight_forces[2*node_i + 1, 0] -= weight_per_node
            weight_forces[2*node_j + 1, 0] -= weight_per_node
        
        return weight_forces
    
    def solve(self, cross_section_areas):
        """
        Solve the truss FEA problem.
        
        IMPERIAL UNITS: All inputs/outputs in inches, kips, ksi
        
        Parameters:
        -----------
        cross_section_areas : torch.Tensor, shape (10,)
            Cross-sectional area for each element in in²
            Must require_grad=True for differentiation
        
        Returns:
        --------
        results : dict
            Dictionary containing:
            - 'displacements': nodal displacements [in], shape (n_dof, 1)
            - 'stresses': element stresses [ksi], shape (n_elements,)
            - 'forces': element forces [kips], shape (n_elements,)
            - 'mass': total mass [kip], scalar
            - 'max_displacement': maximum absolute displacement [in], scalar
            - 'max_stress': maximum absolute stress [ksi], scalar
            - 'force_vector': total applied forces including self-weight [kips]
        """
        cross_section_areas = torch.as_tensor(cross_section_areas)

        # Build total force vector
        force_vector = self.external_loads.clone()
        
        # Add self-weight forces if enabled
        if self.include_self_weight:
            weight_forces = self._compute_self_weight_forces(cross_section_areas)
            force_vector += weight_forces
        
        # Initialize global stiffness matrix
        K_global = torch.zeros(self.n_dof, self.n_dof, 
                              device=self.device, dtype=self.dtype)
        
        # Assemble global stiffness matrix
        for e in range(self.n_elements):
            k_elem = self._build_element_stiffness(cross_section_areas[e], e)
            
            # Get DOF indices for this element
            node_i, node_j = self.elem_con[e]
            dofs = torch.tensor(
                [2*node_i, 2*node_i+1, 2*node_j, 2*node_j+1],
                device=self.device, dtype=torch.long
            )
            
            # Assemble into global matrix
            for i, dof_i in enumerate(dofs):
                for j, dof_j in enumerate(dofs):
                    K_global[dof_i, dof_j] += k_elem[i, j]
        
        # Extract reduced system (free DOFs only)
        K_reduced = K_global[self.free_dofs[:, None], self.free_dofs]
        F_reduced = force_vector[self.free_dofs]
        
        # Solve for displacements (this operation is differentiable)
        u_reduced = torch.linalg.solve(K_reduced, F_reduced)
        
        # Reconstruct full displacement vector
        displacements = torch.zeros(self.n_dof, 1, device=self.device, dtype=self.dtype)
        displacements[self.free_dofs] = u_reduced
        
        # Calculate element stresses and forces
        stresses = torch.zeros(self.n_elements, device=self.device, dtype=self.dtype)
        forces = torch.zeros(self.n_elements, device=self.device, dtype=self.dtype)
        
        for e in range(self.n_elements):
            node_i, node_j = self.elem_con[e]
            c = self.cos_theta[e]
            s = self.sin_theta[e]
            L = self.elem_lengths[e]
            
            # Element DOFs
            u_elem = torch.tensor([
                displacements[2*node_i, 0],
                displacements[2*node_i+1, 0],
                displacements[2*node_j, 0],
                displacements[2*node_j+1, 0]
            ], device=self.device, dtype=self.dtype)
            
            # Stress calculation: σ = (E/L) * [-c, -s, c, s] · u
            stresses[e] = (self.E / L) * torch.dot(
                torch.tensor([-c, -s, c, s], device=self.device, dtype=self.dtype),
                u_elem
            )
            
            forces[e] = stresses[e] * cross_section_areas[e]
        
        # Calculate total mass (pounds)
        # mass = density * volume = (kip/in³) * (in²) * (in) = kip
        mass = torch.sum(cross_section_areas * self.elem_lengths * self.density)
        
        # Additional metrics
        max_displacement = torch.max(torch.abs(displacements))
        max_stress = torch.max(torch.abs(stresses))
        
        results = {
            "displacements": displacements,
            "stresses": stresses,
            "forces": forces,
            "mass": mass,
            "max_displacement": max_displacement,
            "max_stress": max_stress,
            "force_vector": force_vector
        }
        
        return results


def print_results(results, cross_section_areas=None):
    """Print the FEA results in a readable format (IMPERIAL UNITS)."""
    
    print("=" * 70)
    print("10-BAR TRUSS FEA RESULTS (PyTorch - Imperial Units)")
    print("=" * 70)
    
    if cross_section_areas is not None:
        print("\nCROSS-SECTIONAL AREAS [in²]")
        print("-" * 70)
        areas_in2 = cross_section_areas.detach().cpu().numpy()
        for i, area in enumerate(areas_in2):
            print(f"Element {i+1:2d}: {area:10.4f}")
    
    print("\nNODAL DISPLACEMENTS [in]")
    print("-" * 70)
    print("Node    u_x              u_y")
    print("-" * 70)
    disp = results['displacements'].detach().cpu().numpy()
    for i in range(len(disp) // 2):
        print(f"{i+1:4d}    {disp[2*i, 0]:+.6e}    {disp[2*i+1, 0]:+.6e}")
    
    print("\nELEMENT STRESSES AND FORCES")
    print("-" * 70)
    print("Elem    Stress [ksi]     Force [kips]")
    print("-" * 70)
    stresses = results['stresses'].detach().cpu().numpy()
    forces = results['forces'].detach().cpu().numpy()
    for i in range(len(stresses)):
        print(f"{i+1:4d}    {stresses[i]:+12.4f}    {forces[i]:+12.4f}")
    
    print("\n" + "=" * 70)
    print(f"TOTAL MASS:           {results['mass'].item():.3f} kips")
    print(f"MAX DISPLACEMENT:     {results['max_displacement'].item():.6f} in")
    print(f"MAX STRESS:           {results['max_stress'].item():.4f} ksi")
    print("=" * 70)


def example_forward_pass():
    """Example: Basic forward pass with fixed areas."""
    print("EXAMPLE 1: Forward pass with initial cross-sections\n")
    
    # Create solver
    solver = TenBarTrussFEA()
    
    # Initial areas (10 in² for all elements)
    areas = torch.ones(10, device=solver.device, dtype=solver.dtype) * 10.0  # in²
    
    # Solve
    results = solver.solve(areas)
    print_results(results, areas)
    
    # Show weight contribution
    print("\nSelf-weight analysis:")
    weight_forces = solver._compute_self_weight_forces(areas)
    total_self_weight = -weight_forces.sum().item()  # Sum of downward forces (kip)
    total_applied = -solver.external_loads.sum().item()  # Applied loads (kips)
    print(f"  Applied loads:   {total_applied:.2f} kips")
    print(f"  Self-weight:     {total_self_weight:.2f} kips")
    print(f"  Total load:      {(total_applied + total_self_weight):.2f} kips")
    print(f"  Self-weight is {total_self_weight/total_applied*100:.1f}% of applied loads")


# def example_gradient_computation():
#     """Example: Compute gradients of mass and max displacement w.r.t. areas."""
#     print("\n\nEXAMPLE 2: Gradient computation\n")
#     
#     solver = TenBarTrussFEA()
#     
#     # Initial areas with gradient tracking (10 in²)
#     areas = torch.ones(10, device=solver.device, dtype=solver.dtype, 
#                       requires_grad=True) * 10.0
#     
#     # Solve
#     results = solver.solve(areas)
#     
#     # Compute gradient of mass w.r.t. areas
#     mass = results['mass']
#     mass.backward(retain_graph=True)
#     
#     print("Gradient of mass w.r.t. cross-sectional areas [kip/in²]:")
#     print("-" * 70)
#     grad_mass = areas.grad.detach().cpu().numpy()
#     
#     # Reset gradients
#     areas.grad.zero_()
#     
#     # Compute gradient of max displacement w.r.t. areas
#     max_disp = results['max_displacement']
#     max_disp.backward()
#     
#     print("\nGradient of max displacement w.r.t. cross-sectional areas [in/in²]:")
#     print("-" * 70)
#     grad_disp = areas.grad.detach().cpu().numpy()


# def example_gradient_based_optimization():
#     """Example: Simple gradient descent to minimize mass subject to stress constraint."""
#     print("\n\nEXAMPLE 3: Gradient-based optimization\n")
#     print("Objective: Minimize mass")
#     print("Constraint: max_stress <= 25 ksi (approximate with penalty)")
#     print("=" * 70)
#     
#     solver = TenBarTrussFEA()
#     
#     # Initial design (start larger to satisfy constraints)
#     areas = torch.ones(10, device=solver.device, dtype=solver.dtype, 
#                       requires_grad=True) * 5.0  # 5 in²
#     
#     # Optimizer
#     optimizer = torch.optim.Adam([areas], lr=1e-4)
#     
#     # Constraint parameters
#     max_stress_limit = 25   #ksi
#     penalty_weight = 1e-8
#     
#     print("\nIteration | Mass [kip] | Max Stress [ksi] | Loss")
#     print("-" * 70)
#     
#     for iteration in range(100):
#         optimizer.zero_grad()
#         
#         # Solve FEA
#         results = solver.solve(areas)
#         
#         # Objective: minimize mass
#         mass = results['mass']
#         
#         # Penalty for stress constraint violation
#         max_stress = results['max_stress']
#         stress_violation = torch.relu(max_stress - max_stress_limit)
#         
#         # Loss function
#         loss = mass + penalty_weight * stress_violation**2
#         
#         # Backpropagation
#         loss.backward()
#         
#         # Update
#         optimizer.step()
#         
#         # Enforce minimum area constraint (0.1 in²)
#         with torch.no_grad():
#             areas.clamp_(min=0.1)
#         
#         # Print progress
#         if iteration % 10 == 0:
#             print(f"{iteration:9d} | {mass.item():9.2f} | "
#                   f"{max_stress.item():16.2f} | {loss.item():9.2f}")
#     
#     print("\nFinal optimized design:")
#     print_results(results, areas)


if __name__ == "__main__":
    # Run examples
    example_forward_pass()
    #example_gradient_computation()
    #example_gradient_based_optimization()
