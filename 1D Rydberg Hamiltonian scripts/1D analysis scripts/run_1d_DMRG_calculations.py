"""Configuration-driven 1D Rydberg boundary scans; original numerical kernels retained."""
import argparse
import itertools
import traceback
from copy import deepcopy
import math
import sys
from numpy.polynomial.laguerre import laggauss
from scipy.optimize import least_squares, minimize
import hashlib
import os
import pickle
import time
import sys
import math
from numpy.polynomial.laguerre import laggauss
from scipy.optimize import least_squares, minimize
from pathlib import Path
import numpy as np
import scipy
from scipy.sparse.linalg import eigsh
from scipy.signal import find_peaks


# Exponential fitting (original notebook routines)
# -----------------------------
# Utility: build GL-based init
# -----------------------------
def gauss_laguerre_init(K):
    """
    Returns initial positive A (amplitudes) and b (decays) from Gauss-Laguerre quadrature for 1/r^6.
    """
    t, w = laggauss(K)   # nodes and weights for weight e^{-t}
    # From derivation: b_i = t_i, A_i = (w_i * t_i^5 * exp (t_i)) / 5!
    A = (w * (t**5) * np.exp(t)) / math.factorial(5)
    b = t.copy()
    return A, b

# -----------------------------
# Model and residuals
# -----------------------------
def exp_sum(A, b, r):
    # A,b: arrays length K; r: (M,) array
    return np.sum((A[:,None] * np.exp(-b[:,None] * r[None,:])), axis=0)

def residuals_logparam(x, r, target):
    """
    x contains [alpha_0..alpha_{K-1}, beta_0..beta_{K-1}] where
    A_k = exp(alpha_k), b_k = exp(beta_k)
    """
    K = len(x)//2
    alpha = np.exp(x[:K])
    beta = np.exp(x[K:])
    pred = exp_sum(alpha, beta, r)
    target_max = target.max()
    return pred - target

# -----------------------------
# Positive exponential fitting
# -----------------------------
def fit_positive_exp_sum(K, r_fit, refine=True):
    target = 1.0 / (r_fit**6)
    A0, b0 = gauss_laguerre_init(K)
    alpha0 = np.log(A0)
    beta0 = np.log(b0)
    x0 = np.concatenate([alpha0, beta0])

    if not refine:
        return np.exp(alpha0), np.exp(beta0)

    fun = lambda x: residuals_logparam(x, r_fit, target)
    res = least_squares(fun, x0, method='trf', xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=10_000)
    Khalf = len(res.x)//2

    return np.exp(res.x[:Khalf]), np.exp(res.x[Khalf:]), res

def fit_positive_exp_sum_bfgs(K, r_fit, refine=True):
    target = 1.0 / (r_fit**6)
    A0, b0 = gauss_laguerre_init(K)
    alpha0 = np.log(A0)
    beta0  = np.log(b0)
    x0 = np.concatenate([alpha0, beta0])

    if not refine:
        return np.exp(alpha0), np.exp(beta0)

    # Scalar objective: sum of squared residuals
    def obj_fun(x):
        res = residuals_logparam(x, r_fit, target)
        return np.sum(res**2)

    res = minimize(obj_fun, x0, method='L-BFGS-B',
                   options={'gtol':1e-12, 'ftol':1e-12, 'maxiter':10_000, 'disp': True})

    Khalf = len(res.x)//2
    A_opt = np.exp(res.x[:Khalf])
    b_opt = np.exp(res.x[Khalf:])

    return A_opt, b_opt, res

def benchmark_errors_optimizer(K_list, Rmax_list, optimizer="ls"):
    """
    K_list: list of number of exponentials
    Rmax_list: list of maximum r values
    optimizer: "ls" for least_squares, "bfgs" for BFGS

    Returns:
        max_err_matrix: (len(K_list), len(Rmax_list)) array of max abs errors
        sum_err_matrix: (len(K_list), len(Rmax_list)) array of sum abs errors
        K_list: array of K values
        Rmax_list: array of Rmax values
        fit_params: dict keyed by (K, Rmax) with values {'A': A_opt, 'b': b_opt}
    """
    K_list = np.array(K_list)
    Rmax_list = np.array(Rmax_list)
    max_err_matrix = np.zeros((len(K_list), len(Rmax_list)))
    sum_err_matrix = np.zeros((len(K_list), len(Rmax_list)))

    # Dictionary to store fit parameters
    fit_params = {}

    for iK, K in enumerate(K_list):
        for iR, Rmax in enumerate(Rmax_list):
            print(f"\nValue of K: {K}")
            print(f"Value of Rmax: {Rmax}")

            r_fit = np.arange(1, Rmax)      # fit up to Rmax-1
            r_eval = np.linspace(1, Rmax+1)
            exact_eval = 1.0 / (r_eval**6)

            # Select optimizer
            if optimizer.lower() == "ls":
                A_opt, b_opt, _ = fit_positive_exp_sum(K, r_fit, refine=True)
            elif optimizer.lower() == "bfgs":
                A_opt, b_opt, _ = fit_positive_exp_sum_bfgs(K, r_fit)
            else:
                raise ValueError("optimizer must be 'ls' or 'bfgs'")

            approx_eval = exp_sum(A_opt, b_opt, r_eval)
            abs_err = np.abs(approx_eval - exact_eval)
            max_err_matrix[iK, iR] = abs_err.max()
            sum_err_matrix[iK, iR] = abs_err.sum()

            print(f"Max. abs. error: {max_err_matrix[iK, iR]:.3e}")
            print(f"Sum. abs. error: {sum_err_matrix[iK, iR]:.3e}")

            # Store fit parameters
            fit_params[(K, Rmax)] = {'A': A_opt, 'b': b_opt}

    return max_err_matrix, sum_err_matrix, K_list, Rmax_list, fit_params

# Tensor network primitives
def LeftCanonical(M):
    Mcopy = M.copy() #create copy of M
    
    N = len(Mcopy) #nr of sites
    
    for l in range(N):
        # reshape
        Taux = Mcopy[l]
        Taux = np.reshape(Taux,(np.shape(Taux)[0]*np.shape(Taux)[1],np.shape(Taux)[2]))
        
        # SVD
        U,S,Vdag = np.linalg.svd(Taux,full_matrices=False)
        '''
            Note: full_matrices=False leads to a trivial truncation of the matrices (thin SVD).
        '''
        
        # update M[l]
        Mcopy[l] = np.reshape(U,(np.shape(Mcopy[l])[0],np.shape(Mcopy[l])[1],np.shape(U)[1]))
        
        # update M[l+1]
        SVdag = np.matmul(np.diag(S),Vdag)
        if l < N-1:         
            Mcopy[l+1] = np.einsum('ij,jkl',SVdag,Mcopy[l+1])
        else:
            '''
                Note: in the last site (l=N-1), S*Vdag is a number that determines the normalization of the MPS. 
                    We discard this number, which corresponds to normalizing the MPS.
            '''
            
    return Mcopy

def RightCanonical(M):

    Mcopy = M.copy()  # copy the MPS
    N = len(Mcopy)    # number of sites

    for l in reversed(range(N)):
        # reshape: merge left and physical legs
        Taux = Mcopy[l]
        Taux = np.reshape(Taux, (np.shape(Taux)[0], -1))  # (left, phys*right) → prepare for right-to-left sweep

        # SVD
        U, S, Vdag = np.linalg.svd(Taux, full_matrices=False)

        # update M[l] ← V† reshaped back
        Mcopy[l] = np.reshape(Vdag, (np.shape(S)[0], np.shape(Mcopy[l])[1], np.shape(Mcopy[l])[2]))

        # push U·S to the previous site
        if l > 0:
            US = np.matmul(U, np.diag(S))
            Mcopy[l-1] = np.einsum('ijk,kl->ijl', Mcopy[l-1], US)
        else:
            # site l = 0: drop norm factor
            pass

    return Mcopy

def ZipperLeft(Tl,Mb,O,Mt):
    Taux = np.einsum('ijk,klm',Mb,Tl)
    Taux = np.einsum('ijkl,kjmn',Taux,O)
    Tf = np.einsum('ijkl,jlm',Taux,Mt)
    
    return Tf

def ZipperRight(Tr,Mb,O,Mt):
    Taux = np.einsum('ijk,klm',Mt,Tr)
    Taux = np.einsum('ijkl,mnkj',Taux,O)
    Tf = np.einsum('ijkl,jlm',Taux,Mb)
    
    return Tf

def entanglement_entropy(S, eps=1e-15):
    """
    von Neumann entropy from Schmidt values S (singular values).
    Normalizes probabilities p_i = S_i^2 / sum(S^2) and removes tiny terms.
    """
    p = S**2
    norm = p.sum()
    if norm <= 0:
        return 0.0
    p = p / norm
    p = p[p > eps]
    return -np.sum(p * np.log(p))


# Hamiltonian and DMRG
def single_site_interaction_MPO_clean(A_list, b_list, R_b):
    """
    Build numeric single-site MPO tensor W_tensor of shape (D, d, D, d).
    Block structure repeated K times where D = 3*K.
    """
    A_list = np.asarray(A_list, dtype=float)
    b_list = np.asarray(b_list, dtype=float)
    K = len(A_list)
    D = 3 * K
    d = 2
    I2 = np.eye(2, dtype=float)
    n_op = np.array([[0., 0.], [0., 1.]], dtype=float)

    W = np.zeros((D, d, D, d), dtype=float)

    for k in range(K):
        base = 3 * k
        A_k = A_list[k]
        b_k = b_list[k]
        x_k = np.exp(-b_k)

        # block entries (2x2 each)
        W[base + 0, :, base + 0, :] = I2
        W[base + 1, :, base + 0, :] = n_op
        W[base + 1, :, base + 1, :] = x_k * I2
        W[base + 2, :, base + 1, :] = (A_k * x_k * (R_b**6)/2) * n_op
        W[base + 2, :, base + 2, :] = I2

    return W

def build_interaction_chain_from_Wtensor_corrected(W_tensor, N):
    """
    Build chain MPO list of length N from W_tensor (D,d,D,d).
    Activates all channels at left and right boundaries.
    """
    D, d1, D2, d2 = W_tensor.shape
    assert d1 == d2 == 2
    assert D == D2
    assert D % 3 == 0
    K = D // 3

    start_cols = np.arange(0, D, 3)        # start columns of each channel
    end_rows   = start_cols + 2            # end rows of each channel

    H = [None] * N

    # Left boundary: sum of all end_rows rows
    H[0] = np.sum(W_tensor[end_rows, :, :, :], axis=0)[None, :, :, :]

    # Bulk sites: copy W_tensor
    for site in range(1, N-1):
        H[site] = W_tensor.copy()

    # Right boundary: sum of all start_cols columns
    H[-1] = np.sum(W_tensor[:, :, start_cols, :], axis=2)[:, :, None, :]

    return H

def onsite_MPO(
    N,
    Omega,
    delta_bulk,
    boundary_size=0,
    boundary_type=None,
    delta_boundary=None,
    alpha_left=0.0,
    alpha_right=0.0
):
    """
    Build the on-site MPO for a 1D Rydberg chain with site-dependent detuning delta[i],
    including optional boundary detuning profiles.

    Parameters
    ----------
    N : int
        Number of sites.
    Omega : float
        Rabi frequency.
    delta_bulk : float
        Detuning in the bulk sites.
    boundary_size : int, optional
        Number of sites in each boundary region. Default is 0.
    boundary_type : {'uniform', 'linear', 'quadratic', 'cubic', None}, optional
        Type of boundary detuning profile.
        - 'uniform'   : Constant detuning delta_boundary at boundary sites.
        - 'linear'    : Linear interpolation between edge and interface.
        - 'quadratic' : Quadratic interpolation between edge and interface.
        - 'cubic'     : Cubic interpolation between edge and interface.
        Default is None.
    delta_boundary : float, optional
        Detuning at the first and last sites (edge detuning).
        Required for nontrivial boundary profiles.
    alpha_left : float, optional
        Detuning mismatch at the left boundary–bulk interface:
        interface detuning = delta_bulk + alpha_left.
    alpha_right : float, optional
        Detuning mismatch at the right boundary–bulk interface:
        interface detuning = delta_bulk + alpha_right.

    Returns
    -------
    H : list
        MPO tensors for the onsite Hamiltonian.
    delta : np.ndarray
        Site-dependent detuning profile.
    """
    d = 2
    D = 2
    I2 = np.eye(2)
    n_op = np.array([[0., 0.], [0., 1.]])
    sigma_x = np.array([[0., 1.], [1., 0.]])

    # Start with uniform bulk detuning
    delta = np.full(N, delta_bulk, dtype=float)

    def make_ramp(start, stop, size, profile="linear"):
        """
        Interpolate from start -> stop over 'size' points
        using the chosen profile.
        """
        if size <= 0:
            return np.array([], dtype=float)
        if size == 1:
            return np.array([start], dtype=float)

        t = np.linspace(0.0, 1.0, size)

        if profile == "linear":
            s = t
        elif profile == "quadratic":
            s = t**2
        elif profile == "cubic":
            s = t**3
        else:
            raise ValueError(
                "profile must be one of: 'linear', 'quadratic', 'cubic'."
            )

        return start + (stop - start) * s

    if boundary_size > 0 and boundary_type is not None:
        btype = boundary_type.lower()

        # -------------------------------------
        # UNIFORM boundary case
        # -------------------------------------
        if btype == "uniform":
            if delta_boundary is None:
                raise ValueError("For 'uniform' boundaries, delta_boundary must be specified.")

            delta[:boundary_size] = delta_boundary
            delta[-boundary_size:] = delta_boundary

        # -------------------------------------
        # RAMPED boundary cases
        # -------------------------------------
        elif btype in {"linear", "quadratic", "cubic"}:
            if delta_boundary is None:
                raise ValueError(
                    f"For '{btype}' boundaries, delta_boundary must be specified."
                )

            # Define left and right interface detunings
            delta_interface_left = delta_bulk + alpha_left
            delta_interface_right = delta_bulk + alpha_right

            # Left: edge -> interface
            left_ramp = make_ramp(
                start=delta_boundary,
                stop=delta_interface_left,
                size=boundary_size,
                profile=btype
            )

            # Right: interface -> edge
            right_ramp = make_ramp(
                start=delta_boundary,
                stop=delta_interface_right,
                size=boundary_size,
                profile=btype
            )[::-1]

            delta[:boundary_size] = left_ramp
            delta[-boundary_size:] = right_ramp

        else:
            raise ValueError(
                "boundary_type must be one of: "
                "'uniform', 'linear', 'quadratic', 'cubic', or None."
            )

    # -------------------------------------
    # Construct MPO tensors
    # -------------------------------------
    H = []
    for i in range(N):
        W = np.zeros((D, d, D, d))
        W[0, :, 0, :] = I2
        W[1, :, 1, :] = I2
        W[1, :, 0, :] = (Omega / 2) * sigma_x - delta[i] * n_op
        H.append(W)

    # Adjust MPO edges (open boundary conditions)
    H[0] = H[0][-1:, :, :, :]
    H[-1] = H[-1][:, :, 0:1, :]

    return H, delta

def num_operator_MPO(N):
    ## Function to build the number operator MPO

    # Define local operators
    d = 2
    D = 2
    I2 = np.eye(2)
    n_op = np.array([[0.,0.],[0.,1.]])

    # Build the MPO
    H = []
    for site in range(N):
        W = np.zeros((D, d, D, d))
        W[0, :, 0, :] = I2          # propagate identity
        W[1, :, 1, :] = I2          # propagate identity along bottom-right
        W[1, :, 0, :] = n_op  # local on-site term
        H.append(W)

    # Edge tensors
    Hl = W
    H[0] = Hl[-1:np.shape(Hl)[0],:,:,:]
    H[N-1] = Hl[:,:,0:1,:]

    return H

def add_mpos_clean(H1, H2):
    """
    Sum two MPOs (list of length N).
    Preserves correct boundary dimensions: 
      left edge (1,d,D,d), bulk (D,d,D,d), right edge (D,d,1,d).
    """
    assert len(H1) == len(H2)
    N = len(H1)
    Hsum = []
    
    for i in range(N):
        D1l, d1a, D1r, d1b = H1[i].shape
        D2l, d2a, D2r, d2b = H2[i].shape
        assert d1a == d2a == d1b == d2b
        d = d1a

        # left edge
        if i == 0:
            W = np.zeros((1, d, D1r + D2r, d))
            W[0, :, :D1r, :] = H1[i][0, :, :, :]
            W[0, :, D1r:, :] = H2[i][0, :, :, :]
        # right edge
        elif i == N-1:
            W = np.zeros((D1l + D2l, d, 1, d))
            W[:D1l, :, 0, :] = H1[i][:, :, 0, :]
            W[D1l:, :, 0, :] = H2[i][:, :, 0, :]
        # bulk
        else:
            W = np.zeros((D1l + D2l, d, D1r + D2r, d))
            W[:D1l, :, :D1r, :] = H1[i]
            W[D1l:, :, D1r:, :] = H2[i]
        Hsum.append(W)
    
    return Hsum

def fDMRG_1site_GS_OBC_warm_start(H, D, Nsweeps, clip_val=1e10, svd_cutoff=1e-12, M_init=None):
    """
    1-site DMRG for a chain with open boundary conditions.
    H : list of MPOs for each site
    D : bond dimension
    Nsweeps : number of DMRG sweeps
    clip_val : maximum absolute value to clip tensors (avoid NaN/Inf)
    svd_cutoff : cutoff for singular values to avoid small/NaN propagation
    M_init : optional initial MPS (list of tensors). If None, random MPS is used.
    
    Returns:
        E_list : list of energies during sweeps
        M : final optimized MPS
        S_mid_final : final middle-cut entanglement entropy
    """
    N = len(H)
    middle_cut = N // 2   # measure entropy at this cut

    # -----------------------
    # Initialization of MPS
    # -----------------------
    if M_init is None:
        # Random MPS
        M = []
        M.append(np.random.rand(1, np.shape(H[0])[3], D))
        for l in range(1, N-1):
            M.append(np.random.rand(D, np.shape(H[l])[3], D))
        M.append(np.random.rand(D, np.shape(H[N-1])[3], 1))
    else:
        # Use provided initial guess (deep copy to avoid overwriting)
        M = [np.copy(tensor) for tensor in M_init]

    # Canonicalize
    M = LeftCanonical(M)
    M = RightCanonical(M)
    
    # Initialize Hzip
    Hzip = [np.ones((1,1,1)) for _ in range(N+2)]
    for l in range(N-1, -1, -1):
        Hzip[l+1] = ZipperRight(Hzip[l+2], M[l].conj().T, H[l], M[l])
        Hzip[l+1] = np.clip(Hzip[l+1], -clip_val, clip_val)
    
    E_list = []
    S_mid_final = None
    
    for sweep in range(Nsweeps):
        print(f"  DMRG sweep {sweep+1}/{Nsweeps} started", flush=True)
        # Right sweep
        for l in range(N):
            Taux = np.einsum('ijk,jlmn', Hzip[l], H[l])
            Taux = np.einsum('ijklm,nlo', Taux, Hzip[l+2])
            Taux = np.transpose(Taux, (0,2,5,1,3,4))
            Hmat = np.reshape(Taux, (Taux.shape[0]*Taux.shape[1]*Taux.shape[2],
                                      Taux.shape[3]*Taux.shape[4]*Taux.shape[5]))
            Hmat = np.nan_to_num(Hmat, nan=0.0, posinf=clip_val, neginf=-clip_val)
            scale = np.max(np.abs(Hmat))
            if scale > 0:
                Hmat /= scale
            
            if Hmat.shape[0] < 3000:
                val, vec = np.linalg.eigh(Hmat)
                val, vec = val[0:1], vec[:, 0:1]
            else:
                try:
                    val, vec = eigsh(Hmat, k=1, which='SA', maxiter=50000)
                except:
                    val, vec = np.linalg.eigh(Hmat)
                    val, vec = val[0:1], vec[:, 0:1]
            val *= scale
            E_list.append(val[0])
            
            # Update MPS tensor with truncated SVD
            Taux2 = vec.reshape(Taux.shape[0]*Taux.shape[1], Taux.shape[2])
            U, S, Vh = scipy.linalg.svd(Taux2, full_matrices=False)
            keep = S > svd_cutoff
            U, S, Vh = U[:, keep], S[keep], Vh[keep, :]
            M[l] = np.reshape(U, (Taux.shape[0], Taux.shape[1], len(S)))
            if l < N-1:
                M[l+1] = np.einsum('ij,jkl->ikl', np.diag(S) @ Vh, M[l+1])
            
            if l == middle_cut:
                S_mid_final = entanglement_entropy(S)
            
            Hzip[l+1] = ZipperLeft(Hzip[l], M[l].conj().T, H[l], M[l])
            Hzip[l+1] = np.clip(Hzip[l+1], -clip_val, clip_val)
        
        # Left sweep
        for l in range(N-1, -1, -1):
            Taux = np.einsum('ijk,jlmn', Hzip[l], H[l])
            Taux = np.einsum('ijklm,nlo', Taux, Hzip[l+2])
            Taux = np.transpose(Taux, (0,2,5,1,3,4))
            Hmat = np.reshape(Taux, (Taux.shape[0]*Taux.shape[1]*Taux.shape[2],
                                      Taux.shape[3]*Taux.shape[4]*Taux.shape[5]))
            Hmat = np.nan_to_num(Hmat, nan=0.0, posinf=clip_val, neginf=-clip_val)
            scale = np.max(np.abs(Hmat))
            if scale > 0:
                Hmat /= scale
            
            if Hmat.shape[0] < 3000:
                val, vec = np.linalg.eigh(Hmat)
                val, vec = val[0:1], vec[:,0:1]
            else:
                try:
                    val, vec = eigsh(Hmat, k=1, which='SA', maxiter=50000)
                except:
                    val, vec = np.linalg.eigh(Hmat)
                    val, vec = val[0:1], vec[:,0:1]
            val *= scale
            E_list.append(val[0])
            
            # Update MPS tensor
            Taux2 = vec.reshape(Taux.shape[0], Taux.shape[1]*Taux.shape[2])
            U, S, Vh = scipy.linalg.svd(Taux2, full_matrices=False)
            keep = S > svd_cutoff
            U, S, Vh = U[:, keep], S[keep], Vh[keep, :]
            M[l] = np.reshape(Vh, (Vh.shape[0], Taux.shape[1], Taux.shape[2]))
            if l > 0:
                M[l-1] = np.einsum('ijk,kl->ijl', M[l-1], U @ np.diag(S))
            
            if l == middle_cut:
                S_mid_final = entanglement_entropy(S)
            
            Hzip[l+1] = ZipperRight(Hzip[l+2], M[l].conj().T, H[l], M[l])
            Hzip[l+1] = np.clip(Hzip[l+1], -clip_val, clip_val)
    
        print(f"  DMRG sweep {sweep+1}/{Nsweeps} complete | E={E_list[-1]:.10f} | S={S_mid_final:.8f}", flush=True)



    return E_list, M, S_mid_final

def get_excitation_probability(mps, num_mpo, N):
    ## Function to compute the Rydberg excitation probability in the chain

    # Compute expectation value
    Taux = np.ones((1, 1, 1))
    for l in range(N):
        Taux = ZipperLeft(Taux, mps[l].conj().T, num_mpo[l], mps[l])

    # Rydberg excitation probability
    prob = Taux[0, 0, 0] / N
    return prob


# Density and Fourier analysis
def get_per_site_excitation_densities(mps, N):
    """Compute <n_j> for all sites in the chain."""
    return [get_site_excitation_probability(mps, N, j) for j in range(N)]

def single_site_num_operator_MPO(N, j):
    """
    Construct MPO for number operator acting only on site j (0-indexed).
    """
    d = 2
    n_op = np.array([[0., 0.], [0., 1.]])
    I2   = np.eye(2)

    mpo = []
    for site in range(N):
        if site == j:
            W = n_op.reshape(1, d, 1, d)   # shape (1, d, 1, d)
        else:
            W = I2.reshape(1, d, 1, d)
        mpo.append(W)
    
    return mpo

def get_site_excitation_probability(mps, N, j):
    mpo = single_site_num_operator_MPO(N, j)
    Taux = np.ones((1, 1, 1))
    for l in range(N):
        Taux = ZipperLeft(Taux, mps[l].conj().T, mpo[l], mps[l])
    
    return Taux[0, 0, 0].real

def continuous_structure_factor_refined(n, oversample=1000, prominence=1.0):
    """Notebook FFT + local DFT peak refinement, using precomputed densities."""
    n = np.asarray(n)
    N = len(n)
    S_fft = np.abs(np.fft.fft(n))[1:]
    ks_fft = 2 * np.pi * np.arange(1, N) / N
    indices, _ = find_peaks(S_fft, prominence=prominence)
    dk = 2 * np.pi / N
    j = np.arange(N)
    k_peaks, S_peaks = [], []
    for idx in indices:
        k_bin = ks_fft[idx]
        k_local = np.linspace(k_bin-dk/2, k_bin+dk/2, oversample, endpoint=False)
        S_local = np.abs(np.exp(-1j * np.outer(k_local, j)).dot(n))
        i = np.argmax(S_local)
        k_peaks.append(float(k_local[i]))
        S_peaks.append(float(S_local[i]))
    return dict(k_peaks_2pi=[k/(2*np.pi) for k in k_peaks],
                k_peaks=k_peaks, S_peaks=S_peaks)

# ---------------------------------------------------------------------------
# Exponential fitting (original notebook functions)
# ---------------------------------------------------------------------------
# -----------------------------
# Utility: build GL-based init
# -----------------------------
def gauss_laguerre_init(K):
    """
    Returns initial positive A (amplitudes) and b (decays) from Gauss-Laguerre quadrature for 1/r^6.
    """
    t, w = laggauss(K)   # nodes and weights for weight e^{-t}
    # From derivation: b_i = t_i, A_i = (w_i * t_i^5 * exp (t_i)) / 5!
    A = (w * (t**5) * np.exp(t)) / math.factorial(5)
    b = t.copy()
    return A, b

# -----------------------------
# Model and residuals
# -----------------------------
def exp_sum(A, b, r):
    # A,b: arrays length K; r: (M,) array
    return np.sum((A[:,None] * np.exp(-b[:,None] * r[None,:])), axis=0)

def residuals_logparam(x, r, target):
    """
    x contains [alpha_0..alpha_{K-1}, beta_0..beta_{K-1}] where
    A_k = exp(alpha_k), b_k = exp(beta_k)
    """
    K = len(x)//2
    alpha = np.exp(x[:K])
    beta = np.exp(x[K:])
    pred = exp_sum(alpha, beta, r)
    target_max = target.max()
    return pred - target

# -----------------------------
# Positive exponential fitting
# -----------------------------
def fit_positive_exp_sum(K, r_fit, refine=True):
    target = 1.0 / (r_fit**6)
    A0, b0 = gauss_laguerre_init(K)
    alpha0 = np.log(A0)
    beta0 = np.log(b0)
    x0 = np.concatenate([alpha0, beta0])

    if not refine:
        return np.exp(alpha0), np.exp(beta0)

    fun = lambda x: residuals_logparam(x, r_fit, target)
    res = least_squares(fun, x0, method='trf', xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=10_000)
    Khalf = len(res.x)//2

    return np.exp(res.x[:Khalf]), np.exp(res.x[Khalf:]), res

def fit_positive_exp_sum_bfgs(K, r_fit, refine=True):
    target = 1.0 / (r_fit**6)
    A0, b0 = gauss_laguerre_init(K)
    alpha0 = np.log(A0)
    beta0  = np.log(b0)
    x0 = np.concatenate([alpha0, beta0])

    if not refine:
        return np.exp(alpha0), np.exp(beta0)

    # Scalar objective: sum of squared residuals
    def obj_fun(x):
        res = residuals_logparam(x, r_fit, target)
        return np.sum(res**2)

    res = minimize(obj_fun, x0, method='L-BFGS-B',
                   options={'gtol':1e-12, 'ftol':1e-12, 'maxiter':10_000, 'disp': True})

    Khalf = len(res.x)//2
    A_opt = np.exp(res.x[:Khalf])
    b_opt = np.exp(res.x[Khalf:])

    return A_opt, b_opt, res

def benchmark_errors_optimizer(K_list, Rmax_list, optimizer="ls"):
    """
    K_list: list of number of exponentials
    Rmax_list: list of maximum r values
    optimizer: "ls" for least_squares, "bfgs" for BFGS

    Returns:
        max_err_matrix: (len(K_list), len(Rmax_list)) array of max abs errors
        sum_err_matrix: (len(K_list), len(Rmax_list)) array of sum abs errors
        K_list: array of K values
        Rmax_list: array of Rmax values
        fit_params: dict keyed by (K, Rmax) with values {'A': A_opt, 'b': b_opt}
    """
    K_list = np.array(K_list)
    Rmax_list = np.array(Rmax_list)
    max_err_matrix = np.zeros((len(K_list), len(Rmax_list)))
    sum_err_matrix = np.zeros((len(K_list), len(Rmax_list)))

    # Dictionary to store fit parameters
    fit_params = {}

    for iK, K in enumerate(K_list):
        for iR, Rmax in enumerate(Rmax_list):
            print(f"\nValue of K: {K}")
            print(f"Value of Rmax: {Rmax}")

            r_fit = np.arange(1, Rmax)      # fit up to Rmax-1
            r_eval = np.linspace(1, Rmax+1)
            exact_eval = 1.0 / (r_eval**6)

            # Select optimizer
            if optimizer.lower() == "ls":
                A_opt, b_opt, _ = fit_positive_exp_sum(K, r_fit, refine=True)
            elif optimizer.lower() == "bfgs":
                A_opt, b_opt, _ = fit_positive_exp_sum_bfgs(K, r_fit)
            else:
                raise ValueError("optimizer must be 'ls' or 'bfgs'")

            approx_eval = exp_sum(A_opt, b_opt, r_eval)
            abs_err = np.abs(approx_eval - exact_eval)
            max_err_matrix[iK, iR] = abs_err.max()
            sum_err_matrix[iK, iR] = abs_err.sum()

            print(f"Max. abs. error: {max_err_matrix[iK, iR]:.3e}")
            print(f"Sum. abs. error: {sum_err_matrix[iK, iR]:.3e}")

            # Store fit parameters
            fit_params[(K, Rmax)] = {'A': A_opt, 'b': b_opt}

    return max_err_matrix, sum_err_matrix, K_list, Rmax_list, fit_params

# ---------------------------------------------------------------------------
# Input, output and diagnostics
# ---------------------------------------------------------------------------
def compute_exponential_params(lengths):
    """Fit once per chain length and expansion size, before the DMRG scan."""
    params = {}
    for L in lengths:
        for K in (20, 24):
            print(f"Fitting 1/r^6: L={L}, K={K} (L-BFGS-B)", flush=True)
            r = np.arange(1, L)
            A, b, opt = fit_positive_exp_sum_bfgs(K, r)
            if not np.all(np.isfinite(A)) or not np.all(np.isfinite(b)) or np.any(A <= 0) or np.any(b <= 0):
                raise ValueError(f"Invalid exponential fit for L={L}, K={K}")
            err = np.abs(exp_sum(A, b, r) - 1.0/r**6)
            params[K, L] = dict(A=A, b=b)
            print(f"  Max abs error={err.max():.3e} | Sum abs error={err.sum():.3e} | optimizer success={opt.success} | {opt.message}", flush=True)
    return params


def load_pickle(path):
    with Path(path).open('rb') as f:
        return pickle.load(f)  # trusted local files only


def atomic_save(data, path):
    temp = path.with_suffix('.pkl.tmp')
    with temp.open('wb') as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def select_initial_mps(path, L, Rb, delta, layout='auto'):
    data = load_pickle(path)
    if layout == 'auto':
        layout = 'nested' if L in data and isinstance(data[L], dict) else 'flat'
    states = data[L] if layout == 'nested' else data
    if not states or not all(isinstance(k, tuple) and len(k)==2 for k in states):
        raise ValueError(f'Invalid {layout} MPS dictionary: {path}')
    key = min(states, key=lambda k: (float(k[0])-Rb)**2 + (float(k[1])-delta)**2)
    M = states[key]
    if len(M) != L or any(t.ndim != 3 or t.shape[1] != 2 for t in M):
        raise ValueError('Initial MPS has incompatible shape.')
    if M[0].shape[0] != 1 or M[-1].shape[2] != 1 or any(a.shape[2] != b.shape[0] for a,b in zip(M,M[1:])):
        raise ValueError('Initial MPS has incompatible OBC bonds.')
    return M, key, layout


def compute_wavevector(densities, n_boundary, oversample, prominence=1.0):
    bulk = np.asarray(densities)[n_boundary:len(densities)-n_boundary]
    refined = continuous_structure_factor_refined(bulk, oversample, prominence)
    q = np.asarray(refined['k_peaks_2pi'])
    S = np.asarray(refined['S_peaks'])
    ids = np.flatnonzero((q >= 0.25) & (q <= 1/3))
    i = ids[np.argmax(S[ids])] if len(ids) else None
    ids = np.flatnonzero((q > 0) & (q <= 0.5))
    j = ids[np.argmax(S[ids])] if len(ids) else None
    return dict(k_2pi=float(q[i]) if i is not None else float('nan'),
                S_peak=float(S[i]) if i is not None else float('nan'),
                bulk_densities=bulk, refined_peaks=refined,
                dominant_q=float(q[j]) if j is not None else None,
                dominant_S=float(S[j]) if j is not None else None)


def optimize_point(cfg, Rb, M, params, H_onsite, profile):
    L, nb = cfg['L'], cfg['n_boundary']
    scaled = Rb * 2**(1/6) if cfg['rb_convention'] == 'physical' else Rb
    K = 20 if scaled <= 2.4 else 24
    p = params[K,L]
    W = single_site_interaction_MPO_clean(p['A'], p['b'], scaled)
    H = add_mpos_clean(H_onsite, build_interaction_chain_from_Wtensor_corrected(W,L))
    start = time.monotonic()
    E, M, entropy = fDMRG_1site_GS_OBC_warm_start(H,cfg['bond_dim'],cfg['sweeps'],M_init=M)
    densities = np.asarray(get_per_site_excitation_densities(M,L))
    rho = get_excitation_probability(M,num_operator_MPO(L),L)
    result = dict(Rb=scaled, Rb_physical=scaled/2**(1/6), energy=E[-1], energy_trace=E,
                  S_final=entropy, excitation_prob=rho, densities=densities,
                  delta_profile=profile, n_exp=K, bond_dim=cfg['bond_dim'],
                  actual_bond_dim=max(t.shape[2] for t in M), N_sweeps=cfg['sweeps'],
                  left_boundary_edge_exc=densities[nb-1] if nb else None, right_boundary_edge_exc=densities[L-nb] if nb else None,
                  left_far_end_exc=densities[0], right_far_end_exc=densities[-1])
    result.update(compute_wavevector(densities,nb,cfg['oversample'],cfg['prominence']))
    result['elapsed_seconds'] = time.monotonic()-start
    return M,result


def print_result(i,total,r):
    print(f"[{i:03d}/{total:03d}] Rb={r['Rb_physical']:.9f} | MPO Rb={r['Rb']:.9f} | "
          f"E={r['energy']:.10f} | S={r['S_final']:.8f} | rho={r['excitation_prob']:.8f} | "
          f"q={r['k_2pi']:.9f} | peak={r['S_peak']:.8f} | dominant q={r['dominant_q']} | "
          f"chi(actual)={r['actual_bond_dim']} | K={r['n_exp']} | {r['elapsed_seconds']:.1f}s",flush=True)
    if np.isfinite(r['k_2pi']) and r['dominant_q'] != r['k_2pi']:
        print('  WARNING: selected interval peak is not the dominant positive-frequency peak.', flush=True)
    peaks = r['refined_peaks']
    summary = ', '.join(f"q={q:.9f} (S={v:.8f})" for q,v in zip(peaks['k_peaks_2pi'],peaks['S_peaks']))
    print(f"  Refined FFT peaks: {summary or 'none'}", flush=True)
    if not np.isfinite(r['k_2pi']):
        print('  No refined peak in the floating-phase interval.', flush=True)
    print(f"  Interface densities: {r['left_boundary_edge_exc']}, {r['right_boundary_edge_exc']} | "
          f"Outer densities: {r['left_far_end_exc']:.8f}, {r['right_far_end_exc']:.8f}",flush=True)



def say(*args):
    print(*args, flush=True)


def merge(base, override):
    out = dict(base)
    if 'rb_values' in override and override['rb_values'] is not None:
        out['rb_range'] = None
    if 'rb_range' in override and override['rb_range'] is not None:
        out['rb_values'] = None
    if 'n_boundary' in override and 'N_bulk' not in override:
        out['N_bulk'] = None
    if 'N_bulk' in override and 'n_boundary' not in override:
        out['n_boundary'] = None
    out.update(override)
    return out


def expand_cases(cases):
    """Explicit rows are paired; only a row's optional sweep mapping forms a product."""
    for row in cases:
        row = dict(row)
        sweep = row.pop('sweep', {})
        for values in itertools.product(*sweep.values()):
            yield merge(row, dict(zip(sweep, values)))


def resolve(row, overrides=None):
    L = (overrides or {}).get('L', row.get('L', USER_SETTINGS['L']))
    cfg = merge(USER_SETTINGS, CHAIN_SETTINGS.get(L, {}))
    cfg = merge(merge(cfg, row), overrides or {})
    unknown = set(cfg) - set(USER_SETTINGS)
    if unknown: raise ValueError(f'Unknown settings: {unknown}')
    resume = cfg.pop('resume')
    if cfg['N_bulk'] is not None:
        diff = cfg['L'] - cfg['N_bulk']
        if diff < 0 or diff % 2: raise ValueError('Incompatible L and N_bulk')
        nb = diff//2
        if cfg['n_boundary'] is not None and cfg['n_boundary'] != nb:
            raise ValueError('Inconsistent N_bulk and n_boundary')
        cfg['n_boundary'] = nb
    L, nb = cfg['L'], cfg['n_boundary']
    if not isinstance(L,int) or not isinstance(nb,int) or nb<0 or L-2*nb<4:
        raise ValueError('Invalid chain or boundary geometry')
    cfg['N_bulk'] = L-2*nb
    if cfg['require_commensurate'] and (cfg['N_bulk']-1)%12:
        raise ValueError('Bulk not compatible with Z3 and Z4')
    if cfg['boundary_type'] not in (None,'uniform','linear','quadratic','cubic'):
        raise ValueError('Invalid boundary_type')
    if cfg['boundary_type'] in ('linear','quadratic','cubic') and nb<2:
        raise ValueError('Ramps require at least two sites per side')
    for k in ('Omega','delta_bulk','delta_boundary','alpha','prominence'):
        if not np.isfinite(cfg[k]): raise ValueError(f'Invalid {k}')
    if cfg['Omega']<=0 or cfg['alpha']<0 or cfg['prominence']<0: raise ValueError('Invalid physical settings')
    for side in ('left','right'):
        k='alpha_'+side
        if cfg[k] is None: cfg[k]=-cfg['alpha']
        if not np.isfinite(cfg[k]): raise ValueError(f'Invalid {k}')
    for k in ('bond_dim','sweeps','oversample'):
        if not isinstance(cfg[k],int) or cfg[k]<1: raise ValueError(f'Invalid {k}')
    if (cfg['rb_range'] is None)==(cfg['rb_values'] is None): raise ValueError('Choose exactly one Rb grid')
    if cfg['rb_range'] is not None:
        lo,hi,n=cfg['rb_range']
        if n!=int(n) or n<1: raise ValueError('Invalid grid count')
        grid=np.linspace(lo,hi,int(n)).tolist()
    else: grid=list(map(float,cfg['rb_values']))
    if not grid or not np.all(np.isfinite(grid)) or min(grid)<=0 or len(set(grid))!=len(grid): raise ValueError('Invalid Rb grid')
    for k in ('rb_convention','mps_rb_convention'):
        if cfg[k] not in ('physical','scaled'): raise ValueError(f'Invalid {k}')
    if cfg['mps_layout'] not in ('flat','nested','auto'): raise ValueError('Invalid MPS layout')
    cfg['grid']=grid
    cfg['rb_values']=None if cfg['rb_range'] is not None else grid
    if cfg['rb_range'] is not None: cfg['rb_range']=list(cfg['rb_range'])
    cfg['fit_lengths']=sorted(set([L]+list(cfg['fit_lengths'] or [])))
    if any(not isinstance(n,int) or n<2 for n in cfg['fit_lengths']): raise ValueError('Invalid fit lengths')
    for k in ('mps_dir','output_dir'): cfg[k]=str(Path(cfg[k]).resolve())
    cfg['fourier_method']='fft_local_dft_v1'
    tag=hashlib.sha256(repr(sorted(cfg.items())).encode()).hexdigest()[:10]
    name=cfg['output_name'] or f"floating_L{L}_nb{nb}_Omega{cfg['Omega']:g}_delta{cfg['delta_bulk']:g}_alpha{cfg['alpha']:g}_db{cfg['delta_boundary']:g}_chi{cfg['bond_dim']}_sw{cfg['sweeps']}_{tag}.pkl"
    if Path(name).name!=name or not name.endswith('.pkl'): raise ValueError('Invalid output basename')
    return cfg, resume, Path(cfg['output_dir'])/name


def profile_diagnostics(cfg, profile):
    nb=cfg['n_boundary']; out={}
    if not nb: return out
    for side, arr in [('left',profile),('right',profile[::-1])]:
        ramp=arr[:nb]; inc=np.diff(ramp); jump=float(arr[nb]-ramp[-1])
        terminal=float(inc[-1]) if len(inc) else None
        g=float(np.mean(inc)) if len(inc) and cfg['boundary_type']=='linear' else None
        out[side]=dict(outer=float(ramp[0]),interface=float(ramp[-1]),bulk=float(arr[nb]),contrast=float(arr[nb]-ramp[0]),span=float(ramp[-1]-ramp[0]),increments=inc.tolist(),min_increment=float(min(inc)) if len(inc) else None,max_abs_increment=float(max(abs(inc))) if len(inc) else None,mean_increment=float(np.mean(inc)) if len(inc) else None,terminal_increment=terminal,interface_jump=jump,g=g,mu=jump/g if g else None)
    return out


def print_run_summary(jobs):
    say('=== 1D RYDBERG BOUNDARY CAMPAIGN | sequential ===')
    say('Configurations:',len(jobs),'| Rb points:',sum(len(c['grid']) for c,_,_ in jobs))
    for i,(c,_,p) in enumerate(jobs,1):
        say(f"{i:02d} L={c['L']} nb={c['n_boundary']} bulk={c['N_bulk']} db={c['delta_boundary']} alpha(L,R)=({c['alpha_left']},{c['alpha_right']}) profile={c['boundary_type']} points={len(c['grid'])} -> {p.name}")


def print_configuration_header(i,total,c,path):
    say(f'=== CONFIGURATION {i}/{total} ===')
    for k,v in c.items(): say(f'  {k}: {v}')
    say('Z3 compatibility:',(c['N_bulk']-1)%3==0,'| Z4:',(c['N_bulk']-1)%4==0)
    say('Output:',path)


def print_profile_info(diag):
    for side,d in diag.items():
        say('PROFILE',side, {k:v for k,v in d.items() if k!='increments'})
    if not diag: say('Uniform chain; no boundary subsystem.')


def initial_state(c):
    rb=c['grid'][0]
    if c['rb_convention']!=c['mps_rb_convention']:
        rb=rb*2**(1/6) if c['mps_rb_convention']=='scaled' else rb/2**(1/6)
    delta=c['delta_bulk'] if c['delta_bulk_guess'] is None else c['delta_bulk_guess']
    source=Path(c['mps_dir'])/c['mps_filename']
    M,key,layout=select_initial_mps(source,c['L'],rb,delta,c['mps_layout'])
    info=dict(source=str(source),layout=layout,target=(rb,delta),selected=key,rb_convention=c['mps_rb_convention'],difference=(float(key[0])-rb,float(key[1])-delta),initial_max_bond=max(t.shape[2] for t in M),L=len(M))
    return M,info


def print_initial_mps_info(info):
    say('INITIAL MPS | OBC validation PASS:',info)


def print_point_header(i,total,j,n,offset,grand,c):
    say(f"[Config {j}/{n} L={c['L']} nb={c['n_boundary']} db={c['delta_boundary']} | point {i}/{total} | overall {offset+i}/{grand}] Starting Rb={c['grid'][i-1]:.9f} ({c['rb_convention']})")


def print_configuration_summary(data,path,status,elapsed,detail):
    r=list(data['results'].values()); q=[x['k_2pi'] for x in r if np.isfinite(x['k_2pi'])]; chi=[x['actual_bond_dim'] for x in r]
    say(f'{status}: {len(r)}/{len(data["parameters"]["grid"])} | missing q={len(r)-len(q)} | q range={ (min(q),max(q)) if q else None} | chi range={ (min(chi),max(chi)) if chi else None} | session seconds={elapsed:.1f} | {path}')
    if detail:
        for x in r: say(f"  Rb={x['Rb_physical']:.9f} q={x['k_2pi']:.9f} dominant={x['dominant_q']}")


def run_configuration(job,j,n,offset,grand,cache):
    c,resume,path=job; start=time.monotonic(); grid=c['grid']; L=c['L']; nb=c['n_boundary']
    print_configuration_header(j,n,c,path)
    path.parent.mkdir(parents=True,exist_ok=True)
    lock=path.with_suffix('.lock'); fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY); os.close(fd)
    try:
        existed=path.exists()
        if existed:
            if not resume: raise FileExistsError(f'{path} exists; enable resume')
            data=load_pickle(path)
            if data['parameters']!=c: raise ValueError('Checkpoint settings differ')
            done=len(data['results'])
            for k in ('results','mps','entropy','bulk_wavevectors'):
                if list(data[k])!=grid[:done]: raise ValueError(f'Invalid checkpoint prefix: {k}')
        else:
            data=dict(parameters=c,results={},mps={},entropy={},bulk_wavevectors={}); done=0
        if done==len(grid):
            print_configuration_summary(data,path,'PREVIOUSLY COMPLETE',time.monotonic()-start,c['print_wavevector_table']); return done,'PREVIOUSLY COMPLETE'
        H,profile=onsite_MPO(L,c['Omega'],c['delta_bulk'],boundary_size=nb,boundary_type=c['boundary_type'],delta_boundary=c['delta_boundary'],alpha_left=c['alpha_left'],alpha_right=c['alpha_right'])
        diag=profile_diagnostics(c,profile); print_profile_info(diag); data['profile_diagnostics']=diag; data['delta_profile']=profile
        if done:
            M=data['mps'][grid[done-1]]; say('Resuming from checkpoint point',done); print_initial_mps_info(data['initial_mps_info'])
        else:
            M,info=initial_state(c); data['initial_mps_info']=info; data['initial_mps_key']=info['selected']; print_initial_mps_info(info)
        if 'exponential_params' in data:
            params=data['exponential_params']; say('Exponential coefficients restored from checkpoint')
        else:
            params={}
            for length in c['fit_lengths']:
                if length not in cache:
                    say('Fitting coefficients for L=',length)
                    *_,cache[length]=benchmark_errors_optimizer([20,24],[length],optimizer='bfgs')
                else: say('Reusing campaign coefficients for L=',length)
                params.update(cache[length])
            data['exponential_params']=params
        for length in c['fit_lengths']:
            cache[length]={k:v for k,v in params.items() if k[1]==length}
        atomic_save(data,path)
        for i,Rb in enumerate(grid[done:],done+1):
            print_point_header(i,len(grid),j,n,offset,grand,c)
            M,r=optimize_point(c,Rb,M,params,H,profile)
            data['results'][Rb]=r; data['mps'][Rb]=M; data['entropy'][Rb]=r['S_final']; data['bulk_wavevectors'][Rb]=r['k_2pi']
            atomic_save(data,path); print_result(i,len(grid),r); say('Energy/site:',r['energy']/L,'| checkpoint saved:',path)
        status='RESUMED COMPLETE' if existed else 'COMPLETE'
        print_configuration_summary(data,path,status,time.monotonic()-start,c['print_wavevector_table']); return len(grid),status
    finally: lock.unlink()


def print_final_summary(rows,grand,start):
    say('=== FINAL CAMPAIGN SUMMARY ===')
    for row in rows: say(*row)
    say('Completed points:',sum(r[2] for r in rows),'/',grand,'| session seconds:',round(time.monotonic()-start,2))


# ---------------------------------------------------------------------------
# USER SETTINGS / CLI DEFAULTS: edit here, no numerical kernel edits needed.
# ---------------------------------------------------------------------------
USER_SETTINGS=dict(
    L=133,n_boundary=30,N_bulk=None,Omega=1.0,delta_bulk=4.05,
    delta_boundary=0.2,alpha=0.07973886,alpha_left=None,alpha_right=None,
    boundary_type='linear',require_commensurate=True,
    rb_values=[round(3.06+i*.01,2) for i in range(14)],rb_range=None,rb_convention='physical',
    bond_dim=600,sweeps=50,oversample=1000,prominence=1.0,fit_lengths=None,
    mps_dir='/oscar/home/ylokare/2D_DMRG_calculations/Optimized_MPS_data/',
    mps_filename='all_MPS_133_145_atom_chain_quantum.pkl',mps_layout='nested',mps_rb_convention='scaled',
    delta_bulk_guess=4.0588235294117645,
    output_dir='/oscar/home/ylokare/2D_DMRG_calculations/results/1D_results/Boundary_size_sweep/',
    output_name=None,resume=False,print_wavevector_table=True)

# Base (output) directory for all calculations
BASE_OUTPUT_DIR = (
    '/oscar/home/ylokare/2D_DMRG_calculations/'
    'results/1D_results/Delta_boundary_sweep/'
)

CHAIN_SETTINGS={
    121:dict(mps_filename='all_MPS_121_atom_chain_quantum_locating_floating_periood_4_phases.pkl',mps_layout='flat',
    output_dir=BASE_OUTPUT_DIR + 'L_121/'),
    133:dict(mps_filename='all_MPS_133_145_atom_chain_quantum.pkl',mps_layout='nested',
    output_dir=BASE_OUTPUT_DIR + 'L_133/'),
    145:dict(mps_filename='all_MPS_133_145_atom_chain_quantum.pkl',mps_layout='nested',
    output_dir=BASE_OUTPUT_DIR + 'L_145/'),
    #169:dict(mps_filename='all_MPS_longest_chains_quantum.pkl',mps_layout='nested', 
    #output_dir=BASE_OUTPUT_DIR + 'L_169/'),
    #205:dict(mps_filename='all_MPS_longest_chains_193_through_205_quantum.pkl',mps_layout='nested', 
    #output_dir=BASE_OUTPUT_DIR + 'L_205/'),
    #157: dict(
    #mps_filename='all_MPS_longest_chains_quantum.pkl',
    #mps_layout='nested',
    #output_dir=BASE_OUTPUT_DIR + 'L_157/'),
    #181: dict(
    #mps_filename='all_MPS_longest_chains_quantum.pkl',
    #mps_layout='nested',
    #output_dir=BASE_OUTPUT_DIR + 'L_181/'),
    #193: dict(
    #mps_filename='all_MPS_longest_chains_193_through_205_quantum.pkl',
    #mps_layout='nested',
    #output_dir=BASE_OUTPUT_DIR + 'L_193/'),
}
# Explicit alpha values (full precision from fixed mu=2.3/3.75); editable independently.
#CONFIGURATIONS=[
    #dict(L=121,n_boundary=24,alpha=0.1),
    #dict(L=145,n_boundary=36,alpha=0.6133333333333333*3.85/(35+0.6133333333333333)),
    #dict(L=169,n_boundary=48,alpha=0.6133333333333333*3.85/(47+0.6133333333333333)),
    #dict(L=205,n_boundary=66,alpha=0.6133333333333333*3.85/(65+0.6133333333333333)),
#]
# Running calculations for L = 157, 181, 193
mu = 2.3/3.75

#CONFIGURATIONS = [
    #dict(L=157, n_boundary=42, alpha=mu*3.85/(41+mu)),
    #dict(L=181, n_boundary=54, alpha=mu*3.85/(53+mu)),
    #dict(L=193, n_boundary=60, alpha=mu*3.85/(59+mu)),
#]
# Running final validation calculations
CONFIGURATIONS = [
    # Pair I: delta_boundary = 0.45
    dict(L=121, n_boundary=24, delta_boundary=0.45,
         alpha=mu*3.60/(23+mu)),

    dict(L=145, n_boundary=36, delta_boundary=0.45,
         alpha=mu*3.60/(35+mu)),

    # Pair II: delta_boundary = 0.35
    dict(L=121, n_boundary=24, delta_boundary=0.35,
         alpha=mu*3.70/(23+mu)),

    dict(L=133, n_boundary=30, delta_boundary=0.35,
         alpha=mu*3.70/(29+mu)),
]
# Example detuning sweep: CONFIGURATIONS=[dict(L=133,n_boundary=30,alpha=0.07973886,sweep={'delta_boundary':[.2,.45,.7]})]
# Example paired boundary sizes at fixed L: specify separate rows with n_boundary and alpha.
# Set to [1], [2], [3], or [4] for independent SLURM jobs; None runs all.
SELECT_CONFIGS= [4]


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=int,nargs='+',help='1-based expanded configuration indices')
    p.add_argument('--single',action='store_true',help='Ignore CONFIGURATIONS; use defaults and CLI overrides')
    p.add_argument('--dry-run',action='store_true',help='Resolve settings and print profiles without loading MPS or running DMRG')
    p.add_argument('--check-mps',action='store_true',help='With dry-run, also load and validate initial MPS files')
    p.add_argument('--continue-on-error',action='store_true')
    for k in ('L','n_boundary','N_bulk','bond_dim','sweeps','oversample'):
        p.add_argument('--'+k.replace('_','-'),dest=k,type=int,default=argparse.SUPPRESS)
    for k in ('Omega','delta_bulk','delta_boundary','alpha','alpha_left','alpha_right','delta_bulk_guess','prominence'):
        p.add_argument('--'+k.replace('_','-'),dest=k,type=float,default=argparse.SUPPRESS)
    for k in ('mps_dir','mps_filename','output_dir','output_name','rb_convention','mps_rb_convention','mps_layout','boundary_type'):
        p.add_argument('--'+k.replace('_','-'),dest=k,default=argparse.SUPPRESS)
    g=p.add_mutually_exclusive_group(); g.add_argument('--rb-values',type=float,nargs='+',default=argparse.SUPPRESS); g.add_argument('--rb-range',type=float,nargs=3,default=argparse.SUPPRESS)
    p.add_argument('--fit-lengths',type=int,nargs='+',default=argparse.SUPPRESS)
    for k in ('resume','require_commensurate','print_wavevector_table'):
        p.add_argument('--'+k.replace('_','-'),dest=k,action=argparse.BooleanOptionalAction,default=argparse.SUPPRESS)
    return p.parse_args()


def main():
    args=vars(parse_args()); selected=args.pop('config'); single=args.pop('single'); dry=args.pop('dry_run'); check=args.pop('check_mps'); cont=args.pop('continue_on_error')
    if args.get('boundary_type')=='none': args['boundary_type']=None
    # Legacy CLI invocations with --L and no explicit --config select a single run.
    if 'L' in args and selected is None: single=True
    cases=[{}] if single else list(expand_cases(CONFIGURATIONS))
    indices=selected if selected is not None else (None if single else SELECT_CONFIGS)
    if indices is not None:
        if not indices or len(set(indices))!=len(indices) or any(i<1 or i>len(cases) for i in indices): raise ValueError('Invalid configuration selection')
        cases=[cases[i-1] for i in indices]
    jobs=[resolve(row,args) for row in cases]
    if not jobs or len({p for _,_,p in jobs})!=len(jobs): raise ValueError('Empty campaign or duplicate output paths')
    print_run_summary(jobs)
    if dry:
        for j,(c,_,p) in enumerate(jobs,1):
            print_configuration_header(j,len(jobs),c,p)
            _,profile=onsite_MPO(c['L'],c['Omega'],c['delta_bulk'],boundary_size=c['n_boundary'],boundary_type=c['boundary_type'],delta_boundary=c['delta_boundary'],alpha_left=c['alpha_left'],alpha_right=c['alpha_right'])
            print_profile_info(profile_diagnostics(c,profile))
            if check: M,info=initial_state(c); print_initial_mps_info(info); del M
        return
    # Preflight paths and collisions before expensive work. Full tensor checks occur on load.
    for c,resume,p in jobs:
        if p.with_suffix('.lock').exists(): raise FileExistsError(f'Lock exists: {p}')
        if p.exists() and not resume: raise FileExistsError(f'Output exists: {p}')
        if not (Path(c['mps_dir'])/c['mps_filename']).is_file() and not (resume and p.exists()): raise FileNotFoundError(c['mps_filename'])
    grand=sum(len(c['grid']) for c,_,_ in jobs); start=time.monotonic(); rows=[]; cache={}; offset=0; failed=False
    for j,job in enumerate(jobs,1):
        c,_,p=job; t=time.monotonic()
        try: done,status=run_configuration(job,j,len(jobs),offset,grand,cache)
        except Exception:
            traceback.print_exc(); failed=True; status='FAILED'; done=0
            if p.exists():
                try:
                    saved=load_pickle(p)
                    if saved['parameters']==c: done=len(saved['results'])
                except Exception: pass
            rows.append((j,c['L'],done,status,round(time.monotonic()-t,2)))
            if not cont:
                for k,(pending,_,_) in enumerate(jobs[j:],j+1): rows.append((k,pending['L'],0,'PENDING',0))
                print_final_summary(rows,grand,start); raise
        else: rows.append((j,c['L'],done,status,round(time.monotonic()-t,2)))
        offset+=len(c['grid'])
    print_final_summary(rows,grand,start)
    if failed: raise SystemExit(1)


if __name__=='__main__':
    sys.stdout.reconfigure(line_buffering=True,write_through=True)
    sys.stderr.reconfigure(line_buffering=True,write_through=True)
    main()
