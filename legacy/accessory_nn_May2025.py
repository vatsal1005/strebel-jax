#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Mar 25 20:24:47 2025

@author: vatsal
"""

import jax
import jax.numpy as jnp
import optax
import numpy as np
# from functools import partial
from jax import random
import time
from numpy.polynomial.legendre import leggauss

# @jax.jit

def differentiable_roots(coeffs):
    # coeffs: JAX array of shape (n+1,), where n is the polynomial degree.
    c0 = coeffs[0]
    n = coeffs.shape[0] - 1  # For a degree-n polynomial, there are n roots.
    # Compute first row of the companion matrix. Ensure c0 is nonzero. (Since we know c0 = -1, this is fine.)
    first_row = -coeffs[1:] / c0  # Shape (n,)
    # Build an n-by-n companion matrix.
    C = jnp.zeros((n, n), dtype=coeffs.dtype)
    C = C.at[0, :].set(first_row)
    C = C.at[jnp.arange(1, n), jnp.arange(0, n-1)].set(1.0)
    # Add damping: this regularizes the eigenvalue problem.
    # damping = 1e-5  # You can experiment with this value.
    # C = C + damping * jnp.eye(n, dtype=coeffs.dtype)
    # Compute the eigenvalues (the roots). Use differentiable eigenvalue solver. Note: if eigenvalues become non-simple,
    # the gradients might be unstable.
    roots = jnp.linalg.eigvals(C)
    # jax.debug.print("roots: {}", roots)
    return roots

def differentiable_poly_roots(coeffs):
    return differentiable_roots(coeffs)


# ---------------------------
# Define complex CELU activation
# ---------------------------
def complex_celu(x, alpha=0.0):
    # CELU: for u in C, defined elementwise as:
    # CELU(u) = ELU(Re(u)) + i ELU(Im(u)), where ELU(x)= x if x > 0 else alpha*(exp(x)-1)
    real_part = jnp.where(x.real > 0, x.real, alpha * (jnp.exp(x.real) - 1))
    imag_part = jnp.where(x.imag > 0, x.imag, alpha * (jnp.exp(x.imag) - 1))
    return real_part + 1j * imag_part

# ---------------------------
# Define a Dense Complex layer
# ---------------------------
def init_dense_complex(key, in_dim, out_dim, scale=0.01):
    # Initialize weight matrix and bias as complex numbers.
    key_w, key_b = random.split(key)
    W = scale * random.normal(key_w, (in_dim, out_dim), dtype=jnp.complex64)
    b = scale * random.normal(key_b, (out_dim,), dtype=jnp.complex64)
    return {'W': W, 'b': b}

def dense_complex(params, x):
    # x: shape (batch_size, in_dim) (complex)
    # print("params, dense i, b: ",jnp.shape(params['b']))
    # print(jnp.shape(jnp.dot(x, params['W'])))
    # print(jnp.shape(jnp.dot(x, params['W']) + params['b']))
    # print(jnp.shape(jnp.dot(x, params['W'])[0] + params['b']))
    return jnp.dot(x, params['W']) + params['b']

# ---------------------------
# Define the accessory neural network
# Architecture: input -> Dense(512) -> CELU -> Dense(128) -> CELU -> Dense(1028) -> CELU -> Dense(1)
# ---------------------------
def init_network(rng):
    keys = random.split(rng, 4)
    params = {}
    # Layer sizes: 1 -> 512 -> 128 -> 1028 -> 1
    params['dense1'] = init_dense_complex(keys[0], 1, 512)
    params['dense2'] = init_dense_complex(keys[1], 512, 128)
    params['dense3'] = init_dense_complex(keys[2], 128, 1028)
    params['dense4'] = init_dense_complex(keys[3], 1028, 1)
    # print("params, dense1, W: ",params['dense1']['W'].size())
    # print("params, dense1, W: ",jnp.shape(params['dense1']['W']))
    # print("params, dense1, b: ",jnp.shape(params['dense1']['b']))
    return params

def accessory_nn(params, x):
    # x shape: (batch_size, 1) complex
    # print("first input: ", jnp.shape(x[0]))
    x = dense_complex(params['dense1'], x)
    # print("after hidden layer 1: ",jnp.shape(x))
    x = complex_celu(x, alpha=0.0)  # CELU with α = 0 (effectively ReLU on real and imaginary parts)
    x = dense_complex(params['dense2'], x)
    # print("after hidden layer 2: ",jnp.shape(x))
    x = complex_celu(x, alpha=0.0)
    x = dense_complex(params['dense3'], x)
    # print("after hidden layer 3: ",jnp.shape(x))
    x = complex_celu(x, alpha=0.0)
    x = dense_complex(params['dense4'], x)  # no activation on final layer
    # print("final output: ", jnp.shape(x[0]))
    return x

# # ---------------------------
# # (Placeholder) Ground-truth function
# # For demonstration we use the analytic behavior for real moduli (eq. (2.16))
# # Note: In practice, the loss is unsupervised based on the Strebel condition (eq. (2.9)).
# # ---------------------------
# def ground_truth(x):
#     # x is (batch_size, 1) complex moduli.
#     # For real inputs: if Re(x) <= 0 then target=0; if 0<=Re(x)<=1 then target=4*x; if Re(x)>=1 then target=4.
#     r = x.real[:, 0]
#     target = jnp.where(r <= 0, 0.0, jnp.where(r <= 1, 4.0 * x[:, 0], 4.0))
#     # Return as shape (batch_size, 1) with complex type (imaginary part 0).
#     return target.reshape(-1, 1).astype(jnp.complex64)

# # ---------------------------
# # Loss function (placeholder)
# # Here we use mean squared error between the network output and ground truth.
# # Replace with your custom loss (e.g. eq. (2.9)) for unsupervised training.
# # ---------------------------
# def loss_fn(params, batch):
#     preds = accessory_nn(params, batch)  # shape (batch_size, 1)
#     # For demonstration, compute MSE against ground_truth defined above.
#     gt = ground_truth(batch)
#     loss = jnp.mean(jnp.abs(preds - gt)**2)
#     # Optionally add L2 regularization (L2 reg coefficient = 8e-6)
#     l2_reg = 0.0
#     for layer in params.values():
#         l2_reg += jnp.sum(jnp.abs(layer['W'])**2) + jnp.sum(jnp.abs(layer['b'])**2)
#     loss += 8e-6 * l2_reg
#     return loss

# -----------------------------------------------------------

# Implementing the Strebel condition

# -----------------------------------------------------------
# 1. Define the quadratic differential for a 4-punctured sphere.
#    Punctures are fixed at {0, 1, ξ, ∞}.
#    Equation (2.10) gives:
#    ϕ(z) = (-z^4 + a z^3 + (2ξ - (1+ξ)a)z^2 + aξ z - ξ^2) / (z^2 (z-1)^2 (z-ξ)^2)
# -----------------------------------------------------------
# def phi(z, a, xi):
#     return (-z**4 + a*z**3 + (2*xi - (1+xi)*a)*z**2 + a*xi*z - xi**2) / (z**2 * (z-1)**2 * (z-xi)**2)

def phi(z, a, xi, eps=1e-3):
    return (-z**4 + a*z**3 + (2*xi - (1+xi)*a)*z**2 + a*xi*z - xi**2) / ((z**2 + eps) * ((z-1)**2 + eps) * ((z-xi)**2 + eps))

# -----------------------------------------------------------
# 2. Compute the zeros of the numerator polynomial.
#    The numerator is: P(z) = -z^4 + a z^3 + (2ξ - (1+ξ)a)z^2 + aξ z - ξ^2
#    Here we use np.roots for demonstration.
# -----------------------------------------------------------
# def compute_zeros(a, xi):
#     # Build polynomial coefficients as a JAX array.
#     # Coefficients are ordered from highest to lowest degree.
#     coeffs = jnp.array([-1.0, a, 2*xi - (1+xi)*a, a*xi, -xi**2], dtype=jnp.complex64)
#     # Convert to numpy to use np.roots (note: this is not differentiable)
#     coeffs_np = np.array(coeffs)
#     roots_np = np.roots(coeffs_np)
#     # Convert back to JAX array.
#     return jnp.array(roots_np, dtype=jnp.complex64)

# def compute_zeros(a, xi):
#     # Build polynomial coefficients as a JAX array.
#     coeffs = jnp.array([-1.0, a, 2*xi - (1+xi)*a, a*xi, -xi**2], dtype=jnp.complex64)
#     # Stop gradients so that the coefficients become a static NumPy array.
#     coeffs_np = np.array(jax.lax.stop_gradient(coeffs))
#     roots_np = np.roots(coeffs_np)
#     # Convert back to a JAX array.
#     return jnp.array(roots_np, dtype=jnp.complex64)

# def compute_zeros(a, xi):
#     # Build polynomial coefficients as a JAX array.
#     coeffs = jnp.array([-1.0, a, 2*xi - (1+xi)*a, a*xi, -xi**2], dtype=jnp.complex64)
#     # Stop gradients on the coefficients and use the custom primitive.
#     roots = poly_roots(jax.lax.stop_gradient(coeffs))
#     return roots

# def compute_zeros(a, xi):
#     coeffs = jnp.array([-1.0, a, 2*xi - (1+xi)*a, a*xi, -xi**2], dtype=jnp.complex64)
#     # Replace any NaNs or infs with finite numbers.
#     coeffs = jnp.nan_to_num(coeffs, nan=0.0, posinf=1e6, neginf=-1e6)
#     roots = poly_roots(jax.lax.stop_gradient(coeffs))
#     return roots

def compute_zeros(a, xi):
    coeffs = jnp.array([-1.0, a, 2*xi - (1+xi)*a, a*xi, -xi**2], dtype=jnp.complex64)
    # Replace any NaNs or infinities with finite numbers.
    coeffs = jnp.nan_to_num(coeffs, nan=0.0, posinf=1e6, neginf=-1e6)
    # jax.debug.print("coeffs: {}", coeffs)
    # roots = poly_roots(jax.lax.stop_gradient(coeffs))
    roots = differentiable_poly_roots(coeffs)
    # Also sanitize the roots.
    roots = jnp.nan_to_num(roots, nan=0.0, posinf=1e6, neginf=-1e6)
    return roots

# -----------------------------------------------------------
# 3. Implement a continuous square root along a path.
#    Given an array of complex numbers, adjust the sign so that the result varies continuously.
# -----------------------------------------------------------
# def continuous_sqrt(z_array):
#     # z_array is a 1D jnp.array of complex numbers.
#     # We initialize the output with the standard sqrt for the first element.
#     out = [jnp.sqrt(z_array[0])]
#     for i in range(1, len(z_array)):
#         cand = jnp.sqrt(z_array[i])
#         # Choose the sign that minimizes the difference with the previous value.
#         if jnp.abs(cand - out[-1]) > jnp.abs(-cand - out[-1]):
#             cand = -cand
#         out.append(cand)
#     return jnp.array(out)

# def continuous_sqrt(z_array):
#     # Define the scan function.
#     def scan_fun(prev, z):
#         # Compute the candidate square root.
#         cand = jnp.sqrt(z)
#         # Use jax.lax.cond to choose the sign that minimizes the difference.
#         cand = jax.lax.cond(jnp.abs(cand - prev) > jnp.abs(-cand - prev),
#                             lambda _: -cand,
#                             lambda _: cand,
#                             operand=None)
#         return cand, cand  # new carry, and output for this step
#     # Use the first element's sqrt as the initial carry.
#     init = jnp.sqrt(z_array[0])
#     # Scan over the rest of the array.
#     _, sqrt_rest = jax.lax.scan(scan_fun, init, z_array[1:])
#     # Concatenate the initial value back.
#     return jnp.concatenate([jnp.array([init]), sqrt_rest])

def continuous_sqrt(z_array):
    # z_array is a 1D JAX array of complex numbers.
    def scan_fun(prev, z):
        # Compute candidate square root.
        cand = jnp.sqrt(z)
        # Use jax.lax.cond to choose the sign that minimizes the difference with prev.
        chosen = jax.lax.cond(jnp.abs(cand - prev) > jnp.abs(-cand - prev),
                              lambda _: -cand,
                              lambda _: cand,
                              operand=None)
        # Update carry with chosen candidate.
        return chosen, chosen
    init = jnp.sqrt(z_array[0])
    _, sqrt_rest = jax.lax.scan(scan_fun, init, z_array[1:])
    result = jnp.concatenate([jnp.array([init]), sqrt_rest])
    # jax.debug.print("Checking continuity of square root: {}", jnp.nan_to_num(result, nan=0.0, posinf=1e6, neginf=-1e6))
    return jnp.nan_to_num(result, nan=0.0, posinf=1e6, neginf=-1e6)

# -----------------------------------------------------------
# 4. Compute the complex length between two zeros z_i and z_j.
#    We parameterize the straight-line path: z(t) = (z_i + z_j)/2 + (z_j - z_i)/2 * t, t in [-1, 1]
#    Then ℓ(z_i, z_j) = (z_j - z_i)/2 * ∫_{-1}^{1} ±√(ϕ(z(t))) dt.
# -----------------------------------------------------------

# def trapz(y, x):
#     # Compute the differences between consecutive x values.
#     dx = jnp.diff(x)
#     # Apply the trapezoidal rule: sum over dx * average of adjacent y's.
#     integral = jnp.sum(dx * (y[:-1] + y[1:]) / 2)
#     return jnp.nan_to_num(integral, nan=0.0, posinf=1e6, neginf=-1e6)

# def compute_complex_length(z_i, z_j, a, xi, num_points=1000):
#     t = jnp.linspace(-1.0, 1.0, num_points)
#     z_t = (z_i + z_j)/2 + (z_j - z_i)/2 * t
#     phi_vals = jax.vmap(lambda z: phi(z, a, xi))(z_t)
#     sqrt_phi = continuous_sqrt(phi_vals)
#     integral = trapz(sqrt_phi, t)  # Use the custom trapz function here.
#     integral = jnp.nan_to_num(integral, nan=0.0, posinf=1e6, neginf=-1e6)
#     jax.debug.print("Checking stability of numerical integration: {}", integral)
#     return (z_j - z_i)/2 * integral


def compute_complex_length(z_i, z_j, a, xi, zeros, num_nodes=64):
    # 1) collect the 3 punctures and all zeros
    punctures = jnp.array([0.0, 1.0, xi])   # shape (3,)
    zeros      = jnp.array(zeros)          # shape (2*n-4,)

    # 2) build residues r_k = ∏_j (x_k - z_j) / ∏_{m≠k}(x_k - x_m)
    numer = jnp.prod(punctures[:, None] - zeros[None, :], axis=1)  # (3,)
    diffs = punctures[:, None] - punctures[None, :]               # (3,3)
    mask  = ~jnp.eye(3, dtype=bool)
    denom = jnp.prod(jnp.where(mask, diffs, 1.0), axis=1)          # (3,)
    rk    = numer / denom                                         # (3,)

    # 3) Gauss–Legendre nodes & weights on [−1,1] via NumPy
    t_np, w_np = np.polynomial.legendre.leggauss(num_nodes)
    t = jnp.array(t_np)     # shape (num_nodes,)
    w = jnp.array(w_np)     # shape (num_nodes,)

    # 4) map to the straight line between z_i and z_j
    zt = (z_i + z_j)/2 + (z_j - z_i)/2 * t   # (num_nodes,)

    # 5) evaluate √φ and subtract the simple-pole part vectorized over the 3 punctures
    phi_vals   = phi(zt, a, xi)                     # (num_nodes,)
    sqrt_phi   = continuous_sqrt(phi_vals)         # (num_nodes,)
    # broadcast rk[:,None] / (zt[None,:] - punctures[:,None]) → (3,num_nodes),
    # then sum over the 3 punctures → (num_nodes,)
    pole_terms = 1j * jnp.sum(rk[:, None] / (zt[None, :] - punctures[:, None]), axis=0)
    f_nodes    = sqrt_phi - pole_terms              # (num_nodes,)

    # 6) smooth part by Gauss–Legendre quadrature
    I_smooth = jnp.dot(w, f_nodes)                  # scalar

    # 7) analytic pole correction ∑ₖ rₖ π [uₖ − i√(uₖ²−1)], with
    #    uₖ = (z_i + z_j − 2 xₖ)/(z_j − z_i), vectorized over k=0..2
    u = (z_i + z_j - 2 * punctures) / (z_j - z_i)     # (3,)
    pole_corr = jnp.sum(rk * jnp.pi * (u - 1j * jnp.sqrt(u*u - 1)))  # scalar

    # 8) assemble the final complex length
    return (z_j - z_i)/2 * I_smooth + pole_corr




# -----------------------------------------------------------
# 5. Define the unsupervised loss function based on the Strebel condition.
#    For a given moduli point xi and accessory parameter a, we:
#       - Compute the zeros of P(z).
#       - For each pair of zeros, compute the complex length ℓ(z_i,z_j).
#       - The loss for that sample is the average squared imaginary part: mean_{i<j} (Im ℓ(z_i,z_j))².
# -----------------------------------------------------------
def strebel_loss_single(a, xi):
    # Compute zeros of the numerator polynomial.
    zeros = compute_zeros(a, xi)
    # zeros = jax.lax.stop_gradient(compute_zeros(a, xi))
    loss_val = 0.0
    count = 0
    num_zeros = zeros.shape[0]
    for i in range(num_zeros):
        for j in range(i+1, num_zeros):
            lij = compute_complex_length(zeros[i], zeros[j], a, xi, zeros)
            imag_val = jnp.nan_to_num(jnp.imag(lij), nan=0.0, posinf=1e6, neginf=-1e6)
            loss_val += jnp.abs(imag_val)**2
            # loss_val += jnp.abs(jnp.imag(lij))**2
            count += 1
    return loss_val / count

def process_a(a):
    # Force a into a reasonable range using tanh.
    # For example, force real(a) to lie in [-4,4] and imaginary in a similar range.
    scale = 4.0  # adjust as needed
    a_real = scale * jnp.tanh(a.real / scale)
    a_imag = scale * jnp.tanh(a.imag / scale)
    return a_real + 1j * a_imag

# Vectorize the loss over a batch of moduli points.
def unsupervised_loss(params, batch):
    # For each sample moduli (batch is shape (batch_size, 1) complex),
    # get accessory parameter a = NN(moduli).
    # Here we assume the network (accessory_nn) has been defined elsewhere.
    def sample_loss(xi):
        # xi is a scalar complex number.
        def loss_of_a(a, xi):
            return strebel_loss_single(a, xi)

        a0 = accessory_nn(params, xi.reshape(1, 1))[0, 0]
        delta = 1e-7
        fd = (loss_of_a(a0 + delta, xi) - loss_of_a(a0 - delta, xi)) / (2 * delta)
        # jax.debug.print("Finite-difference derivative estimate: {}", fd)
        # print("original xi: ",jnp.shape(xi))
        # print("reshaped xi: ",jnp.shape(xi.reshape(1, 1)))
        a = accessory_nn(params, xi.reshape(1, 1))[0, 0]
        # Clip the accessory parameter to a safe range.
        a = process_a(a)
        xi = jnp.nan_to_num(xi, nan=0.0, posinf=1.0, neginf=-1.0)
        # a = jnp.nan_to_num(a, nan=0.0, posinf=100.0, neginf=-100.0)
        # a = (jnp.clip(a.real, -100.0, 100.0) + 1j * jnp.clip(a.imag, -100.0, 100.0)).astype(jnp.complex64)
        # print(jnp.shape(a))
        loss_val = strebel_loss_single(a, xi)
        # loss_val = jax.lax.stop_gradient(strebel_loss_single(a, xi))
        return loss_val
    
    # def sample_loss(xi):
    #     # xi is a scalar complex number.
    #     a = accessory_nn(params, xi.reshape(1, 1))[0, 0]
    #     return strebel_loss_single(a, xi)
    
    
    loss_batch = jax.vmap(sample_loss)(batch[:, 0])
    # print("loss batch: ",jnp.shape(loss_batch))
    # print("mean loss (unsupervised_loss): ", jnp.mean(loss_batch).astype(jnp.float32))
    return jnp.mean(loss_batch)

# ---------------------------
# Create a learning rate schedule with warmup and exponential decay.
# Hyperparameters for accessory NN (from Appendix B):
#   Base LR = 4e-4, warmup_steps = 20, decay_period = 5, decay_factor = 0.94.
# ---------------------------
def create_learning_rate_schedule(base_lr, warmup_steps, decay_factor, decay_period):
    warmup_fn = optax.linear_schedule(init_value=0.0, end_value=base_lr, transition_steps=warmup_steps)
    decay_fn = optax.exponential_decay(init_value=base_lr, transition_steps=decay_period,
                                       decay_rate=decay_factor, staircase=True)
    schedule_fn = optax.join_schedules([warmup_fn, decay_fn], boundaries=[warmup_steps])
    return schedule_fn

# ---------------------------
# Create optimizer using AdamW with weight decay and gradient clipping.
# Hyperparameters: weight_decay = 8e-5, clip global norm = 6.
# ---------------------------
def create_optimizer(base_lr, warmup_steps, decay_factor, decay_period, weight_decay):
    lr_schedule = create_learning_rate_schedule(base_lr, warmup_steps, decay_factor, decay_period)
    optimizer = optax.chain(
        optax.clip_by_global_norm(6.0),
        optax.adamw(learning_rate=lr_schedule, weight_decay=weight_decay)
    )
    return optimizer

# ---------------------------
# Training step (jit compiled)
# ---------------------------
@jax.jit
def train_step(params, opt_state, batch):
    loss_value, grads = jax.value_and_grad(unsupervised_loss)(params, batch)
    # jax.debug.print("loss value: {}", loss_value)
    s = 0
    for k,v in grads.items():
        # print(k)
        ss = 0
        for y,w in v.items():
            sss = jnp.sum(w)
            # print(len(w))
            # for z in w:
            #     sss += z
            # jax.debug.print("summed param vals: {}", jnp.sum(w))
            # print("sum of weights or biases: ", sss)
            ss += sss
        s+=ss
    # jax.debug.print("sum of gradients of weights or biases (all layers): {}", s)
    
    updates, opt_state = optimizer.update(grads, opt_state, params)
    params = optax.apply_updates(params, updates)
    return params, opt_state, loss_value

# ---------------------------
# Evaluation step (no gradient)
# ---------------------------
@jax.jit
def eval_step(params, batch):
    return unsupervised_loss(params, batch)

# ---------------------------
# Main training loop with early stopping.
# ---------------------------
def train_network(train_data, val_data, rng, num_epochs=1000, batch_size=32, patience=100):
    # Initialize network parameters
    params = init_network(rng)
    # Create optimizer
    global optimizer
    optimizer = create_optimizer(base_lr=4e-4, warmup_steps=20, decay_factor=0.94,
                                   decay_period=5, weight_decay=8e-5)
    opt_state = optimizer.init(params)
    
    num_train = train_data.shape[0]
    num_batches = num_train // batch_size

    best_val_loss = float('inf')
    epochs_without_improve = 0
    best_params = params

    for epoch in range(1, num_epochs+1):
        # Shuffle training data
        perm = np.random.permutation(num_train)
        train_data = train_data[perm]
        
        epoch_loss = 0.0
        for i in range(num_batches):
            batch = train_data[i*batch_size : (i+1)*batch_size]
            # Reshape batch to (batch_size, 1)
            batch = batch.reshape(-1, 1)
            # print("batch shape: ", jnp.shape(batch))
            params, opt_state, loss_val = train_step(params, opt_state, batch)
            # print("loss val at i: ",loss_val, i)
            epoch_loss += loss_val
        epoch_loss /= num_batches
        
        # Evaluate on validation set
        val_loss = eval_step(params, val_data.reshape(-1, 1))
        
        print(f"Epoch {epoch:4d}: Train Loss = {epoch_loss:.3e}, Val Loss = {val_loss:.3e}")
        
        # Early stopping check (if validation loss did not improve)
        if val_loss < best_val_loss - 1e-9:
            best_val_loss = val_loss
            best_params = params
            epochs_without_improve = 0
        else:
            epochs_without_improve += 1
        
        if epochs_without_improve >= patience:
            print(f"Early stopping triggered after {epoch} epochs.")
            break

    return best_params


# ---------------------------
# Example usage:
# Assume you have loaded your training and validation moduli data as NumPy arrays
# (dtype=np.complex64) from files saved by 0_data_sampling.py.
# ---------------------------
def main():
    # For demonstration, we load data saved earlier.
    # Replace these with your actual paths.
    train_data = np.load("train_moduli.npy")
    val_data = np.load("val_moduli.npy")
    test_data = np.load("test_moduli.npy")
    
    # Convert data to JAX arrays of type complex64.
    train_data = jnp.array(train_data, dtype=jnp.complex64)
    val_data = jnp.array(val_data, dtype=jnp.complex64)
    test_data = jnp.array(test_data, dtype=jnp.complex64)
    
    # Use a random seed.
    rng = random.PRNGKey(0)
    
    # Start training.
    start_time = time.time()
    best_params = train_network(train_data, val_data, rng, num_epochs=1000, batch_size=32, patience=100)
    end_time = time.time()
    print(f"Training completed in {end_time - start_time:.1f} seconds.")
    
    # Evaluate on test set.
    test_loss = eval_step(best_params, test_data.reshape(-1, 1))
    print(f"Test Loss: {test_loss:.3e}")
    
    # (Optional) Save the trained parameters.
    np.save("best_params.npy", jax.tree_util.tree_map(lambda x: np.array(x), best_params))

if __name__ == "__main__":
    main()