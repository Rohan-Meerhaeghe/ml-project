import torch
import numpy as np


def grad(outputs, inputs):
    """Computes the partial derivative of
    an output with respect to an input.
    Args:
        outputs: (N, 1) tensor
        inputs: (N, D) tensor
    """
    return torch.autograd.grad(
        outputs, inputs, grad_outputs=torch.ones_like(outputs), create_graph=True
    )


def double_grad(outputs, inputs):
    """Computes the partial derivative of
    an output with respect to an input.
    Args:
        outputs: (N, 1) tensor
        inputs: (N, D) tensor
    """
    first_derivative = torch.autograd.grad(
        outputs, inputs, grad_outputs=torch.ones_like(outputs), create_graph=True
    )
    second_derivative = []
    for i in range(inputs.shape[1]):  # loop over each input dimension
        # compute d²(output)/d(input_i)²
        grad2_i = torch.autograd.grad(
            first_derivative[:, i],
            inputs,
            grad_outputs=torch.ones_like(first_derivative[:, i]),
            create_graph=True,
        )[0][:, i]
        second_derivative.append(grad2_i)
    return torch.stack(second_derivative, dim=1)


def cooling_law(time, Tenv, T0, R):
    T = Tenv + (T0 - Tenv) * np.exp(-R * time)
    return T


def damped_oscillator(time, mass=0.1, c=0.5, k=40, x0=0.1, v0=10):
    zeta = c / (2 * np.sqrt(mass * k))
    omega_n = np.sqrt(k / mass)
    omega_d = omega_n * np.sqrt(1 - zeta**2)
    A = np.sqrt((omega_d**2 * x0**2 + (v0 + zeta * omega_n * x0) ** 2) / omega_d**2)
    phi = np.arctan((omega_d * x0 / (v0 + zeta * omega_n * x0)))
    return A * np.exp(-zeta * omega_n * time) * np.sin(omega_d * time + phi)
