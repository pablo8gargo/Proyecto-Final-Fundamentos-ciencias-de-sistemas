from __future__ import annotations
import random
import time
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from scipy.integrate import solve_ivp
from config import EPOCHS, INITIAL_STATE, LAMBDA_0, LAMBDA_F, LEARNING_RATE, PARAMETERS, SEED, T

@dataclass
class TrainingResult:
    model: nn.Module
    seconds: float
    loss: float

def system_rhs(_t: float, state: np.ndarray) -> np.ndarray:
    x, y = state
    p = PARAMETERS
    interaction = p['a'] * x * y / (1.0 + p['a'] * p['h'] * x)
    dx = p['r'] * x * (1.0 - x / p['K']) - interaction
    dy = p['e'] * interaction - p['m'] * y
    return np.array([dx, dy], dtype=np.float64)

def solve_reference() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    solution = solve_ivp(system_rhs, (0.0, T), INITIAL_STATE, method='RK45', rtol=1e-08, atol=1e-10, dense_output=True)
    if not solution.success or solution.sol is None:
        raise RuntimeError(f'Falló la integración de referencia: {solution.message}')
    t = np.linspace(0.0, T, 5001)
    states = solution.sol(t).T
    amplitudes = np.ptp(states, axis=0)
    if np.any(amplitudes <= 0):
        raise ValueError('La amplitud de un estado resultó nula.')
    return (t, states, amplitudes, solution.sol)

class StateNetwork(nn.Module):

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(1, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 2))

    def forward(self, tau: torch.Tensor) -> torch.Tensor:
        return self.layers(tau)

def scale_states(states: np.ndarray, offset: np.ndarray, amplitude: np.ndarray) -> np.ndarray:
    return (states - offset) / amplitude

def unscale_states(values: np.ndarray, offset: np.ndarray, amplitude: np.ndarray) -> np.ndarray:
    return offset + amplitude * values

def rhs_torch(states: torch.Tensor) -> torch.Tensor:
    x = states[:, 0:1]
    y = states[:, 1:2]
    p = PARAMETERS
    interaction = p['a'] * x * y / (1.0 + p['a'] * p['h'] * x)
    dx = p['r'] * x * (1.0 - x / p['K']) - interaction
    dy = p['e'] * interaction - p['m'] * y
    return torch.cat((dx, dy), dim=1)

def train_model(tau_data: np.ndarray, observed_scaled: np.ndarray, initial_scaled: np.ndarray, offset: np.ndarray, amplitude: np.ndarray, collocation_tau: np.ndarray | None) -> TrainingResult:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    device = torch.device('cpu')
    model = StateNetwork().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    t_data = torch.as_tensor(tau_data[:, None], dtype=torch.float32, device=device)
    y_data = torch.as_tensor(observed_scaled, dtype=torch.float32, device=device)
    t_initial = torch.zeros((1, 1), dtype=torch.float32, device=device)
    y_initial = torch.as_tensor(initial_scaled[None, :], dtype=torch.float32, device=device)
    state_offset = torch.as_tensor(offset, dtype=torch.float32, device=device)
    state_amplitude = torch.as_tensor(amplitude, dtype=torch.float32, device=device)
    t_collocation = None
    if collocation_tau is not None:
        t_collocation = torch.as_tensor(collocation_tau[:, None], dtype=torch.float32, device=device)
    start = time.perf_counter()
    last_loss = float('nan')
    model.train()
    for _ in range(EPOCHS):
        optimizer.zero_grad(set_to_none=True)
        prediction_data = model(t_data)
        data_loss = torch.sum((prediction_data - y_data) ** 2, dim=1).mean()
        initial_loss = torch.sum((model(t_initial) - y_initial) ** 2)
        loss = data_loss + LAMBDA_0 * initial_loss
        if t_collocation is not None:
            tau = t_collocation.detach().clone().requires_grad_(True)
            predicted_scaled = model(tau)
            predicted_physical = state_offset + state_amplitude * predicted_scaled
            derivatives = []
            for state_index in range(2):
                derivative_tau = torch.autograd.grad(predicted_scaled[:, state_index].sum(), tau, create_graph=True, retain_graph=True)[0]
                derivatives.append(derivative_tau * state_amplitude[state_index] / T)
            derivative_physical = torch.cat(derivatives, dim=1)
            residual_scaled = (derivative_physical - rhs_torch(predicted_physical)) * T / state_amplitude
            physics_loss = torch.sum(residual_scaled ** 2, dim=1).mean()
            loss = loss + LAMBDA_F * physics_loss
        loss.backward()
        optimizer.step()
        last_loss = float(loss.detach())
    elapsed = time.perf_counter() - start
    return TrainingResult(model=model, seconds=elapsed, loss=last_loss)

def predict(model: nn.Module, times: np.ndarray, offset: np.ndarray, amplitude: np.ndarray) -> np.ndarray:
    model.eval()
    tau = torch.as_tensor((times / T)[:, None], dtype=torch.float32)
    with torch.no_grad():
        scaled = model(tau).cpu().numpy()
    return unscale_states(scaled, offset, amplitude)
