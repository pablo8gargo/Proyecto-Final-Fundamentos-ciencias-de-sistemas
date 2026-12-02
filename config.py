from pathlib import Path
import numpy as np
SEED = 2026
T = 200.0
N_VALUES = (5, 10, 20, 50)
M_COLLOCATION = 256
EPOCHS = 3000
LEARNING_RATE = 0.001
LAMBDA_0 = 100.0
LAMBDA_F = 0.1
EVALUATION_POINTS = 1000
OUTPUT_DIR = Path(__file__).resolve().parent / 'outputs'
PARAMETERS = {'r': 1.0, 'K': 10.0, 'a': 0.5, 'h': 0.1, 'e': 0.5, 'm': 0.2}
INITIAL_STATE = np.array([4.0, 1.0], dtype=np.float64)
STATE_NAMES = ('Presas', 'Depredadores')
