from __future__ import annotations
import numpy as np
from config import EVALUATION_POINTS, INITIAL_STATE, M_COLLOCATION, N_VALUES, OUTPUT_DIR, SEED, T
from model import TrainingResult, predict, scale_states, solve_reference, train_model
from results import normalized_rmse, save_prediction_figure, save_reference_figure, write_csv

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    t_dense, reference_dense, amplitude, reference_solution = solve_reference()
    offset = reference_dense.min(axis=0)
    save_reference_figure(t_dense, reference_dense)
    rng = np.random.default_rng(SEED)
    trained: dict[int, dict[str, TrainingResult]] = {}
    observations: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    error_rows: list[dict] = []
    time_rows: list[dict] = []
    for n in N_VALUES:
        observation_times = np.linspace(0.0, T / 2, n)
        clean = reference_solution(observation_times).T
        noisy = clean + rng.normal(loc=0.0, scale=0.02 * amplitude, size=clean.shape)
        observations[n] = (observation_times, noisy)
        tau_data = observation_times / T
        noisy_scaled = scale_states(noisy, offset, amplitude)
        initial_scaled = scale_states(INITIAL_STATE[None, :], offset, amplitude)[0]
        collocation_global = np.linspace(0.0, 1.0, M_COLLOCATION)
        models: dict[str, TrainingResult] = {}
        for label, collocation in (('NN', None), ('PINN global', collocation_global)):
            result = train_model(tau_data, noisy_scaled, initial_scaled, offset, amplitude, collocation)
            models[label] = result
            time_rows.append({'experimento': 'cantidad_de_datos', 'N': n, 'modelo': label, 'tiempo_entrenamiento_s': result.seconds, 'perdida_final': result.loss})
        trained[n] = models
        for zone, lower, upper in (('interpolacion', 0.0, T / 2), ('extrapolacion_datos', T / 2, T)):
            eval_times = np.linspace(lower, upper, EVALUATION_POINTS)
            reference = reference_solution(eval_times).T
            for label, result in models.items():
                prediction = predict(result.model, eval_times, offset, amplitude)
                eps = normalized_rmse(prediction, reference, amplitude)
                error_rows.append({'N': n, 'zona': zone, 'modelo': label, 'epsilon_presas': eps[0], 'epsilon_depredadores': eps[1]})
    write_csv(OUTPUT_DIR / 'errores_por_N.csv', ['N', 'zona', 'modelo', 'epsilon_presas', 'epsilon_depredadores'], error_rows)
    n = 20
    observation_times, noisy = observations[n]
    initial_scaled = scale_states(INITIAL_STATE[None, :], offset, amplitude)[0]
    local_collocation = np.linspace(0.0, 0.5, M_COLLOCATION)
    local_pinn = train_model(observation_times / T, scale_states(noisy, offset, amplitude), initial_scaled, offset, amplitude, local_collocation)
    time_rows.append({'experimento': 'papel_de_colocacion', 'N': 20, 'modelo': 'PINN colocacion 0-T/2', 'tiempo_entrenamiento_s': local_pinn.seconds, 'perdida_final': local_pinn.loss})
    comparison = {'NN': trained[20]['NN'].model, 'PINN global': trained[20]['PINN global'].model, 'PINN colocacion [0,T/2]': local_pinn.model}
    collocation_rows: list[dict] = []
    for zone, lower, upper in (('interpolacion', 0.0, T / 2), ('extrapolacion_datos', T / 2, T)):
        eval_times = np.linspace(lower, upper, EVALUATION_POINTS)
        reference = reference_solution(eval_times).T
        for label, model in comparison.items():
            eps = normalized_rmse(predict(model, eval_times, offset, amplitude), reference, amplitude)
            outside_collocation = zone == 'extrapolacion_datos' and label == 'PINN colocacion [0,T/2]'
            collocation_rows.append({'zona': zone, 'modelo': label, 'fuera_dominio_colocacion': outside_collocation, 'epsilon_presas': eps[0], 'epsilon_depredadores': eps[1]})
    write_csv(OUTPUT_DIR / 'papel_colocacion.csv', ['zona', 'modelo', 'fuera_dominio_colocacion', 'epsilon_presas', 'epsilon_depredadores'], collocation_rows)
    horizon_rows: list[dict] = []
    for horizon in (T / 8, T / 4, T / 2):
        lower, upper = (T / 2, T / 2 + horizon)
        eval_times = np.linspace(lower, upper, EVALUATION_POINTS)
        reference = reference_solution(eval_times).T
        for label, model in comparison.items():
            eps = normalized_rmse(predict(model, eval_times, offset, amplitude), reference, amplitude)
            horizon_rows.append({'H': horizon, 'intervalo_inicio': lower, 'intervalo_fin': upper, 'modelo': label, 'epsilon_presas': eps[0], 'epsilon_depredadores': eps[1]})
    write_csv(OUTPUT_DIR / 'horizontes.csv', ['H', 'intervalo_inicio', 'intervalo_fin', 'modelo', 'epsilon_presas', 'epsilon_depredadores'], horizon_rows)
    write_csv(OUTPUT_DIR / 'tiempos_entrenamiento.csv', ['experimento', 'N', 'modelo', 'tiempo_entrenamiento_s', 'perdida_final'], time_rows)
    prediction_times = np.linspace(0.0, T, EVALUATION_POINTS)
    predictions = {'NN': predict(trained[20]['NN'].model, prediction_times, offset, amplitude), 'PINN global': predict(trained[20]['PINN global'].model, prediction_times, offset, amplitude), 'PINN colocación [0,T/2]': predict(local_pinn.model, prediction_times, offset, amplitude)}
    observed_times, observed_values = observations[20]
    save_prediction_figure(prediction_times, reference_solution(prediction_times).T, observed_times, observed_values, predictions)
    print(f'Experimentos terminados. Resultados guardados en: {OUTPUT_DIR}')
    print('Archivos: errores_por_N.csv, papel_colocacion.csv, horizontes.csv,')
    print('          tiempos_entrenamiento.csv, solucion_referencia.png, predicciones_N20.png')

if __name__ == "__main__":
    main()
