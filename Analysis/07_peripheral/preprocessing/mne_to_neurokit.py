#%%
import mne
import neurokit2 as nk
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

# ── project root ──────────────────────────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))

base_dir = os.path.join(project_root, "results")

# Listas para iterar
subjects = [f"{num:02d}" for num in range(1, 42)] # Genera '01', '02', ..., '41'
sessions = ["a", "b"]
tasks = ["sartauditiva", "sartvisual"]

# --- BUCLES DE PROCESAMIENTO ---
# Iteramos sobre cada combinación posible
for subject in subjects:
    for session in sessions:
        for task in tasks:
            print("-" * 60)
            print(f"Procesando: Sujeto={subject}, Sesión={session}, Tarea={task}")
            
            try:
                # 1. Construir rutas de archivos de forma dinámica
                eeg_file = os.path.join(
                    base_dir,
                    f"sub-{subject}",
                    f"ses-{session}",
                    "eeg",
                    f"sub-{subject}_ses-{session}_task-{task}_eeg.fif"
                )
                
                events_file = os.path.join(
                    base_dir,
                    f"sub-{subject}",
                    f"ses-{session}",
                    "eeg",
                    f"sub-{subject}_ses-{session}_task-{task}_events.tsv"
                )

                # 2. Verificar si los archivos necesarios existen ANTES de procesar
                if not os.path.exists(eeg_file):
                    print(f"  [AVISO] Archivo EEG no encontrado, saltando: {eeg_file}")
                    continue  # Salta a la siguiente iteración del bucle (siguiente tarea)
                
                if not os.path.exists(events_file):
                    print(f"  [AVISO] Archivo de eventos no encontrado, saltando: {events_file}")
                    continue

                # 3. Cargar los datos EEG con MNE
                print("  Cargando datos...")
                raw = mne.io.read_raw_fif(eeg_file, preload=True)
                sfreq = raw.info['sfreq']

                nombre_canal_ecg = 'ECG'   
                nombre_canal_eda = 'GSR'
                nombre_canal_resp = 'RESP' 

                # Seleccionamos solo esos canales para no cargar todo el EEG en memoria
                # Si algún canal no existe, quítalo de la lista
                canales_interes = [nombre_canal_ecg, nombre_canal_eda, nombre_canal_resp]

                # 4. Convertir de MNE a Pandas DataFrame
                # MNE escala automáticamente los datos a unidades legibles (ej. uV o V)
                df = raw.to_data_frame(picks=canales_interes)

                # A veces el índice es el tiempo, a veces es muestras. 
                # NeuroKit prefiere datos "limpios" en columnas.
                # Si el dataframe incluye columna 'time', la usamos o la ignoramos según necesitemos.

                print(df.head())

                # =============================================================================
                # (Opcional) Usar los Eventos del .tsv
                # =============================================================================
                # Si quieres visualizar dónde ocurrieron los estímulos sobre la señal fisiológica:

                events_df = pd.read_csv(events_file, sep='\t')

                # Los eventos en BIDS suelen estar en segundos (onset). 
                # Necesitamos convertirlos a muestras para graficar sobre la señal.
                onsets_segundos = events_df['onset'].values
                tiempo_segundos = df.index / sfreq if 'time' not in df.columns else df['time']

                plt.figure(figsize=(18, 6))

                # Trazamos la señal limpia que es más interpretable
                plt.plot(tiempo_segundos, df["GSR"], label='EDA')
                # Dibujar líneas verticales para TODOS los eventos relevantes
                for event_onset in onsets_segundos:
                    plt.axvline(x=event_onset, color='red', linestyle='--', alpha=0.6, linewidth=1)

                plt.title("Señal EDAcon Eventos")
                plt.xlabel("Tiempo (segundos)")
                plt.ylabel("Amplitud (unidades de GSR)")
                plt.legend()
                plt.grid(True, alpha=0.3)
                plt.show()

            except Exception as e:
                print(f"  [ERROR] Ocurrió un error inesperado procesando este archivo: {e}")
                continue # Continúa con la siguiente iteración incluso si hay un error no previsto

print("Procesamiento completado para todas las combinaciones.")
# %%
