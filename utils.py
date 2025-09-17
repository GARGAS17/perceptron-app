import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import io
import base64
from datetime import datetime

def normalizar_datos(X, metodo='none'):
    """
    Normaliza los datos según el método especificado.
    
    Args:
        X: Datos de entrada
        metodo: 'none', 'minmax', 'estandar'
    
    Returns:
        X_normalizado, scaler (o None si no se usa normalización)
    """
    if metodo == 'none':
        return X, None
    elif metodo == 'minmax':
        scaler = MinMaxScaler()
        X_norm = scaler.fit_transform(X)
        return X_norm, scaler
    elif metodo == 'estandar':
        scaler = StandardScaler()
        X_norm = scaler.fit_transform(X)
        return X_norm, scaler
    else:
        return X, None

def crear_grafica_entrenamiento(historial_error, error_maximo, titulo="Evolución del Error durante Entrenamiento"):
    """
    Crea gráfica de evolución del error durante entrenamiento.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    epocas = range(1, len(historial_error) + 1)
    ax.scatter(epocas, historial_error, alpha=0.7, s=30)
    ax.plot(epocas, historial_error, alpha=0.5, linewidth=1)
    
    # Línea horizontal del error máximo permitido
    ax.axhline(y=error_maximo, color='red', linestyle='--', 
               label=f'EMP = {error_maximo}', linewidth=2)
    
    ax.set_xlabel('Época')
    ax.set_ylabel('Error RMS')
    ax.set_title(titulo)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    return fig

def crear_grafica_pesos(historial_pesos, peso_idx=(0,0), titulo="Evolución de Peso W11"):
    """
    Crea gráfica de evolución de un peso específico.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    i, j = peso_idx
    pesos_seleccionados = [pesos[i, j] for pesos in historial_pesos]
    epocas = range(1, len(pesos_seleccionados) + 1)
    
    ax.plot(epocas, pesos_seleccionados, marker='o', markersize=4)
    ax.set_xlabel('Época')
    ax.set_ylabel(f'Valor del Peso W{i+1}{j+1}')
    ax.set_title(titulo)
    ax.grid(True, alpha=0.3)
    
    return fig

def calcular_metricas(y_true, y_pred):
    """
    Calcula métricas de clasificación.
    """
    # Para problemas multiclase, convertir a etiquetas únicas
    if y_true.ndim > 1:
        y_true_labels = np.argmax(y_true, axis=1)
        y_pred_labels = np.argmax(y_pred, axis=1)
    else:
        y_true_labels = y_true
        y_pred_labels = y_pred
    
    accuracy = accuracy_score(y_true_labels, y_pred_labels)
    conf_matrix = confusion_matrix(y_true_labels, y_pred_labels)
    report = classification_report(y_true_labels, y_pred_labels, output_dict=True)
    
    return {
        'accuracy': accuracy,
        'confusion_matrix': conf_matrix,
        'classification_report': report
    }

def generar_reporte_texto(resultados_entrenamiento, metricas=None):
    """
    Genera análisis textual automático del entrenamiento.
    """
    reporte = []
    reporte.append("=== REPORTE DE ENTRENAMIENTO DEL PERCEPTRÓN ===\n")
    
    # Información básica
    reporte.append(f"Épocas completadas: {resultados_entrenamiento['epocas_completadas']}")
    reporte.append(f"Error final: {resultados_entrenamiento['error_final']:.6f}")
    reporte.append(f"Convergencia alcanzada: {'Sí' if resultados_entrenamiento['convergencia'] else 'No'}")
    
    # Análisis de convergencia
    if resultados_entrenamiento['convergencia']:
        reporte.append(f"\n✅ El perceptrón convergió exitosamente en {resultados_entrenamiento['epocas_completadas']} épocas.")
    else:
        reporte.append(f"\n⚠️ El perceptrón no convergió. Se alcanzó el máximo de épocas.")
        reporte.append("Sugerencias:")
        reporte.append("- Reducir la tasa de aprendizaje si hay oscilaciones")
        reporte.append("- Aumentar el número máximo de épocas")
        reporte.append("- Verificar que el problema sea linealmente separable")
    
    # Análisis del error
    historial = resultados_entrenamiento['historial_error']
    if len(historial) > 1:
        tendencia = "descendente" if historial[-1] < historial[0] else "ascendente"
        reporte.append(f"\nTendencia del error: {tendencia}")
        
        if len(historial) > 10:
            ultimas_10 = historial[-10:]
            variacion = np.std(ultimas_10)
            if variacion < 0.01:
                reporte.append("El error se estabilizó en las últimas épocas.")
            else:
                reporte.append("El error presenta oscilaciones. Considere reducir la tasa de aprendizaje.")
    
    # Métricas de clasificación
    if metricas:
        reporte.append(f"\n=== MÉTRICAS DE CLASIFICACIÓN ===")
        reporte.append(f"Precisión (Accuracy): {metricas['accuracy']:.4f}")
    
    reporte.append(f"\nReporte generado: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    return "\n".join(reporte)

def fig_to_base64(fig):
    """
    Convierte figura de matplotlib a base64 para descarga.
    """
    img_buffer = io.BytesIO()
    fig.savefig(img_buffer, format='png', dpi=300, bbox_inches='tight')
    img_buffer.seek(0)
    img_str = base64.b64encode(img_buffer.read()).decode()
    return img_str

def crear_dataset_ejemplo():
    """
    Crea el dataset de ejemplo del documento.
    """
    data = {
        'X1': [1, 1, 0, 0],
        'X2': [1, 0, 1, 0], 
        'X3': [0, 1, 1, 1],
        'Yd1': [1, 0, 0, 0],
        'Yd2': [0, 1, 1, 1]
    }
    
    df = pd.DataFrame(data)
    return df
