import numpy as np
import pandas as pd
import time
from typing import Tuple, List, Optional

class Perceptron:
    """
    Implementación de un perceptrón unicapa con regla delta.
    Soporta entrenamiento en tiempo real con visualización.
    """
    
    def __init__(self, n_entradas: int, n_salidas: int, tasa_aprendizaje: float = 0.5):
        """
        Inicializa el perceptrón con pesos y umbrales aleatorios.
        
        Args:
            n_entradas: Número de entradas (E)
            n_salidas: Número de salidas (S)
            tasa_aprendizaje: Tasa de aprendizaje (α)
        """
        self.n_entradas = n_entradas
        self.n_salidas = n_salidas
        self.tasa_aprendizaje = tasa_aprendizaje
        
        # Inicializar pesos W[E x S] aleatoriamente entre [-1, 1]
        self.pesos = np.random.uniform(-1, 1, (n_entradas, n_salidas))
        
        # Inicializar umbrales U[S] aleatoriamente entre [-1, 1]
        self.umbrales = np.random.uniform(-1, 1, n_salidas)
        
        # Historial de entrenamiento
        self.historial_error = []
        self.historial_pesos = []
        self.historial_umbrales = []
        self.epoca_actual = 0
        
    def funcion_escalon(self, x: np.ndarray) -> np.ndarray:
        """
        Función de activación escalón.
        Si x >= 0 → y = 1
        Si x < 0 → y = 0
        """
        return (x >= 0).astype(int)
    
    def calcular_salida(self, entradas: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Calcula la salida del perceptrón para un patrón de entrada.
        
        Returns:
            salida_soma: Salida de la función soma (S_i)
            salida_atenuada: Salida atenuada por umbral (S_i - U_i)
            salida_final: Salida después de función escalón (YR_i)
        """
        # Función soma: S_i = Σ(X_j * W_ji)
        salida_soma = np.dot(entradas, self.pesos)
        
        # Atenuar por umbral: S_i - U_i
        salida_atenuada = salida_soma - self.umbrales
        
        # Aplicar función escalón
        salida_final = self.funcion_escalon(salida_atenuada)
        
        return salida_soma, salida_atenuada, salida_final
    
    def calcular_error_patron(self, salidas_deseadas: np.ndarray, salidas_reales: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Calcula el error lineal y error del patrón.
        
        Returns:
            error_lineal: EL_i = Yd_i - YR_i
            error_patron: Ep = Σ|EL_i| / N_salidas
        """
        error_lineal = salidas_deseadas - salidas_reales
        error_patron = np.sum(np.abs(error_lineal)) / self.n_salidas
        
        return error_lineal, error_patron
    
    def actualizar_pesos_umbrales(self, entradas: np.ndarray, error_lineal: np.ndarray):
        """
        Actualiza pesos y umbrales usando la regla delta.
        
        W_ji^(k+1) = W_ji^k + α * EL_i * X_j
        U_i^(k+1) = U_i^k + α * EL_i * X_0 (donde X_0 = 1)
        """
        # Actualizar pesos
        for i in range(self.n_salidas):
            for j in range(self.n_entradas):
                self.pesos[j, i] += self.tasa_aprendizaje * error_lineal[i] * entradas[j]
        
        # Actualizar umbrales (X_0 = 1)
        self.umbrales += self.tasa_aprendizaje * error_lineal
    
    def entrenar_epoca(self, X: np.ndarray, Y: np.ndarray, barajar: bool = True) -> float:
        """
        Entrena una época completa con todos los patrones.
        
        Returns:
            error_rms: Error RMS de la época
        """
        n_patrones = X.shape[0]
        indices = np.arange(n_patrones)
        
        if barajar:
            np.random.shuffle(indices)
        
        errores_patrones = []
        
        for idx in indices:
            patron_entrada = X[idx]
            patron_salida_deseada = Y[idx]
            
            # Calcular salida
            _, _, salida_real = self.calcular_salida(patron_entrada)
            
            # Calcular error
            error_lineal, error_patron = self.calcular_error_patron(
                patron_salida_deseada, salida_real
            )
            
            errores_patrones.append(error_patron)
            
            # Actualizar pesos y umbrales solo si hay error
            if not np.allclose(error_lineal, 0):
                self.actualizar_pesos_umbrales(patron_entrada, error_lineal)
        
        # Calcular error RMS de la época
        error_rms = np.mean(errores_patrones)
        
        # Guardar historial
        self.historial_error.append(error_rms)
        self.historial_pesos.append(self.pesos.copy())
        self.historial_umbrales.append(self.umbrales.copy())
        self.epoca_actual += 1
        
        return error_rms
    
    def entrenar(self, X: np.ndarray, Y: np.ndarray, max_epocas: int = 1000, 
                 error_maximo: float = 0.01, callback=None, delay_ms: int = 0) -> dict:
        """
        Entrena el perceptrón hasta convergencia o máximo de épocas.
        
        Args:
            callback: Función a llamar después de cada época
            delay_ms: Delay en milisegundos entre épocas (para modo lento)
        
        Returns:
            Diccionario con resultados del entrenamiento
        """
        self.historial_error = []
        self.historial_pesos = []
        self.historial_umbrales = []
        self.epoca_actual = 0
        
        for epoca in range(max_epocas):
            error_rms = self.entrenar_epoca(X, Y)
            
            # Llamar callback si existe (para actualización en tiempo real)
            if callback:
                callback(epoca, error_rms, self.pesos.copy(), self.umbrales.copy())
            
            # Delay para modo lento
            if delay_ms > 0:
                time.sleep(delay_ms / 1000.0)
            
            # Verificar convergencia
            if error_rms <= error_maximo:
                break
        
        return {
            'epocas_completadas': self.epoca_actual,
            'error_final': error_rms,
            'convergencia': error_rms <= error_maximo,
            'pesos_finales': self.pesos.copy(),
            'umbrales_finales': self.umbrales.copy(),
            'historial_error': self.historial_error.copy()
        }
    
    def predecir(self, X: np.ndarray) -> np.ndarray:
        """
        Predice salidas para nuevos patrones de entrada.
        """
        predicciones = []
        for patron in X:
            _, _, salida = self.calcular_salida(patron)
            predicciones.append(salida)
        
        return np.array(predicciones)
    
    def guardar_pesos_umbrales(self, ruta_pesos: str, ruta_umbrales: str):
        """
        Guarda pesos y umbrales en archivos CSV.
        """
        # Guardar pesos con nombres de columnas
        df_pesos = pd.DataFrame(
            self.pesos, 
            columns=[f'Salida_{i+1}' for i in range(self.n_salidas)],
            index=[f'Entrada_{i+1}' for i in range(self.n_entradas)]
        )
        df_pesos.to_csv(ruta_pesos)
        
        # Guardar umbrales
        df_umbrales = pd.DataFrame(
            {'Umbral': self.umbrales},
            index=[f'Salida_{i+1}' for i in range(self.n_salidas)]
        )
        df_umbrales.to_csv(ruta_umbrales)
    
    def cargar_pesos_umbrales(self, ruta_pesos: str, ruta_umbrales: str):
        """
        Carga pesos y umbrales desde archivos CSV.
        """
        df_pesos = pd.read_csv(ruta_pesos, index_col=0)
        df_umbrales = pd.read_csv(ruta_umbrales, index_col=0)
        
        self.pesos = df_pesos.values
        self.umbrales = df_umbrales['Umbral'].values
        
        # Actualizar dimensiones
        self.n_entradas, self.n_salidas = self.pesos.shape
