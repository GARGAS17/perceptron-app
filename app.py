import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time
from datetime import datetime
import os
import io

from perceptron import Perceptron
from utils import (
    normalizar_datos, crear_grafica_entrenamiento, crear_grafica_pesos,
    calcular_metricas, generar_reporte_texto, fig_to_base64, crear_dataset_ejemplo
)

# Configuración de la página
st.set_page_config(
    page_title="Perceptrón Unicapa - Simulador",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Título principal
st.title("🧠 Simulador de Perceptrón Unicapa")
st.markdown("**Implementación completa con visualización en tiempo real**")

# Crear directorio de checkpoints si no existe
if not os.path.exists('checkpoints'):
    os.makedirs('checkpoints')

# Inicializar estado de la sesión
if 'perceptron' not in st.session_state:
    st.session_state.perceptron = None
if 'dataset' not in st.session_state:
    st.session_state.dataset = None
if 'entrenando' not in st.session_state:
    st.session_state.entrenando = False
if 'pausado' not in st.session_state:
    st.session_state.pausado = False
if 'resultados_entrenamiento' not in st.session_state:
    st.session_state.resultados_entrenamiento = None

# ==================== BARRA LATERAL ====================
st.sidebar.header("🎛️ Panel de Control")

# Sección 1: Carga de Dataset
st.sidebar.subheader("📁 Dataset")

# Botón para cargar dataset de ejemplo
if st.sidebar.button("📋 Cargar Dataset de Ejemplo"):
    st.session_state.dataset = crear_dataset_ejemplo()
    st.sidebar.success("Dataset de ejemplo cargado")

# Carga de archivo CSV
archivo_csv = st.sidebar.file_uploader(
    "Subir archivo CSV", 
    type=['csv'],
    help="Selecciona un archivo CSV con los datos de entrenamiento"
)

if archivo_csv is not None:
    try:
        st.session_state.dataset = pd.read_csv(archivo_csv)
        st.sidebar.success(f"✅ Dataset cargado: {st.session_state.dataset.shape[0]} filas, {st.session_state.dataset.shape[1]} columnas")
    except Exception as e:
        st.sidebar.error(f"Error al cargar el archivo: {str(e)}")

# Mostrar información del dataset
if st.session_state.dataset is not None:
    df = st.session_state.dataset
    st.sidebar.info(f"📊 Filas: {df.shape[0]} | Columnas: {df.shape[1]}")
    
    # Selección de columnas
    st.sidebar.subheader("🎯 Configuración de Variables")
    
    columnas_disponibles = df.columns.tolist()
    
    # Selección de entradas
    columnas_entradas = st.sidebar.multiselect(
        "Seleccionar Entradas (E)",
        columnas_disponibles,
        default=[col for col in columnas_disponibles if col.startswith('X')],
        help="Selecciona las columnas que serán las entradas del perceptrón"
    )
    
    # Selección de salidas
    columnas_salidas = st.sidebar.multiselect(
        "Seleccionar Salidas Deseadas (S)",
        columnas_disponibles,
        default=[col for col in columnas_disponibles if col.startswith('Y') or col.startswith('y')],
        help="Selecciona las columnas que serán las salidas esperadas"
    )
    
    # Normalización
    metodo_normalizacion = st.sidebar.selectbox(
        "Normalización",
        ["none", "minmax", "estandar"],
        format_func=lambda x: {"none": "Sin normalización", "minmax": "Min-Max (0-1)", "estandar": "Estandarización (Z-score)"}[x]
    )

# Sección 2: Hiperparámetros
st.sidebar.subheader("⚙️ Hiperparámetros")

tasa_aprendizaje = st.sidebar.slider(
    "Tasa de Aprendizaje (α)",
    min_value=0.01,
    max_value=1.0,
    value=0.5,
    step=0.01,
    help="Controla qué tan rápido aprende el perceptrón"
)

max_epocas = st.sidebar.number_input(
    "Épocas Máximas",
    min_value=1,
    max_value=10000,
    value=1000,
    step=10,
    help="Número máximo de iteraciones de entrenamiento"
)

error_maximo = st.sidebar.number_input(
    "Error Máximo Permitido (EMP)",
    min_value=0.001,
    max_value=1.0,
    value=0.01,
    step=0.001,
    format="%.3f",
    help="Error mínimo para considerar convergencia"
)

# Modo de entrenamiento
modo_entrenamiento = st.sidebar.radio(
    "Modo de Entrenamiento",
    ["Rápido", "Lento", "Paso a Paso"],
    help="Rápido: sin delay | Lento: con delay ajustable | Paso a Paso: manual"
)

delay_ms = 100
if modo_entrenamiento == "Lento":
    delay_ms = st.sidebar.slider(
        "Delay entre épocas (ms)",
        min_value=50,
        max_value=2000,
        value=500,
        step=50
    )

# Sección 3: Controles de Entrenamiento
st.sidebar.subheader("🚀 Entrenamiento")

col1, col2 = st.sidebar.columns(2)

# Validar que se pueden iniciar entrenamientos
puede_entrenar = (
    st.session_state.dataset is not None and 
    len(columnas_entradas) > 0 and 
    len(columnas_salidas) > 0 and
    not st.session_state.entrenando
)

with col1:
    if st.button("▶️ Iniciar", disabled=not puede_entrenar):
        if st.session_state.dataset is not None:
            # Preparar datos
            X = st.session_state.dataset[columnas_entradas].values
            Y = st.session_state.dataset[columnas_salidas].values
            
            # Normalizar si es necesario
            X_norm, scaler = normalizar_datos(X, metodo_normalizacion)
            
            # Crear perceptrón
            st.session_state.perceptron = Perceptron(
                n_entradas=len(columnas_entradas),
                n_salidas=len(columnas_salidas),
                tasa_aprendizaje=tasa_aprendizaje
            )
            
            st.session_state.entrenando = True
            st.session_state.pausado = False
            st.session_state.X_entrenamiento = X_norm
            st.session_state.Y_entrenamiento = Y
            st.session_state.scaler = scaler

with col2:
    if st.button("⏸️ Pausar", disabled=not st.session_state.entrenando):
        st.session_state.pausado = True

col3, col4 = st.sidebar.columns(2)

with col3:
    if st.button("⏯️ Reanudar", disabled=not st.session_state.pausado):
        st.session_state.pausado = False

with col4:
    if st.button("⏹️ Detener", disabled=not st.session_state.entrenando):
        st.session_state.entrenando = False
        st.session_state.pausado = False

# Sección 4: Guardado y Carga
st.sidebar.subheader("💾 Pesos y Umbrales")

col5, col6 = st.sidebar.columns(2)

with col5:
    if st.button("💾 Guardar", disabled=st.session_state.perceptron is None):
        if st.session_state.perceptron is not None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            ruta_pesos = f"checkpoints/pesos_{timestamp}.csv"
            ruta_umbrales = f"checkpoints/umbrales_{timestamp}.csv"
            
            st.session_state.perceptron.guardar_pesos_umbrales(ruta_pesos, ruta_umbrales)
            st.sidebar.success(f"✅ Guardado en checkpoints/")

with col6:
    archivo_pesos = st.file_uploader("📂 Cargar Pesos", type=['csv'], key="pesos")
    archivo_umbrales = st.file_uploader("📂 Cargar Umbrales", type=['csv'], key="umbrales")

if archivo_pesos and archivo_umbrales:
    if st.sidebar.button("📥 Cargar Pesos/Umbrales"):
        try:
            # Guardar archivos temporalmente
            with open("temp_pesos.csv", "wb") as f:
                f.write(archivo_pesos.read())
            with open("temp_umbrales.csv", "wb") as f:
                f.write(archivo_umbrales.read())
            
            # Crear perceptrón temporal para cargar
            temp_perceptron = Perceptron(1, 1)  # Dimensiones temporales
            temp_perceptron.cargar_pesos_umbrales("temp_pesos.csv", "temp_umbrales.csv")
            
            st.session_state.perceptron = temp_perceptron
            st.sidebar.success("✅ Pesos y umbrales cargados")
            
            # Limpiar archivos temporales
            os.remove("temp_pesos.csv")
            os.remove("temp_umbrales.csv")
            
        except Exception as e:
            st.sidebar.error(f"Error al cargar: {str(e)}")

# ==================== ÁREA PRINCIPAL ====================

# Crear pestañas
tab1, tab2, tab3, tab4 = st.tabs(["📊 Dataset", "🎯 Entrenamiento", "🔮 Simulación", "📋 Reportes"])

# ==================== PESTAÑA 1: DATASET ====================
with tab1:
    st.header("📊 Análisis del Dataset")
    
    if st.session_state.dataset is not None:
        df = st.session_state.dataset
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("Datos Cargados")
            st.dataframe(df, use_container_width=True)
        
        with col2:
            st.subheader("Estadísticas Básicas")
            st.write("**Dimensiones:**")
            st.write(f"- Filas: {df.shape[0]}")
            st.write(f"- Columnas: {df.shape[1]}")
            
            st.write("**Tipos de Datos:**")
            for col in df.columns:
                tipo = df[col].dtype
                st.write(f"- {col}: {tipo}")
            
            st.write("**Estadísticas:**")
            st.dataframe(df.describe())
            
            # Verificar valores faltantes
            valores_faltantes = df.isnull().sum()
            if valores_faltantes.sum() > 0:
                st.warning("⚠️ Valores faltantes detectados:")
                st.write(valores_faltantes[valores_faltantes > 0])
            else:
                st.success("✅ No hay valores faltantes")
    
    else:
        st.info("👆 Carga un dataset desde la barra lateral para comenzar")
        
        # Mostrar ejemplo de formato esperado
        st.subheader("Formato de Dataset Esperado")
        ejemplo_df = crear_dataset_ejemplo()
        st.dataframe(ejemplo_df)
        
        st.markdown("""
        **Formato requerido:**
        - Columnas de entrada: X1, X2, X3, ... (valores numéricos)
        - Columnas de salida: Yd1, Yd2, ... (valores binarios 0/1)
        - Sin valores faltantes
        - Datos en formato CSV
        """)

# ==================== PESTAÑA 2: ENTRENAMIENTO ====================
with tab2:
    st.header("🎯 Entrenamiento del Perceptrón")
    
    if st.session_state.perceptron is not None:
        
        # Área de información en tiempo real
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Época Actual", st.session_state.perceptron.epoca_actual)
        
        with col2:
            error_actual = st.session_state.perceptron.historial_error[-1] if st.session_state.perceptron.historial_error else 0
            st.metric("Error RMS Actual", f"{error_actual:.6f}")
        
        with col3:
            st.metric("Tasa de Aprendizaje", f"{tasa_aprendizaje:.3f}")
        
        with col4:
            estado = "🟢 Entrenando" if st.session_state.entrenando and not st.session_state.pausado else "🔴 Detenido"
            if st.session_state.pausado:
                estado = "🟡 Pausado"
            st.metric("Estado", estado)
        
        # Gráfica en tiempo real
        st.subheader("📈 Evolución del Error")
        
        if st.session_state.perceptron.historial_error:
            fig = crear_grafica_entrenamiento(
                st.session_state.perceptron.historial_error, 
                error_maximo,
                "Error RMS vs Época"
            )
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("La gráfica aparecerá cuando comience el entrenamiento")
        
        # Mostrar pesos y umbrales en tiempo real
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("⚖️ Matriz de Pesos (W)")
            if st.session_state.perceptron.pesos is not None:
                df_pesos = pd.DataFrame(
                    st.session_state.perceptron.pesos,
                    columns=[f'Salida_{i+1}' for i in range(st.session_state.perceptron.n_salidas)],
                    index=[f'Entrada_{i+1}' for i in range(st.session_state.perceptron.n_entradas)]
                )
                st.dataframe(df_pesos, use_container_width=True)
        
        with col2:
            st.subheader("🎚️ Vector de Umbrales (U)")
            if st.session_state.perceptron.umbrales is not None:
                df_umbrales = pd.DataFrame(
                    {'Umbral': st.session_state.perceptron.umbrales},
                    index=[f'Salida_{i+1}' for i in range(st.session_state.perceptron.n_salidas)]
                )
                st.dataframe(df_umbrales, use_container_width=True)
        
        # Log de eventos
        st.subheader("📝 Log de Entrenamiento")
        log_container = st.empty()
        
        # Lógica de entrenamiento en tiempo real
        if st.session_state.entrenando and not st.session_state.pausado:
            
            # Placeholder para el entrenamiento
            progress_bar = st.progress(0)
            
            # Función callback para actualización en tiempo real
            def callback_entrenamiento(epoca, error_rms, pesos, umbrales):
                # Actualizar progreso
                progreso = min((epoca + 1) / max_epocas, 1.0)
                progress_bar.progress(progreso)
                
                # Log de eventos
                mensaje = f"Época {epoca + 1}: Error RMS = {error_rms:.6f}"
                if error_rms <= error_maximo:
                    mensaje += " - ✅ Convergencia alcanzada!"
                
                log_container.text(mensaje)
                
                # Forzar actualización de la interfaz
                time.sleep(0.01)
            
            # Ejecutar entrenamiento
            try:
                resultados = st.session_state.perceptron.entrenar(
                    st.session_state.X_entrenamiento,
                    st.session_state.Y_entrenamiento,
                    max_epocas=max_epocas,
                    error_maximo=error_maximo,
                    callback=callback_entrenamiento,
                    delay_ms=delay_ms if modo_entrenamiento == "Lento" else 0
                )
                
                st.session_state.resultados_entrenamiento = resultados
                st.session_state.entrenando = False
                
                # Guardar checkpoint automático
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                ruta_pesos = f"checkpoints/auto_pesos_{timestamp}.csv"
                ruta_umbrales = f"checkpoints/auto_umbrales_{timestamp}.csv"
                st.session_state.perceptron.guardar_pesos_umbrales(ruta_pesos, ruta_umbrales)
                
                if resultados['convergencia']:
                    st.success(f"🎉 ¡Entrenamiento completado! Convergencia en {resultados['epocas_completadas']} épocas")
                else:
                    st.warning(f"⚠️ Entrenamiento detenido. Máximo de épocas alcanzado ({resultados['epocas_completadas']})")
                
            except Exception as e:
                st.error(f"Error durante el entrenamiento: {str(e)}")
                st.session_state.entrenando = False
    
    else:
        st.info("👆 Configura y carga un dataset para comenzar el entrenamiento")

# ==================== PESTAÑA 3: SIMULACIÓN ====================
with tab3:
    st.header("🔮 Simulación con Nuevos Patrones")
    
    if st.session_state.perceptron is not None:
        
        st.subheader("📝 Ingresar Patrón Manual")
        
        # Crear formulario para entrada manual
        with st.form("patron_manual"):
            st.write("Ingresa los valores para cada entrada:")
            
            valores_entrada = []
            cols = st.columns(st.session_state.perceptron.n_entradas)
            
            for i in range(st.session_state.perceptron.n_entradas):
                with cols[i]:
                    valor = st.number_input(
                        f"Entrada {i+1}",
                        value=0.0,
                        step=0.1,
                        key=f"entrada_{i}"
                    )
                    valores_entrada.append(valor)
            
            if st.form_submit_button("🔍 Predecir"):
                patron = np.array([valores_entrada])
                
                # Normalizar si es necesario
                if 'scaler' in st.session_state and st.session_state.scaler is not None:
                    patron = st.session_state.scaler.transform(patron)
                
                prediccion = st.session_state.perceptron.predecir(patron)
                
                st.subheader("📊 Resultado de la Predicción")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write("**Entradas:**")
                    for i, val in enumerate(valores_entrada):
                        st.write(f"X{i+1}: {val}")
                
                with col2:
                    st.write("**Salidas Predichas:**")
                    for i, pred in enumerate(prediccion[0]):
                        st.write(f"YR{i+1}: {pred}")
        
        st.divider()
        
        # Carga de archivo de prueba
        st.subheader("📂 Cargar Patrones de Prueba")
        
        archivo_prueba = st.file_uploader(
            "Subir archivo CSV con patrones de prueba",
            type=['csv'],
            key="prueba",
            help="El archivo debe tener las mismas columnas de entrada que el dataset de entrenamiento"
        )
        
        if archivo_prueba is not None:
            try:
                df_prueba = pd.read_csv(archivo_prueba)
                st.write("**Patrones de prueba cargados:**")
                st.dataframe(df_prueba)
                
                if st.button("🚀 Ejecutar Predicciones"):
                    # Extraer entradas
                    if 'columnas_entradas' in locals():
                        X_prueba = df_prueba[columnas_entradas].values
                    else:
                        # Asumir que las primeras n columnas son entradas
                        X_prueba = df_prueba.iloc[:, :st.session_state.perceptron.n_entradas].values
                    
                    # Normalizar si es necesario
                    if 'scaler' in st.session_state and st.session_state.scaler is not None:
                        X_prueba = st.session_state.scaler.transform(X_prueba)
                    
                    # Predecir
                    predicciones = st.session_state.perceptron.predecir(X_prueba)
                    
                    # Crear DataFrame con resultados
                    df_resultados = df_prueba.copy()
                    for i in range(st.session_state.perceptron.n_salidas):
                        df_resultados[f'YR{i+1}'] = predicciones[:, i]
                    
                    st.subheader("📊 Resultados de las Predicciones")
                    st.dataframe(df_resultados)
                    
                    # Calcular métricas si hay salidas esperadas
                    columnas_salidas_prueba = [col for col in df_prueba.columns if col.startswith('Y') or col.startswith('y')]
                    if columnas_salidas_prueba:
                        Y_esperadas = df_prueba[columnas_salidas_prueba].values
                        metricas = calcular_metricas(Y_esperadas, predicciones)
                        
                        st.subheader("📈 Métricas de Evaluación")
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.metric("Precisión (Accuracy)", f"{metricas['accuracy']:.4f}")
                        
                        with col2:
                            st.write("**Matriz de Confusión:**")
                            st.write(metricas['confusion_matrix'])
                    
                    # Botón de descarga
                    csv_resultados = df_resultados.to_csv(index=False)
                    st.download_button(
                        label="📥 Descargar Resultados (CSV)",
                        data=csv_resultados,
                        file_name=f"predicciones_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv"
                    )
                    
            except Exception as e:
                st.error(f"Error al procesar el archivo: {str(e)}")
    
    else:
        st.info("👆 Primero entrena un perceptrón para poder hacer simulaciones")

# ==================== PESTAÑA 4: REPORTES ====================
with tab4:
    st.header("📋 Reportes y Análisis")
    
    if st.session_state.resultados_entrenamiento is not None:
        
        resultados = st.session_state.resultados_entrenamiento
        
        # Resumen ejecutivo
        st.subheader("📊 Resumen Ejecutivo")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Épocas Completadas", resultados['epocas_completadas'])
        
        with col2:
            st.metric("Error Final", f"{resultados['error_final']:.6f}")
        
        with col3:
            convergencia_texto = "✅ Sí" if resultados['convergencia'] else "❌ No"
            st.metric("Convergencia", convergencia_texto)
        
        with col4:
            tiempo_estimado = resultados['epocas_completadas'] * (delay_ms / 1000) if modo_entrenamiento == "Lento" else "< 1s"
            st.metric("Tiempo Entrenamiento", f"{tiempo_estimado}s" if isinstance(tiempo_estimado, (int, float)) else tiempo_estimado)
        
        # Análisis textual automático
        st.subheader("📝 Análisis Automático")
        
        reporte_texto = generar_reporte_texto(resultados)
        st.text_area("Reporte Detallado", reporte_texto, height=300)
        
        # Gráficas para reporte
        st.subheader("📈 Visualizaciones")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if resultados['historial_error']:
                fig_error = crear_grafica_entrenamiento(
                    resultados['historial_error'], 
                    error_maximo,
                    "Evolución del Error - Reporte Final"
                )
                st.pyplot(fig_error)
        
        with col2:
            if st.session_state.perceptron.historial_pesos:
                fig_peso = crear_grafica_pesos(
                    st.session_state.perceptron.historial_pesos,
                    (0, 0),
                    "Evolución del Peso W11"
                )
                st.pyplot(fig_peso)
        
        # Sección de descargas
        st.subheader("💾 Descargas")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            # Descargar pesos finales
            df_pesos_final = pd.DataFrame(
                resultados['pesos_finales'],
                columns=[f'Salida_{i+1}' for i in range(st.session_state.perceptron.n_salidas)],
                index=[f'Entrada_{i+1}' for i in range(st.session_state.perceptron.n_entradas)]
            )
            csv_pesos = df_pesos_final.to_csv()
            st.download_button(
                "📥 Pesos Finales (CSV)",
                csv_pesos,
                f"pesos_finales_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                "text/csv"
            )
        
        with col2:
            # Descargar umbrales finales
            df_umbrales_final = pd.DataFrame(
                {'Umbral': resultados['umbrales_finales']},
                index=[f'Salida_{i+1}' for i in range(st.session_state.perceptron.n_salidas)]
            )
            csv_umbrales = df_umbrales_final.to_csv()
            st.download_button(
                "📥 Umbrales Finales (CSV)",
                csv_umbrales,
                f"umbrales_finales_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                "text/csv"
            )
        
        with col3:
            # Descargar reporte completo
            st.download_button(
                "📥 Reporte Completo (TXT)",
                reporte_texto,
                f"reporte_entrenamiento_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                "text/plain"
            )
        
        # Historial de errores
        if resultados['historial_error']:
            st.subheader("📊 Historial de Errores")
            df_historial = pd.DataFrame({
                'Epoca': range(1, len(resultados['historial_error']) + 1),
                'Error_RMS': resultados['historial_error']
            })
            
            st.dataframe(df_historial, use_container_width=True)
            
            csv_historial = df_historial.to_csv(index=False)
            st.download_button(
                "📥 Historial de Errores (CSV)",
                csv_historial,
                f"historial_errores_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                "text/csv"
            )
    
    else:
        st.info("👆 Completa un entrenamiento para generar reportes")
        
        # Mostrar información sobre qué incluirán los reportes
        st.subheader("📋 ¿Qué incluyen los reportes?")
        st.markdown("""
        Los reportes automáticos incluirán:
        
        **📊 Métricas de Entrenamiento:**
        - Número de épocas completadas
        - Error final alcanzado
        - Estado de convergencia
        - Tiempo de entrenamiento
        
        **📈 Visualizaciones:**
        - Gráfica de evolución del error por época
        - Evolución de pesos seleccionados
        - Línea de referencia del error máximo permitido
        
        **💾 Archivos Descargables:**
        - Pesos finales (CSV)
        - Umbrales finales (CSV)
        - Historial de errores (CSV)
        - Reporte textual completo (TXT)
        - Gráficas (PNG)
        
        **🤖 Análisis Automático:**
        - Evaluación de convergencia
        - Sugerencias de mejora
        - Análisis de tendencias
        - Recomendaciones de hiperparámetros
        """)

# ==================== PIE DE PÁGINA ====================
st.divider()
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>🧠 <strong>Simulador de Perceptrón Unicapa</strong> | Implementación completa con visualización en tiempo real</p>
    <p>Desarrollado con Streamlit, NumPy y Matplotlib | Algoritmo basado en la regla delta</p>
</div>
""", unsafe_allow_html=True)
