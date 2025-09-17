# 🧠 Simulador de Perceptrón Unicapa

Implementación completa de un perceptrón unicapa con interfaz web interactiva y visualización en tiempo real.

## 📋 Características

- **Interfaz Web Completa**: Desarrollada con Streamlit
- **Entrenamiento en Tiempo Real**: Visualización de la evolución del error
- **Múltiples Modos**: Entrenamiento rápido, lento y paso a paso
- **Normalización de Datos**: MinMax, Estandarización o sin normalización
- **Guardado/Carga**: Pesos y umbrales en formato CSV
- **Simulación**: Predicción con nuevos patrones
- **Reportes Automáticos**: Análisis completo con descargas

## 🚀 Instalación y Ejecución

### 1. Instalar Dependencias

\`\`\`bash
pip install -r requirements.txt
\`\`\`

### 2. Ejecutar la Aplicación

\`\`\`bash
streamlit run app.py
\`\`\`

### 3. Abrir en el Navegador

La aplicación se abrirá automáticamente en `http://localhost:8501`

## 📊 Uso de la Aplicación

### Paso 1: Cargar Dataset

1. **Opción A**: Usar el dataset de ejemplo incluido
   - Clic en "📋 Cargar Dataset de Ejemplo"

2. **Opción B**: Subir archivo CSV propio
   - Usar el botón "Subir archivo CSV"
   - Formato requerido: columnas de entrada (X1, X2, ...) y salidas (Yd1, Yd2, ...)

### Paso 2: Configurar Variables

1. Seleccionar **columnas de entrada** (E)
2. Seleccionar **columnas de salidas deseadas** (S)
3. Elegir método de **normalización** si es necesario

### Paso 3: Ajustar Hiperparámetros

- **Tasa de Aprendizaje (α)**: 0.01 - 1.0 (recomendado: 0.5)
- **Épocas Máximas**: Número máximo de iteraciones
- **Error Máximo Permitido (EMP)**: Criterio de convergencia
- **Modo de Entrenamiento**: Rápido, Lento o Paso a Paso

### Paso 4: Entrenar el Perceptrón

1. Clic en "▶️ Iniciar" para comenzar el entrenamiento
2. Observar la evolución en tiempo real:
   - Gráfica de error vs época
   - Actualización de pesos y umbrales
   - Log de eventos

### Paso 5: Simular con Nuevos Datos

1. Ir a la pestaña "🔮 Simulación"
2. **Opción A**: Ingresar patrón manual
3. **Opción B**: Cargar archivo CSV con patrones de prueba

### Paso 6: Generar Reportes

1. Ir a la pestaña "📋 Reportes"
2. Revisar el análisis automático
3. Descargar archivos (CSV, TXT, PNG)

## 🧪 Casos de Prueba

### Caso 1: Carga de Dataset
\`\`\`bash
1. Ejecutar: streamlit run app.py
2. Clic en "📋 Cargar Dataset de Ejemplo"
3. Verificar: Tabla con 4 filas, 5 columnas
\`\`\`

### Caso 2: Entrenamiento Lento
\`\`\`bash
1. Cargar dataset de ejemplo
2. Seleccionar modo "Lento" con delay 500ms
3. Clic "▶️ Iniciar"
4. Verificar: Gráfica se actualiza cada 500ms
\`\`\`

### Caso 3: Guardar y Recargar Pesos
\`\`\`bash
1. Completar un entrenamiento
2. Clic "💾 Guardar"
3. Verificar archivos en carpeta checkpoints/
4. Cargar archivos usando "📂 Cargar Pesos/Umbrales"
\`\`\`

### Caso 4: Simulación con Patrones Nuevos
\`\`\`bash
1. Entrenar perceptrón
2. Ir a pestaña "🔮 Simulación"
3. Ingresar valores manualmente
4. Clic "🔍 Predecir"
5. Verificar salidas YR1, YR2
\`\`\`

### Caso 5: Generar Reporte
\`\`\`bash
1. Completar entrenamiento
2. Ir a pestaña "📋 Reportes"
3. Verificar métricas y análisis
4. Descargar archivos CSV y TXT
\`\`\`

## 📁 Estructura del Proyecto

\`\`\`
perceptron-app/
├── app.py                 # Aplicación principal Streamlit
├── perceptron.py          # Clase del perceptrón
├── utils.py               # Utilidades y visualización
├── requirements.txt       # Dependencias
├── README.md             # Este archivo
├── ejemplo_dataset.csv   # Dataset de ejemplo
├── ejemplo_pesos.csv     # Ejemplo de pesos
├── ejemplo_umbrales.csv  # Ejemplo de umbrales
└── checkpoints/          # Carpeta para guardado automático
\`\`\`

## 🔧 Algoritmo Implementado

### Regla Delta (Corrección de Error)

**Actualización de Pesos:**
\`\`\`
W_ji^(k+1) = W_ji^k + α * EL_i * X_j
\`\`\`

**Actualización de Umbrales:**
\`\`\`
U_i^(k+1) = U_i^k + α * EL_i * X_0  (donde X_0 = 1)
\`\`\`

**Función de Activación:**
\`\`\`
Si (S_i - U_i) >= 0 → YR_i = 1
Si (S_i - U_i) < 0  → YR_i = 0
\`\`\`

**Error Lineal:**
\`\`\`
EL_i = Yd_i - YR_i
\`\`\`

**Error del Patrón:**
\`\`\`
Ep = Σ|EL_i| / N_salidas
\`\`\`

**Error RMS:**
\`\`\`
E_RMS = Σ(Ep) / N_patrones
\`\`\`

## 📈 Características Técnicas

- **Tipos de Datos Soportados**: Binarios (0/1), Bipolares (-1/1), Reales
- **Normalización**: MinMax (0-1), Estandarización (Z-score), Sin normalización
- **Entrenamiento**: Online (patrón por patrón) con barajado automático
- **Visualización**: Matplotlib con actualización en tiempo real
- **Guardado**: CSV con timestamps automáticos
- **Métricas**: Accuracy, Matriz de Confusión, Precision/Recall

## ⚠️ Limitaciones

- **Problemas Linealmente Separables**: El perceptrón solo puede resolver problemas linealmente separables
- **Función de Activación**: Solo función escalón (no sigmoide u otras)
- **Arquitectura**: Solo perceptrón unicapa (no multicapa)

## 🐛 Solución de Problemas

### Error: "No convergence"
- **Causa**: Problema no linealmente separable o tasa de aprendizaje muy alta
- **Solución**: Reducir α o verificar los datos

### Error: "File not found"
- **Causa**: Archivo CSV mal formateado
- **Solución**: Verificar formato y nombres de columnas

### Gráfica no se actualiza
- **Causa**: Modo rápido seleccionado
- **Solución**: Cambiar a modo "Lento" con delay > 100ms

## 📞 Soporte

Para reportar problemas o sugerencias:
1. Verificar que todos los requisitos estén instalados
2. Revisar el formato del dataset
3. Consultar los casos de prueba incluidos

## 📄 Licencia

Proyecto educativo - Libre uso para fines académicos

---

**Desarrollado con ❤️ usando Streamlit, NumPy y Matplotlib**
