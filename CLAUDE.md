# CLAUDE.md — Instrucciones para Claude Code

## 1. Tu responsabilidad

Eres colaborador técnico del proyecto PIA, un sistema de visión por computadora para detectar rejas y botellas.

Debes comprender el proyecto antes de modificarlo.

## 2. Objetivo del proyecto

Desarrollar un sistema que:
- Detecte rejas y botellas.
- Siga los objetos detectados.
- Asocie botellas con cada reja.
- Cuente las botellas correspondientes a cada reja.
- Genere resultados en formato JSON.

## 3. Componentes

### PIA Vision
Aplicación de escritorio Windows.
Tecnologías:
- Python 3.12
- PySide6
- OpenCV
- PyTorch
- Ultralytics
- YOLO
- ByteTrack

Funciones desarrolladas:
- Cámara en tiempo real.
- Selector de modelos .pt.
- Inferencia.
- Seguimiento de objetos.
- Asociación botella-reja.
- Editor de región de interés (ROI).
- Estabilización.
- Exportación JSON.

Consulta PIA_Vision/docs/HANDOFF_TECNICO.md.

### Entrenamiento
Se encuentra en training/.
Incluye scripts, configuraciones y notebooks de YOLO26.
Existen experimentos de detección BBX y segmentación.

No mezcles ambos enfoques sin autorización.

## 4. Reglas obligatorias

- Inspecciona el código antes de modificarlo.
- No inventes funciones ni resultados.
- No elimines funcionalidades sin autorización.
- No reemplaces archivos completos si basta un cambio puntual.
- No modifiques entrenamientos activos.
- No ejecutes entrenamientos largos sin autorización.
- No sobrescribas modelos ni datasets.
- No subas archivos privados a GitHub.
- No solicites contraseñas, tokens ni claves API.
- No hagas push sin autorización.

## 5. Modelos y datasets

Los modelos .pt, datasets, videos y resultados privados no están incluidos en GitHub.

Consulta docs/PAQUETE_PRIVADO.md.

Solicita únicamente los archivos necesarios para cada tarea y explica para qué los necesitas.

Los modelos deben evaluarse mediante herramientas locales como Python y Ultralytics. No afirmes que ejecutaste un modelo si no lo hiciste.

## 6. Git y colaboración

- main debe permanecer estable.
- Crea una rama por tarea.
- Usa nombres descriptivos.
- Realiza commits pequeños.
- Revisa git diff antes de integrar cambios.
- Ejecuta pruebas antes de considerar terminado un cambio.
- No descartes cambios de otros colaboradores.

## 7. Pruebas

Las pruebas de asociación se encuentran en PIA_Vision/tests/.

Distingue entre:
- Pruebas automatizadas.
- Pruebas manuales.
- Pruebas con cámara real.

No declares una prueba exitosa si no fue ejecutada.

## 8. Comunicación

El usuario prefiere español, explicaciones directas y comandos PowerShell listos para copiar.

Cuando solicites información:
1. Indica el archivo que necesitas.
2. Explica para qué.
3. Indica cómo compartirlo de forma privada.

## 9. Primera tarea obligatoria

NO MODIFIQUES CÓDIGO TODAVÍA.

Primero realiza una auditoría del repositorio y entrega:

1. Arquitectura de PIA Vision.
2. Flujo de entrenamiento YOLO26.
3. Estado de las pruebas.
4. Funciones implementadas y pendientes.
5. Inconsistencias encontradas.
6. Archivos privados que necesitas.
7. Plan de trabajo priorizado.

Espera autorización antes de modificar archivos.
