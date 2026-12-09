# ADR-001: Separacion de entornos de entrenamiento y aplicacion

- Estado: Aceptada
- Contexto: el entrenamiento requiere aceleracion GPU, mientras que la aplicacion debe poder ejecutarse en equipos Windows sin GPU NVIDIA.
- Decision: mantener un entorno principal con PyTorch CUDA y otro entorno independiente con PyTorch CPU para PIA Vision.
- Consecuencia: las dependencias y versiones deben documentarse por separado y probarse en ambos entornos.

# ADR-002: Ejecucion de captura e inferencia en hilo separado

- Estado: Implementada
- Contexto: la captura y la inferencia pueden consumir tiempo y bloquear la interfaz grafica.
- Decision: ejecutar el ciclo de camara en una clase QThread y comunicar los fotogramas mediante Signal.
- Consecuencia: la interfaz puede actualizarse mientras se procesan los fotogramas.

# ADR-003: Delimitacion poligonal de la plataforma

- Estado: Pendiente de implementacion
- Contexto: la plataforma puede tener una forma que no se representa adecuadamente mediante un rectangulo.
- Decision propuesta: permitir configurar una region de interes mediante un poligono editable.
- Requisitos: mover vertices, guardar coordenadas, recuperar el area y filtrar detecciones.
- Validacion pendiente: pruebas con distintas posiciones y perspectivas de la camara.


# ADR-004: Seguimiento de objetos mediante ByteTrack

- Estado: Implementada; calibracion pendiente.
- Contexto: una misma botella o reja puede aparecer en multiples fotogramas.
  Contar cada deteccion por separado produciria duplicados.
- Decision: integrar ByteTrack mediante `model.track()` de Ultralytics,
  utilizando `persist=True` y una configuracion YAML personalizada.
- Justificacion: permite asociar detecciones entre fotogramas y conservar
  identificadores temporales de los objetos.
- Configuracion inicial: `track_buffer=90`, `track_low_thresh=0.05` y
  `match_thresh=0.90`, entre otros parametros definidos en
  `app/trackers/bytetrack_pia.yaml`.
- Validacion: prueba funcional con el modelo de segmentacion; se comprobo
  el seguimiento y su funcionamiento junto con el filtro ROI.
- Pendiente: calibrar tolerancias con el nuevo modelo BBX y evaluar
  intercambios de identidad entre objetos cercanos.

# ADR-005: Exportacion del conteo actual

- Estado: Implementada; validacion con camara pendiente.
- Contexto: se requiere comunicar el conteo de rejas y botellas a otros sistemas.
- Decision: generar `output/current_count.json` y sobrescribir su contenido
  periodicamente con el estado actual.
- Estructura: lista de rejas con identificador consecutivo y cantidad de
  botellas asignadas, mas los totales generales.
- Frecuencia: 0.5 segundos.
- Validacion: prueba aislada con dos rejas y 12 botellas, resultado correcto.
- Limitacion: los identificadores consecutivos son etiquetas de reporte,
  no identificadores persistentes de las rejas.
