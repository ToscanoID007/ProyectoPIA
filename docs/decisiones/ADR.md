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
