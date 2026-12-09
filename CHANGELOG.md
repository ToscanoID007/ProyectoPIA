# Registro de cambios

## 2026-12-08
- Inventario inicial de la aplicacion PIA Vision.
- Documentacion de la arquitectura existente.
- Registro de dependencias y separacion de entornos CPU/CUDA.
- Registro de decisiones sobre QThread y delimitacion poligonal.
- Inicio de la documentacion tecnica versionada.

- Implementacion de ByteTrack con configuracion personalizada.
- Integracion del seguimiento persistente en el motor de deteccion.
- Prueba funcional de seguimiento junto con el filtro ROI.
- Actualizacion del ADR-003 y registro del ADR-004.
- Calibracion fina del seguimiento pendiente con el nuevo modelo BBX.

## [Unreleased]

### Added
- Exportacion del conteo actual de rejas y botellas a JSON.
- Actualizacion periodica del archivo de resultados cada 0.5 segundos.

### Tests
- Prueba aislada de generacion JSON aprobada con dos rejas y 12 botellas.
- Pendiente validar el resultado con la camara y el modelo real.
