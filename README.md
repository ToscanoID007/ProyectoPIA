# Proyecto PIA — Visión por computadora

Sistema de inteligencia artificial para detectar rejas y botellas mediante YOLO26.

## Objetivo
- Detectar rejas y botellas.
- Seguir objetos mediante tracking.
- Asociar botellas con sus respectivas rejas.
- Generar conteos actuales en JSON.

## Componentes

### PIA Vision
Aplicación de escritorio para Windows desarrollada con Python, PySide6, OpenCV y Ultralytics.

Consulta: PIA_Vision/docs/HANDOFF_TECNICO.md

### Entrenamiento
La carpeta training contiene scripts, configuraciones y notebooks para entrenar y evaluar modelos YOLO26.

## Comenzar

Clonar el proyecto:

    git clone https://github.com/ToscanoID007/ProyectoPIA.git

Entrar al repositorio:

    cd ProyectoPIA

Abrir Claude Code:

    claude

Antes de modificar código, Claude debe leer CLAUDE.md.

## Recursos privados

Los datasets, modelos .pt y resultados de entrenamiento no están incluidos. Consulta docs/PAQUETE_PRIVADO.md.

## Colaboración
- Trabajar mediante ramas.
- No modificar main directamente.
- Ejecutar pruebas.
- No subir modelos ni datasets.
- No publicar credenciales.
