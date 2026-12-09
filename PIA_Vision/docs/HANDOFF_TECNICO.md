New-Item -ItemType Directory -Force .\\docs | Out-Null



@'

\# PIA Vision — Documento de transferencia técnica



\*\*Proyecto:\*\* PIA Vision  

\*\*Tecnología principal:\*\* Python, PySide6, OpenCV, Ultralytics YOLO  

\*\*Estado:\*\* Desarrollo activo  

\*\*Última actualización:\*\* 9 de diciembre de 2026



\---



\## 1. Objetivo del proyecto



PIA Vision es una aplicación de visión artificial que utiliza una cámara para identificar:



\- Rejas.

\- Botellas.



Su objetivo funcional es detectar las rejas presentes en una plataforma, identificar las botellas que se encuentran dentro de cada una y generar un conteo actual por reja.



El resultado esperado del conteo es:



```json

{

&#x20; "rejas": \[

&#x20;   {"id": 1, "botellas": 7},

&#x20;   {"id": 2, "botellas": 5}

&#x20; ],

&#x20; "total\_rejas": 2,

&#x20; "total\_botellas": 12

}

