# README - Datos de Análisis de Input (Supermercado)

Este directorio contiene los conjuntos de datos recolectados sobre el funcionamiento del supermercado. Estos archivos están preparados exclusivamente para que resuelvas el **Análisis de Input**, identifiques las distribuciones de probabilidad que mejor representan el comportamiento de las variables y valides si corresponden a las estimadas en el proyecto.

A continuación, se detalla el contenido de los archivos CSV y las unidades de medida correspondientes para cada variable.

---

## 1. Registros de Llegadas de Clientes (Proceso de Poisson)

Estos archivos contienen el registro temporal de la llegada de los clientes al sistema. 
**Nota importante:** Los datos de llegadas representan un periodo de observación continuo de **70 días (antes eran 30 días)**.

* **Archivos:** * `registro_llegadas_normales.csv`
    * `registro_llegadas_preferentes.csv`
* **Columnas:** `Dia` (Día de la observación) y `Minuto_Llegada`.
* **Unidades:** **Minutos del día** (tiempo absoluto desde las 00:00. Por ejemplo, el minuto 540 equivale a las 09:00, horario de apertura).

---

## 2. Variables Operativas del Sistema

Los siguientes archivos contienen las observaciones individuales para cada uno de los procesos del supermercado, divididos por sector o tipo de caja. 

* **Ítems comprados por sector (X_s)**
    * Archivos: `Items_sector_almacen.csv`, `Items_sector_veldureria.csv`, `Items_sector_refrigerados.csv`, `Items_sector_panaderia.csv`
    * Unidades: **Cantidad** (Número entero de ítems)

* **Tiempo de permanencia en el sector (T_s)**
    * Archivos: `Tiempos_permanencia_almacen.csv`, `Tiempos_permanencia_veldureria.csv`, `Tiempos_permanencia_refrigerados.csv`, `Tiempos_permanencia_panaderia.csv`
    * Unidades: **Minutos**

* **Tiempo de escaneo por ítem en caja (W_k)**
    * Archivos: `Tiempos_escaneo_por_producto_C_normal.csv`, `Tiempos_escaneo_por_producto_C_prioritario.csv`
    * Unidades: **Segundos**

* **Tiempo de balanza por ítem (V)**
    * Archivos: `Tiempos_balanza_por_producto.csv` (Contiene Verdulería y Panadería)
    * Unidades: **Minutos**

* **Tiempo fijo de pago (Y_k)**
    * Archivos: `Tiempos_pago_cliente_C_normal.csv`, `Tiempos_pago_cliente_C_prioritario.csv`
    * Unidades: **Segundos**

* **Tiempo de trabajo de reposición en sala (H_s)**
    * Archivos: `Tiempos_reponer_en_almacen.csv`, `Tiempos_reponer_en_veldureria.csv`, `Tiempos_reponer_en_refrigerados.csv`, `Tiempos_reponer_en_panaderia.csv`
    * Unidades: **Minutos**

* **Utilidad por producto (U_s)**
    * Archivos: `Utilidades_productos_almacen.csv`, `Utilidades_productos_veldureria.csv`, `Utilidades_productos_refrigerados.csv`, `Utilidades_productos_panaderia.csv`
    * Unidades: **Pesos** (Valor monetario)

* **Cantidad de productos a reponer (Q)**
    * Archivos: `Cantidad_productos_reponer.csv` (Agrupa todos los sectores)
    * Unidades: **Cantidad** (Número de productos)