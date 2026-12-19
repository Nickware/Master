# Mejoras propuestas para el caso OpenFOAM

Este documento describe la evolución necesaria para convertir el prototipo
actual en una simulación física completa y reproducible.

El estado actual es deliberadamente simple: el solver crea el campo `U` en
memoria, asigna un perfil parabólico, escribe el campo y exporta las posiciones
de las celdas a un CSV. Todavía no resuelve las ecuaciones de momento y
continuidad.

## Estado actual

- La malla es rectangular: `1 x 0.1 x 0.1 m`.
- `parabolicFoam.C` crea `U` sin leerlo de `0/`.
- La velocidad se asigna directamente mediante una ecuación parabólica.
- El caso no contiene un campo `p` inicializado.
- `controlDict` ejecuta una sola iteración sin resolver presión o velocidad.
- El programa exporta el CSV desde el directorio del caso.
- No se registran residuos ni funciones de postprocesado.

## 1. Configurar condiciones de contorno reales en `0/U`

El primer paso es dejar de crear `U` únicamente en memoria y definirlo como
campo legible desde `0/U`.

Debe crearse `C++/parabolicChannel/0/U` con:

- una condición `fixedValue` o `uniformFixedValue` para el perfil de entrada;
- `zeroGradient` en la salida;
- `noSlip` o `fixedValue` igual a cero en las paredes superior e inferior;
- `empty` en las caras frontal y posterior;
- una condición coherente en el campo inicial interno.

Ejemplo conceptual de entrada:

```cpp
inlet
{
    type            fixedValue;
    value           uniform (1 0 0);
}

bottom
{
    type            noSlip;
}

top
{
    type            noSlip;
}

outlet
{
    type            zeroGradient;
}

frontAndBack
{
    type            empty;
}
```

Para la entrada parabólica pueden utilizarse `codedFixedValue` o una expresión
`codedValue`. Si se requiere mayor compatibilidad con OpenFOAM v2012, conviene
comprobar primero qué sintaxis admite la versión instalada.

El campo interno puede inicializarse con:

```cpp
internalField   uniform (1 0 0);
```

Los límites deben verificarse después de ejecutar `checkMesh` y antes de
resolver el flujo.

## 2. Sustituir el campo creado directamente por una ecuación

Actualmente el programa contiene una asignación manual en `parabolicFoam.C`:

```cpp
U[celli].x() = 1.0 - sqr((y - h/2)/(h/2));
```

El siguiente paso es separar este valor del binario del solver y configurarlo
mediante el sistema OpenFOAM.

Las opciones son:

### Condición de contorno programada

Crear una condición de entrada con `codedFixedValue` o `expressionFixedValue`
calcula el perfil desde la coordenada `y`.

Ventajas:

- la configuración queda en `0/U`;
- el perfil puede cambiar sin recompilar el solver;
- el archivo C++ conserva la lógica numérica del programa.

### Archivo de función

Agregar una función a `system/controlDict` para calcular o procesar el campo,
por ejemplo una función personalizada o una función estándar de OpenFOAM.

Ventajas:

- separación entre solver y postprocesado;
- mayor reproducibilidad;
- configuración visible en `system/`.

### Campo definido por ecuación

Para una implementación avanzada puede utilizarse `coded` o una expresión
definida durante la ejecución. La expresión debe incluir:

- el valor máximo de velocidad;
- la altura del canal;
- el centro geométrico del perfil;
- protección ante valores fuera del dominio.

La ecuación objetivo debe mantenerse en esta forma:

$$
U_x(y) = U_{max}\left[1 - \left(\frac{y-h/2}{h/2}\right)^2\right].
$$

Para el caso actual, `h = 0.1 m` y `U_max = 1 m/s`.

No mezclar esta ecuación con la geometría del dominio: el canal sigue siendo
rectangular y la parábola describe la distribución de velocidad.

## 3. Añadir presión y resolver el flujo físicamente

La simulación completa requiere un campo de presión `p`, propiedades del fluido
y ecuaciones físicas.

### Campos necesarios

Crear:

- `0/U`: campo de velocidad;
- `0/p`: campo de presión;
- `constant/transportProperties`: viscosidad cinemática;
- `system/fvSchemes`: esquemas de discretización;
- `system/fvSolution`: métodos de solución y tolerancias.

Ejemplo conceptual de `constant/transportProperties`:

```cpp
nu              1e-5;
```

Ejemplo conceptual de `0/p`:

```cpp
internalField   uniform 0;

boundaryField
{
    inlet
    {
        type            zeroGradient;
    }

    outlet
    {
        type            fixedValue;
        value           uniform 0;
    }

    bottom
    {
        type            zeroGradient;
    }

    top
    {
        type            zeroGradient;
    }

    frontAndBack
    {
        type            empty;
    }
}
```

Las condiciones anteriores son una base inicial y deben ajustarse al modelo
físico seleccionado.

### Modelo de resolución

Dependiendo del objetivo, puede utilizarse:

- `icoFoam` para flujo laminar transitorio;
- `simpleFoam` para flujo estacionario;
- un solver personalizado basado en el modelo existente;
- `pimpleFoam` para simulaciones transitorias con acoplamiento presión-velocidad.

Para un flujo estacionario inicial, `simpleFoam` es el modelo más directo.
Después se puede comparar el perfil obtenido con el perfil teórico. Para
resolverlo mediante un solver personalizado, `parabolicFoam.C` debe incluir:

- creación o lectura de `U` y `p`;
- derivación y divergencia del momento;
- ecuación de presión o corrección;
- iteración SIMPLE o PISO/PIMPLE;
- criterios de convergencia;
- escritura controlada por `controlDict`.

El perfil debe surgir de la solución o de una condición de entrada, no
asignarse manualmente a todas las celdas después de crear el campo.

## 4. Registrar errores, convergencia y postprocesado

El caso actual no genera residuos ni archivos de análisis cuando no se usa
`Allrun` con funciones adicionales.

### Registro de errores

`Allrun` debe validar cada etapa y detenerse ante fallos:

```sh
runApplication blockMesh
runApplication checkMesh
runApplication parabolicFoam
```

También debe comprobar que existen los archivos esperados:

```sh
if [ ! -f octaveData/velocityData.csv ]; then
    echo "ERROR: velocityData.csv no fue generado"
    exit 1
fi
```

Los registros deben conservarse como:

- `log.blockMesh`;
- `log.checkMesh`;
- `log.parabolicFoam`;
- `log.postProcess` si se agrega postprocesado.

### Residuales y convergencia

Agregar opciones para registrar:

- residual inicial y final de `Ux`;
- residual inicial y final de `Uy`;
- residual de `Uz` si aplica;
- residual de presión;
- número de iteraciones;
- continuidad y balance de flujo.

Para `controlDict` puede utilizarse:

```cpp
libs
(
    "libutilityFunctionObjects.so"
);

functions
{
    residuals
    {
        type            residuals;
        libs            ("libutilityFunctionObjects.so");
        field           (U p);
        executeControl  timeStep;
        executeInterval 1;
        writeControl    timeStep;
        writeInterval   1;
    }
}
```

Los nombres exactos de las bibliotecas y funciones dependen de la distribución
de OpenFOAM. Deben verificarse con la instalación seleccionada.

### Postprocesado

El caso debe exportar al menos:

- perfil de `Ux(y)`;
- velocidad promedio;
- caudal de entrada y salida;
- presión a lo largo del canal;
- residuos;
- calidad de malla;
- imágenes 2D y 3D;
- CSV de resultados.

Puede reutilizarse el código actual para exportar datos de las celdas, pero el
CSV debería incluir metadatos o identificadores consistentes si se amplía el
modelo.

Ejemplo de columna adicional:

```text
x,y,z,Ux,Uy,Uz,p
```

## Orden recomendado de implementación

1. Crear `0/U` con condiciones de contorno reales.
2. Crear `0/p` y las propiedades de transporte.
3. Sustituir la asignación manual por una condición o expresión configurable.
4. Resolver el flujo con `simpleFoam` o modificar `parabolicFoam.C`.
5. Agregar residuos y criterios de convergencia.
6. Agregar postprocesado y exportación CSV.
7. Comparar el campo calculado contra la solución parabólica.
8. Actualizar los README con rutas y archivos generados realmente.

## Criterios de aceptación

La mejora se considera implementada cuando:

- existe `0/U` y la velocidad no se asigna a todas las celdas manualmente;
- las paredes, entrada y salida tienen condiciones de contorno justificadas;
- existe `0/p` o el solver incluye su campo de presión;
- el flujo usa ecuaciones de momento y continuidad;
- el perfil no se fuerza artificialmente después de calcular el flujo;
- aparecen registros de residuos y convergencia;
- el CSV incluye los campos necesarios para el análisis;
- el script de Octave usa datos reales obtenidos de la solución;
- `checkMesh` y la ejecución automática terminan sin errores.

## Relación con los documentos existentes

- [`validacion_openfoam.md`](validacion_openfoam.md) describe cómo preparar el
  contenedor y validar el estado actual.
- Este documento define el trabajo necesario para ampliar el caso.
- [`readme.md`](../readme.md) describe la ejecución y las limitaciones vigentes.
