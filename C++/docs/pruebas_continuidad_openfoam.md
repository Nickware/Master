# Pruebas de continuidad y validación numérica

Esta guía propone las comprobaciones que deben permanecer en el repositorio
para detectar cambios accidentales en la malla, el solver y el perfil de
velocidad.

Estas pruebas complementan la validación manual descrita en
[validacion_openfoam.md](validacion_openfoam.md) y la evolución del caso descrita
en [mejoras_openfoam.md](mejoras_openfoam.md).

## Objetivos

La prueba de continuidad debe confirmar que:

- una ejecución limpia puede preparar el caso nuevamente;
- `blockMesh` crea una malla válida;
- `checkMesh` satisface criterios aceptables;
- `parabolicFoam` exporta datos numéricos;
- el perfil `Ux(y)` coincide con la ecuación parabólica dentro de una tolerancia;
- los resultados reproducibles no quedan ocultos por ejecuciones anteriores.

## 1. Crear `Allclean`

Debe añadirse `C++/parabolicChannel/Allclean` para eliminar solamente archivos
generados y conservar los archivos de configuración del caso.

El script debe eliminar:

- `constant/polyMesh`;
- los directorios temporales de tiempo, incluido `0/` cuando haya sido generado;
- `octaveData/`;
- `log.*`;
- posibles archivos de postprocesado generados;
- cachés o resultados temporales locales.

Ejemplo inicial:

```sh
#!/bin/sh

cd ${0%/*} || exit 1

rm -rf constant/polyMesh
rm -rf [1-9]*
rm -rf 0 octaveData
rm -rf postProcessing
rm -f log.*

#------------------------------------------------------------------------------
```

Para este proyecto, `rm -rf [1-9]*` puede eliminar directorios de tiempo reales.
Debe revisarse antes de usarlo si el caso incorpora otros directorios de
resultado. Una limpieza más explícita puede ser preferible:

```sh
rm -rf constant/polyMesh
rm -rf 0 octaveData postProcessing
rm -f log.blockMesh log.checkMesh log.parabolicFoam log.postProcess
```

Este último enfoque es conservador y solo elimina archivos conocidos.

El script debe ser ejecutable:

```bash
chmod +x C++/parabolicChannel/Allclean
```

Después puede integrarse en `C++/parabolicChannel/Makefile`:

```make
.PHONY: all run clean

all:
	$(MAKE) -C .. solver

run: all
	./Allrun

clean:
	./Allclean
	$(MAKE) -C .. clean
```

El objetivo `clean` debe incluir dos niveles:

- limpiar el caso generado mediante `Allclean`;
- limpiar el ejecutable mediante el `Makefile` raíz.

Desde la raíz del repositorio:

```bash
make -C C++/parabolicChannel clean
make -C C++ clean
```

## 2. Registrar criterios aceptables de `checkMesh`

`checkMesh` presenta métricas que dependen de la geometría, la versión de
OpenFOAM y la construcción de la malla.

Los criterios iniciales pueden documentarse como valores objetivo, no como
supuestos universales:

| Métrica | Criterio inicial | Motivo |
|---|---:|---|
| Mesh validity | `Mesh OK` | La estructura básica de caras y celdas es válida. |
| Celdas abiertas | `0` | No debe existir una interfaz accidentalmente abierta. |
| Celdas invertidas | `0` | Las normales y el volumen deben ser válidos. |
| Aspect ratio máximo | $< 20$ | Límite inicial para una malla rectangular. |
| Non-orthogonality máxima | $< 70^\circ$ | Umbral conservador para el prototipo. |
| Skewness máxima | $< 4$ | Umbral inicial, no una garantía física. |

Los límites anteriores deben tomarse como criterios de revisión inicial. Si
OpenFOAM informa diferentes unidades o textos de resumen, el criterio debe
extraerse del significado geométrico y no de una cadena exacta.

### Validación automática con una salida conservadora

Puede añadirse una comprobación al final de `Allrun`:

```sh
checkMesh > log.checkMesh

if ! grep -q "Mesh OK" log.checkMesh; then
    echo "ERROR: la malla no supero checkMesh"
    exit 1
fi
```

No todos los informes de `checkMesh` usan el mismo texto en todas las
versiones de OpenFOAM. Una prueba robusta debería extraer métricas o verificar
el código de salida real del comando:

```sh
if ! runApplication checkMesh; then
    echo "ERROR: checkMesh termino con un fallo"
    exit 1
fi
```

El criterio numérico puede mantenerse en una tabla o script independiente si
`checkMesh` produce variaciones entre versiones.

## 3. Validar el perfil frente a la ecuación parabólica

El campo generado por el solver debe compararse con:

$$
U_x(y) = U_{max}\left[1 - \left(\frac{y-h/2}{h/2}\right)^2\right].
$$

Para el caso actual:

- $U_{max} = 1\ \mathrm{m/s}$;
- $h = 0.1\ \mathrm{m}$;
- $y \in [0, 0.1]\ \mathrm{m}$;
- $U_y = 0$;
- $U_z = 0$.

El CSV tiene las columnas:

```text
x,y,z,Ux,Uy,Uz
```

### Error absoluto

Para cada fila se calcula:

$$
E_i = \left|U_{x,i} - U_{x,teorico}(y_i)\right|.
$$

El criterio inicial puede expresarse como:

$$
E_{max} \leq \epsilon
$$

con una tolerancia numérica inicial:

```text
epsilon = 1e-6
```

También conviene registrar:

- error absoluto máximo;
- error medio absoluto;
- norma cuadrática de los errores;
- número de filas fuera de tolerancia;
- valor máximo y mínimo de `Ux`.

Para datos generados por el mismo método matemático, una tolerancia de
`1e-6` puede ser adecuada. Si se utiliza una solución física posterior, esta
prueba debe cambiarse a una comparación entre la solución calculada y una
solución analítica o a una prueba de convergencia de malla.

### Comprobación con `awk`

Una primera validación sin agregar paquetes puede ejecutarse con `awk`:

```bash
awk -F, -v h=0.1 -v umax=1 -v tol=1e-6 '
NR == 1 { next }
{
    y = $2
    u = $4
    theoretical = umax * (1 - (((y - h/2)/(h/2))^2))
    error = u - theoretical
    if (error < 0) error = -error

    if (error > maxError) maxError = error
    sumError += error
    count++

    if (error > tol) outOfTolerance++
}
END {
    meanError = count ? sumError/count : 0
    printf "filas=%d error_max=%.12e error_medio=%.12e fuera_tol=%d\n",
           count, maxError, meanError, outOfTolerance

    exit(outOfTolerance > 0)
}
' C++/parabolicChannel/octaveData/velocityData.csv
```

El patrón anterior es útil para la ejecución manual. Una prueba automatizada
debe conservar una salida legible y un código de salida distinto de cero
cuando falle.

### Comprobación más rigurosa con Octave

La comparación puede implementarse en Octave o MATLAB para reutilizar el flujo
de análisis:

```matlab
data = dlmread('octaveData/velocityData.csv', ',', 1, 0);

y = data(:, 2);
Ux = data(:, 4);

h = 0.1;
Ux_teorico = 1 - ((y - h/2)/(h/2)).^2;

error_absoluto = abs(Ux - Ux_teorico);
error_maximo = max(error_absoluto);
error_medio = mean(error_absoluto);
tolerancia = 1e-6;

if error_maximo > tolerancia
    error('El perfil excede la tolerancia numerica');
end

fprintf('Error máximo: %.12e\n', error_maximo);
fprintf('Error medio: %.12e\n', error_medio);
```

Esta prueba debe ejecutarse contra `octaveData/velocityData.csv` generado por
la ejecución real. No debe utilizar un arreglo creado a mano con valores
arbitrarios.

## 4. Secuencia de prueba continua

Una vez existan `Allclean`, `Allrun` y la prueba numérica, la secuencia puede
ser:

```bash
cd C++/parabolicChannel

./Allclean
./Allrun

if [ $? -ne 0 ]; then
    echo "ERROR: la simulacion fallo"
    exit 1
fi

cd ../..
awk -F, -v h=0.1 -v umax=1 -v tol=1e-6 '
NR > 1 {
    y = $2
    u = $4
    theoretical = umax * (1 - (((y-h/2)/(h/2))^2))
    error = u-theoretical
    if (error < 0) error = -error
    if (error > maxError) maxError = error
    if (error > tol) outOfTolerance++
}
END {
    print "error_max=", maxError
    print "fuera_tol=", outOfTolerance
    exit(outOfTolerance > 0)
}
' C++/parabolicChannel/octaveData/velocityData.csv
```

El nombre `Allclean` puede integrarse luego en el `Makefile` y en una prueba
central que compile, limpie, ejecute y compare.

## 5. Procedimiento manual pendiente

Las siguientes verificaciones deben ser ejecutadas por el usuario. No deben
automatizarse ni sustituirse por suposiciones documentales hasta que exista
una salida real que pueda revisarse.

### 5.1 Revisar la sangría del README

1. Abrir [`../readme.md`](../readme.md).
2. Ir a la sección `Archivos principales`.
3. Comprobar que cada elemento terminado contiene su descripción alineada con
   dos espacios adicionales y que no comienza una nueva viñeta en medio de una
   descripción.
4. Revisar la representación final en el visor de Markdown.
5. Marcar este punto como completado solamente si todas las descripciones se
   muestran como texto continuo dentro del elemento correspondiente.

Ejemplo de formato esperado:

```markdown
- `parabolicFoam.C`: crea el campo `U`, asigna el perfil parabólico y exporta
  las velocidades de las celdas.
```

### 5.2 Confirmar la versión de OpenFOAM

1. Ejecutar manualmente:

   ```bash
   source /ruta/a/OpenFOAM-v2012/etc/bashrc
   command -v wmake
   command -v blockMesh
   command -v checkMesh
   echo "$WM_PROJECT_DIR"
   ```

2. Confirmar que `wmake`, `blockMesh` y `checkMesh` pertenecen a OpenFOAM
   v2012.
3. Revisar los README y aceptar únicamente esta declaración:

   ```text
   El proyecto fue construido para OpenFOAM v2012.
   Otras versiones no han sido verificadas.
   ```

4. Ejecutar una búsqueda manual de referencias inconsistentes:

   ```bash
   grep -RIn "OpenFOAM 10\|OpenFOAM 10 o superior" README.md C++/docs C++/readme.md
   ```

   Si el resultado no está vacío, sustituir las referencias por la declaración
   anterior. Si la búsqueda no devuelve coincidencias, puede continuar.

### 5.3 Ejecutar Octave con datos reales

1. Instalar Octave solamente si no está disponible:

   ```bash
   sudo apt update
   sudo apt install -y octave
   ```

2. Compilar y ejecutar primero el caso OpenFOAM:

   ```bash
   make -C C++ all
   make -C C++ run
   ```

3. Comprobar que existe el CSV real:

   ```bash
   test -s C++/parabolicChannel/octaveData/velocityData.csv
   head -5 C++/parabolicChannel/octaveData/velocityData.csv
   ```

4. Entrar al directorio de Octave y ejecutar el script:

   ```bash
   cd Octave
   octave --no-gui plotVelocity.m
   ```

5. Revisar manualmente las tres visualizaciones:

   - perfil 2D `y` frente a `Ux`;
   - campo vectorial 2D en el plano `XY`;
   - campo vectorial 3D distribuido sobre el canal.

6. Comparar las figuras con el CSV y registrar si la parábola, las direcciones
de los vectores y el dominio cumplen las expectativas.

7. Si falta Octave, si falta el CSV o si las figuras no coinciden con los datos,
detener la validación y registrar el error. No marcar este punto como aprobado
solo por haber ejecutado el comando.

## 6. Criterios de aceptación

La prueba de continuidad se considera exitosa cuando:

- `Allclean` elimina malla, resultados y logs sin borrar el código fuente;
- `Allrun` puede ejecutarse después de una limpieza completa;
- `blockMesh` termina sin errores;
- `checkMesh` cumple los criterios registrados;
- `parabolicFoam` genera `0/U` y el CSV;
- todas las filas tienen seis valores numéricos;
- el error máximo del perfil está dentro de `1e-6`;
- no se reportan coordenadas fuera de $[0,1]\times[0,0.1]\times[0,0.1]$;
- el CSV puede abrirse nuevamente mediante Octave;
- una segunda ejecución desde limpio produce resultados equivalentes dentro de
  la tolerancia definida.

## Resultado esperado

La prueba no debe demostrar solamente que OpenFOAM termina. Debe demostrar que:

1. la malla es válida;
2. el CSV contiene datos reales;
3. el campo `Ux` coincide con la ecuación prevista;
4. el resultado puede reproducirse después de borrar archivos generados;
5. una modificación accidental rompe la prueba o produce un diagnóstico claro.

## Relación con los documentos existentes

- [`readme.md`](../readme.md) describe la ejecución del proyecto.
- [`validacion_openfoam.md`](validacion_openfoam.md) explica la instalación y
  validación inicial con Distrobox.
- [`mejoras_openfoam.md`](mejoras_openfoam.md) describe la evolución hacia una
  simulación física completa.
