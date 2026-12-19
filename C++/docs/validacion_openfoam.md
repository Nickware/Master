# Validación de la simulación con distrobox y OpenFOAM

Esta guía describe cómo crear un entorno reproducible para compilar y ejecutar
la simulación parabólica desde una distribución Linux anfitriona compatible con
[distrobox](https://distrobox.it/).

El objetivo es verificar:

- que el solver se compila con `wmake`;
- que `blockMesh` genera la malla rectangular local;
- que `checkMesh` acepta la geometría;
- que `parabolicFoam` crea el campo `U` y exporta el CSV;
- que los datos pueden abrirse con el script de Octave.

## 1. Preparación del host

Instala `distrobox` y un motor de contenedores compatible, como Podman o Docker.
Los nombres de los paquetes dependen de la distribución anfitriona.

Fedora:

```bash
sudo dnf install -y distrobox podman
systemctl --user enable --now podman.socket
```

Ubuntu o Debian:

```bash
sudo apt update
sudo apt install -y distrobox podman
systemctl --user enable --now podman.socket
```

Arch Linux:

```bash
sudo pacman -S distrobox podman
systemctl --user enable --now podman.socket
```

Comprueba las herramientas:

```bash
distrobox --version
podman --version
```

También puedes usar Docker si tu instalación de distrobox está configurada para
ello.

## 2. Crear el contenedor OpenFOAM

El archivo [`parabolicFoam.C`](../parabolicFoam.C) usa encabezados de OpenFOAM
v2012. El contenedor debe proporcionar esa versión, o una compatible, con
`wmake`, `blockMesh`, `checkMesh` y `parabolicFoam`.

### Opción A: contenedor Ubuntu con OpenFOAM.com

Crea un contenedor basado en Ubuntu 22.04:

```bash
distrobox create --name openfoam-v2012 --image ubuntu:22.04

distrobox enter openfoam-v2012
```

Dentro del contenedor instala las herramientas básicas:

```bash
sudo apt update
sudo apt install -y ca-certificates curl build-essential git make sudo
```

Instala el repositorio oficial de OpenFOAM.com y el paquete v2012:

```bash
curl -s https://dl.openfoam.com/add-debian-repo.sh | sudo bash
sudo apt update
sudo apt install -y openfoam2012-default
```

Los nombres de paquete pueden cambiar según la distribución o la fecha. Si el
paquete anterior no existe, busca la distribución disponible con:

```bash
apt-cache search openfoam
```

### Opción B: imagen de contenedor

También puede utilizarse una imagen oficial o mantenida de OpenFOAM v2012:

```bash
distrobox create \
  --name openfoam-v2012 \
  --image docker.io/openfoam/openfoam-v2012-default \
  --home "$HOME"

distrobox enter openfoam-v2012
```

Antes de continuar, comprueba que el motor puede descargar la imagen:

```bash
podman pull docker.io/openfoam/openfoam-v2012-default
```

Si la imagen no existe o deja de estar disponible, usa la opción A.

## 3. Cargar el entorno OpenFOAM

En el contenedor, busca el archivo de entorno:

```bash
find /opt /usr/lib -path '*/etc/bashrc' 2>/dev/null | grep openfoam
```

Cárgalo usando la ruta encontrada. Para una instalación por paquete de OpenFOAM
común es:

```bash
source /usr/lib/openfoam/openfoam2012/etc/bashrc
```

En una instalación propia o en una imagen puede ser otra ruta, por ejemplo:

```bash
source /opt/openfoam/OpenFOAM-v2012/etc/bashrc
```

No ejecutes el caso hasta que estas comprobaciones sean exitosas:

```bash
command -v wmake
command -v blockMesh
command -v checkMesh
command -v parabolicFoam || true
echo "$WM_PROJECT_DIR"
```

El primer comando debe devolver una ruta a `wmake`, `WM_PROJECT_DIR` debe tener
contenido y `parabolicFoam` todavía puede no existir antes de la compilación.

## 4. Entrar al repositorio

Distrobox comparte normalmente el directorio personal del usuario. Entra al
repositorio desde el contenedor:

```bash
cd /home/$USER/gitHub/Master
pwd
ls C++/parabolicChannel/system
```

Si el repositorio está ubicado en otro directorio, sustitúyelo por la ruta
real.

## 5. Limpiar una ejecución anterior

Desde la raíz del repositorio:

```bash
rm -rf C++/parabolicChannel/constant/polyMesh \
       C++/parabolicChannel/0 \
       C++/parabolicChannel/octaveData \
       C++/parabolicChannel/log.*

make -C C++ clean
```

No elimines `system/blockMeshDict`, `system/controlDict` ni `Allrun`.

## 6. Compilar el solver

Desde la raíz del repositorio:

```bash
make -C C++ all
```

El objetivo usa `wmake` y los archivos:

- `C++/Make/files`;
- `C++/Make/options`.

La compilación debe terminar sin errores y crear `parabolicFoam` en
`$FOAM_USER_APPBIN`.

Comprueba:

```bash
command -v parabolicFoam
```

Si `wmake` no se encuentra, vuelve a cargar el archivo `bashrc` de OpenFOAM.
Si faltan encabezados o bibliotecas, confirma que `WM_PROJECT_DIR`,
`LIB_SRC` y la distribución de OpenFOAM corresponden a la misma instalación.

## 7. Ejecutar la simulación

El flujo completo puede ejecutarse desde la raíz:

```bash
make -C C++ run
```

Esto ejecuta `C++/parabolicChannel/Allrun`, que realiza:

1. entrada al directorio del caso;
2. `blockMesh` usando `system/blockMeshDict`;
3. `checkMesh`;
4. `parabolicFoam`.

También puede ejecutarse manualmente para identificar con precisión dónde falla
el proceso:

```bash
cd C++/parabolicChannel
blockMesh
checkMesh
parabolicFoam
cd ../..
```

## 8. Verificar los resultados

En el directorio del caso deben existir:

```text
constant/polyMesh/
0/U
octaveData/velocityData.csv
log.blockMesh
log.checkMesh
log.parabolicFoam
```

Comprueba la malla:

```bash
grep -E "Mesh OK|Failed" C++/parabolicChannel/log.checkMesh
```

Comprueba el CSV:

```bash
head -5 C++/parabolicChannel/octaveData/velocityData.csv
wc -l C++/parabolicChannel/octaveData/velocityData.csv
```

La primera línea debe tener la cabecera:

```text
x,y,z,Ux,Uy,Uz
```

Cada fila posterior debe contener seis valores numéricos separados por comas.
Comprueba el campo `U`:

```bash
sed -n '1,40p' C++/parabolicChannel/0/U
```

## 9. Validar el perfil parabólico

El solver asigna:

```text
Ux(y) = 1 - ((y - 0.05) / 0.05)^2
Uy = 0
Uz = 0
```

Para una comprobación rápida con `awk`, calcula el rango y los extremos del
componente `Ux`:

```bash
awk -F, 'NR > 1 {
    if (NR == 2 || $4 < min) min = $4
    if (NR == 2 || $4 > max) max = $4
    count++
}
END { print "filas:", count, "min Ux:", min, "max Ux:", max }' \
C++/parabolicChannel/octaveData/velocityData.csv
```

El valor máximo esperado está cerca de `1.0` y el mínimo está cerca de `0.0`
para las dos paredes. Las diferencias pequeñas pueden deberse a la generación
de los centros de celda y al número de componentes.

## 10. Visualizar con Octave

La distribución OpenFOAM puede mantenerse dentro del contenedor; Octave puede
usar el mismo sistema de archivos compartido.

Instala Octave si todavía no está disponible:

```bash
sudo apt update
sudo apt install -y octave
```

Desde la raíz del repositorio:

```bash
mkdir -p Octave/octaveData
cp C++/parabolicChannel/octaveData/velocityData.csv Octave/octaveData/
cd Octave
octave --no-gui plotVelocity.m
```

> **Nota:** esta validación visual debe hacerse siempre con los datos reales
> exportados por `parabolicFoam`, no con datos generados artificialmente ni
> con una copia editada manualmente. El CSV debe conservar las columnas
> `x,y,z,Ux,Uy,Uz` y las filas correspondientes a los centros de las celdas.
>
> Comprueba las tres visualizaciones:
>
> - **Perfil parabólico:** el gráfico de `y` frente a `Ux` debe seguir una
>   curva suave de máxima velocidad cerca de `y = 0.05 m` y valores menores
>   hacia las paredes. Las muestras reales deben aproximarse a la curva
>   teórica y no coincidir únicamente con puntos de prueba.
> - **Campo vectorial 2D:** las flechas en el plano `XY` deben señalar
>   principalmente en dirección `+X`, sin componentes `Uy` que predominen.
> - **Campo vectorial 3D:** las flechas deben distribuirse sobre el canal,
>   conservar una magnitud coherente con `Ux(y)` y permitir rotar la vista
>   sin puntos fuera del dominio.
>
> Si una figura no representa estos comportamientos, no declares terminada la
> validación: revisa el CSV, la malla y los valores generados por el solver.

## Criterios de aceptación

La validación se considera exitosa cuando se cumplen todos estos puntos:

- `wmake` termina sin errores.
- `blockMesh` crea `constant/polyMesh`.
- `checkMesh` informa que la malla es correcta y termina sin fallos.
- `parabolicFoam` termina sin errores y genera `0/U`.
- `velocityData.csv` tiene una cabecera y filas numéricas.
- `Ux` ocupa aproximadamente el intervalo `[0, 1]`.
- Octave abre el perfil 2D y el campo vectorial sin errores.

## Problemas frecuentes

### `wmake: command not found`

Vuelve a cargar el entorno:

```bash
source /usr/lib/openfoam/openfoam2012/etc/bashrc
command -v wmake
```

### `getApplication: command not found` o una variable `WM_PROJECT_DIR` vacía

El entorno no está cargado o se cargó la ruta de una versión distinta.
Busca el `bashrc` de OpenFOAM y vuelve a cargarlo.

### `parabolicFoam: command not found`

Compila primero:

```bash
make -C C++ all
```

Si el ejecutable existe en `FOAM_USER_APPBIN`, carga nuevamente el entorno para
que el `PATH` incluya esa carpeta.

### `checkMesh` informa una malla no válida

Revisa `C++/parabolicChannel/system/blockMeshDict` y elimina una malla anterior:

```bash
rm -rf C++/parabolicChannel/constant/polyMesh
cd C++/parabolicChannel
blockMesh
checkMesh
```

### Los datos no aparecen en Octave

Comprueba la ruta desde la carpeta `Octave`:

```bash
ls -l octaveData/velocityData.csv
ls -l ../C++/parabolicChannel/octaveData/velocityData.csv
```

El script actual busca las rutas del directorio del script, el directorio
actual y las rutas alternativas del proyecto. No es necesario copiar el CSV si
el script puede encontrarlo en la ubicación de salida del solver.
