# Metodología de Resolución para Agent Smith (MBPP y SWE-bench)

Este documento recoge la experiencia práctica obtenida al resolver manualmente tareas de **MBPP** y **SWE-bench** (`sympy__sympy-14711`) utilizando exclusivamente las herramientas que tendrá disponibles el agente. Su objetivo es servir como **plantilla y guía de diseño para los System Prompts** y el bucle de razonamiento (*ReAct / Tool-Use*) de `agent_mbpp` y `agent_swebench`.

---

## 1. Resolución Manual de Tarea MBPP (`task_id: 390`)

### 1.1. Entrada recibida (`task_mbpp.json`)
- **`task_id`**: `390`
- **`task_definition`**: *"Write a function to insert a given string at the beginning of all items in a list."*
- **`function_definition`**: `def add_string(list_, string):`
- **`test_imports`**: `[]`
- **`test_list`** (tests públicos):
  ```python
  assert add_string(['a','b','c','d'], 'python{0}')==[ 'pythona', 'pythonb', 'pythonc', 'pythond']
  assert add_string([5,6,7,8],'string{0}')==['string5', 'string6', 'string7', 'string8']
  ```

### 1.2. Proceso de resolución paso a paso
1. **Análisis de la firma y de los `assert` públicos**:
   - Aunque el enunciado en lenguaje natural dice *"insert a given string at the beginning"*, los tests públicos muestran que el parámetro `string` contiene un placeholder de formato (`'python{0}'`, `'string{0}'`) y que los elementos de `list_` pueden ser tanto `str` como `int`.
   - **Lección clave para el prompt de MBPP**: *Siempre inspeccionar los `test_list` públicos antes de escribir código, ya que especifican el contrato exacto (tipos de entrada, formato de cadenas, estructura de retorno) de forma mucho más precisa que `task_definition`.*
2. **Implementación**:
   ```python
   def add_string(list_, string):
       return [string.format(i) for i in list_]
   ```
3. **Verificación en Sandbox**:
   - Ejecutar en el sandbox el código de la función concatenado con `test_imports` y `test_list`.
   - Comprobar que la ejecución devuelve código de salida `0` sin `AssertionError`.
   - Validación con moulinette (`uv run moulinette_eval validate mbpp task_mbpp.json solution_mbpp.json`): **PASSED** (incluyendo el test oculto `skip_first_k_tests=0`).

---

## 2. Resolución Manual de SWE-bench (`sympy__sympy-14711`)

### 2.1. Entrada recibida (`task_sympy_14711.json`)
- **`instance_id`**: `sympy__sympy-14711`
- **`repo`**: `sympy/sympy`
- **`problem_statement`**:
  ```python
  from sympy.physics.vector import ReferenceFrame, Vector
  from sympy import symbols
  N = ReferenceFrame('N')
  sum([N.x, (0 * N.x)])
  ```
  Lanza `TypeError: A Vector must be supplied` en `sympy/physics/vector/vector.py`, dentro de `Vector.__add__` al llamar a `_check_vector(other)`.

### 2.2. Registro de acciones (solo con herramientas del agente)

#### A. ¿Qué se buscó? (`grep` / `find_by_name`)
1. **Extracción de pistas del traceback y del `problem_statement`**:
   - Ruta directa mencionada en el traceback: `sympy/physics/vector/vector.py`.
   - Símbolos implicados: `class Vector`, método `def __add__(self, other):`, método `def __radd__(self, other):` y función `def _check_vector(other):`.
   - Búsqueda de tests asociados al módulo: `sympy/physics/vector/tests/test_vector.py`.
2. **Comandos de búsqueda equivalentes a herramientas del agente**:
   - `grep_search(query="def __add__", path="sympy/physics/vector")`
   - `grep_search(query="def _check_vector", path="sympy/physics/vector")`
   - `find_by_name(pattern="*test_vector*", path="sympy/physics/vector")`

#### B. ¿Qué ficheros y líneas se leyeron? (`read_file`)
1. **`sympy/physics/vector/vector.py` (líneas 45–120)**:
   - Se leyó `Vector.__add__(self, other)` (alrededor de la línea 57):
     ```python
     def __add__(self, other):
         """The add operator for Vector. """
         #if other == 0: return self
         other = _check_vector(other)
         return Vector(self.args + other.args)
     ```
   - Se leyó `Vector.__radd__(self, other)` y `Vector.__mul__(self, other)` para entender cómo interactúan `sum([...])` y `0 * N.x`:
     - En Python, `sum(iterable)` comienza con el valor inicial `0` (`int`) y evalúa `0 + N.x`, lo que invoca `N.x.__radd__(0)`, que delega en `N.x.__add__(0)`.
     - Además, `0 * N.x` devuelve `Vector(0)` (cuyo `args` es `[]`), pero cuando `other` es el literal `0` (o `0 * N.x` evaluado como `0`), `__add__` pasa `other` directamente a `_check_vector(other)`.
2. **`sympy/physics/vector/vector.py` (líneas 700–715)**:
   - Se leyó `_check_vector(other)`:
     ```python
     def _check_vector(other):
         if not isinstance(other, Vector):
             raise TypeError('A Vector must be supplied')
         return other
     ```
3. **`sympy/physics/vector/tests/test_vector.py` (líneas 1–40)**:
   - Se leyó `test_Vector()` para ver cómo se estructuran las aserciones unitarias en ese módulo (`A = ReferenceFrame('A')`, comprobaciones sobre `A.x`, `A.y`, `A.z`).

#### C. ¿Qué cambio se aplicó? (`edit_file`)
- En `sympy/physics/vector/vector.py`, dentro de `Vector.__add__`:
  ```python
  diff --git a/sympy/physics/vector/vector.py b/sympy/physics/vector/vector.py
  --- a/sympy/physics/vector/vector.py
  +++ b/sympy/physics/vector/vector.py
  @@ -57,6 +57,8 @@ def __hash__(self):
   
       def __add__(self, other):
           """The add operator for Vector. """
  +        if other == 0:
  +            return self
           other = _check_vector(other)
           return Vector(self.args + other.args)
  ```
- **Por qué es mínimo y seguro**:
  - Solo añade las 2 líneas necesarias (`if other == 0: return self`) justo antes de `_check_vector(other)`.
  - No modifica archivos de test ni deja código de depuración (requisito indispensable porque la moulinette aplica su propio `test_patch` y evalúa el `git diff` resultante).

#### D. ¿Cómo se verificó? (`run_command` en el contenedor)
1. **Reproducción del bug / one-liner de verificación**:
   ```bash
   python -c "from sympy.physics.vector import ReferenceFrame; N = ReferenceFrame('N'); assert sum([N.x, (0 * N.x)]) == N.x; assert N.x + 0 == N.x; assert 0 + N.x == N.x"
   ```
2. **Ejecución de la suite de tests específica del módulo**:
   ```bash
   PYTHONWARNINGS='ignore::UserWarning,ignore::SyntaxWarning' bin/test -C --verbose sympy/physics/vector/tests/test_vector.py
   ```
3. **Inspección del parche final**:
   ```bash
   git status
   git diff
   ```
   Confirmando que el diff contiene únicamente la modificación en `sympy/physics/vector/vector.py`, con marcadores `diff --git`, `--- a/`, `+++ b/` y `@@`.

---

## 3. Reglas Reutilizables para los Prompts de los Agentes

Estas directrices deben incorporarse directamente en los *System Prompts* de `agent_mbpp` y `agent_swebench`:

### 3.1. Directrices para el Prompt de `agent_mbpp`
1. **Priorizar `function_definition` y `test_list`**:
   - Respetar **exactamente** el nombre de la función y el orden de parámetros de `function_definition`.
   - Analizar todos los `assert` de `test_list` para deducir tipos de entrada/salida, casos borde (`0`, listas vacías, negativos) y formatos esperados.
2. **Solo imports autorizados (`SandboxConfig`)**:
   - Usar únicamente módulos de la librería estándar permitidos (`math`, `collections`, `itertools`, `re`, `json`, `typing`, `functools`, `operator`, `heapq`, `bisect`, `copy`, `string`, `random`, `datetime`, `array`, `cmath`).
3. **Ciclo corto de verificación**:
   - Ejecutar siempre la solución candidata junto con `test_imports` y `test_list` en el sandbox antes de dar la tarea por terminada.
   - Si un test falla, leer el traceback (`AssertionError`, `TypeError`, `IndexError`) y corregir la lógica sin repetir el mismo código en pasos consecutivos (la moulinette penaliza `sandbox_input` idénticos consecutivos en sus *consistency checks*).

### 3.2. Directrices para el Prompt de `agent_swebench`
1. **Fase 1 — Localización rápida (1 a 3 pasos)**:
   - Extraer del `problem_statement` y `hints_text`: rutas de ficheros, nombres de clases/funciones y mensajes de excepción.
   - Usar `grep` o búsqueda de ficheros de forma acotada al subdirectorio relevante (evitar listar todo el repositorio).
2. **Fase 2 — Lectura focalizada (`read_file` con rangos de líneas)**:
   - Leer una ventana de 40–80 líneas alrededor de la función sospechosa y su archivo de test correspondiente (`test_*.py`) para ahorrar tokens de entrada (límite: `300,000` input tokens y `30` iteraciones).
3. **Fase 3 — Edición mínima (`edit_file`)**:
   - Aplicar el cambio más pequeño y quirúrgico posible que resuelva la causa raíz.
   - **No dejar modificaciones en archivos de test ni crear archivos temporales sin borrarlos** antes de extraer el `git diff`.
4. **Fase 4 — Verificación y extracción del parche**:
   - Ejecutar únicamente el archivo de test afectado (p. ej. `pytest <ruta_test>` o `bin/test <ruta_test>`).
   - Ejecutar `git diff` para verificar que el parche no está vacío, contiene cabeceras válidas (`diff --git`, `--- a/`, `+++ b/`, `@@`) y solo toca los ficheros de código fuente necesarios.
