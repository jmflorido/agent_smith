# Diseño del Sandbox: Aislamiento en Proceso Hijo y Protocolo IPC

Este documento describe la arquitectura elegida para el sandbox de ejecución de **Agent Smith** (§V.2 de `subject.md` — *Sandbox isolation approaches*), justificando la decisión de diseño y sus *trade-offs* para su integración en la sección **`Sandbox design`** del `README.md` final.

---

## 1. Decisión Arquitectónica: Worker Persistente en Proceso Hijo (`multiprocessing` + `Pipe`)

Se ha optado por ejecutar el código Python generado por el LLM en un **proceso hijo separado y persistente** (`multiprocessing` con contexto `spawn`) comunicado con el proceso padre mediante un canal bidireccional (`multiprocessing.Pipe`).

```text
+-------------------------------------------------------------------+
| Proceso Padre (Orquestador / SandboxWorker)                       |
|  - Gestiona ciclo de vida del hijo (start, stop, restart, timeout)|
|  - Mantiene el cliente MCP y ejecuta las herramientas externas    |
+-------------------------------------------------------------------+
                 |                                 ^
   Pipe (execute / tool_result)      Pipe (tool_call / final_answer / result)
                 v                                 |
+-------------------------------------------------------------------+
| Proceso Hijo (_worker_loop)                                       |
|  - Namespace persistente (`dict`) entre iteraciones del agente    |
|  - Proxies de herramientas MCP + constructo nativo `final_answer` |
|  - Captura aislada de `stdout`, `stderr` y `traceback`            |
|  - Frontera de seguridad (AST, builtins, audit hooks, RLIMIT_AS)  |
+-------------------------------------------------------------------+
```

---

## 2. Comparativa y Trade-offs frente a Ejecución In-Process

| Criterio (§V.2) | Proceso Hijo Persistente (Elegido) | Ejecución en el Mismo Proceso (`exec` local) | Proceso Nuevo por Paso (Subproceso efímero) |
| :--- | :--- | :--- | :--- |
| **Frontera de seguridad** | **Alta**: Los `sys.addaudithook` (red y filesystem) y `resource.setrlimit` (`RLIMIT_AS` para RAM) se aplican solo al hijo sin bloquear al agente ni al cliente MCP en el padre. | **Baja/Inviable**: Un `sys.addaudithook` es global e irreversible; bloquear `socket` o `open` en el proceso principal impediría al agente llamar a la API del LLM o al servidor MCP. | **Alta**: Aislamiento por proceso en cada paso. |
| **Persistencia de estado (§III.1)** | **Nativa**: El diccionario `namespace` vive en la memoria del hijo; variables, funciones e imports creados en el paso $N$ siguen disponibles en el paso $N+1$. | **Nativa**: Un diccionario en memoria persiste entre llamadas a `exec()`. | **Compleja/Frágil**: Requiere serializar (`pickle`/`dill`) todo el namespace tras cada paso, fallando con generadores, módulos o descriptores. |
| **Gestión de Timeouts (§V.2.3)** | **Determinista**: El padre vigila el pipe con timeout y puede terminar (`terminate()` / `kill()`) al hijo inmediatamente si hay un bucle infinito (`while True: pass`) o bloqueo en C, relanzando un worker limpio. | **Insegura**: Los hilos en Python no se pueden matar forzosamente y `signal.alarm` solo funciona en el hilo principal y puede ser ignorado o bloqueado por extensiones en C. | **Determinista**: `subprocess.run(..., timeout=...)` mata el proceso fácilmente. |
| **Comunicación (IPC) y Herramientas MCP** | **Protocolo RPC sobre Pipe**: Cuando el código del hijo invoca una herramienta MCP, el proxy envía `{"type": "tool_call", ...}` por el pipe, el padre ejecuta la acción fuera del sandbox (sin que aplique el timeout ni las restricciones del sandbox) y devuelve el resultado al hijo. | **Directa**: Llamada directa a funciones en memoria, pero expone el cliente MCP y sus sockets al código no confiable del LLM. | **Costosa**: Requiere levantar un canal IPC o servidor local en cada fragmento de código ejecutado. |

---

## 3. Protocolo Padre ↔ Hijo por Pipe

El canal `multiprocessing.Pipe(duplex=True)` transporta mensajes estructurados (diccionarios serializables):

1. **Mensajes Padre → Hijo**:
   - `{"type": "execute", "code": "<python_code>"}`: Compila y ejecuta el bloque en el `namespace` persistente del hijo redirigiendo `stdout` y `stderr`.
   - `{"type": "register_tools", "tool_names": [...]}`: Actualiza dinámicamente los *wrappers* de herramientas MCP inyectados en el namespace.
   - `{"type": "reset"}`: Limpia las variables de usuario del namespace conservando `final_answer` y las herramientas registradas.
   - `{"type": "shutdown"}`: Cierra limpiamente el bucle del proceso hijo.

2. **Mensajes Hijo → Padre**:
   - `{"type": "tool_call", "name": str, "args": tuple, "kwargs": dict}`: Solicita al padre la ejecución de una herramienta MCP; el hijo espera sincrónicamente la respuesta `{"status": "ok", "result": ...}` o `{"status": "error", "error": ...}` para continuar la ejecución de la línea actual.
   - `{"type": "final_answer", "value": str, "stdout": str, "stderr": str}`: Captura la llamada a `final_answer(arg)` mediante la señal interna `_FinalAnswerSignal(BaseException)` (que no es interceptada por `except Exception:`) e informa al bucle del agente que la tarea ha concluido.
   - `{"type": "result", "stdout": str, "stderr": str, "error": Optional[str], "traceback": Optional[str]}`: Devuelve la salida estándar, error estándar y el traceback formateado si ocurrió una excepción durante el paso.
   - `{"type": "control_exception", "exc_type": "KeyboardInterrupt" | "SystemExit", "code": Any}`: Garantiza que `KeyboardInterrupt` y `SystemExit` no sean silenciadas y se propaguen intactas hasta el bucle principal del agente (§V.2.2).
