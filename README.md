# TimeMixer — Bankruptcy Classification

Adapts TimeMixer (MLP-based time-series model) for binary bankruptcy prediction on 8,262 US public companies (1999–2018).

---

## Instalación

### Opción A — CPU (siempre funciona, recomendada para empezar)

```bash
# Windows
setup.bat

# Linux / Mac / WSL
bash setup.sh
```

Sin argumentos, los scripts instalan PyTorch CPU-only. No requiere GPU ni drivers CUDA.

---

### Opción B — GPU NVIDIA (más rápido si tienes tarjeta compatible)

**Paso 1 — verificar qué versión de CUDA tiene tu GPU:**

```bash
nvidia-smi
```

Busca la línea `CUDA Version: XX.X` en la esquina superior derecha del output.

**Paso 2 — instalar los drivers NVIDIA (si no los tienes):**

```
https://www.nvidia.com/drivers
```

Descarga e instala el driver para tu modelo de GPU. Reinicia el equipo.

**Paso 3 — instalar PyTorch con el índice correcto según tu versión de CUDA:**

```bash
# Windows — elige según tu CUDA version:
setup.bat cuda118    # CUDA 11.8
setup.bat cuda121    # CUDA 12.1
setup.bat cuda124    # CUDA 12.4

# Linux / WSL:
bash setup.sh cuda118
bash setup.sh cuda121
bash setup.sh cuda124
```

**Paso 4 — verificar que PyTorch detecta la GPU:**

```bash
venv\Scripts\activate          # Windows
source venv/bin/activate       # Linux/WSL

python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Si devuelve `True` y el nombre de tu GPU, está listo.

---

### Reinstalar PyTorch si el error es `WinError 1114` (DLL failed)

Este error ocurre incluso con la build CPU-only si la versión de torch es demasiado nueva para tu combinación de Python + Windows. **Solución confirmada:**

```powershell
pip uninstall torch torchvision torchaudio -y
pip install "torch==2.4.1" --index-url https://download.pytorch.org/whl/cpu
python -c "import torch; print(torch.__version__)"
# Esperado: 2.4.1+cpu
```

Si sigue fallando, instala el Visual C++ Redistributable:
```powershell
winget install Microsoft.VCRedist.2015+.x64
```
Luego repite los comandos de arriba. Ver sección completa en `DOCUMENTATION.md`.

---

## Quick start

```bash
# 1. Setup (ver sección de instalación arriba)
setup.bat        # Windows CPU
bash setup.sh    # Linux/WSL CPU

# 2. Activar entorno
venv\Scripts\activate          # Windows
source venv/bin/activate       # Linux/WSL

# 3. Descargar dataset
# https://github.com/sowide/bankruptcy_dataset
# → renombrar a american_bankruptcy.csv → colocar en data/

# 4. Verificar modelo (sin dataset)
python src/smoke_test.py

# 5. Pipeline completo
python src/explore_data.py     # analizar dataset
python src/prepare_data.py     # procesar datos
python src/train.py            # entrenar
python src/evaluate.py         # métricas en test
```

---

## Dataset split

| Split | Años | Uso |
|---|---|---|
| Train | 1999–2011 | Entrenamiento del modelo |
| Val | 2012–2014 | Early stopping |
| Test | 2015–2018 | Evaluación final |

---

## Hiperparámetros principales

```bash
python src/prepare_data.py --window 3 --stride 1
python src/train.py --epochs 100 --batch_size 512 --lr 1e-3 --d_model 32 --e_layers 2
```

Todos los defaults están en `src/config.py`.

---

## Output esperado de evaluate.py

```
====================================================
  TEST SET EVALUATION  —  TimeMixerClassifier
====================================================
  Accuracy  : 0.8712
  Precision : 0.5431
  Recall    : 0.6820
  F1-Score  : 0.6048
  ROC-AUC   : 0.8341
====================================================
  Optimal threshold (max F1): 0.30  →  F1=0.6412
====================================================
```

---

## Arquitectura

`TimeMixerEncoder` (PDM blocks con descomposición multi-escala) → mean-pool por escala → concatenación → MLP clasificador de 2 capas.

Ver `PLAN.md` para decisiones de diseño, `BEST_PRACTICES.md` para guía de ingeniería y `DOCUMENTATION.md` para documentación técnica completa.
