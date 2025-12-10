# 🌌 InstantDiff Generator

**Фреймворк для обучения, дистилляции и генерации изображений на основе диффузионных моделей**

InstantDiff Generator — это модульный и гибкий инструмент для экспериментов с диффузионными моделями, их дистилляцией, ускорением и оптимизацией. Проект включает набор готовых скриптов для обучения teacher/student моделей, генерации изображений и исследования различных техник уменьшения количества шагов (multi-step и single-step inference).

---

## 📦 Основные возможности

* **📘 Обучение teacher-моделей**
  Полный пайплайн для тренировки базовой диффузионной модели.

* **🎓 Дистилляция в student-модели**
  Поддержка step-distillation, tiny-student, single-step генераторов и других подходов.

* **⚡ Быстрая генерация изображений**
  Tiny-student модели позволяют существенно ускорить инференс без значительной потери качества.

* **🔬 Эксперименты и исследование моделей**
  В комплект включены тестовые и вспомогательные скрипты: от проверки SD-пайплайна до генерации последним шагом.

* **🐳 Поддержка Docker**
  Возможность разворачивать окружение в контейнере для стабильной и воспроизводимой работы.

---

## 📂 Структура проекта

```
generator-main/
│
├── instantdiff/                     # Основной модуль обучения и дистилляции
│   ├── __init__.py
│   └── training/
│       └── distill_trainer.py       # Логика distillation training
│
├── scripts/                         # Скрипты генерации и обучения
│   ├── generate_teacher.py
│   ├── generate_student_tiny.py
│   ├── generate_student_tiny_multistep.py
│   ├── generate_last_step_student.py
│   ├── train_step_distill.py
│   ├── train_step_distill_tiny.py
│   ├── train_tiny_student.py
│   ├── train_tiny_consistency.py
│   └── train_dummy.py
│
├── test_sd.py                       # Тестирование SD-пайплайна
├── Dockerfile                       # Docker-окружение
├── requirements.txt                 # Зависимости Python
└── .gitignore / .dockerignore
```

---

## 🔧 Установка и запуск

### 1. Клонирование проекта

```bash
git clone https://github.com/your/repo.git
cd generator-main
```

### 2. Установка зависимостей

```bash
pip install -r requirements.txt
```

### 3. (Опционально) Сборка Docker-образа

```bash
docker build -t instantdiff .
```

---

## 🚀 Использование

Ниже — основные примеры запуска различных скриптов.

---

### ▶️ Генерация изображений

#### Teacher-модель

```bash
python scripts/generate_teacher.py \
    --config configs/teacher_config.yaml \
    --prompt "a futuristic city on Mars"
```

#### Tiny-student модель

```bash
python scripts/generate_student_tiny.py \
    --model checkpoints/tiny_student.pt \
    --prompt "a cyberpunk-style neon dragon"
```

#### Multi-step student

```bash
python scripts/generate_student_tiny_multistep.py \
    --steps 4 \
    --model checkpoints/tiny_student_multistep.pt \
    --prompt "a magical forest with glowing mushrooms"
```

#### Генерация последним шагом student-модели

```bash
python scripts/generate_last_step_student.py \
    --model checkpoints/student_last_step.pt \
    --prompt "portrait of a viking warrior"
```

---

## 🏋️ Обучение моделей

### Обучение teacher-модели

```bash
python scripts/train_dummy.py \
    --config configs/train_teacher.yaml
```

### Step-distillation

```bash
python scripts/train_step_distill.py \
    --teacher checkpoints/teacher.pt \
    --student checkpoints/student_init.pt \
    --config configs/distill.yaml
```

### Tiny-student distillation

```bash
python scripts/train_step_distill_tiny.py \
    --teacher checkpoints/teacher.pt \
    --config configs/tiny_distill.yaml
```

### Consistency-training tiny-student

```bash
python scripts/train_tiny_consistency.py \
    --config configs/consistency.yaml
```

---

## 🧪 Тестирование и диагностика

Проверить стабильность Stable Diffusion пайплайна:

```bash
python test_sd.py
```

---

## 📘 Требования

* Python 3.9+
* PyTorch (версия зависит от GPU/CUDA)
* CUDA 11.7+ (если используется GPU)
* Видеокарта с 6–12 GB VRAM для обучения tiny-моделей
  (для teacher-модели может потребоваться значительно больше)

---

## 📄 Лицензия

Проект распространяется под лицензией **MIT**.

---
