# Алгоритм DT (Decision Transformer)

Курсовая работа по дисциплине «Методы глубокого машинного обучения». Автор — Михаил Познянский, ИУ6-74Б.

В проекте исследуется, как длина контекста и смешанная точность влияют на качество агента и пиковую память обучения. Программа собирает траектории, обучает Decision Transformer и клонирование поведения (BC) на сохранённых данных, оценивает модели и строит графики по журналам экспериментов.

## Результаты

| Серия | Что измеряли | Результат |
| --- | --- | --- |
| MemoryCue | Награду при целевом RTG = 1 | Для DT с контекстом 1, 4 и 12 шагов — 0,500, 0,500 и 1,000. Для BC — 0,500. |
| CartPole-v1 | Длину эпизода | Все варианты DT и BC достигли потолка в 500 шагов. |
| Pendulum-v1 | Влияние контекста при скрытой угловой скорости | При переходе от 1 к 12 шагам средняя награда выросла на 64,64. Парный 95%-й t-интервал на фиксированных эпизодах — [8,72; 120,57]. При повторной выборке и моделей, и эпизодов интервал включает ноль. |
| Pendulum-v1 | FP32 и AMP FP16 на CPU при контексте 1 и полном наблюдении | Разница нормированных наград AMP − FP32 составила −0,00027. Односторонняя 95%-я нижняя граница выше порога −0,05. Отношение пиков памяти FP32/AMP ≈ 1,00 при целевом значении 1,8. Совместный критерий качества и памяти не выполнен. |

MemoryCue — диагностическая задача со скрытым сигналом. Агент получает его в начале эпизода и выбирает ответ через 11 переходов. В Pendulum доступны три дискретных крутящих момента. В основной серии выполнено 56 обучений, по 8 начальных чисел на режим. Для сравнения точности измерено 18 отдельных процессов. Пик относится к тензорам PyTorch с учётом входного пакета. Время шага измерялось отдельно от записи трассы.

![Средняя награда на Pendulum-v1 при разных длинах контекста](results/final_analysis/figures/pendulum_context.png)

[Результаты первой серии](results/analysis/summary.json) · [Результаты основной серии](results/final_analysis/summary.json) · [Тепловая карта MemoryCue](results/analysis/figures/heatmap.png) · [График пиковой памяти](results/final_analysis/figures/cpu_precision_memory.png)

## Установка и короткий запуск

Эксперименты проверены на Windows с Python 3.12 и PyTorch 2.8.0+cpu. Откройте корень клона в PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m dt_course.cli suite --config configs/smoke.json --output results/smoke --threads 2
```

Для Linux используйте `.venv/bin/python`. В [environment_cpu.txt](environment_cpu.txt) перечислены версии пакетов, с которыми проводились измерения. Короткий запуск проверяет сбор данных, обучение и оценивание на малой конфигурации.

## Проверка сохранённых измерений

Модели, траектории и журналы входят в репозиторий. Чтобы пересобрать сводки без нового обучения, выполните команды ниже.

```powershell
.\.venv\Scripts\python.exe -m dt_course.analysis --input results/pilot --output results/rebuilt_pilot
.\.venv\Scripts\python.exe -m dt_course.final_analysis --root results/final --out results/rebuilt_final
.\.venv\Scripts\python.exe -m dt_course.audit
```

Последняя команда проверяет первую серию и повторно оценивает две модели. Анализ основной серии сверяет контрольные суммы запусков и трасс, пересчитывает интервалы и строит графики. Для пересчёта без графиков добавьте `--no-plots` к команде анализа.

### Оценить сохранённую модель

```powershell
.\.venv\Scripts\python.exe -m dt_course.cli evaluate results/pilot/runs/cartpole_dt_k12_fp32_s17/model.pt --episodes 40 --seed 200000 --output results/recheck.json
.\.venv\Scripts\python.exe -m dt_course.cli evaluate results/final/runs/full_dt_k1_cpu_amp_fp16_s17/model.pt --episodes 64 --seed 810001 --output results/recheck_amp.json
```

Первая команда оценивает CartPole на новой панели эпизодов. Вторая повторяет исходную панель Pendulum с AMP FP16. Для Pendulum программа берёт целевой RTG из `training.json` рядом с моделью. Параметр `--target` позволяет задать другую цель.

## Повторить обучение

```powershell
# Первая серия: MemoryCue и CartPole
.\.venv\Scripts\python.exe -m dt_course.cli suite --config configs/pilot.json --output results/reproduced_pilot --threads 2
.\.venv\Scripts\python.exe -m dt_course.analysis --input results/reproduced_pilot --output results/reproduced_pilot_analysis

# Основная серия: Pendulum
.\.venv\Scripts\python.exe -m dt_course.final_study --config configs/final_cpu.json --output results/reproduced_final
.\.venv\Scripts\python.exe -m dt_course.cpu_memory --root results/reproduced_final --output results/reproduced_final/memory
.\.venv\Scripts\python.exe -m dt_course.final_analysis --root results/reproduced_final --out results/reproduced_final_analysis
```

Записывайте повторения в отдельные каталоги. При повторном запуске команды обучения завершённые режимы пропускаются. Если обучение прервалось, перенесите незавершённый подкаталог и снова запустите команду с той же конфигурацией. Для сопоставимых замеров памяти запускайте профилирование после обучения, без параллельных тяжёлых задач. Показатель частной памяти процесса доступен на Windows.

### Дополнительные опыты с CUDA

[Colab_DT.ipynb](Colab_DT.ipynb) содержит сценарий для дополнительных замеров на GPU. Откройте ноутбук в Colab, выберите среду с GPU и загрузите ZIP этого репозитория через ячейку загрузки. Ячейки проверяют наличие CUDA, запускают профилирование и опыты на MemoryCue и CartPole. Результаты этого сценария на GPU пока не получены.

## Структура репозитория

| Путь | Содержимое |
| --- | --- |
| [dt_course/](dt_course/) | Модель, сбор траекторий, обучение, оценивание, профилирование и анализ |
| [configs/](configs/) | Конфигурации полной, короткой и дополнительной GPU-серий |
| [tests/](tests/) | Автоматические проверки |
| [results/pilot/](results/pilot/) и [results/analysis/](results/analysis/) | Траектории, модели, журналы и графики первой серии |
| [results/final/](results/final/) и [results/final_analysis/](results/final_analysis/) | Результаты Pendulum, трассы памяти и сводки |
| [results/audits/](results/audits/) | Сохранённые результаты проверок |
| [source_manifest.json](source_manifest.json) | Контрольные суммы исходных файлов и конфигураций |

## Источники

- Chen et al. [Decision Transformer: Reinforcement Learning via Sequence Modeling](https://arxiv.org/abs/2106.01345), 2021. [Оригинальная реализация](https://github.com/kzl/decision-transformer).
- Документация Gymnasium по средам [CartPole-v1](https://gymnasium.farama.org/environments/classic_control/cart_pole/) и [Pendulum-v1](https://gymnasium.farama.org/environments/classic_control/pendulum/).

В курсовой реализован компактный вариант DT с дискретными действиями и обучением последней целевой метки в окне. Траектории для исследования сгенерированы программой проекта.
