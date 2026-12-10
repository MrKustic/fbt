# FBT / Hybrid KV-cache

E0–E4 сравнивают латентную обратную связь при сокращении KV-cache на SmolLM2-360M. Все варианты используют одни pretrained Llama-блоки, RoPE, токенизатор и связанный embedding / LM head.

| Hydra | Глобальные / локальные слои | Обратная связь | Trainable параметры |
|---|---:|---|---:|
| `experiment=e0` | 32 / 0 | Нет | 361 821 120 |
| `experiment=e1` | 4 / 28 | Нет | 361 821 120 |
| `experiment=e2` | 4 / 28 | FULL attention output | 365 753 308 |
| `experiment=e3` | 4 / 28 | FAR с полным softmax-знаменателем | 365 753 308 |
| `experiment=e4` | 4 / 28 | Нормированный last hidden до final RMSNorm | 362 066 881 |

Локальное окно включает текущий токен. FAR на позиции `i` содержит ключи `j <= i-W+1` и впервые подаётся получателю на `i=W`. Глобальный residual по-прежнему получает FULL attention. Каждый подготовительный проход пересчитывает backbone под `no_grad`. В последнем проходе градиент проходит через P, U, gate и весь Llama backbone. Только последний проход вычисляет training loss. Конфигурация пилота задаёт один K=3 на каждые десять optimizer steps и K=2 для остальных шагов E2–E4.

`decode_step` обязан начинаться с пустого состояния для нового примера. На каждом локальном слое выделяется отдельный кольцевой буфер не длиннее W, на глобальном хранится весь префикс. Последовательность позиций RoPE сохраняется после вытеснения. После approximate prefill KV и компактный carry соответствуют финальному проходу. Метрики различают exact, parallel_K и approximate-prefill continuation.

## Установка на сервере

Проверяемая комбинация Python 3.12, Torch 2.7.1 + CUDA 12.6 и Transformers 4.51.3. У A100 используется FlashAttention 2. Wheel должен совпадать с Torch, Python и C++ ABI. Команды для Linux x86_64 с C++11 ABI и CUDA 12.6:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements-lock.txt
pip install -e . --no-deps
pip install --no-deps 'https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post2/flash_attn-2.8.3.post2%2Bcu12torch2.7cxx11abiTRUE-cp312-cp312-linux_x86_64.whl#sha256=1acb95a0758941925d91e7a6d87ad826cb8eff83458810f746497d4086139c5d'
```

При наличии общего совместимого Torch можно выбрать его интерпретатор через `FBT_PYTHON` и поставить оставшиеся пакеты в частный каталог. Добавьте этот каталог и `src` в `PYTHONPATH`. `requirements-lock.txt` фиксирует Python-пакеты сверх Torch и GPU wheel. [FlashAttention 2.8.3.post2](https://github.com/Dao-AILab/flash-attention/releases/tag/v2.8.3.post2)

## Модель и данные

```bash
fbt action=prepare_model model.revision=f8027fd0eaeea54caa13c31d31b9fdc459c38b49
```

По умолчанию модель скачивается в `data/model`. Можно зарегистрировать уже скачанный снапшот через `prepare.source=/path/to/snapshot` и указать его исходный commit SHA. `asset_manifest.json` содержит хеши весов и токенизатора. Обучение и оценка читают веса локально из указанного каталога. [SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M)

```bash
fbt action=prepare_data \
  data.fineweb=/path/to/fineweb-edu-parquet data.fineweb_revision=DATASET_SHA \
  data.pg19=/path/to/pg19 data.pg19_revision=DATASET_SHA
```

FineWeb-Edu поддерживает локальные Parquet, Arrow streams от Hugging Face и JSONL с полем `text`. Для PG-19 укажите каталог с официальными `train/`, `validation/`, `test/`. Каждый split может содержать книги `.txt` или те же форматы шардов. Перед запуском задайте идентификаторы именно тех снапшотов, которые расположены на сервере. FineWeb делится по SHA-256 текста до выборки окон. PG-19 сохраняет официальное разделение по книгам. В подготовленном корпусе отбрасываются полные дубликаты текста. Поиск near-duplicates и проверка пересечения с pretraining SmolLM2 остаются отдельными задачами. [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) · [PG-19](https://github.com/google-deepmind/pg19)

Train corpus содержит 48 830 последовательностей по 2048 входных токенов. Каждый блок из десяти содержит восемь окон FineWeb-Edu, одно PG-19, одно synthetic. Две синтетические задачи используют разные диапазоны ключей и значений для train/dev/test. Для синтетики маска включает ответ и завершающую точку. Prompt IDs доступны как префикс строки токенов до `answer_start`. `train_manifest.json`, `eval_manifest.json` и sidecar JSONL фиксируют порядок, IDs документов, offsets, границы ответов и хеши. Данные не pack-ятся, BOS/EOS не добавляются автоматически. При недостатке окон подготовка завершается с недостающими квотами. Для ограниченного теста можно установить меньшие `data.train_sequences`, `data.natural_per_length` и `data.synthetic_per_bin` в отдельную папку.

### Аудит подготовленного корпуса

```bash
fbt action=verify_data data.prepared_dir=data/prepared out=data/prepared
```

Команда сверяет SHA-256 всех выходных файлов и токенизатора, квоты и порядок общего train-потока, допустимые token IDs, границы синтетических ответов, разбиения по документам и точные дубликаты окон между split. Если рядом с исходными данными лежит `source_manifest.json`, команда также сверяет размеры и SHA-256 перечисленных исходных файлов и принадлежность книг официальным спискам PG-19. Результат и максимальный объём в целых optimizer batches сохраняются в `corpus_verification.json`. Для PG-19 одна книга может дать по одному окну на разных длинах внутри своего официального split.

## Проверки и профиль

```bash
OMP_NUM_THREADS=2 FBT_MODEL_PATH="$PWD/data/model" python -m pytest -q -rs -m 'not cuda'
fbt --config-name smoke out=runs/smoke data.prepared_dir=runs/smoke/data

export FBT_MODEL_PATH="$PWD/data/model" FBT_REAL_GPU=1 FBT_REQUIRE_CUDA=1
srun --nodes=1 --ntasks=1 --cpus-per-task=6 --gres=gpu:1 --time=00:12:00 \
  python -m pytest -q -rs -s -m cuda
```

CPU smoke создаёт маленькие тестовые данные, обучает все пять вариантов на двух шагах, сохраняет checkpoints, загружает их для exact evaluation, запускает бенчмарк и собирает отчёт. GPU smoke проверяет FlashAttention на GQA, обе реализации FAR и по одному шагу SmolLM2 для каждого эксперимента. `far_direct` — стабильный default. `near_subtract` доступен для предварительной калибровки и может терять точность при малой массе FAR. Не меняйте метод после калибровки. Dense attention ограничен 512 токенами и предназначен для тестов. При отсутствии FA2 длинный запуск завершается ошибкой.

Короткая проверка DDP на двух GPU после CPU smoke:

```bash
srun --nodes=1 --ntasks=1 --cpus-per-task=8 --gres=gpu:2 --time=00:06:00 \
  python -m torch.distributed.run --standalone --nproc_per_node=2 -m fbt_kv.cli \
  --config-name smoke action=train out=runs/ddp-smoke data.prepared_dir=runs/smoke/data \
  training.device=cuda training.dtype=bf16 training.micro_batch_sequences=1 \
  model.attention_backend=flash_attn2
```

## Отдельные запуски и 20 часов

Исполняемые команды ниже выделяют четыре GPU для финального слота. `--dry-run` выводит команды и не вызывает Slurm.

```bash
bash scripts/run_pilot.sh --dry-run --out runs/pilot

mkdir -p runs
sbatch --nodes=1 --ntasks=1 --cpus-per-task=24 --gres=gpu:4 --time=02:00:00 \
  --output=runs/preflight-%j.log scripts/preflight.sh --execute --out runs/pilot

for e in e0 e1 e2 e3; do
  bash scripts/train_slurm.sh "$e" "out=runs/pilot/${e^^}" \
    training.pilot_plan=runs/pilot/preflight/pilot_plan.json
done
bash scripts/train_slurm.sh e4 out=runs/pilot/E4 \
  training.pilot_plan=runs/pilot/preflight/pilot_plan.json

sbatch --nodes=1 --ntasks=1 --cpus-per-task=24 --gres=gpu:4 --time=20:00:00 \
  --output=runs/pilot-%j.log scripts/run_pilot.sh --execute --out runs/pilot
```

Для полного запуска выберите новый `--out`. План ограничивает preflight двумя часами, E0–E3 двенадцатью часами параллельно, E4 тремя часами DDP. Для оценки предусмотрены два часа и до часа резерва. Когда этап завершается раньше, следующий может начаться сразу в пределах своего бюджета. Preflight фиксирует N* из скоростей по каждому K, доступного объёма данных и 85% временного бюджета. Основной запуск проверяет соответствие профилю. Все пять веток стартуют с одних весов SmolLM2. Время подготовки модели и корпуса следует вынести за пределы GPU-слота.

Каждый запуск сохраняет `config.yaml`, `environment.json`, `metrics.jsonl`, `status.json`, атомарный `resume.pt` и общие снимки `step_*.pt`. `equal_tokens.pt` появляется, когда достигнут N*. Для продолжения в пределах лимита времени задайте `training.extend_to_time_cap=true`. `time_cap.pt` хранится отдельно при дополнительном или прерванном прогрессе. Модельные снимки по умолчанию экспортируются в BF16, `resume.pt` сохраняет FP32 master weights, optimizer, scheduler и RNG каждого rank. Для возобновления добавьте `training.resume=runs/pilot/E3/resume.pt` к исходной команде E3 с тем же effective batch и world size.

## Оценка, память и отчёт

```bash
COMMON=(experiment=e3 inference.checkpoint=runs/pilot/E3/equal_tokens.pt out=runs/pilot/eval/E3)

srun --gres=gpu:1 --time=00:30:00 fbt action=evaluate "${COMMON[@]}" inference.limit=16
srun --gres=gpu:1 --time=00:30:00 fbt action=evaluate "${COMMON[@]}" inference.mode=grid inference.limit=64
srun --gres=gpu:1 --time=00:30:00 fbt action=evaluate "${COMMON[@]}" \
  inference.suite=synthetic inference.limit=64 inference.greedy_limit=8
srun --gres=gpu:1 --time=00:10:00 fbt action=benchmark "${COMMON[@]}" \
  inference.mode=parallel inference.k=2 inference.batch_size=8 inference.bench_capacity=8192
fbt action=report report_root=runs/pilot out=runs/pilot/report
```

В exact teacher-forced replay состояние сбрасывается перед каждым batch. `inference.mode=grid` оценивает K=1,2,3,4,8 для feedback-экспериментов. `inference.mode=approx` оценивает хвост после `inference.prompt_length`. `inference.length=4096` или 8192 использует соответствующий набор natural. При оценке снимков backend и FAR наследуются от обучения. Опция `inference.override_backend=true` разрешает явный диагностический override. Greedy для synthetic сравнивает ID ответа с завершающей точкой и берёт предписанное число токенов для примера. Режимы оценки записываются отдельно.

Бенчмарк использует фиксированные токены, CUDA synchronization, warmup и повторы. Вывод содержит время prefill, TTFT до первого argmax, throughput последующего декодирования, выделенные/занятые байты KV, carry и статистику CUDA allocator. Для capacity 8192 prompt по умолчанию содержит 8160 токенов, затем декодируются 32. Отчёт использует общую ступень сохранения и пересечение ID E0–E4 для сравнения exact 2K. В отдельные CSV входят результаты на time cap, paired NLL, exact–K mismatch и бенчмарки. Отсутствующие измерения отображаются как `NA`.

Теоретический BF16 KV на одну последовательность составляет 80/320 MiB при 2K/8K в E0 и 18.75/48.75 MiB в E1–E4. Эти числа описывают K/V; реальный VRAM дополнительно включает веса, carry и рабочие буферы. Качество, throughput и N* получают из фактических запусков.

## Допущения пилота

- `G=1` и K-pass обучение приближают точную рекурсию. E2/E3 добавляют ~3.9 млн параметров относительно E1. E4 реализует контроль с компактным last-hidden carry, вдохновлённый FBT.
- Основной CUDA-метод `far_direct` избегает BF16 cancellation. Для сохранения одинакового обычного attention path реализация запрашивает LSE отдельным FA2 вызовом. Дополнительная работа учитывается в калибровке.
- Cache работает с equal-length batches. Exact generation поддерживает фиксированное число токенов; остановка по EOS и variable-length batches остаются расширениями.
- Используются полные document hashes, одно зерно обучения и общий набор данных. Степень обобщения на другие seeds и пересечение с pretraining не определены.

## Проверено на сервере

- CPU-тесты включают загрузку зафиксированных весов, подсчёт параметров, работу реального токенизатора с локальными тестовыми шардами, причинность и точный resume. Логиты E0 совпали с HF FP32 на длинах 1, 9 и 33.
- Один Slurm-запуск на A100-SXM4-80GB выполнил семь CUDA-тестов. Каждый из E0–E4 сделал один шаг с реальными весами. Для E3 прошёл exact decode за окном W=256. При T=263 и W=256 относительная RMS-ошибка FAR к плотному эталону составила 0.257% для `far_direct` и 2.23% для `near_subtract`.
- Slurm smoke на двух A100 выполнил два шага с accumulation, общим batch из четырёх последовательностей и записью полного checkpoint. Прошли CPU end-to-end smoke для пяти вариантов и dry run 20-часового плана.
- CUDA-бенчмарк базовых весов с B=1 и BF16 измерил физические 80/320 MiB KV в E0 и 18.75/48.75 MiB в E3 при 2K/8K. Carry E3 занял ещё 1024 байта. Это измерение cache, дообучение в бенчмарке не выполнялось.

Калибровка N* на четырёх GPU, полная подготовка FineWeb-Edu/PG-19 и сравнение качества обученных моделей остаются этапами пилота.
