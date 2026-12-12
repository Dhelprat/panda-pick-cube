import csv
import json
import os
import shutil
import subprocess


def last_checkpoint(folder):
    files = {}
    for path in folder.glob("model_*.pt"):
        number = path.stem.split("_")[-1]
        if number.isdigit():
            files[int(number)] = path
    if not files:
        raise FileNotFoundError(f"В папке {folder} нет чекпоинтов.")
    return files[max(files)]


def reward_curve(folder, tag="Train/mean_reward"):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    events = EventAccumulator(str(folder), size_guidance={"scalars": 0})
    events.Reload()
    return events.Scalars(tag)


def reward_change(script):
    for line in script.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("raw_env = registry.load"):
            break
        if line.startswith("env_cfg.reward_config.scales."):
            return line
    return ""


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def run_script(command, root, source, log):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(source)
    env["MUJOCO_GL"] = "egl"
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    print(f"Ход выполнения записывается в {log}")
    with log.open("w", encoding="utf-8") as file:
        subprocess.run(command, cwd=root, env=env, stdout=file, stderr=subprocess.STDOUT, check=True)


def train(root, source, python, name, num_envs, iterations, change):
    folder = root / "logs" / name
    info = folder / "training.json"
    settings = {}
    if iterations != 1001:
        settings["MAX_ITERS"] = iterations
    if change:
        settings["assignment"] = change

    if info.exists():
        saved = json.loads(info.read_text())
        if saved["settings"] != settings or saved["num_envs"] != num_envs or saved["iterations"] != iterations:
            raise ValueError(f"Настройки {name} изменились. Нужен новый номер серии.")
        checkpoint = last_checkpoint(folder)
        if checkpoint.name != saved["checkpoint"]:
            raise ValueError(f"Чекпоинт {name} не совпадает с журналом.")
        print(f"{name} использует сохранённый чекпоинт.")
        return checkpoint

    original = source.parent / "logs" / name / "train.py"
    if reward_change(original) != change:
        raise ValueError(f"Вес награды в {original} отличается от настройки опыта.")
    if folder.exists():
        raise ValueError(f"В папке {folder} остался незавершённый запуск. Нужен новый номер серии.")
    folder.mkdir(parents=True)
    script = folder / "train.py"
    shutil.copyfile(original, script)
    log = folder / "training.log"
    command = [python, "-u", str(script), "--exp_name", name, "--num_envs", str(num_envs),
               "--max_iters", str(iterations), "--seed", "1"]
    run_script(command, root, source, log)

    checkpoint = last_checkpoint(folder)
    point = reward_curve(folder)[-1]
    if point.step != iterations - 1 or checkpoint.name != f"model_{point.step}.pt":
        raise ValueError(f"Обучение {name} не завершено.")
    seconds = int(log.read_text().split("Обучение завершено за ")[-1].split()[0])
    save_json(info, {
        "experiment": name, "settings": settings, "num_envs": num_envs,
        "iterations": iterations, "checkpoint": checkpoint.name, "last_step": point.step,
        "mean_reward": point.value, "training_seconds": seconds,
    })
    return checkpoint


def evaluate(root, source, python, name, checkpoint):
    folder = root / "results" / name
    folder.mkdir(parents=True, exist_ok=True)
    info = folder / "evaluation.json"
    video = folder / "rollout.mp4"
    table = folder / "episodes.csv"

    if info.exists():
        saved = json.loads(info.read_text())
        if saved["checkpoint"] != checkpoint.name or saved["episodes"] != 10 or saved["seed"] != 42:
            raise ValueError(f"Настройки проверки {name} не совпадают.")
        if not table.is_file() or not video.is_file():
            raise FileNotFoundError(f"В {folder} нет таблицы или видео.")
        return

    command = [python, "-u", str(source / "inference.py"), "--checkpoint", str(checkpoint),
               "--episodes", "10", "--seed", "42", "--record", str(video), "--csv", str(table)]
    run_script(command, root, source, folder / "inference.log")
    with table.open(encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    if [int(row["Seed"]) for row in rows] != list(range(42, 52)) or not video.stat().st_size:
        raise ValueError(f"Не все эпизоды {name} записаны.")
    save_json(info, {
        "experiment": name, "checkpoint": checkpoint.name, "episodes": len(rows), "seed": 42,
        "grasps": sum(int(row["Захват"]) for row in rows),
        "successes": sum(int(row["Доставка"]) for row in rows),
    })
