
import sqlite3
import json
from pathlib import Path
from datetime import datetime


# =====================================================
# PROJECT AND DATABASE PATHS
# =====================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATABASE_DIR = PROJECT_DIR / "database"
DATABASE_FILE = DATABASE_DIR / "experiments.db"

UNLOCK_TARGET = 3

BUILT_IN_DATASETS = {
    "Iris",
    "Titanic",
    "House Pricing",
    "Student Performance",
    "Mall Customers"
}


# =====================================================
# DATABASE CONNECTION
# =====================================================

def get_connection():
    DATABASE_DIR.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DATABASE_FILE)
    connection.row_factory = sqlite3.Row

    return connection


# =====================================================
# DATABASE INITIALIZATION
# =====================================================

def init_database():
    """Create required tables without deleting existing records."""

    with get_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS experiments (
                experiment_id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                experiment_type TEXT DEFAULT 'baseline',
                dataset_name TEXT NOT NULL,
                task_type TEXT,
                algorithm TEXT NOT NULL,
                parameters TEXT,
                metrics TEXT,
                training_time REAL,
                model_path TEXT,
                notes TEXT
            )
        """)

        # Preserve compatibility with older database versions.
        columns = {
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(experiments)"
            ).fetchall()
        }

        if "experiment_type" not in columns:
            connection.execute("""
                ALTER TABLE experiments
                ADD COLUMN experiment_type TEXT DEFAULT 'baseline'
            """)

        # Persistent application settings.
        connection.execute("""
            CREATE TABLE IF NOT EXISTS app_settings (
                setting_key TEXT PRIMARY KEY,
                setting_value TEXT NOT NULL
            )
        """)

        # Start the new unlock counter at zero.
        # INSERT OR IGNORE preserves progress on future restarts.
        connection.execute("""
            INSERT OR IGNORE INTO app_settings (
                setting_key,
                setting_value
            )
            VALUES ('successful_builtin_experiments', '0')
        """)


# =====================================================
# UPLOAD UNLOCK PROGRESS
# =====================================================

def get_unlock_progress():
    """Return the number of qualifying experiments completed."""

    with get_connection() as connection:

        row = connection.execute("""
            SELECT setting_value
            FROM app_settings
            WHERE setting_key = 'successful_builtin_experiments'
        """).fetchone()

    if row is None:
        return 0

    try:
        return max(0, int(row["setting_value"]))
    except (TypeError, ValueError):
        return 0


def get_unlock_status():
    """Return progress, remaining experiments and unlock status."""

    completed = get_unlock_progress()

    return {
        "completed": completed,
        "required": UNLOCK_TARGET,
        "remaining": max(0, UNLOCK_TARGET - completed),
        "unlocked": completed >= UNLOCK_TARGET
    }


def is_builtin_dataset(dataset_name):
    """Check whether a dataset is one of the five built-in datasets."""

    return dataset_name in BUILT_IN_DATASETS


def increment_unlock_progress():
    """
    Increment the counter.

    Call this only after a new built-in dataset experiment
    has successfully completed both training and evaluation.

    Prefer save_experiment(count_toward_unlock=True) so that
    saving and counting happen in the same database transaction.
    """

    with get_connection() as connection:

        connection.execute("""
            UPDATE app_settings
            SET setting_value = CAST(setting_value AS INTEGER) + 1
            WHERE setting_key = 'successful_builtin_experiments'
        """)

        row = connection.execute("""
            SELECT setting_value
            FROM app_settings
            WHERE setting_key = 'successful_builtin_experiments'
        """).fetchone()

    return int(row["setting_value"])


# =====================================================
# SAVE EXPERIMENT
# =====================================================

def save_experiment(
    dataset_name,
    algorithm,
    metrics,
    parameters=None,
    task_type=None,
    training_time=None,
    model_path=None,
    notes=None,
    experiment_type="baseline",
    count_toward_unlock=False
):
    """
    Save a completed experiment.

    count_toward_unlock defaults to False so existing scripts
    and old experiment workflows do not affect the new counter.

    Set it to True only after successful training AND evaluation
    of a new built-in dataset experiment.
    """

    should_count = (
        count_toward_unlock
        and is_builtin_dataset(dataset_name)
    )

    with get_connection() as connection:

        cursor = connection.execute("""
            INSERT INTO experiments (
                timestamp,
                experiment_type,
                dataset_name,
                task_type,
                algorithm,
                parameters,
                metrics,
                training_time,
                model_path,
                notes
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            experiment_type,
            dataset_name,
            task_type,
            algorithm,
            json.dumps(parameters or {}, default=str),
            json.dumps(metrics or {}, default=str),
            training_time,
            str(model_path) if model_path else None,
            notes
        ))

        experiment_id = cursor.lastrowid

        # Save and count atomically.
        if should_count:

            connection.execute("""
                UPDATE app_settings
                SET setting_value = CAST(setting_value AS INTEGER) + 1
                WHERE setting_key = 'successful_builtin_experiments'
            """)

    return experiment_id


# =====================================================
# GET ALL EXPERIMENTS
# =====================================================

def get_experiments():
    """Retrieve all experiments, newest first."""

    with get_connection() as connection:

        rows = connection.execute("""
            SELECT * FROM experiments
            ORDER BY experiment_id DESC
        """).fetchall()

    experiments = []

    for row in rows:

        experiment = dict(row)

        experiment["parameters"] = json.loads(
            experiment["parameters"] or "{}"
        )

        experiment["metrics"] = json.loads(
            experiment["metrics"] or "{}"
        )

        experiments.append(experiment)

    return experiments


# =====================================================
# GET ONE EXPERIMENT
# =====================================================

def get_experiment_by_id(experiment_id):
    """Retrieve one experiment using its ID."""

    with get_connection() as connection:

        row = connection.execute("""
            SELECT * FROM experiments
            WHERE experiment_id = ?
        """, (experiment_id,)).fetchone()

    if row is None:
        return None

    experiment = dict(row)

    experiment["parameters"] = json.loads(
        experiment["parameters"] or "{}"
    )

    experiment["metrics"] = json.loads(
        experiment["metrics"] or "{}"
    )

    return experiment


# =====================================================
# COMPARE EXPERIMENTS
# =====================================================

def compare_experiments(experiment_ids):
    """Retrieve selected experiments for comparison."""

    if not experiment_ids:
        return []

    placeholders = ",".join(
        "?" for _ in experiment_ids
    )

    with get_connection() as connection:

        rows = connection.execute(
            f"""
            SELECT * FROM experiments
            WHERE experiment_id IN ({placeholders})
            ORDER BY experiment_id
            """,
            tuple(experiment_ids)
        ).fetchall()

    experiments = []

    for row in rows:

        experiment = dict(row)

        experiment["parameters"] = json.loads(
            experiment["parameters"] or "{}"
        )

        experiment["metrics"] = json.loads(
            experiment["metrics"] or "{}"
        )

        experiments.append(experiment)

    return experiments


# =====================================================
# INITIALIZE DATABASE
# =====================================================

init_database()
