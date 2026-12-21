"""The template generator must not depend on the day it runs (frozen set: 2026-12-08)."""
import importlib.util
import json
from datetime import datetime
from pathlib import Path

import faker.providers.date_time as faker_dates
from faker import Faker

ROOT = Path(__file__).resolve().parents[1]


def test_birth_dates_do_not_depend_on_the_current_day(monkeypatch):
    spec = importlib.util.spec_from_file_location("make_templates", ROOT / "tools/templates/make_templates.py")
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)

    class Later(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2027, 6, 1, tzinfo=tz)

    def draw():
        fake = Faker("tr_TR")
        fake.seed_instance(generator.variant_seed(42, "email_view", 1))
        return [generator.birth_date(fake) for _ in range(20)]

    before = draw()
    monkeypatch.setattr(faker_dates, "datetime", Later)
    assert draw() == before


def test_frozen_ground_truth_names_the_generator_version_in_use():
    text = (ROOT / "tools/templates/make_templates.py").read_text(encoding="utf-8")
    truth = json.loads((ROOT / "data/templates/ground_truth/email_view_001.json").read_text(encoding="utf-8"))
    assert f'GENERATOR_VERSION = "{truth["generator_version"]}"' in text
