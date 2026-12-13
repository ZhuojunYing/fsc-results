"""Exercise the portable entry points with synthetic controllers and banks."""

from contextlib import redirect_stderr
import hashlib
import io as streams
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from memory_only import main as memory
from memory_only.closed_loop import Sampling
from model import evaluation, io, lookup, quadratic
from model.initialization import factor
from sampling_only import calibration
from model import main as full
from sampling_only import fit as feature_fit
from sampling_only import main as sampling


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs"


def options(**values):
    return [part for key, val in values.items() for part in ("--" + key.replace("_", "-"), str(val))]


class EntryPointTest(unittest.TestCase):
    def test_help_and_missing_checkpoint(self):
        commands = {
            "model": ("train", "evaluate"),
            "memory_only": ("generate", "fit", "evaluate", "summarize"),
            "sampling_only": ("calibrate", "fit", "pool", "transfer", "summarize"),
        }
        for module, expected in commands.items():
            result = subprocess.run([sys.executable, "-m", module + ".main", "--help"],
                                    check=True, capture_output=True, text=True)
            for command in expected:
                self.assertIn(command, result.stdout)
        with redirect_stderr(streams.StringIO()) as captured, self.assertRaises(SystemExit):
            full.main(["evaluate", *options(config=CONFIG/"model/historical_quadratic.json",
                                            checkpoint="missing.npz")])
        self.assertIn("Missing input file", captured.getvalue())

    def test_native_fit_and_portable_checkpoint(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = root / "model.json"
            recipe = root / "recipe.json"
            io.write(cfg, {"model": dict(io.read(CONFIG/"model/historical_quadratic.json")["model"], K=2)})
            io.write(recipe, dict(settings=dict(
                training_worlds=12, training_world_seed=722, chunk=6, seconds=120,
                refresh_training_worlds=True, plans_per_move=3, protection_steps=2,
                joint_steps=2, plan_moves=6,
            ), milestones=[35, 65], checkpoint_trials=20,
                checkpoint_bank=dict(world=3, noise=4, policy=5, memory=6)))
            run = options(config=cfg, recipe=recipe, output_dir=root/"fit")
            selected = full.main(["train", *run])
            self.assertEqual(selected["status"], "complete")
            self.assertEqual(selected, full.main(["train", *run, "--resume"]))
            result = full.main(["evaluate", *options(config=cfg,
                checkpoint=root/"fit"/selected["selected"]["checkpoint"])])
            self.assertAlmostEqual(result["reward"] - .01 * result["observations"], result["utility"])

    def test_external_replay_cli(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            stored = root/"donor.npz"
            lookup.save(stored, lookup.initial(4., 2, 7), 4.)
            cfg = root/"memory.json"
            io.write(cfg, {"receiver": dict(method="replay", sigma=4., K=2, seed=7)})
            knobs = dict(epochs=2, train_trials=80, checkpoint_trials=60, test_trials=300,
                         batch=16, learning_rate=.003, gradient_clip=10., checkpoint_every=1)
            with patch.dict(memory.settings.STAGE_B, knobs):
                for i, role in enumerate(("train", "checkpoint", "test")):
                    memory.main(["generate", *options(config=cfg, source=stored, kind="lookup",
                        role=role, world_seed=2*i+1, policy_seed=2*i+2, output_dir=root/role)])
                run = memory.main(["fit", *options(config=cfg, train_bank=root/"train/bank.npz",
                    checkpoint_bank=root/"checkpoint/bank.npz", output_dir=root/"receiver")])
                self.assertEqual(run["status"], "complete")
                result = memory.main(["evaluate", *options(config=cfg, test_bank=root/"test/bank.npz",
                    receiver_seed=12, checkpoint=root/"receiver/fit/selected_1.npz",
                    output_dir=root/"evaluation")])
                self.assertTrue(result["certified"])
            summary = memory.main(["summarize", str(root/"evaluation/report.json")])
            self.assertAlmostEqual(summary[0]["reward"] - .01 * summary[0]["N"], summary[0]["J"])

    def test_closed_loop_receiver_cli(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            table = root/"arms.npz"
            p = np.broadcast_to([.2, .3, .5], (29, 2, 3))
            Sampling(p, p[0, 0]).save(table)
            cfg = root/"memory.json"
            io.write(cfg, {"receiver": dict(method="closed_loop", sigma=4., K=2, seed=7)})
            # The tiny schedule is solely for the test harness.
            fit_receiver = memory.closed_loop_training.run
            with patch.object(memory.closed_loop_training, "run", side_effect=lambda path, initial, sigma,
                    family, frozen, steps, identity: fit_receiver(
                        path, initial, sigma, family, frozen, 2, identity, standard=2)):
                result = memory.main(["fit", *options(config=cfg, arm_table=table, output_dir=root/"fit")])
            self.assertEqual(result["status"], "complete")
            with patch.dict(memory.settings.STAGE_B, test_trials=300):
                result = memory.main(["evaluate", *options(config=cfg, arm_table=table,
                    checkpoint=root/"fit/fit/selected_1.npz", world_seed=10, policy_seed=11,
                    output_dir=root/"evaluate")])
            self.assertTrue(result["certified"])

    def test_stationary_sampling_cli(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = CONFIG/"sampling_only/stationary_single_z.json"
            source = root/"source.npz"
            t = quadratic.Task("bandit3", .01, 30, sigma=4., quadrature_order=128)
            quadratic.initial(t, 2, 7).save(source)
            frozen = root/"frozen"
            sampling.main(["calibrate", *options(config=config, source=source, output_dir=frozen)])
            registry = root/"sources.json"
            io.write(registry, dict(checkpoints=[0, 1, 2, 3], sources=[dict(
                index=0, K=2, sigma=4., seed=7, source="source.npz", features="frozen/frozen.npz",
                calibration_receipt="frozen/calibration.json", banks=dict(checkpoint=41, validation=42, test=43))]))
            tiny = SimpleNamespace(variant="stationary_single", steps=3, learning_rate=.03,
                                   checkpoint_trials=40, validation_trials=60, test_trials=300)
            with patch.object(sampling.configurations, "load_config", return_value=tiny), \
                    patch.object(feature_fit, "ELIGIBLE", (1, 2, 3)):
                result = sampling.main(["fit", *options(config=config, registry=registry, index=0,
                                       output_dir=root/"fit")])
                self.assertEqual(result["updates"], 3)
                transfer = sampling.main(["transfer", *options(config=config, registry=registry,
                    selected=root/"fit/selection.json", target=0, output_dir=root/"transfer")])
            self.assertEqual(transfer["relation"], "own")
            self.assertTrue(transfer["certified"])
            self.assertAlmostEqual(transfer["reward"] - .01 * transfer["observations"], transfer["utility"])

    def test_original_stationary_cache_and_pooled_selection(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = CONFIG/"sampling_only/stationary_pooled_z.json"
            t = quadratic.Task("bandit3", .01, 30, sigma=4., quadrature_order=128)
            rows = []
            for index, seed in enumerate((7, 9)):
                source = root/f"source_{index}.npz"
                folder = root/f"frozen_{index}"
                folder.mkdir()
                controller = quadratic.initial(t, 2, seed)
                controller.save(source)
                report = calibration.calibrate(source, folder, pooled=True)
                arrays = io.arrays(folder/"frozen.npz")
                frozen = dict(router=controller.parameters, d=factor(controller.pi)[2], tau=controller.tau,
                              G=arrays["G"], B=arrays["B"], arm_features=arrays["arm"],
                              stop_features=arrays["stop"])
                row = dict(index=index, K=2, sigma=4., seed=seed, source=source.name,
                           features=f"{folder.name}/frozen.npz", calibration_receipt=f"{folder.name}/historical.json",
                           banks=dict(checkpoint_f0=50+index, validation_f0=80+index, test=120+index))
                certificate = report["certificate"]
                io.write(folder/"historical.json", dict(status="passed", identity=row,
                    integration=certificate["integration"], tighter_integration=certificate["tighter_integration"],
                    frozen_hashes={key: hashlib.sha256(array.tobytes()).hexdigest() for key, array in frozen.items()}))
                rows.append(row)
            registry = root/"pool.json"
            io.write(registry, dict(checkpoints=[0, 1, 2, 3], sources=rows))
            actor = dict(index=0, fold=0, capacity=2, sigma=4., train=[0, 1], heldout=[])
            starts = [dict(actor=0, start=i, perturbation_seed=[9, i], perturbation_SD=.1 if i else 0)
                      for i in range(3)]
            tiny = SimpleNamespace(variant="stationary_pooled_z", steps=3, learning_rate=.03,
                                   checkpoint_trials=40, validation_trials=60, test_trials=300)
            with patch.object(sampling.configurations, "load_config", return_value=tiny), \
                    patch.object(feature_fit, "ELIGIBLE", (1, 2, 3)), \
                    patch.object(sampling.design, "sources", return_value=rows), \
                    patch.object(sampling.design, "grid", return_value=([actor], starts, [])):
                selected = sampling.main(["pool", *options(config=cfg, registry=registry, actor=0,
                                         output_dir=root/"pool")])
                with redirect_stderr(streams.StringIO()) as captured, self.assertRaises(SystemExit):
                    sampling.main(["transfer", *options(config=cfg, registry=registry, target=1,
                        selected=root/"pool/selection.json", output_dir=root/"bad_transfer")])
            self.assertIn("not held out", captured.getvalue())
            results = io.read(root/"pool/selection.json")
            eligible = [r for r in results["candidates"] if r["step"] in (1, 2, 3)]
            self.assertEqual(len(eligible), 9)
            self.assertEqual(selected["chosen"], min(eligible,
                             key=lambda r: (-r["validation_utility"], r["step"], r["start"])))

    def test_visit_bank_execution_matches_preserved_rollout(self):
        from model import diagnostics
        from model.routers import Controller

        t = quadratic.Task("bandit3", .01, 30, sigma=4., quadrature_order=128)
        q = quadratic.initial(t, 2, 7)
        c = Controller(q.pi, q.parameters, q.tau, "quadratic", 4., q_override=q.q)
        bank = evaluation.visit_bank(t, 64, 321)
        first = np.array([.31, .39, .30])
        historical_action_table = diagnostics.action_table
        def with_first(task, controller, depth):
            if depth == 0:
                return np.broadcast_to(np.r_[first, np.zeros(3)], controller.pi.shape)
            return historical_action_table(task, controller, depth)
        with patch.object(diagnostics, "action_table", with_first):
            expected = diagnostics.rollout(t, c, bank)["metrics"]
        result = evaluation.conditional_trials(t, c, first, bank)
        for key, name in (("reward", "expected_reward"), ("observations", "N"), ("utility", "expected_J")):
            np.testing.assert_array_equal(result[key], expected[name])
